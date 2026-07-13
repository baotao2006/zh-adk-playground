mod examples;

use axum::{
    extract::Json,
    http::StatusCode,
    response::{
        sse::{Event, Sse},
        IntoResponse,
    },
    routing::{get, post},
    Router,
};
use serde::{Deserialize, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::Mutex;
use tower_http::cors::{Any, CorsLayer};
use tower_http::services::ServeDir;

#[derive(Deserialize)]
struct RunRequest {
    code: String,
    #[serde(default = "default_example")]
    example_id: String,
}

fn default_example() -> String {
    "custom".into()
}

#[derive(Serialize, Clone)]
struct RunSummary {
    compile_ms: u64,
    run_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    input_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    total_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cost_estimate: Option<f64>,
}

#[derive(Serialize, Clone)]
struct RunResponse {
    success: bool,
    stdout: String,
    stderr: String,
    duration_ms: u64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    traces: Vec<TraceEvent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    summary: Option<RunSummary>,
}

#[derive(Serialize, Clone)]
struct TraceEvent {
    timestamp_ms: u64,
    level: String,
    name: String,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    agent: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<String>,
    kind: String, // "agent", "llm", "tool_call", "tool_result", "info", "warn"
    #[serde(skip_serializing_if = "String::is_empty")]
    target: String,
}

/// 需要转发到示例进程的所有 API 密钥环境变量
const ENV_KEYS: &[&str] = &[
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "DEEPSEEK_API_KEY",
    "MISTRAL_API_KEY",
    "XAI_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENROUTER_MODEL",
    "AZURE_AI_ENDPOINT",
    "AZURE_AI_API_KEY",
    "AZURE_AI_MODEL",
    "AWS_REGION",
    "AWS_DEFAULT_REGION",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "BEDROCK_MODEL_ID",
    "POSTGRES_URL",
    "MONGODB_URL",
    "NEO4J_URL",
    "NEO4J_USER",
    "NEO4J_PASS",
];

/// 如果为 true 则服务器处于公共（受限）模式。
/// 在公共模式下，只能执行已注册的示例。
fn is_public_mode() -> bool {
    std::env::var("PLAYGROUND_MODE")
        .map(|v| v.eq_ignore_ascii_case("public"))
        .unwrap_or(false)
}

async fn health() -> &'static str {
    "ok"
}

async fn list_examples() -> Json<Vec<examples::Example>> {
    Json(examples::load_examples())
}

/// 解析要执行的代码。在公共模式下，只允许已注册的示例。
/// 如果被拒绝则返回 Ok(code) 或 Err(response)。
fn resolve_code(req: &RunRequest) -> Result<String, RunResponse> {
    if is_public_mode() {
        let examples = examples::load_examples();
        if let Some(ex) = examples.iter().find(|e| e.id == req.example_id) {
            Ok(ex.code.clone())
        } else {
            Err(RunResponse {
                success: false,
                stdout: String::new(),
                stderr: "公共模式：只能执行已注册的示例。请从侧边栏选择一个示例。"
                    .into(),
                duration_ms: 0,
                traces: Vec::new(),
                summary: None,
            })
        }
    } else {
        Ok(req.code.clone())
    }
}

async fn run_code(
    state: axum::extract::State<AppState>,
    Json(req): Json<RunRequest>,
) -> impl IntoResponse {
    let code = match resolve_code(&req) {
        Ok(c) => c,
        Err(resp) => return (StatusCode::OK, Json(resp)),
    };
    let workspace = &state.workspace_dir;
    let _lock = state.build_lock.lock().await;
    let err = |s: String, ms: u64| RunResponse {
        success: false,
        stdout: String::new(),
        stderr: s,
        duration_ms: ms,
        traces: Vec::new(),
        summary: None,
    };

    let code_with_tracing = inject_tracing_init(&code);
    let source_hash = hash_source(&code_with_tracing);

    // 先检查二进制缓存
    let cached_binary = {
        let cache = state.binary_cache.lock().await;
        cache.get(&source_hash).cloned()
    };

    let start = std::time::Instant::now();
    let mut compile_ms = 0u64;

    let binary_path = if let Some(cached) = cached_binary {
        // 缓存命中——无需编译
        cached
    } else {
        // 缓存未命中——需要构建
        ensure_workspace(workspace).await;

        if let Err(e) = tokio::fs::write(workspace.join("src/main.rs"), &code_with_tracing).await {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(err(format!("写入源码失败: {e}"), 0)),
            );
        }

        let build_output = tokio::time::timeout(
            std::time::Duration::from_secs(2400),
            Command::new("cargo")
                .arg("build")
                .current_dir(workspace)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output(),
        )
        .await;
        compile_ms = start.elapsed().as_millis() as u64;

        let build_result = match build_output {
            Ok(Ok(o)) => o,
            Ok(Err(e)) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(err(format!("运行 cargo 失败: {e}"), compile_ms)),
                )
            }
            Err(_) => {
                return (
                    StatusCode::OK,
                    Json(err("构建超时（5 分钟限制）。".into(), compile_ms)),
                )
            }
        };
        if !build_result.status.success() {
            let stderr = String::from_utf8_lossy(&build_result.stderr).to_string();
            return (
                StatusCode::OK,
                Json(err(format!("编译失败:\n{stderr}"), compile_ms)),
            );
        }

        // 缓存二进制文件
        let built = workspace.join("target/debug/playground-run");
        let cache_dir = workspace.join("bin-cache");
        let _ = tokio::fs::create_dir_all(&cache_dir).await;
        let cached = cache_dir.join(format!("ex-{source_hash}"));
        if tokio::fs::copy(&built, &cached).await.is_ok() {
            state
                .binary_cache
                .lock()
                .await
                .insert(source_hash, cached.clone());
            cached
        } else {
            built
        }
    };

    // 在二进制工作目录旁边写入 .env
    let mut env_lines = Vec::new();
    for key in ENV_KEYS {
        if let Ok(val) = std::env::var(key) {
            env_lines.push(format!("{key}={val}"));
        }
    }
    if !env_lines.is_empty() {
        let _ = tokio::fs::write(workspace.join(".env"), env_lines.join("\n")).await;
    }

    // --- 运行阶段：直接执行缓存的二进制文件 ---
    let run_start = std::time::Instant::now();
    let mut run_cmd = Command::new(&binary_path);
    run_cmd
        .current_dir(workspace)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env(
            "RUST_LOG",
            "info,hyper=warn,reqwest=warn,h2=warn,rustls=warn,tonic=warn",
        );
    for key in ENV_KEYS {
        if let Ok(val) = std::env::var(key) {
            run_cmd.env(key, val);
        }
    }

    let run_output =
        tokio::time::timeout(std::time::Duration::from_secs(2400), run_cmd.output()).await;
    let run_ms = run_start.elapsed().as_millis() as u64;
    let duration_ms = start.elapsed().as_millis() as u64;

    match run_output {
        Ok(Ok(output)) => {
            let stdout = String::from_utf8_lossy(&output.stdout).to_string();
            let raw_stderr = String::from_utf8_lossy(&output.stderr).to_string();
            // 始终解析追踪——即使失败——这样 Trace 标签页就能正常工作
            // 并且 Output 标签页显示干净的错误文本而不是原始 JSON
            let (stderr, traces) = parse_traces(&raw_stderr, 0);
            let model = extract_model_from_code(&code);
            let (input_tokens, output_tokens, total_tokens) = extract_token_usage(&stdout);
            let cost_estimate = estimate_cost(model.as_deref(), input_tokens, output_tokens);
            let summary = Some(RunSummary {
                compile_ms,
                run_ms,
                model,
                input_tokens,
                output_tokens,
                total_tokens,
                cost_estimate,
            });
            (
                StatusCode::OK,
                Json(RunResponse {
                    success: output.status.success(),
                    stdout,
                    stderr,
                    duration_ms,
                    traces,
                    summary,
                }),
            )
        }
        Ok(Err(e)) => (
            StatusCode::OK,
            Json(err(format!("运行失败: {e}"), duration_ms)),
        ),
        Err(_) => (
            StatusCode::OK,
            Json(err("执行超时（2400 秒限制）".into(), duration_ms)),
        ),
    }
}

/// SSE 流式版本的 run_code。以流式方式传输 stdout/stderr 行。
async fn run_code_stream(
    state: axum::extract::State<AppState>,
    Json(req): Json<RunRequest>,
) -> impl IntoResponse {
    let code = match resolve_code(&req) {
        Ok(c) => c,
        Err(resp) => {
            let stream = futures::stream::once(async move {
                Ok::<_, std::convert::Infallible>(
                    Event::default()
                        .event("error")
                        .data(serde_json::to_string(&resp).unwrap_or_default()),
                )
            });
            return Sse::new(stream).into_response();
        }
    };

    let workspace = state.workspace_dir.clone();
    let binary_cache = state.binary_cache.clone();
    let build_lock = state.build_lock.clone();

    let stream = async_stream::stream! {
        let _lock = build_lock.lock().await;
        let code_with_tracing = inject_tracing_init(&code);
        let source_hash = hash_source(&code_with_tracing);

        // 检查二进制缓存
        let cached_binary = {
            let cache = binary_cache.lock().await;
            cache.get(&source_hash).cloned()
        };

        let start = std::time::Instant::now();
        let mut compile_ms = 0u64;

        let binary_path = if let Some(cached) = cached_binary {
            cached
        } else {
            ensure_workspace(&workspace).await;
            if let Err(e) = tokio::fs::write(workspace.join("src/main.rs"), &code_with_tracing).await {
                yield Ok::<_, std::convert::Infallible>(Event::default().event("error").data(format!("写入源码失败: {e}")));
                return;
            }

            yield Ok(Event::default().event("status").data("编译中"));

            let build_output = tokio::time::timeout(
                std::time::Duration::from_secs(2400),
                Command::new("cargo").arg("build").current_dir(&workspace)
                    .stdout(Stdio::piped()).stderr(Stdio::piped()).output(),
            ).await;
            compile_ms = start.elapsed().as_millis() as u64;

            match build_output {
                Ok(Ok(o)) if o.status.success() => {
                    let built = workspace.join("target/debug/playground-run");
                    let cache_dir = workspace.join("bin-cache");
                    let _ = tokio::fs::create_dir_all(&cache_dir).await;
                    let cached = cache_dir.join(format!("ex-{source_hash}"));
                    if tokio::fs::copy(&built, &cached).await.is_ok() {
                        binary_cache.lock().await.insert(source_hash, cached.clone());
                        cached
                    } else {
                        built
                    }
                }
                Ok(Ok(o)) => {
                    let stderr = String::from_utf8_lossy(&o.stderr).to_string();
                    yield Ok(Event::default().event("error").data(format!("编译失败:\n{stderr}")));
                    return;
                }
                Ok(Err(e)) => {
                    yield Ok(Event::default().event("error").data(format!("运行 cargo 失败: {e}")));
                    return;
                }
                Err(_) => {
                    yield Ok(Event::default().event("error").data("构建超时（5 分钟限制）。"));
                    return;
                }
            }
        };

        // 写入 .env
        let mut env_lines = Vec::new();
        for key in ENV_KEYS {
            if let Ok(val) = std::env::var(key) { env_lines.push(format!("{key}={val}")); }
        }
        if !env_lines.is_empty() {
            let _ = tokio::fs::write(workspace.join(".env"), env_lines.join("\n")).await;
        }

        yield Ok(Event::default().event("status").data(format!("运行中（编译耗时：{compile_ms}ms）")));

        // 通过管道 stdout/stderr 启动进程
        let mut cmd = Command::new(&binary_path);
        cmd.current_dir(&workspace)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env("RUST_LOG", "info,hyper=warn,reqwest=warn,h2=warn,rustls=warn,tonic=warn");
        for key in ENV_KEYS {
            if let Ok(val) = std::env::var(key) { cmd.env(key, val); }
        }
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                yield Ok(Event::default().event("error").data(format!("启动进程失败: {e}")));
                return;
            }
        };

        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();
        let mut stdout_reader = BufReader::new(stdout).lines();
        let mut stderr_reader = BufReader::new(stderr).lines();

        let run_start = std::time::Instant::now();
        let timeout = tokio::time::sleep(std::time::Duration::from_secs(2400));
        tokio::pin!(timeout);

        let mut all_stderr = Vec::new();

        loop {
            tokio::select! {
                line = stdout_reader.next_line() => {
                    match line {
                        Ok(Some(l)) => {
                            yield Ok(Event::default().event("stdout").data(l));
                        }
                        Ok(None) => break, // stdout 关闭
                        Err(_) => break,
                    }
                }
                line = stderr_reader.next_line() => {
                    match line {
                        Ok(Some(l)) => {
                            all_stderr.push(l.clone());
                            // 将追踪 JSON 行作为 trace 事件发送，跳过噪声
                            let t = l.trim();
                            if t.starts_with('{') {
                                yield Ok(Event::default().event("trace").data(l));
                            } else if !t.is_empty()
                                && !t.starts_with("Compiling ")
                                && !t.starts_with("Finished ")
                                && !t.starts_with("Running ")
                                && !t.starts_with("warning:")
                                && !t.contains("generated 1 warning")
                            {
                                yield Ok(Event::default().event("stderr").data(l));
                            }
                        }
                        Ok(None) => break,
                        Err(_) => break,
                    }
                }
                _ = &mut timeout => {
                    let _ = child.kill().await;
                    yield Ok(Event::default().event("error").data("执行超时（2400 秒限制）"));
                    break;
                }
            }
        }

        // 等待进程结束
        let status = child.wait().await;
        let run_ms = run_start.elapsed().as_millis() as u64;
        let success = status.map(|s| s.success()).unwrap_or(false);

        // 发送摘要
        let model = extract_model_from_code(&code);
        let summary = serde_json::json!({
            "success": success,
            "compile_ms": compile_ms,
            "run_ms": run_ms,
            "model": model,
        });
        yield Ok(Event::default().event("done").data(summary.to_string()));
    };

    Sse::new(stream).into_response()
}

/// 通过查找常见模式从用户代码中提取模型名称
fn extract_model_from_code(code: &str) -> Option<String> {
    // 辅助函数：提取位置之后的第 N 个带引号的字符串
    fn nth_quoted_string(text: &str, n: usize) -> Option<String> {
        let mut count = 0;
        let mut in_string = false;
        let mut start = 0;
        for (i, c) in text.char_indices() {
            if c == '"' {
                if in_string {
                    count += 1;
                    if count == n {
                        let s = &text[start..i];
                        if !s.is_empty() && s.len() < 60 {
                            return Some(s.to_string());
                        }
                    }
                    in_string = false;
                } else {
                    in_string = true;
                    start = i + 1;
                }
            }
            if c == ')' && !in_string {
                break;
            }
        }
        None
    }

    // 模式 1: GeminiModel::new(&key, "model-name") —— 第二个带引号的字符串
    if let Some(pos) = code.find("GeminiModel::new(") {
        let after = &code[pos + "GeminiModel::new(".len()..];
        if let Some(m) = nth_quoted_string(after, 2) {
            if !m.starts_with('&') {
                return Some(m);
            }
        }
    }

    // 模式 2: Provider::new(Config::new(key, "model")) —— 第二个带引号的字符串
    let config_patterns = [
        "OpenAIConfig::new(",
        "AnthropicConfig::new(",
        "OpenAICompatibleConfig::mistral(",
        "OpenAICompatibleConfig::xai(",
        "OpenRouterConfig::new(",
    ];
    for pat in &config_patterns {
        if let Some(pos) = code.find(pat) {
            let after = &code[pos + pat.len()..];
            if let Some(m) = nth_quoted_string(after, 2) {
                return Some(m);
            }
            // 回退：如果只有一个参数则取第一个带引号的字符串
            if let Some(m) = nth_quoted_string(after, 1) {
                if m.contains('-') || m.contains('/') {
                    return Some(m);
                }
            }
        }
    }

    // 模式 3: DeepSeekConfig::chat(key) 或 ::reasoner(key) —— 模型是隐式的
    if code.contains("DeepSeekConfig::reasoner(") {
        return Some("deepseek-reasoner".to_string());
    }
    if code.contains("DeepSeekConfig::chat(") {
        return Some("deepseek-chat".to_string());
    }

    // 模式 4: 直接字符串模式如 .model("gemini-...") 或 model: "gpt-..."
    let patterns = [".model(\"", "model: \"", "\"model\": \""];
    for pat in &patterns {
        if let Some(pos) = code.find(pat) {
            let after = &code[pos + pat.len()..];
            if let Some(end) = after.find('"') {
                let model = &after[..end];
                if !model.is_empty()
                    && model.len() < 60
                    && (model.contains('-') || model.contains('/'))
                {
                    return Some(model.to_string());
                }
            }
        }
    }
    None
}

/// 从 stdout 提取 token 用量
fn extract_token_usage(stdout: &str) -> (Option<u64>, Option<u64>, Option<u64>) {
    let mut input = None;
    let mut output = None;
    let mut total = None;

    for line in stdout.lines() {
        let lower = line.to_lowercase();
        if lower.contains("prompt") && lower.contains("token") {
            if let Some(n) = extract_last_number(line) {
                input = Some(n);
            }
        } else if (lower.contains("candidate")
            || lower.contains("output")
            || lower.contains("completion"))
            && lower.contains("token")
        {
            if let Some(n) = extract_last_number(line) {
                output = Some(n);
            }
        } else if lower.contains("total") && lower.contains("token") {
            if let Some(n) = extract_last_number(line) {
                total = Some(n);
            }
        } else if lower.contains("input:") && lower.contains("output:") {
            for p in line.split(',') {
                let pl = p.to_lowercase();
                if pl.contains("input") {
                    if let Some(n) = extract_last_number(p) {
                        input = Some(n);
                    }
                }
                if pl.contains("output") {
                    if let Some(n) = extract_last_number(p) {
                        output = Some(n);
                    }
                }
            }
        }
    }
    if total.is_none() {
        if let (Some(i), Some(o)) = (input, output) {
            total = Some(i + o);
        }
    }
    (input, output, total)
}

fn extract_last_number(s: &str) -> Option<u64> {
    s.split(|c: char| !c.is_ascii_digit())
        .filter(|w| !w.is_empty())
        .filter_map(|w| w.parse::<u64>().ok())
        .last()
}

/// 基于模型定价估算费用（美元）
fn estimate_cost(
    model: Option<&str>,
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
) -> Option<f64> {
    let (inp, out) = (input_tokens?, output_tokens?);
    // 每百万 token 价格：(输入, 输出)
    let (ip, op) = match model? {
        m if m.contains("flash-lite") => (0.25, 1.50),
        m if m.contains("flash") => (0.15, 0.60),
        m if m.contains("pro") => (1.25, 5.00),
        m if m.contains("gpt-4.1-mini") => (0.40, 1.60),
        m if m.contains("gpt-4.1") => (2.00, 8.00),
        m if m.contains("gpt-4o-mini") => (0.15, 0.60),
        m if m.contains("gpt-4o") => (2.50, 10.00),
        m if m.contains("gpt-5-mini") => (0.40, 1.60),
        m if m.contains("o4-mini") => (1.10, 4.40),
        m if m.contains("o3-mini") => (1.10, 4.40),
        m if m.contains("claude-sonnet-4-5") => (2.00, 10.00),
        m if m.contains("claude-sonnet-4") || m.contains("claude-3-7-sonnet") => (3.00, 15.00),
        m if m.contains("claude-3-5-haiku") => (0.80, 4.00),
        m if m.contains("claude-3-5-sonnet") => (3.00, 15.00),
        m if m.contains("deepseek-chat") => (0.27, 1.10),
        m if m.contains("deepseek-reasoner") => (0.55, 2.19),
        m if m.contains("mistral-medium") => (0.40, 1.20),
        m if m.contains("mistral-small") => (0.10, 0.30),
        m if m.contains("mistral-large") => (2.00, 6.00),
        m if m.contains("grok-3-mini") => (0.30, 0.50),
        m if m.contains("grok-3") => (3.00, 15.00),
        _ => return None,
    };
    Some((inp as f64 * ip + out as f64 * op) / 1_000_000.0)
}

/// 在用户代码中注入 JSON 追踪 subscriber 初始化，以便捕获结构化的追踪数据。
fn inject_tracing_init(code: &str) -> String {
    // 在 `dotenvy::dotenv().ok();` 之后插入追踪初始化
    // 使用 FmtSpan::CLOSE 来发出 span 关闭事件——这可以捕获
    // gen_ai.usage.* 和 gcp.vertex.agent.llm_response 等字段，
    // 这些字段是在初始日志事件触发之后才记录到 span 上的。
    let tracing_init = r#"
    // --- Playground 追踪（自动注入） ---
    {
        use tracing_subscriber::fmt::format::FmtSpan;
        tracing_subscriber::fmt()
            .json()
            .with_target(true)
            .with_span_list(true)
            .with_span_events(FmtSpan::CLOSE)
            .with_env_filter(tracing_subscriber::EnvFilter::new(
                "info,adk_agent=debug,adk_model=debug,adk_tool=debug,adk_telemetry=debug,hyper=warn,reqwest=warn,h2=warn,rustls=warn,tonic=warn"
            ))
            .with_writer(std::io::stderr)
            .init();
    }
    // --- Playground 追踪结束 ---"#;

    if let Some(pos) = code.find("dotenvy::dotenv().ok();") {
        let insert_at = pos + "dotenvy::dotenv().ok();".len();
        let mut result = String::with_capacity(code.len() + tracing_init.len());
        result.push_str(&code[..insert_at]);
        result.push_str(tracing_init);
        result.push_str(&code[insert_at..]);
        result
    } else {
        code.to_string()
    }
}

/// 将 stderr 中的追踪输出解析为结构化的追踪事件。
/// 返回 (user_stderr, traces)。
fn parse_traces(raw_stderr: &str, _run_start_ms: u64) -> (String, Vec<TraceEvent>) {
    let mut traces = Vec::new();
    let mut user_lines = Vec::new();
    let mut ms_counter: u64 = 0;
    let mut run_start: Option<chrono::DateTime<chrono::Utc>> = None;

    for line in raw_stderr.lines() {
        let t = line.trim();

        // 跳过 cargo 的噪声输出
        if t.starts_with("Compiling ")
            || t.starts_with("Finished ")
            || t.starts_with("Running ")
            || t.starts_with("Downloading ")
            || t.starts_with("Downloaded ")
            || t.starts_with("Building ")
            || t.starts_with("Updating ")
            || t.starts_with("Locking ")
            || t.starts_with("warning: unused")
            || t.starts_with("warning: `playground-run`")
            || t.contains("generated 1 warning")
        {
            continue;
        }

        // 尝试解析追踪 JSON 行（来自 tracing-subscriber JSON 格式）
        if t.starts_with('{') {
            if let Ok(json) = serde_json::from_str::<serde_json::Value>(t) {
                // 捕获第一个时间戳作为相对时间计算的起始点
                if run_start.is_none() {
                    run_start = json
                        .get("timestamp")
                        .and_then(|v| v.as_str())
                        .and_then(|ts| chrono::DateTime::parse_from_rfc3339(ts).ok())
                        .map(|dt| dt.with_timezone(&chrono::Utc));
                }
                if let Some(evt) = parse_trace_json(&json, ms_counter, run_start.as_ref()) {
                    ms_counter = evt.timestamp_ms + 1;
                    traces.push(evt);
                    continue;
                }
            }
        }

        // 解析结构化的追踪文本输出："  INFO agent.execute{...}: message"
        if let Some(evt) = parse_trace_text(t, ms_counter) {
            ms_counter = evt.timestamp_ms + 1;
            traces.push(evt);
            continue;
        }

        // 其余的都是用户 stderr
        user_lines.push(line);
    }

    // 如果没有结构化的追踪数据，则从 stdout 模式合成
    let user_stderr = user_lines.join("\n").trim().to_string();
    (user_stderr, traces)
}

fn parse_trace_json(
    json: &serde_json::Value,
    ms: u64,
    run_start: Option<&chrono::DateTime<chrono::Utc>>,
) -> Option<TraceEvent> {
    // tracing-subscriber JSON 格式：
    // {"timestamp":"...","level":"INFO","fields":{"message":"...","tool.name":"..."},"target":"adk_agent::llm_agent","span":{"name":"agent.execute"},"spans":[...]}
    let level = json.get("level")?.as_str()?.to_lowercase();
    let target = json.get("target").and_then(|v| v.as_str()).unwrap_or("");
    let fields = json
        .get("fields")
        .cloned()
        .unwrap_or(serde_json::Value::Null);
    let message = fields
        .get("message")
        .and_then(|m| m.as_str())
        .unwrap_or("")
        .to_string();

    // 从 tracing-subscriber 输出中解析真实时间戳
    let timestamp_ms = json
        .get("timestamp")
        .and_then(|v| v.as_str())
        .and_then(|ts| chrono::DateTime::parse_from_rfc3339(ts).ok())
        .map(|dt| {
            if let Some(start) = run_start {
                let diff = dt.signed_duration_since(*start);
                diff.num_milliseconds().max(0) as u64
            } else {
                ms
            }
        })
        .unwrap_or(ms);

    // 从 "spans" 数组或 "span" 对象中提取 span 信息
    let span_name = json
        .get("span")
        .and_then(|s| s.get("name"))
        .and_then(|n| n.as_str())
        .or_else(|| {
            json.get("spans")
                .and_then(|s| s.as_array())
                .and_then(|arr| arr.last())
                .and_then(|s| s.get("name"))
                .and_then(|n| n.as_str())
        })
        .unwrap_or("");

    // 从 spans 中提取 agent 名称
    let agent = json
        .get("spans")
        .and_then(|s| s.as_array())
        .and_then(|arr| {
            arr.iter().find_map(|s| {
                s.get("agent.name").and_then(|v| v.as_str()).or_else(|| {
                    s.get("gcp.vertex.agent.agent_name")
                        .and_then(|v| v.as_str())
                })
            })
        })
        .or_else(|| fields.get("agent.name").and_then(|v| v.as_str()))
        .map(|s| s.to_string());

    // 提取工具名称
    let tool = fields
        .get("tool.name")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    // 提取详细信息（工具参数或结果）
    let detail = fields
        .get("tool.args")
        .or_else(|| fields.get("tool.result"))
        .and_then(|v| v.as_str())
        .map(|s| {
            if s.len() > 500 {
                format!("{}...", &s[..500])
            } else {
                s.to_string()
            }
        });

    let kind = classify_trace(span_name, target, &message, tool.as_deref());

    // 跳过嘈杂的内部追踪
    if target.starts_with("hyper")
        || target.starts_with("reqwest")
        || target.starts_with("h2")
        || target.starts_with("rustls")
        || target.starts_with("tonic")
        || target.starts_with("tower")
        || target.starts_with("mio")
        || target.starts_with("want")
    {
        return None;
    }

    Some(TraceEvent {
        timestamp_ms,
        level,
        name: if span_name.is_empty() {
            target.to_string()
        } else {
            span_name.to_string()
        },
        message,
        agent,
        tool,
        detail,
        kind,
        target: target.to_string(),
    })
}

fn parse_trace_text(line: &str, ms: u64) -> Option<TraceEvent> {
    // 匹配模式如："  INFO agent.execute{...}: Agent execution complete"
    // 或 "  INFO tool_call agent.name=foo tool.name=bar"
    let trimmed = line.trim();

    let (level, rest) = if trimmed.starts_with("INFO ") {
        ("info", &trimmed[5..])
    } else if trimmed.starts_with("WARN ") {
        ("warn", &trimmed[5..])
    } else if trimmed.starts_with("DEBUG ") {
        ("debug", &trimmed[6..])
    } else {
        return None;
    };

    let agent = extract_field(rest, "agent.name=");
    let tool = extract_field(rest, "tool.name=");
    let tool_args = extract_field(rest, "tool.args=");
    let tool_result = extract_field(rest, "tool.result=");

    let (name, message) = if let Some(colon_pos) = rest.find(": ") {
        let span_part = &rest[..colon_pos];
        let msg_part = &rest[colon_pos + 2..];
        let name = span_part.split('{').next().unwrap_or(span_part).trim();
        (name.to_string(), msg_part.to_string())
    } else {
        (
            rest.split_whitespace().next().unwrap_or("").to_string(),
            rest.to_string(),
        )
    };

    let kind = classify_trace(&name, "", &message, tool.as_deref());

    let detail = tool_args.or(tool_result);

    Some(TraceEvent {
        timestamp_ms: ms,
        level: level.to_string(),
        name,
        message,
        agent,
        tool,
        detail,
        kind,
        target: String::new(),
    })
}

fn extract_field(text: &str, prefix: &str) -> Option<String> {
    text.find(prefix).map(|start| {
        let val_start = start + prefix.len();
        let val = &text[val_start..];
        val.split_whitespace().next().unwrap_or("").to_string()
    })
}

fn classify_trace(name: &str, target: &str, message: &str, tool: Option<&str>) -> String {
    let msg_lower = message.to_lowercase();
    if name.contains("agent.execute")
        || msg_lower.contains("agent execution")
        || msg_lower.contains("agent '")
    {
        "agent".to_string()
    } else if name.contains("llm")
        || msg_lower.contains("llm_response")
        || msg_lower.contains("llm_call")
        || target.contains("gemini")
        || target.contains("model")
    {
        "llm".to_string()
    } else if msg_lower.contains("tool_call") || (tool.is_some() && msg_lower.contains("tool_call"))
    {
        "tool_call".to_string()
    } else if msg_lower.contains("tool_result") {
        "tool_result".to_string()
    } else if msg_lower.contains("tool_error") || msg_lower.contains("tool_timeout") {
        "tool_error".to_string()
    } else if tool.is_some() {
        "tool_call".to_string()
    } else if msg_lower.contains("warn") || message.contains("WARN") {
        "warn".to_string()
    } else {
        "info".to_string()
    }
}

/// 信息端点：告知前端服务器当前所处的模式
async fn server_info() -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "mode": if is_public_mode() { "public" } else { "local" },
        "version": env!("CARGO_PKG_VERSION"),
        "custom_code_enabled": !is_public_mode(),
    }))
}

const CARGO_TOML_CONTENT: &str = r#"[package]
name = "playground-run"
version = "0.1.0"
edition = "2024"

[dependencies]
adk-rust = { version = "1.0.0", default-features = false, features = ["full", "openai", "anthropic", "deepseek", "bedrock", "azure-ai", "openrouter", "postgres-session", "mongodb-session", "neo4j-session"] }
adk-tool = { version = "1.0.0", features = ["mcp"] }
adk-audio = { version = "1.0.0", default-features = false, features = ["tts"] }
adk-realtime = { version = "1.0.0", default-features = false, features = ["openai", "gemini"] }
adk-skill = "1.0.0"
adk-plugin = "1.0.0"
adk-code = "1.0.0"
adk-sandbox = { version = "1.0.0", features = ["process", "sandbox-native"] }
adk-rag = "1.0.0"
adk-core = "1.0.0"
adk-model = { version = "1.0.0", features = ["openai-conversations", "gemini-interactions"] }
adk-agent = { version = "1.0.0", features = ["guardrails", "ambient"] }
adk-session = { version = "1.0.0", features = ["encrypted-session"] }
adk-graph = { version = "1.0.0", features = ["functional"] }
adk-anthropic = { version = "1.0.0", features = ["managed-agents"] }
adk-artifact = "1.0.0"
adk-cli = "1.0.0"
adk-guardrail = "1.0.0"
adk-memory = "1.0.0"
adk-auth = { version = "1.0.0", features = ["sso"] }
adk-payments = { version = "1.0.0", features = ["acp"] }
adk-action = "1.0.0"
adk-telemetry = "1.0.0"
adk-gemini = { version = "1.0.0", features = ["interactions"] }
adk-runner = "1.0.0"
adk-server = { version = "1.0.0", features = ["yaml-agent", "agent-registry", "a2a-interceptors", "background"] }
adk-eval = { version = "1.0.0", features = ["personas", "statistics", "embedding", "ci-helpers"] }
adk-enterprise = "1.0.0"
adk-managed = "1.0.0"
adk-awp = "1.0.0"
awp-types = "1.0.0"
chrono = { version = "0.4", features = ["serde"] }
rustls = { version = "0.23", features = ["ring"] }
tokio = { version = "1", features = ["full"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
schemars = "1"
async-trait = "0.1"
anyhow = "1"
dotenvy = "0.15"
base64 = "0.22"
tracing-subscriber = { version = "0.3", features = ["json", "env-filter"] }
sqlx = { version = "0.8", features = ["runtime-tokio-rustls", "postgres"] }
mongodb = "3"
neo4rs = "0.8"
tempfile = "3"
serde_yaml = "0.9"
regex = "1"
sha2 = "0.10"
futures = "0.3"
tracing = "0.1"
tokio-util = { version = "0.7", features = ["rt"] }
blake3 = "1"
axum = "0.8"
reqwest = { version = "0.12", features = ["json"] }
ollama-rs = "0.3.4"
uuid = "1.23.3"
"#;

fn hash_source(code: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    code.hash(&mut hasher);
    hasher.finish()
}

async fn ensure_workspace(workspace: &PathBuf) {
    let _ = tokio::fs::create_dir_all(workspace.join("src")).await;
    let _ = tokio::fs::create_dir_all(workspace.join("bin-cache")).await;
    // 始终写入 Cargo.toml 以保持与模板同步
    let _ = tokio::fs::write(workspace.join("Cargo.toml"), CARGO_TOML_CONTENT).await;
}

/// 在启动时预构建所有已注册的示例，使每位用户都能即时运行。
async fn prebuild_examples(state: &AppState, examples: &[examples::Example]) {
    let workspace = &state.workspace_dir;
    ensure_workspace(workspace).await;

    let cache_dir = workspace.join("bin-cache");

    for ex in examples {
        let code_with_tracing = inject_tracing_init(&ex.code);
        let h = hash_source(&code_with_tracing);
        let cached_bin = cache_dir.join(format!("ex-{h}"));

        // 如果磁盘上已有缓存则跳过（服务器重启后仍可保留）
        if cached_bin.exists() {
            state
                .binary_cache
                .lock()
                .await
                .insert(h, cached_bin.clone());
            println!("   ♻️  {}（已缓存）", ex.id);
            continue;
        }

        // 写入源码并构建
        if let Err(e) = tokio::fs::write(workspace.join("src/main.rs"), &code_with_tracing).await {
            eprintln!("   ❌ {} 写入失败: {e}", ex.id);
            continue;
        }

        let output = tokio::process::Command::new("cargo")
            .arg("build")
            .current_dir(workspace)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .await;

        match output {
            Ok(o) if o.status.success() => {
                let binary = workspace.join("target/debug/playground-run");
                if let Err(e) = tokio::fs::copy(&binary, &cached_bin).await {
                    eprintln!("   ❌ {} 复制失败: {e}", ex.id);
                    continue;
                }
                state.binary_cache.lock().await.insert(h, cached_bin);
                println!("   ✅ {}", ex.id);
            }
            Ok(o) => {
                let stderr = String::from_utf8_lossy(&o.stderr);
                eprintln!(
                    "   ❌ {} 构建失败: {}",
                    ex.id,
                    &stderr[..stderr.floor_char_boundary(800)]
                );
            }
            Err(e) => {
                eprintln!("   ❌ {} cargo 错误: {e}", ex.id);
            }
        }
    }
}

#[derive(Clone)]
struct AppState {
    workspace_dir: PathBuf,
    build_lock: Arc<Mutex<()>>,
    /// 将源码哈希映射到缓存的二进制文件路径
    binary_cache: Arc<Mutex<HashMap<u64, PathBuf>>>,
}

#[tokio::main]
async fn main() {
    dotenvy::dotenv().ok();

    let mode = if is_public_mode() { "public" } else { "local" };
    let workspace = PathBuf::from("/var/tmp/adk-playground-workspace");

    let state = AppState {
        workspace_dir: workspace.clone(),
        build_lock: Arc::new(Mutex::new(())),
        binary_cache: Arc::new(Mutex::new(HashMap::new())),
    };

    // 在后台预构建所有已注册的示例，以便服务器可以立即启动
    let examples = examples::load_examples();
    if !examples.is_empty() {
        let prebuild_state = state.clone();
        tokio::spawn(async move {
            println!("🔨 后台预构建 {} 个示例中...", examples.len());
            prebuild_examples(&prebuild_state, &examples).await;
            let cache = prebuild_state.binary_cache.lock().await;
            println!("✅ {} 个示例已预构建并缓存", cache.len());
        });
    }

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let app = Router::new()
        .route("/api/health", get(health))
        .route("/api/info", get(server_info))
        .route("/api/examples", get(list_examples))
        .route("/api/run", post(run_code))
        .route("/api/run-stream", post(run_code_stream))
        .nest_service("/api/audio", ServeDir::new(workspace.join("audio-output")))
        .fallback_service(ServeDir::new("../frontend/dist"))
        .layer(cors)
        .with_state(state);

    let port = std::env::var("PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(9876u16);

    println!(
        "🚀 ADK-Rust Playground 服务器运行于 http://localhost:{}",
        port
    );
    println!("   模式: {} | 自定义代码: {}", mode, !is_public_mode());

    let listener = tokio::net::TcpListener::bind(format!("0.0.0.0:{}", port))
        .await
        .unwrap();
    axum::serve(listener, app).await.unwrap();
}
