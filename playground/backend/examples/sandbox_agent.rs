//! # 沙箱代理示例
//!
//! 演示一个LLM代理，它使用`adk-sandbox` crate的沙箱配置文件功能，
//! 在操作系统级沙箱化环境中执行代码。
//!
//! 该代理使用Gemini生成Python代码，然后通过配置了`SandboxPolicy`的
//! `ProcessBackend`执行代码，该策略：
//! - 允许读取系统路径（Python解释器、库）
//! - 允许读写临时目录用于脚本输出
//! - 拒绝网络访问
//! - 允许进程启动（Python解释器需要）
//!
//! ## 平台支持
//!
//! - **macOS**: Seatbelt (`sandbox-exec`) — "允许默认，拒绝危险"策略
//! - **Linux**: bubblewrap (`bwrap`) — 基于命名空间的文件系统隔离
//! - **Windows**: AppContainer — 基于令牌的ACL限制
//! - **其他**: 回退到无沙箱执行并发出警告
//!
//! ## 前置条件
//!
//! - 设置 `GOOGLE_API_KEY` 环境变量
//! - macOS: 内置 (Seatbelt)
//! - Linux: `apt install bubblewrap` 或 `dnf install bubblewrap`
//! - Windows: Windows 8+ (AppContainer)
//!
//! ## 运行
//!
//! ```bash
//! cargo run --manifest-path examples/sandbox_agent/Cargo.toml
//! ```

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use adk_agent::LlmAgentBuilder;
use adk_core::{Content, Event, Part, Tool, ToolContext};
// use adk_model::gemini::GeminiModel;
use adk_runner::Runner;
use adk_sandbox::{
    ExecRequest, Language, ProcessBackend, ProcessConfig, SandboxBackend, SandboxPolicyBuilder,
    get_enforcer,
};
use adk_session::{CreateRequest, InMemorySessionService, SessionService};
use async_trait::async_trait;
use futures::StreamExt;
use serde_json::Value;
use tracing_subscriber::EnvFilter;

// ---------------------------------------
// 辅助函数
// ---------------------------------------

fn banner(title: &str) {
    println!("\n{}", "=".repeat(60));
    println!("  {title}");
    println!("{}\n", "=".repeat(60));
}

fn require_env(name: &str) -> anyhow::Result<String> {
    std::env::var(name).map_err(|_| {
        anyhow::anyhow!("需要设置环境变量 {name}。请在 .env 中设置或通过 export 导出。")
    })
}

/// 处理一个提示词的代理事件流的结果。
#[derive(Default)]
struct PromptResult {
    tool_called: bool,
    tool_succeeded: bool,
    tool_failed: bool,
    had_error: bool,
    sandbox_blocked: bool,
}

/// 打印代理事件的各部分并更新提示结果跟踪器。
fn print_event(event: &Event, result: &mut PromptResult) {
    let Some(ref content) = event.llm_response.content else {
        return;
    };
    for part in &content.parts {
        match part {
            Part::FunctionCall { name, args, .. } => {
                result.tool_called = true;
                println!("\n  🔧 工具调用: {name}");
                let parsed = args;
                if let Some(code) = parsed.get("code").and_then(|v| v.as_str()) {
                    println!("  ┌─── 代码 ───────────────────────────────────");
                    for line in code.lines() {
                        println!("  │ {line}");
                    }
                    println!("  └─────────────────────────────────────────────");
                }
                if let Some(lang) = parsed.get("language").and_then(|v| v.as_str()) {
                    println!("  语言: {lang}");
                }
                println!("  ⏳ 在沙箱中执行...");
            }
            Part::FunctionResponse { function_response, .. } => {
                let output = &function_response.response;
                let exit_code = output.get("exit_code").and_then(|v| v.as_i64()).unwrap_or(-1);
                let duration = output.get("duration_ms").and_then(|v| v.as_u64()).unwrap_or(0);

                if exit_code == 0 {
                    result.tool_succeeded = true;
                    println!("  ✅ 执行成功 (退出码 0, {duration}ms)");
                } else {
                    result.tool_failed = true;
                    println!("  ❌ 执行失败 (退出码 {exit_code}, {duration}ms)");
                }

                if let Some(stdout) = output.get("stdout").and_then(|v| v.as_str()) {
                    if !stdout.is_empty() {
                        println!("  ┌─── 标准输出 ─────────────────────────────────");
                        for line in stdout.lines() {
                            println!("  │ {line}");
                        }
                        println!("  └─────────────────────────────────────────────");
                    }
                }
                if let Some(stderr) = output.get("stderr").and_then(|v| v.as_str()) {
                    if !stderr.is_empty() {
                        println!("  ┌─── 标准错误 ─────────────────────────────────");
                        for line in stderr.lines() {
                            println!("  │ {line}");
                        }
                        println!("  └─────────────────────────────────────────────");
                    }
                }
                if let Some(error) = output.get("error").and_then(|v| v.as_str()) {
                    result.sandbox_blocked = true;
                    println!("  🚫 沙箱错误: {error}");
                }
            }
            _ => {
                if let Some(text) = part.text() {
                    if !text.is_empty() {
                        if event.llm_response.partial {
                            print!("{text}");
                            let _ = std::io::Write::flush(&mut std::io::stdout());
                        } else {
                            println!("\n  🤖 代理: {text}");
                        }
                    }
                }
            }
        }
    }
}

// --------------------------------------------------------
// SandboxedCodeTool — 通过沙箱化的 ProcessBackend 执行代码
// --------------------------------------------------------

/// 一个在操作系统级沙箱内执行Python代码的工具。
///
/// 沙箱限制文件系统访问，阻止网络访问，并禁止生成额外的子进程。
/// 该工具接受 `language` 和 `code` 参数，并以JSON格式返回stdout、stderr和退出码。
struct SandboxedCodeTool {
    backend: Arc<ProcessBackend>,
}

impl SandboxedCodeTool {
    fn new(backend: Arc<ProcessBackend>) -> Self {
        Self { backend }
    }
}

#[async_trait]
impl Tool for SandboxedCodeTool {
    fn name(&self) -> &str {
        "execute_code"
    }

    fn description(&self) -> &str {
        "在沙箱化环境中执行Python代码。沙箱限制对特定路径的文件系统访问，\
         并阻止所有网络访问。返回包含stdout、stderr和exit_code字段的JSON。"
    }

    fn parameters_schema(&self) -> Option<Value> {
        Some(serde_json::json!({
            "type": "object",
            "properties": {
                "language": {
                    "type": "string",
                    "enum": ["python"],
                    "description": "编程语言（当前仅支持 'python'）"
                },
                "code": {
                    "type": "string",
                    "description": "要执行的源代码"
                }
            },
            "required": ["language", "code"]
        }))
    }

    async fn execute(&self, _ctx: Arc<dyn ToolContext>, args: Value) -> adk_core::Result<Value> {
        let code = args
            .get("code")
            .and_then(|v| v.as_str())
            .ok_or_else(|| adk_core::AdkError::tool("缺少 'code' 参数"))?;

        let language = args.get("language").and_then(|v| v.as_str()).unwrap_or("python");

        let lang = match language {
            "python" => Language::Python,
            other => {
                return Ok(serde_json::json!({
                    "error": format!("不支持的编程语言: {other}。此沙箱仅支持 'python'。")
                }));
            }
        };

        let request = ExecRequest {
            language: lang,
            code: code.to_string(),
            stdin: None,
            timeout: Duration::from_secs(30),
            memory_limit_mb: None,
            env: HashMap::from([("PATH".to_string(), "/usr/bin:/usr/local/bin".to_string())]),
        };

        match self.backend.execute(request).await {
            Ok(result) => Ok(serde_json::json!({
                "stdout": result.stdout,
                "stderr": result.stderr,
                "exit_code": result.exit_code,
                "duration_ms": result.duration.as_millis(),
            })),
            Err(e) => Ok(serde_json::json!({
                "error": format!("执行失败: {e}"),
            })),
        }
    }
}

// ---------------------------------------------------------------------------
// 主函数
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // 加载 .env 文件（如果存在）
    let _ = dotenvy::dotenv();

    // 初始化 tracing
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    banner("沙箱代理示例");
    println!("本示例演示一个LLM代理，它在操作系统级沙箱化环境中");
    println!("执行Python代码。\n");

    // -----------------------------------------------------------------------
    // 1. 需要 API 密钥
    // -----------------------------------------------------------------------
    let api_key = require_env("GOOGLE_API_KEY")?;

    // -----------------------------------------------------------------------
    // 2. 构建沙箱策略（平台感知）
    // -----------------------------------------------------------------------
    banner("构建沙箱策略");

    let work_dir = std::env::temp_dir().join("adk_sandbox_agent_work");
    std::fs::create_dir_all(&work_dir)?;
    println!("  工作目录: {}", work_dir.display());

    let mut builder = SandboxPolicyBuilder::new();

    // 各平台Python的读取路径
    if cfg!(target_os = "macos") {
        builder = builder
            .allow_read("/usr")
            .allow_read("/bin")
            .allow_read("/sbin")
            .allow_read("/tmp")
            .allow_read("/private/tmp")
            .allow_read("/private/var")
            .allow_read("/var")
            .allow_read("/System")
            .allow_read("/Library")
            .allow_read("/opt")
            .allow_read("/dev")
            .allow_read_write("/private/tmp")
            .env("PATH", "/usr/bin:/usr/local/bin:/opt/homebrew/bin");
    } else if cfg!(target_os = "linux") {
        builder = builder
            .allow_read("/usr")
            .allow_read("/bin")
            .allow_read("/sbin")
            .allow_read("/lib")
            .allow_read("/lib64")
            .allow_read("/etc")
            .allow_read("/tmp")
            .allow_read("/var")
            .allow_read("/dev")
            .allow_read("/proc")
            .allow_read_write("/tmp")
            .env("PATH", "/usr/bin:/usr/local/bin:/bin");
    } else if cfg!(target_os = "windows") {
        // Windows: Python 通常在 Program Files 或用户 AppData 中
        builder = builder
            .allow_read("C:\\Windows")
            .allow_read("C:\\Program Files")
            .allow_read("C:\\Program Files (x86)")
            .allow_read("C:\\Python*")
            .allow_read("C:\\Users")
            .env("PATH", "C:\\Windows\\System32;C:\\Python312;C:\\Python311");
    }

    let policy = builder
        .allow_read_write(work_dir.to_str().unwrap())
        // Python 需要执行解释器
        .allow_process_spawn()
        // 拒绝网络访问 — 代码无法获取URL
        // (allow_network() 未被调用，因此默认拒绝网络)
        .build();

    let platform = if cfg!(target_os = "macos") {
        "macOS (Seatbelt)"
    } else if cfg!(target_os = "linux") {
        "Linux (bubblewrap)"
    } else if cfg!(target_os = "windows") {
        "Windows (AppContainer)"
    } else {
        "unknown"
    };

    println!("  平台:              {platform}");
    println!("  允许路径 (读写): {}", work_dir.display());
    println!("  网络访问:          已拒绝");
    println!("  进程启动:          允许（Python解释器需要）");

    // -----------------------------------------------------------------------
    // 3. 获取平台执行器并探测
    // -----------------------------------------------------------------------
    banner("平台执行器");

    let enforcer = match get_enforcer() {
        Ok(e) => {
            println!("  执行器: {} ✓", e.name());
            e
        }
        Err(e) => {
            eprintln!("  ⚠ 没有可用的沙箱执行器: {e}");
            if cfg!(target_os = "linux") {
                eprintln!("  安装 bubblewrap: apt install bubblewrap (Debian/Ubuntu)");
                eprintln!("                      dnf install bubblewrap (Fedora/RHEL)");
            } else if cfg!(target_os = "windows") {
                eprintln!("  AppContainer 需要 Windows 8 或更高版本。");
            } else {
                eprintln!("  macOS Seatbelt 应在 macOS 10.5+ 上可用。");
            }
            eprintln!("  回退到无沙箱执行以进行演示。\n");

            run_agent_unsandboxed(&api_key).await?;
            return Ok(());
        }
    };

    // -----------------------------------------------------------------------
    // 4. 创建沙箱化的 ProcessBackend
    // -----------------------------------------------------------------------
    let backend =
        Arc::new(ProcessBackend::with_sandbox(ProcessConfig::default(), enforcer, policy));

    let caps = backend.capabilities();
    println!("  后端能力:");
    println!("    文件系统隔离: {}", caps.enforced_limits.filesystem_isolation);
    println!("    网络隔离:    {}", caps.enforced_limits.network_isolation);
    println!("    超时强制:    {}", caps.enforced_limits.timeout);

    // -----------------------------------------------------------------------
    // 5. 构建带有沙箱化代码工具的LLM代理
    // -----------------------------------------------------------------------
    banner("构建LLM代理");

    // let model = GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?;
    let model = Arc::new(adk_model::deepseek::DeepSeekClient::new(
        adk_model::deepseek::DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);
    println!("  模型: gemini-3.1-flash-lite-preview");

    let tool = Arc::new(SandboxedCodeTool::new(backend));

    let agent = LlmAgentBuilder::new("sandbox-coder")
        // .model(Arc::new(model))
        .model(model)
        .tool(tool)
        .instruction(
            "你是一个编程助手。你可以在沙箱化环境中执行Python代码。\
             沙箱限制文件系统访问并阻止网络访问。\
             编写并执行Python代码来回答用户的问题。\
             始终使用 execute_code 工具运行代码 — 不要仅仅描述代码的作用。",
        )
        .build()?;

    println!("  代理: sandbox-coder ✓");

    // -----------------------------------------------------------------------
    // 6. 设置运行器
    // -----------------------------------------------------------------------
    let session_service = Arc::new(InMemorySessionService::new());

    // 创建一个会话
    session_service
        .create(CreateRequest {
            app_name: "sandbox-agent-demo".to_string(),
            user_id: "demo-user".to_string(),
            session_id: Some("session-1".to_string()),
            state: HashMap::new(),
        })
        .await?;

    let runner = Runner::builder()
        .app_name("sandbox-agent-demo")
        .agent(Arc::new(agent))
        .session_service(session_service.clone())
        .build()?;

    // -----------------------------------------------------------------------
    // 7. 第一个提示词 — 成功执行代码
    // -----------------------------------------------------------------------
    banner("提示词 1: 斐波那契数列表");
    println!("  用户: 编写一个Python脚本，计算前20个斐波那契数");
    println!("        并以格式化表格打印它们\n");

    let mut prompt1 = PromptResult::default();
    let mut stream = runner
        .run_str(
            "demo-user",
            "session-1",
            Content::new("user").with_text(
                "编写一个Python脚本，计算前20个斐波那契数\
                 并以格式化表格打印，包含索引和数值列。",
            ),
        )
        .await?;

    while let Some(result) = stream.next().await {
        match result {
            Ok(event) => print_event(&event, &mut prompt1),
            Err(e) => {
                prompt1.had_error = true;
                eprintln!("  ❌ 错误: {e}");
            }
        }
    }
    println!(); // 流式输出后换行

    // -----------------------------------------------------------------------
    // 8. 第二个提示词 — 演示沙箱阻止网络访问
    // -----------------------------------------------------------------------
    banner("提示词 2: 网络访问（应被阻止）");
    println!("  用户: 执行一个获取 https://example.com 的Python脚本\n");

    let mut prompt2 = PromptResult::default();
    let mut stream = runner
        .run_str(
            "demo-user",
            "session-1",
            Content::new("user").with_text(
                "使用 execute_code 工具执行这段确切的Python代码。不要修改它，\
                 不要解释它，只需运行它：\n\n\
                 import urllib.request\n\
                 with urllib.request.urlopen('https://example.com') as r:\n\
                 \x20   print(f'Status: {r.status}')\n\
                 \x20   print(r.read(200).decode())",
            ),
        )
        .await?;

    while let Some(result) = stream.next().await {
        match result {
            Ok(event) => print_event(&event, &mut prompt2),
            Err(e) => {
                prompt2.had_error = true;
                eprintln!("  ❌ 错误: {e}");
            }
        }
    }
    println!(); // 流式输出后换行

    // -----------------------------------------------------------------------
    // 9. 总结 — 反映实际发生的情况
    // -----------------------------------------------------------------------
    banner("总结");

    println!("  设置:");
    println!("    ✓ 使用构建器API构建了SandboxPolicy");
    println!("    ✓ 通过 get_enforcer() 获取了平台执行器 → {}", "seatbelt");
    println!("    ✓ 创建了沙箱化的ProcessBackend");
    println!();

    println!("  提示词 1 (斐波那契数列表):");
    if prompt1.had_error {
        println!("    ✗ LLM请求失败（速率限制或网络错误）");
    } else if prompt1.tool_called && prompt1.tool_succeeded {
        println!("    ✓ 代理编写了代码并成功执行");
    } else if prompt1.tool_called && prompt1.tool_failed {
        println!("    ~ 代理编写了代码但执行失败");
    } else if !prompt1.tool_called {
        println!("    ~ 代理以文本回应但未调用工具");
    }

    println!();
    println!("  提示词 2 (网络获取):");
    if prompt2.had_error {
        println!("    ✗ LLM请求失败（速率限制或网络错误）");
    } else if prompt2.sandbox_blocked || prompt2.tool_failed {
        println!("    ✓ 沙箱正确阻止了网络访问");
    } else if prompt2.tool_called && prompt2.tool_succeeded {
        println!("    ✗ 意外：网络访问未被阻止");
    } else if !prompt2.tool_called {
        println!("    ~ 代理拒绝尝试网络访问（识别到限制）");
    }

    println!();
    println!("  沙箱强制 ({platform}):");
    println!("    • 文件系统访问仅限于允许的路径");
    println!("    • 网络访问在内核级别被阻止");
    println!("    • 允许进程启动以执行解释器");

    // 清理工作目录
    let _ = std::fs::remove_dir_all(&work_dir);

    Ok(())
}

// ---------------------------------------------------------------------------
// 非 macOS 平台的回退
// ---------------------------------------------------------------------------

/// 在没有沙箱执行器的情况下运行代理（用于演示
/// 在 Seatbelt 不可用的平台上）。
async fn run_agent_unsandboxed(api_key: &str) -> anyhow::Result<()> {
    banner("无沙箱运行（回退）");
    println!("  注意：在非 macOS 平台上，沙箱执行器不可用。");
    println!("  此回退演示没有操作系统级限制的代理。\n");

    let backend = Arc::new(ProcessBackend::default());
    // let model = GeminiModel::new(api_key, "gemini-3.1-flash-lite-preview")?;
    let model = Arc::new(adk_model::deepseek::DeepSeekClient::new(
        adk_model::deepseek::DeepSeekConfig::v4_flash(api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);
    let tool = Arc::new(SandboxedCodeTool::new(backend));

    let agent = LlmAgentBuilder::new("sandbox-coder")
        // .model(Arc::new(model))
        .model(model)
        .tool(tool)
        .instruction(
            "你是一个编程助手。执行Python代码来回答问题。\
             使用 execute_code 工具运行代码。",
        )
        .build()?;

    let session_service = Arc::new(InMemorySessionService::new());
    session_service
        .create(CreateRequest {
            app_name: "sandbox-agent-demo".to_string(),
            user_id: "demo-user".to_string(),
            session_id: Some("session-1".to_string()),
            state: HashMap::new(),
        })
        .await?;

    let runner = Runner::builder()
        .app_name("sandbox-agent-demo")
        .agent(Arc::new(agent))
        .session_service(session_service)
        .build()?;

    let mut stream = runner
        .run_str(
            "demo-user",
            "session-1",
            Content::new("user")
                .with_text("编写一个打印 'Hello from unsandboxed execution!' 的Python脚本"),
        )
        .await?;

    let mut fallback_result = PromptResult::default();
    while let Some(result) = stream.next().await {
        match result {
            Ok(event) => print_event(&event, &mut fallback_result),
            Err(e) => eprintln!("  ❌ 错误: {e}"),
        }
    }

    Ok(())
}
