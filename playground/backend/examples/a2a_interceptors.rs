//! # A2A 拦截器示例
//!
//! 演示 ADK-Rust 的 A2A（Agent-to-Agent）拦截器链用于请求处理，
//! 展示如何实现可组合的拦截器来实现身份验证、速率限制和审计日志记录。
//!
//! ## 本示例展示的内容
//!
//! - 实现 `A2aInterceptor` trait 以进行自定义请求处理
//! - 使用多个拦截器配置 `InterceptorChain`
//! - `InterceptorDecision::Continue` 用于将请求传递通过
//! - `InterceptorDecision::Reject` 用于身份验证失败
//! - `InterceptorDecision::ShortCircuit` 用于速率限制强制
//! - 对所有被拦截的请求进行审计日志记录
//!
//! ## 前提条件
//!
//! - 设置 `GOOGLE_API_KEY` 环境变量（用于 Gemini LLM 提供者）
//!
//! ## 运行
//!
//! ```bash
//! cargo run --manifest-path examples/a2a_interceptors/Cargo.toml
//! ```

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::Value;
use tokio::sync::Mutex;
use tracing_subscriber::EnvFilter;

// ---------------------------------------------------------------------------
// 共享辅助函数
// ---------------------------------------------------------------------------

/// 获取环境变量，如果缺失则返回可操作的错误消息。
fn require_env(name: &str) -> anyhow::Result<String> {
    std::env::var(name).map_err(|_| {
        anyhow::anyhow!(
            "缺少必需的环境变量: {name}\n\
             请在 .env 文件中设置或在 shell 中导出。\n\
             查看 .env.example 了解所有必需的变量。"
        )
    })
}

/// 将 LLM 错误分类为可读的类别并提供可操作的建议。
#[allow(dead_code)]
fn classify_llm_error(err: &anyhow::Error) -> &'static str {
    let msg = err.to_string().to_lowercase();
    if msg.contains("401") || msg.contains("unauthorized") || msg.contains("invalid api key") {
        "认证失败。请检查 GOOGLE_API_KEY 是否有效且未过期。"
    } else if msg.contains("429") || msg.contains("rate limit") || msg.contains("quota") {
        "速率限制。请稍等片刻后重试，或检查您的 API 配额。"
    } else if msg.contains("token") || msg.contains("context length") {
        "上下文过长。对话已超出模型的 token 限制。"
    } else {
        "意外错误。请查看上面的错误详情。"
    }
}

/// 打印示例横幅，包含功能名称和版本号。
fn print_banner(feature_name: &str) {
    let title = format!("  {feature_name} — ADK-Rust v0.8.0");
    let width = title.len().max(42);
    let border = "═".repeat(width);
    let padded_title = format!("{title:<width$}");
    println!("╔═{border}═╗");
    println!("║ {padded_title} ║");
    println!("╚═{border}═╝\n");
}

/// 打印带编号的步骤标题。
fn print_step(number: usize, description: &str) {
    println!("--- 步骤 {number}: {description} ---\n");
}

/// 打印成功指示器。
fn print_success(message: &str) {
    println!("  ✓ {message}");
}

/// 打印进度指示器。
fn print_progress(message: &str) {
    println!("  → {message}");
}

/// 打印警告指示器。
fn print_warning(message: &str) {
    println!("  ⚠ {message}");
}

/// 打印摘要部分。
fn print_summary(lines: &[&str]) {
    println!("\n--- 摘要 ---\n");
    for line in lines {
        println!("  {line}");
    }
    println!("\n✅ 示例执行成功完成。");
}

// ---------------------------------------------------------------------------
// A2A 拦截器框架（模拟）
// ---------------------------------------------------------------------------

/// 拦截器对请求做出的决定。
///
/// 这模拟了 ADK-Rust 中来自 `adk_server::a2a::interceptor` 的 `InterceptorDecision` 枚举。
#[derive(Debug, Clone)]
enum InterceptorDecision {
    /// 允许请求继续到下一个拦截器或处理器。
    Continue,
    /// 用错误消息拒绝请求。请求被拒绝，
    /// 后续拦截器不会执行。
    Reject { reason: String },
    /// 短路拦截器链并立即返回响应。
    /// 用于速率限制或缓存响应。
    ShortCircuit { response: Value },
}

impl std::fmt::Display for InterceptorDecision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InterceptorDecision::Continue => write!(f, "Continue"),
            InterceptorDecision::Reject { reason } => {
                write!(f, "Reject({reason})")
            }
            InterceptorDecision::ShortCircuit { .. } => {
                write!(f, "ShortCircuit")
            }
        }
    }
}

/// 表示一个带有元数据的传入 A2A 请求。
#[derive(Debug, Clone)]
struct A2aRequest {
    /// 被调用的 JSON-RPC 方法。
    method: String,
    /// 来自 Authorization 标头的 bearer token（如果存在）。
    bearer_token: Option<String>,
    /// 从 token 或连接中提取的客户端标识。
    client_id: Option<String>,
    /// 请求的负载内容。
    #[allow(dead_code)]
    payload: Value,
}

/// A2A 拦截器的 trait，可以检查、修改或拒绝请求。
///
/// 拦截器按链的顺序执行。每个拦截器可以：
/// - 允许请求继续 (`InterceptorDecision::Continue`)
/// - 拒绝请求 (`InterceptorDecision::Reject`)
/// - 立即返回响应以短路 (`InterceptorDecision::ShortCircuit`)
#[async_trait]
trait A2aInterceptor: Send + Sync {
    /// 此拦截器的名称（用于日志记录和调试）。
    fn name(&self) -> &str;

    /// 在请求被委托给代理之前调用。
    /// 返回关于是继续、拒绝还是短路的决定。
    async fn before_delegation(
        &self,
        request: &mut A2aRequest,
    ) -> InterceptorDecision;
}

/// 为每个请求按顺序执行的一组拦截器链。
///
/// 链在第一个 `Reject` 或 `ShortCircuit` 决定处停止。
/// 如果所有拦截器都返回 `Continue`，请求将继续到处理器。
struct InterceptorChain {
    interceptors: Vec<Arc<dyn A2aInterceptor>>,
}

impl InterceptorChain {
    /// 使用给定的拦截器创建一个新链（按顺序执行）。
    fn new(interceptors: Vec<Arc<dyn A2aInterceptor>>) -> Self {
        Self { interceptors }
    }

    /// 在请求上执行拦截器链。
    /// 返回最终决定和已执行的拦截器列表。
    async fn execute(
        &self,
        request: &mut A2aRequest,
    ) -> (InterceptorDecision, Vec<String>) {
        let mut executed = Vec::new();

        for interceptor in &self.interceptors {
            executed.push(interceptor.name().to_string());
            let decision = interceptor.before_delegation(request).await;

            match &decision {
                InterceptorDecision::Continue => {
                    // 继续到下一个拦截器
                }
                InterceptorDecision::Reject { .. }
                | InterceptorDecision::ShortCircuit { .. } => {
                    return (decision, executed);
                }
            }
        }

        (InterceptorDecision::Continue, executed)
    }
}

// ---------------------------------------------------------------------------
// BearerAuthInterceptor
// ---------------------------------------------------------------------------

/// 根据已知有效 token 列表验证 bearer token。
///
/// 如果请求包含有效的 bearer token，拦截器会提取客户端标识
/// 并允许请求继续。无效或缺失的 token 会导致拒绝。
struct BearerAuthInterceptor {
    /// 有效 bearer token 到客户端标识的映射集合。
    valid_tokens: HashMap<String, String>,
}

impl BearerAuthInterceptor {
    fn new(tokens: HashMap<String, String>) -> Self {
        Self {
            valid_tokens: tokens,
        }
    }
}

#[async_trait]
impl A2aInterceptor for BearerAuthInterceptor {
    fn name(&self) -> &str {
        "BearerAuthInterceptor"
    }

    async fn before_delegation(
        &self,
        request: &mut A2aRequest,
    ) -> InterceptorDecision {
        match &request.bearer_token {
            None => InterceptorDecision::Reject {
                reason: "缺少 Authorization 标头：需要 bearer token".to_string(),
            },
            Some(token) => {
                if let Some(client_id) = self.valid_tokens.get(token) {
                    // 有效 token —— 在请求上设置客户端标识
                    request.client_id = Some(client_id.clone());
                    InterceptorDecision::Continue
                } else {
                    InterceptorDecision::Reject {
                        reason: format!(
                            "无效的 bearer token：token '{}' 认证失败",
                            &token[..token.floor_char_boundary(8)]
                        ),
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// RateLimitInterceptor
// ---------------------------------------------------------------------------

/// 跟踪每个客户端的请求计数并强制执行速率限制。
///
/// 当客户端在配置的时间窗口内超过最大请求数时，
/// 后续请求将被短路并返回速率限制响应。
struct RateLimitInterceptor {
    /// 每个客户端在时间窗口内允许的最大请求数。
    max_requests: usize,
    /// 速率限制的时间窗口。
    window: Duration,
    /// 每个客户端的请求跟踪：client_id → (count, window_start)。
    state: Arc<Mutex<HashMap<String, (usize, Instant)>>>,
}

impl RateLimitInterceptor {
    fn new(max_requests: usize, window: Duration) -> Self {
        Self {
            max_requests,
            window,
            state: Arc::new(Mutex::new(HashMap::new())),
        }
    }
}

#[async_trait]
impl A2aInterceptor for RateLimitInterceptor {
    fn name(&self) -> &str {
        "RateLimitInterceptor"
    }

    async fn before_delegation(
        &self,
        request: &mut A2aRequest,
    ) -> InterceptorDecision {
        let client_id = request
            .client_id
            .clone()
            .unwrap_or_else(|| "anonymous".to_string());

        let mut state = self.state.lock().await;
        let now = Instant::now();

        let entry = state
            .entry(client_id.clone())
            .or_insert((0, now));

        // 如果时间窗口已过期则重置计数器
        if now.duration_since(entry.1) > self.window {
            *entry = (0, now);
        }

        entry.0 += 1;

        if entry.0 > self.max_requests {
            InterceptorDecision::ShortCircuit {
                response: serde_json::json!({
                    "error": {
                        "code": 429,
                        "message": format!(
                            "客户端 '{}' 的速率限制已超：{:?} 内 {} 个请求（上限：{}）",
                            client_id, self.window, entry.0, self.max_requests
                        ),
                    }
                }),
            }
        } else {
            InterceptorDecision::Continue
        }
    }
}

// ---------------------------------------------------------------------------
// AuditLogInterceptor
// ---------------------------------------------------------------------------

/// 审计日志条目，记录被拦截请求的详细信息。
#[derive(Debug, Clone)]
struct AuditEntry {
    /// 被调用的 JSON-RPC 方法。
    method: String,
    /// 客户端标识（如果已认证）。
    client_id: String,
    /// 请求的接收时间。
    #[allow(dead_code)]
    timestamp: Instant,
    /// 拦截器链处理所花费的时间。
    duration: Duration,
    /// 链做出的最终决定。
    decision: String,
}

impl std::fmt::Display for AuditEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "[{:>8.3}ms] method={:<20} client={:<15} decision={}",
            self.duration.as_secs_f64() * 1000.0,
            self.method,
            self.client_id,
            self.decision,
        )
    }
}

/// 记录所有请求的方法、客户端标识、时间戳和持续时间。
///
/// 审计日志拦截器始终返回 `Continue` —— 它只观察但
/// 从不阻止请求。它在请求继续之前记录条目。
struct AuditLogInterceptor {
    /// 所有审计条目的共享日志。
    log: Arc<Mutex<Vec<AuditEntry>>>,
}

impl AuditLogInterceptor {
    fn new(log: Arc<Mutex<Vec<AuditEntry>>>) -> Self {
        Self { log }
    }
}

#[async_trait]
impl A2aInterceptor for AuditLogInterceptor {
    fn name(&self) -> &str {
        "AuditLogInterceptor"
    }

    async fn before_delegation(
        &self,
        request: &mut A2aRequest,
    ) -> InterceptorDecision {
        // 记录审计条目（决定将在链完成后更新）
        let entry = AuditEntry {
            method: request.method.clone(),
            client_id: request
                .client_id
                .clone()
                .unwrap_or_else(|| "unauthenticated".to_string()),
            timestamp: Instant::now(),
            duration: Duration::ZERO, // 链执行后更新
            decision: "pending".to_string(),
        };
        self.log.lock().await.push(entry);
        InterceptorDecision::Continue
    }
}

// ---------------------------------------------------------------------------
// A2A 服务器模拟
// ---------------------------------------------------------------------------

/// 模拟一个通过拦截器链处理请求的 A2A 服务器。
struct A2aServer {
    chain: InterceptorChain,
    audit_log: Arc<Mutex<Vec<AuditEntry>>>,
}

impl A2aServer {
    /// 通过拦截器链处理请求并返回结果。
    async fn handle_request(
        &self,
        mut request: A2aRequest,
    ) -> (InterceptorDecision, Vec<String>) {
        let start = Instant::now();
        let (decision, executed) = self.chain.execute(&mut request).await;
        let duration = start.elapsed();

        // 用最终决定和持续时间更新最后一条审计条目
        let mut log = self.audit_log.lock().await;
        if let Some(entry) = log.last_mut() {
            entry.duration = duration;
            entry.decision = decision.to_string();
            // 如果在认证期间设置了客户端标识则更新
            if let Some(ref cid) = request.client_id {
                entry.client_id = cid.clone();
            }
        }

        (decision, executed)
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // --- 环境设置 ---
    dotenvy::dotenv().ok();
    // tracing_subscriber::fmt()
    //     .with_env_filter(
    //         EnvFilter::try_from_default_env()
    //             .unwrap_or_else(|_| EnvFilter::new("info")),
    //     )
    //     .init();

    print_banner("A2A 拦截器");

    let api_key = require_env("GOOGLE_API_KEY")?;
    print_success(&format!(
        "GOOGLE_API_KEY 已加载（{} 个字符）",
        api_key.len()
    ));
    println!();

    // -------------------------------------------------------------------
    // 步骤 1：配置拦截器链
    // -------------------------------------------------------------------

    print_step(1, "使用拦截器链配置 A2A 服务器");

    // 设置用于认证的有效 token
    let valid_tokens: HashMap<String, String> = HashMap::from([
        (
            "valid-token-abc".to_string(),
            "agent-client-1".to_string(),
        ),
        (
            "valid-token-def".to_string(),
            "agent-client-2".to_string(),
        ),
    ]);

    let audit_log: Arc<Mutex<Vec<AuditEntry>>> =
        Arc::new(Mutex::new(Vec::new()));

    // 构建拦截器链：认证 → 速率限制 → 审计日志
    let auth_interceptor = Arc::new(BearerAuthInterceptor::new(valid_tokens));
    let rate_limit_interceptor = Arc::new(RateLimitInterceptor::new(
        3,                          // 每个客户端最多 3 个请求
        Duration::from_secs(60),    // 在 60 秒的时间窗口内
    ));
    let audit_interceptor =
        Arc::new(AuditLogInterceptor::new(Arc::clone(&audit_log)));

    let chain = InterceptorChain::new(vec![
        auth_interceptor as Arc<dyn A2aInterceptor>,
        rate_limit_interceptor as Arc<dyn A2aInterceptor>,
        audit_interceptor as Arc<dyn A2aInterceptor>,
    ]);

    let server = A2aServer {
        chain,
        audit_log: Arc::clone(&audit_log),
    };

    print_success("InterceptorChain 已配置 3 个拦截器：");
    println!("      1. BearerAuthInterceptor — 验证 bearer token");
    println!(
        "      2. RateLimitInterceptor — 每个客户端最多 3 个请求/60 秒"
    );
    println!(
        "      3. AuditLogInterceptor  — 记录方法、客户端、持续时间"
    );
    println!();

    // -------------------------------------------------------------------
    // 步骤 2：使用有效 token 发送请求
    // -------------------------------------------------------------------

    print_step(2, "使用有效的 Bearer Token 发送请求");
    print_progress(
        "发送 'tasks/send'，bearer token：valid-token-abc",
    );

    let valid_request = A2aRequest {
        method: "tasks/send".to_string(),
        bearer_token: Some("valid-token-abc".to_string()),
        client_id: None,
        payload: serde_json::json!({
            "jsonrpc": "2.0",
            "method": "tasks/send",
            "params": {
                "message": {
                    "role": "user",
                    "parts": [{"text": "Summarize the latest news"}]
                }
            }
        }),
    };

    let (decision, executed) =
        server.handle_request(valid_request).await;

    print_success(&format!("决定：{decision}"));
    print_success(&format!(
        "已执行的拦截器：{}",
        executed.join(" → ")
    ));
    print_success(
        "请求通过了所有拦截器 —— 正在继续到代理处理器",
    );
    println!();

    // -------------------------------------------------------------------
    // 步骤 3：使用无效 token 发送请求
    // -------------------------------------------------------------------

    print_step(3, "使用无效的 Bearer Token 发送请求");
    print_progress(
        "发送 'tasks/send'，bearer token：invalid-token-xyz",
    );

    let invalid_request = A2aRequest {
        method: "tasks/send".to_string(),
        bearer_token: Some("invalid-token-xyz".to_string()),
        client_id: None,
        payload: serde_json::json!({
            "jsonrpc": "2.0",
            "method": "tasks/send",
            "params": {
                "message": {
                    "role": "user",
                    "parts": [{"text": "Do something unauthorized"}]
                }
            }
        }),
    };

    let (decision, executed) =
        server.handle_request(invalid_request).await;

    match &decision {
        InterceptorDecision::Reject { reason } => {
            print_warning(&format!("决定：Reject"));
            print_warning(&format!("原因：{reason}"));
        }
        _ => {
            print_success(&format!("决定：{decision}"));
        }
    }
    print_success(&format!(
        "已执行的拦截器：{}",
        executed.join(" → ")
    ));
    print_progress(
        "链在 BearerAuthInterceptor 处停止 —— \
         RateLimitInterceptor 和 AuditLogInterceptor 被跳过",
    );
    println!();

    // -------------------------------------------------------------------
    // 步骤 4：超出速率限制
    // -------------------------------------------------------------------

    print_step(4, "超出速率限制（ShortCircuit）");
    print_progress(
        "从 agent-client-1 发送 4 个快速请求（限制：3/60 秒）",
    );
    println!();

    // 发送请求 2、3 和 4（请求 1 已在步骤 2 中发送）
    for i in 2..=4 {
        let request = A2aRequest {
            method: format!("tasks/send#{i}"),
            bearer_token: Some("valid-token-abc".to_string()),
            client_id: None,
            payload: serde_json::json!({
                "jsonrpc": "2.0",
                "method": "tasks/send",
                "params": {
                    "message": {
                        "role": "user",
                        "parts": [{"text": format!("Request #{i}")}]
                    }
                }
            }),
        };

        let (decision, executed) =
            server.handle_request(request).await;

        match &decision {
            InterceptorDecision::Continue => {
                print_success(&format!(
                    "请求 #{i}: Continue（已执行：{}）",
                    executed.join(" → ")
                ));
            }
            InterceptorDecision::ShortCircuit { response } => {
                print_warning(&format!(
                    "请求 #{i}: ShortCircuit —— 速率限制已超！"
                ));
                print_warning(&format!(
                    "响应：{}",
                    response["error"]["message"]
                        .as_str()
                        .unwrap_or("rate limited")
                ));
                print_success(&format!(
                    "已执行的拦截器：{}",
                    executed.join(" → ")
                ));
            }
            InterceptorDecision::Reject { reason } => {
                print_warning(&format!(
                    "请求 #{i}: Reject —— {reason}"
                ));
            }
        }
    }
    println!();

    // -------------------------------------------------------------------
    // 步骤 5：打印审计日志
    // -------------------------------------------------------------------

    print_step(5, "打印审计日志条目");

    let log = audit_log.lock().await;
    print_success(&format!("已记录 {} 条审计条目：\n", log.len()));

    println!(
        "  {:<10} {:<22} {:<17} {}",
        "Duration", "Method", "Client", "Decision"
    );
    println!("  {}", "─".repeat(70));

    for entry in log.iter() {
        println!("  {entry}");
    }
    println!();

    // -------------------------------------------------------------------
    // 摘要
    // -------------------------------------------------------------------

    let total_requests = log.len();
    let continued = log
        .iter()
        .filter(|e| e.decision == "Continue")
        .count();
    let rejected = log
        .iter()
        .filter(|e| e.decision.starts_with("Reject"))
        .count();
    let short_circuited = log
        .iter()
        .filter(|e| e.decision == "ShortCircuit")
        .count();

    drop(log); // 在打印摘要前释放锁

    print_summary(&[
        &format!(
            "已处理的请求总数：{total_requests}"
        ),
        &format!(
            "  已继续（通过所有拦截器）：{continued}"
        ),
        &format!(
            "  已拒绝（认证失败）：{rejected}"
        ),
        &format!(
            "  已短路（速率限制）：{short_circuited}"
        ),
        "",
        "BearerAuthInterceptor：验证 token，设置客户端标识，拒绝无效凭证",
        "RateLimitInterceptor：强制执行每个客户端的请求限制，超出时短路",
        "AuditLogInterceptor：记录所有请求的方法、客户端标识和持续时间",
        "InterceptorChain 按顺序执行拦截器；早期决定会跳过剩余链",
    ]);

    Ok(())
}

// ---------------------------------------------------------------------------
// 测试
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_require_env_missing_variable() {
        let result = require_env("ADK_TEST_NONEXISTENT_VAR_A2A_12345");
        assert!(result.is_err());
        let err = result.unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("ADK_TEST_NONEXISTENT_VAR_A2A_12345"),
            "Error should contain the variable name, got: {msg}"
        );
        assert!(
            msg.contains(".env.example"),
            "Error should reference .env.example, got: {msg}"
        );
    }

    #[test]
    fn test_require_env_present_variable() {
        unsafe { std::env::set_var("ADK_TEST_A2A_PRESENT_VAR", "test_value") };
        let result = require_env("ADK_TEST_A2A_PRESENT_VAR");
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "test_value");
        unsafe { std::env::remove_var("ADK_TEST_A2A_PRESENT_VAR") };
    }

    #[test]
    fn test_classify_llm_error_auth() {
        let err = anyhow::anyhow!("HTTP 401 Unauthorized");
        let classification = classify_llm_error(&err);
        assert!(
            classification.contains("Authentication"),
            "Should classify as auth error, got: {classification}"
        );
    }

    #[test]
    fn test_classify_llm_error_rate_limit() {
        let err = anyhow::anyhow!("HTTP 429 rate limit exceeded");
        let classification = classify_llm_error(&err);
        assert!(
            classification.contains("Rate limited"),
            "Should classify as rate limit, got: {classification}"
        );
    }

    #[test]
    fn test_classify_llm_error_context_length() {
        let err =
            anyhow::anyhow!("context length exceeded maximum token limit");
        let classification = classify_llm_error(&err);
        assert!(
            classification.contains("Context too large"),
            "Should classify as context error, got: {classification}"
        );
    }

    #[test]
    fn test_classify_llm_error_unknown() {
        let err = anyhow::anyhow!("some random network error");
        let classification = classify_llm_error(&err);
        assert!(
            classification.contains("Unexpected error"),
            "Should classify as unexpected, got: {classification}"
        );
    }

    #[test]
    fn test_interceptor_decision_display() {
        let cont = InterceptorDecision::Continue;
        assert_eq!(format!("{cont}"), "Continue");

        let reject = InterceptorDecision::Reject {
            reason: "bad token".to_string(),
        };
        assert_eq!(format!("{reject}"), "Reject(bad token)");

        let sc = InterceptorDecision::ShortCircuit {
            response: serde_json::json!({"error": "rate limited"}),
        };
        assert_eq!(format!("{sc}"), "ShortCircuit");
    }

    #[tokio::test]
    async fn test_bearer_auth_valid_token() {
        let tokens = HashMap::from([
            ("token-1".to_string(), "client-a".to_string()),
        ]);
        let interceptor = BearerAuthInterceptor::new(tokens);

        let mut request = A2aRequest {
            method: "tasks/send".to_string(),
            bearer_token: Some("token-1".to_string()),
            client_id: None,
            payload: serde_json::json!({}),
        };

        let decision =
            interceptor.before_delegation(&mut request).await;
        assert!(
            matches!(decision, InterceptorDecision::Continue),
            "Valid token should continue"
        );
        assert_eq!(
            request.client_id,
            Some("client-a".to_string()),
            "Client ID should be set"
        );
    }

    #[tokio::test]
    async fn test_bearer_auth_invalid_token() {
        let tokens = HashMap::from([
            ("token-1".to_string(), "client-a".to_string()),
        ]);
        let interceptor = BearerAuthInterceptor::new(tokens);

        let mut request = A2aRequest {
            method: "tasks/send".to_string(),
            bearer_token: Some("bad-token".to_string()),
            client_id: None,
            payload: serde_json::json!({}),
        };

        let decision =
            interceptor.before_delegation(&mut request).await;
        assert!(
            matches!(decision, InterceptorDecision::Reject { .. }),
            "Invalid token should be rejected"
        );
    }

    #[tokio::test]
    async fn test_bearer_auth_missing_token() {
        let tokens = HashMap::from([
            ("token-1".to_string(), "client-a".to_string()),
        ]);
        let interceptor = BearerAuthInterceptor::new(tokens);

        let mut request = A2aRequest {
            method: "tasks/send".to_string(),
            bearer_token: None,
            client_id: None,
            payload: serde_json::json!({}),
        };

        let decision =
            interceptor.before_delegation(&mut request).await;
        assert!(
            matches!(decision, InterceptorDecision::Reject { .. }),
            "Missing token should be rejected"
        );
    }

    #[tokio::test]
    async fn test_rate_limiter_allows_within_limit() {
        let limiter = RateLimitInterceptor::new(
            3,
            Duration::from_secs(60),
        );

        for i in 1..=3 {
            let mut request = A2aRequest {
                method: format!("tasks/send#{i}"),
                bearer_token: None,
                client_id: Some("test-client".to_string()),
                payload: serde_json::json!({}),
            };

            let decision =
                limiter.before_delegation(&mut request).await;
            assert!(
                matches!(decision, InterceptorDecision::Continue),
                "Request #{i} should be allowed within limit"
            );
        }
    }

    #[tokio::test]
    async fn test_rate_limiter_short_circuits_over_limit() {
        let limiter = RateLimitInterceptor::new(
            2,
            Duration::from_secs(60),
        );

        // 消耗完限额
        for _ in 0..2 {
            let mut request = A2aRequest {
                method: "tasks/send".to_string(),
                bearer_token: None,
                client_id: Some("test-client".to_string()),
                payload: serde_json::json!({}),
            };
            limiter.before_delegation(&mut request).await;
        }

        // 第三个请求应被短路
        let mut request = A2aRequest {
            method: "tasks/send".to_string(),
            bearer_token: None,
            client_id: Some("test-client".to_string()),
            payload: serde_json::json!({}),
        };

        let decision =
            limiter.before_delegation(&mut request).await;
        assert!(
            matches!(
                decision,
                InterceptorDecision::ShortCircuit { .. }
            ),
            "Exceeding rate limit should short-circuit"
        );
    }

    #[tokio::test]
    async fn test_audit_log_records_entries() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let interceptor = AuditLogInterceptor::new(Arc::clone(&log));

        let mut request = A2aRequest {
            method: "tasks/get".to_string(),
            bearer_token: None,
            client_id: Some("audit-client".to_string()),
            payload: serde_json::json!({}),
        };

        let decision =
            interceptor.before_delegation(&mut request).await;
        assert!(matches!(decision, InterceptorDecision::Continue));

        let entries = log.lock().await;
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].method, "tasks/get");
        assert_eq!(entries[0].client_id, "audit-client");
    }

    #[tokio::test]
    async fn test_interceptor_chain_stops_on_reject() {
        let tokens = HashMap::from([
            ("good-token".to_string(), "client".to_string()),
        ]);
        let auth = Arc::new(BearerAuthInterceptor::new(tokens));
        let log = Arc::new(Mutex::new(Vec::new()));
        let audit = Arc::new(AuditLogInterceptor::new(log.clone()));

        // 先认证，后审计 —— 如果认证拒绝，审计不应运行
        let chain = InterceptorChain::new(vec![
            auth as Arc<dyn A2aInterceptor>,
            audit as Arc<dyn A2aInterceptor>,
        ]);

        let mut request = A2aRequest {
            method: "tasks/send".to_string(),
            bearer_token: Some("bad-token".to_string()),
            client_id: None,
            payload: serde_json::json!({}),
        };

        let (decision, executed) =
            chain.execute(&mut request).await;

        assert!(matches!(decision, InterceptorDecision::Reject { .. }));
        // 只有认证拦截器应该执行
        assert_eq!(executed.len(), 1);
        assert_eq!(executed[0], "BearerAuthInterceptor");

        // 审计日志应为空，因为它从未被到达
        let entries = log.lock().await;
        assert_eq!(entries.len(), 0);
    }

    #[tokio::test]
    async fn test_interceptor_chain_all_continue() {
        let tokens = HashMap::from([
            ("good-token".to_string(), "client".to_string()),
        ]);
        let auth = Arc::new(BearerAuthInterceptor::new(tokens));
        let limiter = Arc::new(RateLimitInterceptor::new(
            10,
            Duration::from_secs(60),
        ));
        let log = Arc::new(Mutex::new(Vec::new()));
        let audit = Arc::new(AuditLogInterceptor::new(log));

        let chain = InterceptorChain::new(vec![
            auth as Arc<dyn A2aInterceptor>,
            limiter as Arc<dyn A2aInterceptor>,
            audit as Arc<dyn A2aInterceptor>,
        ]);

        let mut request = A2aRequest {
            method: "tasks/send".to_string(),
            bearer_token: Some("good-token".to_string()),
            client_id: None,
            payload: serde_json::json!({}),
        };

        let (decision, executed) =
            chain.execute(&mut request).await;

        assert!(matches!(decision, InterceptorDecision::Continue));
        assert_eq!(executed.len(), 3);
    }
}
