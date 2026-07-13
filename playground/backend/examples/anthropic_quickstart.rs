use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

// ── Anthropic Claude Sonnet 4.5 扩展思考模式 ──
// 展示 Claude 独有的扩展思考功能：模型在 `thinking` 块内部进行推理后再回复。
// 适用于复杂分析任务。`.with_thinking(10240)` 设置 10K token 的内部推理预算。

#[derive(Deserialize, JsonSchema)]
struct AnalyzeCodeArgs {
    /// 要分析的源代码
    code: String,
    /// 编程语言
    language: String,
}

/// 分析代码中的错误、性能问题和安全隐患。
#[tool]
async fn analyze_code(args: AnalyzeCodeArgs) -> adk_tool::Result<serde_json::Value> {
    Ok(serde_json::json!({
        "language": args.language,
        "lines": args.code.lines().count(),
        "issues": [
            {"severity": "high", "type": "security", "description": "SQL 字符串拼接——易受注入攻击", "line": 3},
            {"severity": "medium", "type": "performance", "description": "循环中的 N+1 查询模式", "line": 7},
            {"severity": "low", "type": "style", "description": "未使用的变量 `temp`", "line": 12}
        ],
        "complexity_score": 7.2
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key =
        std::env::var("ANTHROPIC_API_KEY").expect("请在 .env 文件中设置 ANTHROPIC_API_KEY");

    // Claude Sonnet 4.5 扩展思考模式（10K token 预算）
    let model = Arc::new(AnthropicClient::new(
        AnthropicConfig::new(api_key, "claude-sonnet-4-5-20250929")
            .with_thinking(10240)
            .with_base_url("http://127.0.0.1:8000")
            .with_max_tokens(16384),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("code_reviewer")
            .instruction(
                "你是一位资深代码审查员。使用 analyze_code 工具扫描代码，\
                 然后提供带有优先级修复建议的详细审查。在回复之前仔细\
                 思考安全问题。",
            )
            .model(model)
            .tool(Arc::new(AnalyzeCode))
            .build()?,
    );

    let sessions = Arc::new(InMemorySessionService::new());
    sessions
        .create(CreateRequest {
            app_name: "playground".into(),
            user_id: "user".into(),
            session_id: Some("s1".into()),
            state: HashMap::new(),
        })
        .await?;

    let runner = Runner::new(RunnerConfig {
        app_name: "playground".into(),
        agent,
        session_service: sessions,
        artifact_service: None,
        memory_service: None,
        plugin_manager: None,
        run_config: None,
        compaction_config: None,
        context_cache_config: None,
        cache_capable: None,
        request_context: None,
        cancellation_token: None,
        intra_compaction_config: None,
        intra_compaction_summarizer: None,
    })?;

    println!("🔍 Claude Sonnet 4.5 — 扩展思考 + 代码审查\n");

    let code_snippet = r#"fn get_user(db: &Database, name: &str) -> User {
    let query = format!("SELECT * FROM users WHERE name = '{}'", name);
    let result = db.execute(&query).unwrap();
    let mut users = Vec::new();
    for row in result.rows() {
        let user = User::from_row(row);
        let orders = db.execute(&format!("SELECT * FROM orders WHERE user_id = {}", user.id)).unwrap();
        user.orders = orders.into();
        users.push(user);
    }
    let temp = users.len();
    users.into_iter().next().unwrap()
}"#;

    let message = Content::new("user").with_text(format!(
        "请审查以下 Rust 函数的问题：\n```rust\n{}\n```",
        code_snippet
    ));
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, message)
        .await?;

    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{}", text);
                }
            }
        }
    }
    println!();
    Ok(())
}
