use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

// ── xAI Grok-3-mini 工具使用 ──
// 通过 OpenAI 兼容 API 展示 xAI 的 Grok 模型。
// Grok-3-mini-fast 针对速度进行了优化，具有强大的工具调用能力。
// 使用 `OpenAICompatibleConfig::xai()` — 一行代码即可连接到 xAI。

#[derive(Deserialize, JsonSchema)]
struct DebugArgs {
    /// 错误消息或堆栈跟踪
    error: String,
    /// 编程语言
    language: String,
}

/// 分析错误并建议修复方案。
#[tool]
async fn debug_error(args: DebugArgs) -> adk_tool::Result<serde_json::Value> {
    Ok(serde_json::json!({
        "error": args.error,
        "language": args.language,
        "analysis": {
            "error_type": "NullPointerException",
            "root_cause": "Accessing `.unwrap()` on a None value at line 42",
            "related_issues": ["Missing null check", "No error propagation"],
            "suggested_fix": "Replace `.unwrap()` with `.ok_or_else(|| anyhow!(\"missing value\"))?`"
        }
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key = std::env::var("XAI_API_KEY").expect("Set XAI_API_KEY in your .env file");

    // Grok-3-mini-fast: xAI 的快速模型，具有强大的工具调用能力
    let model = Arc::new(OpenAICompatible::new(OpenAICompatibleConfig::xai(
        api_key,
        "grok-3-mini-fast",
    ).with_base_url("http://127.0.0.1:8000/v1"))?);

    let agent = Arc::new(
        LlmAgentBuilder::new("debug_assistant")
            .instruction(
                "你是由 Grok 驱动的调试助手。使用 debug_error 工具分析错误，\
                 然后解释根本原因并提供清晰的修复方案。\
                 要直接且实用。",
            )
            .model(model)
            .tool(Arc::new(DebugError))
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

    println!("🔧 Grok-3-mini — 调试助手\n");

    let message = Content::new("user").with_text(
        "我遇到了这个 Rust 错误：`thread 'main' panicked at 'called `Option::unwrap()` \
              on a `None` value', src/main.rs:42:37`。代码正在尝试解析配置文件。\
             帮我调试这个问题。",
    );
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
