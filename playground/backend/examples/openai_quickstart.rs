use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::model::openai::{OpenAIResponsesClient, OpenAIResponsesConfig, ReasoningEffort};
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

// ── OpenAI Responses API — 使用工具调用的 o4-mini ──
// 使用 `OpenAIResponsesClient`（POST /v1/responses），OpenAI 的最新端点。
// o4-mini 在内部应用思维链推理。
// `ReasoningEffort::Low` 保持快速且经济。

#[derive(Deserialize, JsonSchema)]
struct FactCheckArgs {
    /// 需要验证的主张
    claim: String,
}

/// 验证主张并返回带有推理的判定结果。
#[tool]
async fn fact_check(args: FactCheckArgs) -> adk_tool::Result<serde_json::Value> {
    let verdict = if args.claim.to_lowercase().contains("rust") {
        serde_json::json!({
            "claim": args.claim,
            "verdict": "TRUE",
            "evidence": "Rust was first released in 2015 by Mozilla Research. It has won Stack Overflow's 'most loved language' survey multiple years running.",
            "confidence": 0.95
        })
    } else {
        serde_json::json!({
            "claim": args.claim,
            "verdict": "UNVERIFIED",
            "evidence": "No matching records found in knowledge base.",
            "confidence": 0.3
        })
    };
    Ok(verdict)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key = std::env::var("OPENAI_API_KEY")
        .expect("请在 .env 文件中设置 OPENAI_API_KEY");

    // 通过 Responses API 使用 o4-mini — 快速推理，可配置的思考力度
    let config =
        OpenAIResponsesConfig::new(api_key, "o4-mini")
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_reasoning_effort(ReasoningEffort::Low);
    let model = Arc::new(OpenAIResponsesClient::new(config)?);

    let agent = Arc::new(
        LlmAgentBuilder::new("fact_checker")
            .instruction(
                "你是一名事实核查助手。请使用 fact_check 工具来验证主张。\
                 清晰地总结判定结果并附上置信度。",
            )
            .model(model)
            .tool(Arc::new(FactCheck))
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

    println!("🧠 OpenAI o4-mini — 带工具调用的 Responses API\n");

    let message = Content::new("user")
        .with_text("请核查事实：Rust 是由 Mozilla 创建的系统编程语言。");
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
