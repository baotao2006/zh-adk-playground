use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use std::collections::HashMap;
use std::sync::Arc;

// ── DeepSeek Reasoner 带思维链 ──
// 展示 DeepSeek 的推理模型：`DeepSeekConfig::reasoner()` 启用
// 思维模式，模型在给出最终答案之前展示其思维链推理过程。
// 适用于数学、逻辑和编程谜题。

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key =
        std::env::var("DEEPSEEK_API_KEY").expect("请在 .env 文件中设置 DEEPSEEK_API_KEY");

    // // DeepSeek Reasoner：带思维链的推理模式
    // let model = Arc::new(DeepSeekClient::new(
    //     DeepSeekConfig::reasoner(api_key).with_max_tokens(4096),
    // )?);
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::reasoner(api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("reasoning_tutor")
            .instruction(
                "你是一名数学和逻辑导师。逐步展示你的推理过程。\
                 将复杂问题分解为较小的部分并逐一解决。",
            )
            .model(model)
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

    println!("🧮 DeepSeek Reasoner — 思维链推理\n");

    let message = Content::new("user").with_text(
        "一个农民有 3 块田地。第一块田地的面积是第二块的两倍。\
         第三块田地比第一块多 10 英亩。三块田地总共 130 英亩。\
         每块田地各有多大？",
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
