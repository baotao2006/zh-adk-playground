use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use std::collections::HashMap;
use std::sync::Arc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key = std::env::var("GOOGLE_API_KEY")?;
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);
    let researcher = Arc::new(
        LlmAgentBuilder::new("researcher")
            .instruction("研究给定的主题。找出 3 个关键点并提供证据。")
            // .model(Arc::new(GeminiModel::new(
            //     &api_key,
            //     "gemini-3.1-flash-lite-preview",
            // )?))
            .model(model.clone())
            .build()?,
    ) as Arc<dyn Agent>;

    let writer = Arc::new(
        LlmAgentBuilder::new("writer")
            .instruction("根据研究内容撰写一份精炼的 2 段摘要。")
            // .model(Arc::new(GeminiModel::new(
            //     &api_key,
            //     "gemini-3.1-flash-lite-preview",
            // )?))
            .model(model.clone())
            .build()?,
    ) as Arc<dyn Agent>;

    let editor = Arc::new(
        LlmAgentBuilder::new("editor")
            .instruction("进行编辑以提高清晰度和简洁性。修复任何问题。输出最终版本。")
            // .model(Arc::new(GeminiModel::new(
            //     &api_key,
            //     "gemini-3.1-flash-lite-preview",
            // )?))
            .model(model)
            .build()?,
    ) as Arc<dyn Agent>;

    // 流水线: researcher → writer → editor
    let pipeline = Arc::new(SequentialAgent::new(
        "research_pipeline",
        vec![researcher, writer, editor],
    ));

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
        agent: pipeline,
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

    println!("运行 3 阶段流水线: researcher → writer → editor\n");
    let message = Content::new("user").with_text("Rust 对系统编程的影响");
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
