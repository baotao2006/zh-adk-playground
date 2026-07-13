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
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);
    // 指令模板使用 {key} 占位符，从会话状态中解析
    let agent = Arc::new(
        LlmAgentBuilder::new("personalized_assistant")
            .instruction(
                "你正在协助 {user:name}，他/她使用 {user:language} 语言。\
                 始终用 {user:language} 回复。\
                 用户的知识水平是 {user:expertise}。\
                 请据此调整你的解释方式。",
            )
            .model(model)
            .build()?,
    );

    let sessions = Arc::new(InMemorySessionService::new());

    // 预填充会话状态，提供用户上下文信息
    let mut state = HashMap::new();
    state.insert("user:name".to_string(), "Alice".into());
    state.insert("user:language".to_string(), "French".into());
    state.insert("user:expertise".to_string(), "beginner".into());

    sessions
        .create(CreateRequest {
            app_name: "playground".into(),
            user_id: "user".into(),
            session_id: Some("s1".into()),
            state,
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

    // 智能体将以法语回复，并针对名为 Alice 的初学者调整语气
    let message = Content::new("user").with_text("解释什么是 API");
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
