use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, GetRequest, SessionService};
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
    let agent = Arc::new(
        LlmAgentBuilder::new("stateful_assistant")
            .instruction(
                "你是一个有用的助手。记住之前消息的上下文。\
                 回答要简洁。",
            )
            .model(model)
            .build()?,
    );

    // 创建会话服务以及一个带有初始状态的会话
    let sessions = Arc::new(InMemorySessionService::new());
    let mut initial_state = HashMap::new();
    initial_state.insert("user_preference".to_string(), "简洁的回答".into());

    sessions
        .create(CreateRequest {
            app_name: "demo".into(),
            user_id: "alice".into(),
            session_id: Some("session-1".into()),
            state: initial_state,
        })
        .await?;

    let runner = Runner::new(RunnerConfig {
        app_name: "demo".into(),
        agent,
        session_service: sessions.clone(),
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

    // 第 1 轮
    println!("--- 第 1 轮 ---");
    let msg1 = Content::new("user").with_text("我叫 Alice，我喜欢 Rust。");
    let mut stream = runner
        .run(UserId::new("alice")?, SessionId::new("session-1")?, msg1)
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
    println!("\n");

    // 第 2 轮 — 代理应记住第 1 轮中的名字
    println!("--- 第 2 轮 ---");
    let msg2 = Content::new("user").with_text("我叫什么名字？我喜欢什么语言？");
    let mut stream = runner
        .run(UserId::new("alice")?, SessionId::new("session-1")?, msg2)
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

    // 显示会话信息
    let session = sessions
        .get(GetRequest {
            app_name: "demo".into(),
            user_id: "alice".into(),
            session_id: "session-1".into(),
            num_recent_events: None,
            after: None,
        })
        .await?;
    println!("\n会话 ID: {}", session.id());
    println!("事件数量: {}", session.events().len());
    Ok(())
}
