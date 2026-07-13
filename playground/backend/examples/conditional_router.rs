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
    // 使用 Gemini 模型（已注释，改用 DeepSeek）
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    // 专业智能体
    let tech_agent: Arc<dyn Agent> = Arc::new(
        LlmAgentBuilder::new("tech_expert")
            .instruction(
                "你是一名资深软件工程师。请用代码示例、技术深度和最佳实践来回答。要精确。",
            )
            .model(model.clone())
            .build()?,
    );

    let general_agent: Arc<dyn Agent> = Arc::new(
        LlmAgentBuilder::new("general_helper")
            .instruction(
                "你是一名友好的通用助手。用简单易懂的方式解释，避免术语。多用类比。语气要温暖亲切。",
            )
            .model(model.clone())
            .build()?,
    );

    let creative_agent: Arc<dyn Agent> = Arc::new(
        LlmAgentBuilder::new("creative_writer")
            .instruction(
                "你是一名创意写作者。要富有想象力、表现力和感染力。运用生动的语言和讲故事技巧。",
            )
            .model(model.clone())
            .build()?,
    );

    // 基于 LLM 的条件路由——让 LLM 对查询进行分类
    let router = Arc::new(
        LlmConditionalAgent::builder("smart_router", model)
            .instruction(
                "将用户的问题归类为以下三种之一：\
                 'technical'（技术类：编程、调试、架构），\
                 'general'（通用类：事实、知识、操作方法），\
                 'creative'（创意类：写作、故事、头脑风暴）。\
                 只回复类别名称。",
            )
            .route("technical", tech_agent)
            .route("general", general_agent.clone())
            .route("creative", creative_agent)
            .default_route(general_agent)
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
        agent: router,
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

    println!("=== LLM 条件路由 ===");
    println!("路由：technical | general | creative\n");

    let message = Content::new("user").with_text(
        "给我写一首短诗，关于一位 Rust 程序员终于战胜了借用检查器",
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
