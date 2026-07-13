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
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("logged_agent")
            .model(model)
            .instruction("你是一个乐于助人的助手。请保持简洁明了。")
            // 前置回调 —— 代理开始处理时记录日志
            .before_callback(Box::new(|ctx| {
                Box::pin(async move {
                    println!("[日志] 代理 '{}' 启动", ctx.agent_name());
                    println!("[日志] 会话：{}", ctx.session_id());
                    println!("[日志] 用户：{}", ctx.user_id());
                    Ok(None) // 继续正常执行
                })
            }))
            // 后置回调 —— 代理完成时记录日志
            .after_callback(Box::new(|ctx| {
                Box::pin(async move {
                    println!("[日志] 代理 '{}' 完成", ctx.agent_name());
                    Ok(None) // 保留原始结果
                })
            }))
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

    println!("=== 回调：日志示例 ===\n");
    let message = Content::new("user")
        .with_text("在代理系统中使用回调有哪些好处？");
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
