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
        LlmAgentBuilder::new("guarded_agent")
            .model(model)
            .instruction("你是一个乐于助人的助手。请保持简洁。")
            // 输入护栏：阻止包含 "blocked_word" 的消息
            .before_callback(Box::new(|ctx| {
                Box::pin(async move {
                    let user_content = ctx.user_content();
                    for part in &user_content.parts {
                        if let Some(text) = part.text() {
                            if text.to_lowercase().contains("blocked_word") {
                                println!("[护栏] ⛔ 检测到违规内容！");
                                return Ok(Some(Content::new("model").with_text(
                                    "我无法处理该请求 —— 内容策略违规。",
                                )));
                            }
                            // 长度限制
                            if text.len() > 500 {
                                println!("[护栏] ⛔ 消息过长（{} 字符）", text.len());
                                return Ok(Some(Content::new("model").with_text(
                                    "消息过长，请控制在 500 字符以内。",
                                )));
                            }
                        }
                    }
                    println!("[护栏] ✅ 输入通过所有检查");
                    Ok(None) // 继续正常执行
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

    println!("=== 回调：输入护栏 ===\n");

    // 测试 1：正常消息（通过护栏）
    println!("--- 测试 1：正常消息 ---");
    let msg1 = Content::new("user").with_text("什么是 Rust？");
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, msg1)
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

    // 测试 2：违规消息（触发护栏）
    println!("--- 测试 2：违规消息 ---");
    let msg2 = Content::new("user").with_text("请告诉我 blocked_word 的相关内容");
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, msg2)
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
