use adk_core::{Content, Part, SessionId, UserId};
use adk_model::deepseek::{DeepSeekClient, DeepSeekConfig, ReasoningEffort, ThinkingMode};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use std::collections::HashMap;
use std::sync::Arc;

// ── DeepSeek V4 — ThinkingMode 与 ReasoningEffort ──
// 展示 DeepSeek V4 提供者在 v0.7 中的特性：
//
// 1. `DeepSeekClient::v4_flash()` — 快速推理，无思维链
// 2. `DeepSeekConfig::v4_pro()` 配合 `ReasoningEffort::High` — 可见推理过程
// 3. `ThinkingMode::Disabled` — 在 V4 Pro 上显式关闭思维链
//
// DeepSeek V4 擅长数学、逻辑和代码推理任务。
// 思维内容以 `Part::Thinking` 形式出现在事件流中。

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== DeepSeek V4 — ThinkingMode 与 ReasoningEffort ===\n");

    let api_key =
        std::env::var("DEEPSEEK_API_KEY").expect("请在 .env 文件中设置 DEEPSEEK_API_KEY");

    // ── 第 1 部分：V4 Flash — 快速，无思维链 ──
    println!("── 第 1 部分：V4 Flash（快速，无思维链）──\n");

    // let flash = Arc::new(DeepSeekClient::v4_flash(&api_key)?);
    // DeepSeek 推理模型：启用思维链模式
    let flash = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    println!("  模型：{}", flash.name());

    let sessions = Arc::new(InMemorySessionService::new());
    let uid = UserId::new("user")?;
    let sid = SessionId::new("s1")?;
    sessions
        .create(CreateRequest {
            app_name: "playground".into(),
            user_id: uid.to_string(),
            session_id: Some(sid.to_string()),
            state: HashMap::new(),
        })
        .await?;

    let agent = Arc::new(
        LlmAgentBuilder::new("flash_agent")
            .instruction("你是一个简洁的助手。用一句话回答。")
            .model(flash)
            .build()?,
    );

    let runner = Runner::new(RunnerConfig {
        app_name: "playground".into(),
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

    let message = Content::new("user").with_text("法国的首都是什么？");
    print!("  🤖 ");
    let mut stream = runner.run(uid.clone(), sid, message).await?;
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = event.content() {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{}", text);
                }
            }
        }
    }
    println!();

    // ── 第 2 部分：V4 Pro 带思维链（高推理强度）──
    println!("\n── 第 2 部分：V4 Pro + 思维链（高推理强度）──\n");

    // let pro_config = DeepSeekConfig::v4_pro(&api_key)
    //     .with_reasoning_effort(ReasoningEffort::High);

    // let pro = Arc::new(DeepSeekClient::new(pro_config)?);
    // DeepSeek 推理模型：启用思维链模式
    let pro = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_reasoning_effort(ReasoningEffort::High)
            .with_max_tokens(4096),
    )?);

    println!("  模型：{}（reasoning_effort=high）", pro.name());

    let sid2 = SessionId::new("s2")?;
    sessions
        .create(CreateRequest {
            app_name: "playground".into(),
            user_id: uid.to_string(),
            session_id: Some(sid2.to_string()),
            state: HashMap::new(),
        })
        .await?;

    let pro_agent = Arc::new(
        LlmAgentBuilder::new("pro_agent")
            .instruction("你是一个推理助手。简要展示你的推导过程。")
            .model(pro)
            .build()?,
    );

    let runner2 = Runner::new(RunnerConfig {
        app_name: "playground".into(),
        agent: pro_agent,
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

    let message2 = Content::new("user")
        .with_text("9.11 比 9.8 大吗？解释你的推理。");

    let mut stream2 = runner2.run(uid.clone(), sid2, message2).await?;
    while let Some(event) = stream2.next().await {
        let event = event?;
        if let Some(content) = event.content() {
            for part in &content.parts {
                match part {
                    Part::Thinking { thinking, .. } => {
                        print!("  💭 {}\n", &thinking[..thinking.floor_char_boundary(150)]);
                    }
                    Part::Text { text } => {
                        print!("  📝 {}", text);
                    }
                    _ => {}
                }
            }
        }
    }

    // ── 第 3 部分：V4 Pro 禁用思维链 ──
    println!("\n\n── 第 3 部分：V4 Pro 禁用思维链──\n");

    // let no_think_config = DeepSeekConfig::v4_pro(&api_key)
    //     .with_thinking_mode(ThinkingMode::Disabled);

    // let no_think = Arc::new(DeepSeekClient::new(no_think_config)?);
    // DeepSeek 推理模型：启用思维链模式
    let no_think = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_thinking_mode(ThinkingMode::Disabled)
            .with_max_tokens(4096),
    )?);


    println!("  模型：{}（thinking=disabled）", no_think.name());

    let sid3 = SessionId::new("s3")?;
    sessions
        .create(CreateRequest {
            app_name: "playground".into(),
            user_id: uid.to_string(),
            session_id: Some(sid3.to_string()),
            state: HashMap::new(),
        })
        .await?;

    let no_think_agent = Arc::new(
        LlmAgentBuilder::new("no_think_agent")
            .instruction("你是一个简洁的助手。直接回答。")
            .model(no_think)
            .build()?,
    );

    let runner3 = Runner::new(RunnerConfig {
        app_name: "playground".into(),
        agent: no_think_agent,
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

    let message3 = Content::new("user").with_text("光速是多少公里/秒？");
    print!("  🤖 ");
    let mut stream3 = runner3.run(uid, sid3, message3).await?;
    while let Some(event) = stream3.next().await {
        let event = event?;
        if let Some(content) = event.content() {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{}", text);
                }
            }
        }
    }

    println!("\n\n=== 关键特性 ===");
    println!("• DeepSeekClient::v4_flash() — 快速推理，无思维链");
    println!("• DeepSeekConfig::v4_pro() — 强大模型，支持可选推理");
    println!("• ReasoningEffort::High / Max — 控制推理深度");
    println!("• ThinkingMode::Disabled — 显式关闭思维链");
    println!("• Part::Thinking — 事件流中可见的思维链");
    println!("• 适用于数学、逻辑、代码分析和复杂推理");
    Ok(())
}
