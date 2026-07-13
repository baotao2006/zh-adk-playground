use adk_core::{Content, LlmRequest, SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use std::collections::HashMap;
use std::sync::Arc;

// ── Anthropic Token 计数与模型发现 ──
// 演示在 Agent 流程中封装的两个 Anthropic 特有 API：
// 1. 模型发现 — AnthropicClient 上的 list_models() 和 get_model()
// 2. Token 计数 — count_tokens() 在发送前估算成本
// 然后运行 Agent 以展示实际与估算的 Token 用量对比。

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key =
        std::env::var("ANTHROPIC_API_KEY").expect("请在 .env 文件中设置 ANTHROPIC_API_KEY");

    let model_name = "claude-sonnet-4-20250514";
    let client = AnthropicClient::new(
        AnthropicConfig::new(&api_key, model_name)
            .with_base_url("http://127.0.0.1:8000")
            .with_max_tokens(512),
    )?;

    // ── 第 1 部分：模型发现 ──
    println!("=== 第 1 部分：模型发现 ===\n");

    println!("📌 当前模型: {}", model_name);
    match client.get_model(model_name).await {
        Ok(info) => {
            println!("    ID:      {}", info.id);
            println!("    创建时间: {}", info.created_at);
        }
        Err(e) => println!("   （API 调用已跳过或不可用: {e}）"),
    }

    // ── 第 2 部分：Token 计数（发送前） ──
    println!("\n=== 第 2 部分：Token 计数（发送前） ===\n");

    let system_prompt = "你是一位简洁的技术写手。用 2-3 句话解释概念。";
    let user_prompt = "请解释 Rust 中 Box、Rc 和 Arc 的区别。\
                       我应该何时使用它们？";

    let request = LlmRequest {
        model: String::new(),
        contents: vec![
            Content::new("system").with_text(system_prompt),
            Content::new("user").with_text(user_prompt),
        ],
        config: None,
        tools: HashMap::new(),
        previous_response_id: None,
    };

    let count = client.count_tokens(&request).await?;
    println!("📏 发送前 Token 计数: {} 输入 tokens", count.input_tokens);
    println!("   系统: \"{}\"", &system_prompt[..system_prompt.floor_char_boundary(60)]);
    println!("   用户: \"{}\"", &user_prompt[..user_prompt.floor_char_boundary(60)]);

    // 估算成本（Claude Sonnet: $3/M 输入，$15/M 输出）
    let est_input_cost = count.input_tokens as f64 * 3.0 / 1_000_000.0;
    println!("   估算输入成本: ${:.6}", est_input_cost);

    // ── 第 3 部分：运行 Agent ──
    println!("\n=== 第 3 部分：Agent 响应（实际用量） ===\n");

    let model = Arc::new(AnthropicClient::new(
        AnthropicConfig::new(&api_key, model_name).with_max_tokens(512),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("rust_explainer")
            .instruction(system_prompt)
            .model(model)
            .build()?,
    );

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

    let message = Content::new("user").with_text(user_prompt);
    let mut stream = runner.run(uid, sid, message).await?;

    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{}", text);
                }
            }
        }
        if let Some(usage) = &event.llm_response.usage_metadata {
            if usage.total_token_count > 0 {
                println!("\n\n📊 实际用量 — 输入: {}, 输出: {}, 总计: {}",
                    usage.prompt_token_count, usage.candidates_token_count, usage.total_token_count);
                let actual_cost = (usage.prompt_token_count as f64 * 3.0
                    + usage.candidates_token_count as f64 * 15.0)
                    / 1_000_000.0;
                println!("   实际成本: ${:.6}", actual_cost);
                println!("   发送前估算为 {} 输入 tokens（实际: {}）",
                    count.input_tokens, usage.prompt_token_count);
            }
        }
    }

    // ── 速率限制信息 ──
    println!("\n=== 速率限制状态 ===");
    let rate = client.latest_rate_limit_info().await;
    if let Some(remaining) = rate.requests_remaining {
        println!("   剩余请求数: {}", remaining);
    }
    if let Some(remaining) = rate.tokens_remaining {
        println!("   剩余 Token: {}", remaining);
    }
    if rate.requests_remaining.is_none() && rate.tokens_remaining.is_none() {
        println!("   （未收到速率限制头信息）");
    }

    Ok(())
}
