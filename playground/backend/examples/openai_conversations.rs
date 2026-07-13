//! OpenAI Responses API — 对话 API 示例。
//!
//! 演示完整的对话 API 生命周期：创建对话、
//! 发送多条消息（由服务器管理历史记录）、检索元数据、
//! 以及删除对话。
//!
//! # 运行
//!
//! ```bash
//! export OPENAI_API_KEY=sk-...
//! cargo run --manifest-path examples/openai_conversations/Cargo.toml
//! ```

use adk_model::openai::{ConversationsClient, OpenAIResponsesClient, OpenAIResponsesConfig};
use adk_rust::prelude::*;
use futures::StreamExt;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("═══════════════════════════════════════════════════");
    println!("  OpenAI 对话 API — 生命周期示例");
    println!("═══════════════════════════════════════════════════");
    println!();

    let api_key = std::env::var("OPENAI_API_KEY")
        .expect("OPENAI_API_KEY 必须设置 — 参见 .env.example");

    // 创建用于生命周期管理的对话客户端
    let conversations = ConversationsClient::new(&api_key, None);

    // 创建用于发送消息的响应客户端
    let config = OpenAIResponsesConfig::new(&api_key, "gpt-4.1-nano")
        .with_base_url("http://127.0.0.1:8000/v1");
    let client = OpenAIResponsesClient::new(config)?;

    // ─── 步骤 1：创建新对话 ───────────────────────────────
    println!("📝 正在创建新对话...");
    let conversation_id = conversations.create().await?;
    println!("✅ 已创建对话：{conversation_id}");
    println!();

    // ─── 步骤 2：使用 conversation_id 发送第一条消息 ─────────────────
    println!("💬 正在发送第一条消息...");
    let mut gen_config = adk_rust::GenerateContentConfig::default();
    gen_config.extensions.insert(
        "openai".to_string(),
        serde_json::json!({
            "conversation_id": conversation_id
        }),
    );

    let request = LlmRequest {
        model: "gpt-4.1-nano".to_string(),
        contents: vec![Content::new("user").with_text(
            "我叫 Alice，我正在构建一个名为 Starlight 的 Rust 项目。请记住这一点。",
        )],
        config: Some(gen_config),
        tools: Default::default(),
        previous_response_id: None,
    };

    let mut stream = client.generate_content(request, false).await?;
    if let Some(response) = stream.next().await {
        let response = response?;
        if let Some(content) = &response.content {
            for part in &content.parts {
                if let Part::Text { text } = part {
                    println!("🤖 回复：{text}");
                }
            }
        }
    }
    println!();

    // ─── 步骤 3：发送后续消息（服务器保留历史记录） ─────────
    println!("💬 正在发送后续消息（服务器管理历史记录）...");
    let mut gen_config = adk_rust::GenerateContentConfig::default();
    gen_config.extensions.insert(
        "openai".to_string(),
        serde_json::json!({
            "conversation_id": conversation_id
        }),
    );

    let request = LlmRequest {
        model: "gpt-4.1-nano".to_string(),
        contents: vec![Content::new("user").with_text(
            "我的名字是什么，我正在做什么项目？",
        )],
        config: Some(gen_config),
        tools: Default::default(),
        previous_response_id: None,
    };

    let mut stream = client.generate_content(request, false).await?;
    if let Some(response) = stream.next().await {
        let response = response?;
        if let Some(content) = &response.content {
            for part in &content.parts {
                if let Part::Text { text } = part {
                    println!("🤖 回复：{text}");
                }
            }
        }
    }
    println!();
    println!("   ↑ 模型记住了上下文，无需客户端重新发送历史记录！");
    println!();

    // ─── 步骤 4：检索对话元数据 ──────────────────────────
    println!("📋 正在检索对话元数据...");
    let metadata = conversations.get(&conversation_id).await?;
    println!("   元数据：{}", serde_json::to_string_pretty(&metadata)?);
    println!();

    // ─── 步骤 5：删除对话 ─────────────────────────────────
    println!("🗑️  正在删除对话...");
    conversations.delete(&conversation_id).await?;
    println!("✅ 对话已删除。");

    println!();
    println!("✅ 示例执行成功。");
    Ok(())
}
