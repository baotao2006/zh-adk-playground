//! OpenAI Responses API — 开放响应模式示例。
//!
//! 演示使用可配置端点的提供者无关（provider-agnostic）用法。开放
//! 响应模式放宽了严格的 OpenAI 字段校验，使您可以连接到任何兼容的
//! 第三方提供者（LM Studio、Ollama、vLLM）而无需修改代码。
//!
//! # 运行
//!
//! ```bash
//! # 直接使用 OpenAI（默认）：
//! export OPENAI_API_KEY=sk-...
//! cargo run --manifest-path examples/openai_open_responses/Cargo.toml
//!
//! # 使用本地提供者（例如 LM Studio）：
//! export OPEN_RESPONSES_BASE_URL=http://localhost:1234/v1
//! export OPEN_RESPONSES_MODEL=local-model
//! cargo run --manifest-path examples/openai_open_responses/Cargo.toml
//! ```

use adk_model::openai::{OpenAIResponsesClient, OpenAIResponsesConfig};
use adk_rust::prelude::*;
use futures::StreamExt;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("═══════════════════════════════════════════════════");
    println!("  OpenAI 开放响应 — 提供者无关示例");
    println!("═══════════════════════════════════════════════════");
    println!();

    // 从环境变量中读取配置，并提供合理的默认值。
    // OPENAI_API_KEY 使用 unwrap_or_default()，因为第三方提供者
    // 可能根本不需要 API 密钥。
    let api_key = std::env::var("OPENAI_API_KEY").unwrap_or_default();

    let base_url = std::env::var("OPEN_RESPONSES_BASE_URL")
        .unwrap_or_else(|_| "http://127.0.0.1:8000/v1".to_string());

    let model = std::env::var("OPEN_RESPONSES_MODEL")
        .unwrap_or_else(|_| "gpt-4.1-nano".to_string());

    println!("🔧 配置：");
    println!("   Base URL（基础 URL）：{base_url}");
    println!("   Model（模型）：      {model}");
    println!(
        "   API Key（密钥）：  {}",
        if api_key.is_empty() {
            "（未设置 — 使用第三方提供者）"
        } else {
            "（已设置）"
        }
    );
    println!();

    // 配置客户端，启用开放响应模式并设置自定义基础 URL。
    let config = OpenAIResponsesConfig::new(&api_key, &model)
        .with_open_responses_mode(true)
        .with_base_url(&base_url);

    let client = OpenAIResponsesClient::new(config)?;

    // 构建一个简单请求
    let request = LlmRequest {
        model: model.clone(),
        contents: vec![Content::new("user").with_text(
            "用一句话解释开放响应兼容性对 AI 提供者的意义。",
        )],
        config: None,
        tools: Default::default(),
        previous_response_id: None,
    };

    // 发送提示并流式接收响应
    println!("📤 正在向 {base_url} 发送提示...");
    println!();

    let mut stream = client.generate_content(request, true).await?;
    let mut received_content = false;

    while let Some(response) = stream.next().await {
        match response {
            Ok(llm_response) => {
                if let Some(content) = &llm_response.content {
                    for part in &content.parts {
                        if let Part::Text { text } = part {
                            if !text.is_empty() {
                                print!("{text}");
                                received_content = true;
                            }
                        }
                    }
                }
            }
            Err(e) => {
                // 优雅地处理可能因第三方提供者缺少 OpenAI 特定字段
                // 而发生的错误。
                eprintln!("⚠️  流错误（某些提供者可能出现此情况）：{e}");
            }
        }
    }

    if received_content {
        println!();
    }

    println!();
    println!("✅ 示例执行成功。");
    Ok(())
}
