//! OpenAI Responses API — 内置工具示例。
//!
//! 演示通过请求扩展配置 OpenAI 托管的内置工具。
//! 内置工具在 OpenAI 的服务器端运行 — 除了 `OPENAI_API_KEY` 之外，
//! 无需外部基础设施或额外的 API 密钥。
//!
//! 场景：
//! 1. 图像生成 — 配置带尺寸/质量参数的 `image_generation`
//! 2. 网页搜索 — 配置 `web_search` 让模型搜索互联网
//!
//! # 运行
//!
//! ```bash
//! export OPENAI_API_KEY=sk-...
//! cargo run --manifest-path examples/openai_builtin_tools/Cargo.toml
//! ```

use adk_model::openai::{OpenAIResponsesClient, OpenAIResponsesConfig};
use adk_rust::prelude::*;
use futures::StreamExt;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("═══════════════════════════════════════════════════");
    println!("  OpenAI 内置工具 — 图像生成与网页搜索");
    println!("═══════════════════════════════════════════════════");
    println!();

    let api_key = std::env::var("OPENAI_API_KEY")
        .expect("OPENAI_API_KEY 必须设置 — 参见 .env.example");

    // 创建 Responses API 客户端
    let config = OpenAIResponsesConfig::new(&api_key, "gpt-4.1-mini")
        .with_base_url("http://127.0.0.1:8000/v1");
    let client = OpenAIResponsesClient::new(config)?;

    // ─── 场景 1：图像生成 ───────────────────────────────────────────
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  场景 1：图像生成（内置工具）");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!();

    let mut gen_config = adk_rust::GenerateContentConfig::default();
    gen_config.extensions.insert(
        "openai".to_string(),
        serde_json::json!({
            "built_in_tools": [
                {
                    "type": "image_generation",
                    "size": "1024x1024",
                    "quality": "low"
                }
            ]
        }),
    );

    let request = LlmRequest {
        model: "gpt-4.1-mini".to_string(),
        contents: vec![Content::new("user").with_text(
            "生成一张日落时分宁静山间湖泊的图像，天空呈现紫色和橙色。",
        )],
        config: Some(gen_config),
        tools: Default::default(),
        previous_response_id: None,
    };

    println!("📤 正在发送图像生成请求...");
    let mut stream = client.generate_content(request, false).await?;

    while let Some(response) = stream.next().await {
        let response = response?;

        // 打印模型返回的任何文本内容
        if let Some(content) = &response.content {
            for part in &content.parts {
                if let Part::Text { text } = part {
                    println!("📝 模型回复：{text}");
                }
            }
        }

        // 检查 provider_metadata 中的图像生成结果
        if let Some(metadata) = &response.provider_metadata {
            if let Some(openai_meta) = metadata.get("openai") {
                if let Some(output) = openai_meta.get("output") {
                    println!("🖼️  在 provider_metadata 中检测到图像生成输出：");
                    println!(
                        "   {}",
                        serde_json::to_string_pretty(output)
                            .unwrap_or_else(|_| format!("{output:?}"))
                    );
                }
                if let Some(response_id) = openai_meta.get("response_id") {
                    println!("📋 响应 ID：{response_id}");
                }
            }
        }
    }

    println!();

    // ─── 场景 2：网页搜索 ─────────────────────────────────────────────────
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  场景 2：网页搜索（内置工具）");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!();

    let mut gen_config = adk_rust::GenerateContentConfig::default();
    gen_config.extensions.insert(
        "openai".to_string(),
        serde_json::json!({
            "built_in_tools": [
                { "type": "web_search" }
            ]
        }),
    );

    let request = LlmRequest {
        model: "gpt-4.1-mini".to_string(),
        contents: vec![Content::new("user").with_text(
            "Rust 编程语言当前的稳定版本号是多少？",
        )],
        config: Some(gen_config),
        tools: Default::default(),
        previous_response_id: None,
    };

    println!("📤 正在发送网页搜索请求...");
    println!("   模型将搜索互联网来回答问题。");
    println!();

    let mut stream = client.generate_content(request, false).await?;

    while let Some(response) = stream.next().await {
        let response = response?;

        // 打印任何文本内容
        if let Some(content) = &response.content {
            for part in &content.parts {
                if let Part::Text { text } = part {
                    println!("📝 模型回复：{text}");
                }
            }
        }

        // 检查 provider_metadata 中的网页搜索结果
        if let Some(metadata) = &response.provider_metadata {
            if let Some(openai_meta) = metadata.get("openai") {
                if let Some(output) = openai_meta.get("output") {
                    if let Some(arr) = output.as_array() {
                        for item in arr {
                            if item.get("type").and_then(|t| t.as_str())
                                == Some("web_search_call")
                            {
                                println!("🔍 模型已调用网页搜索");
                            }
                        }
                    }
                }
                if let Some(response_id) = openai_meta.get("response_id") {
                    println!("📋 响应 ID：{response_id}");
                }
            }
        }
    }

    println!();
    println!("✅ 示例执行成功。");
    Ok(())
}
