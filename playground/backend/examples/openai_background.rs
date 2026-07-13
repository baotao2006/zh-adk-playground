//! OpenAI Responses API — 后台模式示例。
//!
//! 演示使用 `background: true` 提交请求并通过 `poll_response()` 轮询完成结果。
//! 后台模式适用于长时间运行的请求，无需保持连接打开。
//!
//! # 运行
//!
//! ```bash
//! export OPENAI_API_KEY=sk-...
//! cargo run --manifest-path examples/openai_background/Cargo.toml
//! ```

use adk_model::openai::{OpenAIResponsesClient, OpenAIResponsesConfig};
use adk_rust::prelude::*;
use futures::StreamExt;
use std::time::Duration;

const DEFAULT_POLL_INTERVAL_SECS: u64 = 2;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("═══════════════════════════════════════════════════");
    println!("  OpenAI 后台模式 — 提交与轮询示例");
    println!("═══════════════════════════════════════════════════");
    println!();

    let api_key = std::env::var("OPENAI_API_KEY")
        .expect("OPENAI_API_KEY 必须设置 — 参见 .env.example");

    let poll_interval = std::env::var("POLL_INTERVAL_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_POLL_INTERVAL_SECS);

    // 创建 Responses API 客户端
    let config = OpenAIResponsesConfig::new(&api_key, "gpt-4.1-nano")
        .with_base_url("http://127.0.0.1:8000/v1");
    let client = OpenAIResponsesClient::new(config)?;

    // 通过扩展构建一个带有 background: true 的请求
    let mut gen_config = adk_rust::GenerateContentConfig::default();
    gen_config.extensions.insert(
        "openai".to_string(),
        serde_json::json!({
            "background": true
        }),
    );

    let request = LlmRequest {
        model: "gpt-4.1-nano".to_string(),
        contents: vec![Content::new("user").with_text(
            "写一段关于异步编程好处的简短段落。",
        )],
        config: Some(gen_config),
        tools: Default::default(),
        previous_response_id: None,
    };

    // 提交后台请求
    println!("📤 正在提交后台请求...");
    let mut stream = client.generate_content(request, false).await?;
    let initial_response = stream
        .next()
        .await
        .ok_or_else(|| anyhow::anyhow!("未收到初始响应"))??;

    // 从 provider_metadata 中提取 response_id
    let response_id = initial_response
        .provider_metadata
        .as_ref()
        .and_then(|m| m.get("openai"))
        .and_then(|o| o.get("response_id"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| anyhow::anyhow!("provider_metadata 中缺少 response_id"))?
        .to_string();

    let initial_status = initial_response
        .provider_metadata
        .as_ref()
        .and_then(|m| m.get("openai"))
        .and_then(|o| o.get("status"))
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");

    println!("📋 响应 ID：{response_id}");
    println!("📊 初始状态：{initial_status}");
    println!();

    // 如果响应已完成（快速模型），打印并退出
    if initial_status == "completed" {
        println!("⚡ 响应立即完成！");
        if let Some(content) = &initial_response.content {
            for part in &content.parts {
                if let Part::Text { text } = part {
                    println!("{text}");
                }
            }
        }
        println!();
        println!("✅ 示例执行成功。");
        return Ok(());
    }

    // 轮询直到终端状态
    println!("🔄 每 {poll_interval} 秒轮询一次等待完成...");
    loop {
        tokio::time::sleep(Duration::from_secs(poll_interval)).await;

        let poll_result = client.poll_response(&response_id).await?;

        let status = poll_result
            .provider_metadata
            .as_ref()
            .and_then(|m| m.get("openai"))
            .and_then(|o| o.get("status"))
            .and_then(|v| v.as_str())
            .unwrap_or("unknown");

        match status {
            "completed" => {
                println!("✅ 响应完成！");
                println!();
                if let Some(content) = &poll_result.content {
                    for part in &content.parts {
                        if let Part::Text { text } = part {
                            println!("{text}");
                        }
                    }
                }
                break;
            }
            "failed" => {
                let error_code =
                    poll_result.error_code.as_deref().unwrap_or("unknown");
                let error_message =
                    poll_result.error_message.as_deref().unwrap_or("无错误消息");
                println!("❌ 响应失败！");
                println!("   错误代码：{error_code}");
                println!("   错误消息：{error_message}");
                return Err(anyhow::anyhow!("后台响应失败：{error_message}"));
            }
            "cancelled" => {
                println!("⚠️  响应已取消。");
                return Err(anyhow::anyhow!("后台响应已被取消"));
            }
            other => {
                println!("   ⏳ 状态：{other} — 仍在处理中...");
            }
        }
    }

    println!();
    println!("✅ 示例执行成功。");
    Ok(())
}
