//! OpenAI Responses API — 深度研究示例。
//!
//! 演示使用深度研究模型（`o3-deep-research`、`o4-mini-deep-research`），
//! 这些模型会自动启用后台模式，无需显式设置 `background: true`。
//! 本示例提交一个研究查询，轮询进度，并在完成时打印带有引文的结构化
//! 研究成果。
//!
//! # 运行
//!
//! ```bash
//! export OPENAI_API_KEY=sk-...
//! cargo run --manifest-path examples/openai_deep_research/Cargo.toml
//! ```

use adk_model::openai::{OpenAIResponsesClient, OpenAIResponsesConfig};
use adk_rust::prelude::*;
use futures::StreamExt;
use std::time::Duration;

const DEFAULT_POLL_INTERVAL_SECS: u64 = 10;
const DEFAULT_MODEL: &str = "o3-deep-research";

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("═══════════════════════════════════════════════════");
    println!("  OpenAI 深度研究 — 自动后台模式");
    println!("═══════════════════════════════════════════════════");
    println!();

    let api_key = std::env::var("OPENAI_API_KEY")
        .expect("OPENAI_API_KEY 必须设置 — 参见 .env.example");

    let poll_interval = std::env::var("POLL_INTERVAL_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_POLL_INTERVAL_SECS);

    let model = std::env::var("DEEP_RESEARCH_MODEL")
        .unwrap_or_else(|_| DEFAULT_MODEL.to_string());

    // 深度研究模型会自动启用后台模式 —
    // 无需在扩展中显式设置 `background: true`。
    println!("🔬 模型：{model}");
    println!("⏱️  轮询间隔：{poll_interval} 秒");
    println!();

    // 使用深度研究模型创建 Responses API 客户端
    let config = OpenAIResponsesConfig::new(&api_key, &model)
        .with_base_url("http://127.0.0.1:8000/v1");
    let client = OpenAIResponsesClient::new(config)?;

    // 构建研究查询 — 深度研究需要 web_search_preview 工具
    let mut gen_config = adk_rust::GenerateContentConfig::default();
    gen_config.extensions.insert(
        "openai".to_string(),
        serde_json::json!({
            "built_in_tools": [
                { "type": "web_search_preview" }
            ]
        }),
    );

    let request = LlmRequest {
        model: model.clone(),
        contents: vec![Content::new("user").with_text(
            "截至 2024 年，量子纠错领域的最新进展是什么？\
             请包含关键论文、研究团队以及构建容错量子计算机的实际影响。",
        )],
        config: Some(gen_config),
        tools: Default::default(),
        previous_response_id: None,
    };

    // 提交研究查询（自动在后台运行）
    println!("📤 正在提交深度研究查询...");
    println!("   （深度研究模型会自动启用后台模式）");
    println!();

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

    // 如果响应已完成（深度研究不太可能立即完成），打印并退出
    if initial_status == "completed" {
        println!("⚡ 研究立即完成！");
        print_research_output(&initial_response);
        println!();
        println!("✅ 示例执行成功。");
        return Ok(());
    }

    // 轮询直到终端状态 — 深度研究可能需要数分钟
    println!("🔄 每 {poll_interval} 秒轮询一次等待完成...");
    println!("   （深度研究通常需要 1-5 分钟）");
    println!();

    let mut poll_count = 0u32;
    loop {
        tokio::time::sleep(Duration::from_secs(poll_interval)).await;
        poll_count += 1;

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
                println!("✅ 深度研究完成！（经过 {poll_count} 次轮询）");
                println!();
                print_research_output(&poll_result);
                break;
            }
            "failed" => {
                let error_code =
                    poll_result.error_code.as_deref().unwrap_or("unknown");
                let error_message =
                    poll_result.error_message.as_deref().unwrap_or("无错误消息");
                println!("❌ 研究失败！");
                println!("   错误代码：{error_code}");
                println!("   错误消息：{error_message}");
                return Err(anyhow::anyhow!("深度研究失败：{error_message}"));
            }
            "cancelled" => {
                println!("⚠️  研究已取消。");
                return Err(anyhow::anyhow!("深度研究已被取消"));
            }
            other => {
                let elapsed = poll_count as u64 * poll_interval;
                println!("   ⏳ [{elapsed} 秒] 状态：{other} — 正在研究...");
            }
        }
    }

    println!();
    println!("✅ 示例执行成功。");
    Ok(())
}

/// 打印包含引文的结构化研究成果。
fn print_research_output(response: &LlmResponse) {
    println!("═══════════════════════════════════════════════════");
    println!("  研究成果");
    println!("═══════════════════════════════════════════════════");
    println!();

    // 打印主要研究内容
    if let Some(content) = &response.content {
        for part in &content.parts {
            if let Part::Text { text } = part {
                println!("{text}");
            }
        }
    } else {
        println!("（响应中无内容）");
    }

    // 如果可用，从 provider_metadata 中打印引文
    if let Some(metadata) = &response.provider_metadata {
        if let Some(openai) = metadata.get("openai") {
            if let Some(citations) = openai.get("citations") {
                if let Some(arr) = citations.as_array() {
                    if !arr.is_empty() {
                        println!();
                        println!("───────────────────────────────────────────────────");
                        println!("  引文（共 {} 个来源）", arr.len());
                        println!("───────────────────────────────────────────────────");
                        for (i, citation) in arr.iter().enumerate() {
                            let title = citation
                                .get("title")
                                .and_then(|v| v.as_str())
                                .unwrap_or("无标题");
                            let url = citation
                                .get("url")
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            println!("  [{}] {title}", i + 1);
                            if !url.is_empty() {
                                println!("      {url}");
                            }
                        }
                    }
                }
            }
        }
    }
}
