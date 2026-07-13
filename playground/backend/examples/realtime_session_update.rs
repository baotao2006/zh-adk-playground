// 实时会话更新 — 会话中切换人格
//
// 演示 OpenAI Realtime API 的动态会话更新：
// 阶段 1：通用助手回答问题
// 阶段 2：在会话中切换到旅行助手人格并带新工具
// WebSocket 保持打开 — 无需重新连接。
//
// 需要：OPENAI_API_KEY

use adk_realtime::config::{RealtimeConfig, SessionUpdateConfig, ToolDefinition};
use adk_realtime::events::ServerEvent;
use adk_realtime::runner::{FnToolHandler, RealtimeRunner};
use serde_json::json;
use std::sync::Arc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    rustls::crypto::ring::default_provider()
        .install_default()
        .expect("无法安装 rustls 加密提供者");
    let api_key = std::env::var("OPENAI_API_KEY")?;
    let model_id = "gpt-4o-mini-realtime-preview-2024-12-17";

    println!("=== 实时会话更新 — 会话中切换人格 ===\n");

    // ── 阶段 1：带天气工具的通用助手 ──
    let model = adk_realtime::openai::OpenAIRealtimeModel::new(&api_key, model_id);

    let weather_tool = ToolDefinition {
        name: "get_weather".into(),
        description: Some("获取某个城市的当前天气".into()),
        parameters: Some(json!({
            "type": "object",
            "properties": {
                "city": { "type": "string", "description": "城市名称" }
            },
            "required": ["city"]
        })),
    };

    let runner = RealtimeRunner::builder()
        .model(Arc::new(model))
        .config(
            RealtimeConfig::default()
                .with_instruction("你是一个乐于助人的通用助手。简洁回答 — 1-2 句话。")
                .with_voice("alloy")
                .with_modalities(vec!["text".to_string()]),
        )
        .tool(
            weather_tool,
            FnToolHandler::new(|call| {
                let city = call.arguments["city"].as_str().unwrap_or("unknown");
                println!("  🌤️ 已调用天气工具，城市：{}", city);
                Ok(json!({"city": city, "temp_f": 72, "condition": "sunny", "humidity": "45%"}))
            }),
        )
        .build()?;

    println!("📡 正在连接到 OpenAI Realtime API...");
    runner.connect().await?;
    println!("✅ 已连接 — 阶段 1：通用助手\n");

    // 询问天气
    let q1 = "西雅图的天气怎么样？";
    println!("👤 用户：{}\n", q1);
    runner.send_text(q1).await?;
    runner.create_response().await?;

    let response1 = collect_text_response(&runner).await;
    println!("🤖 助手：{}\n", response1);

    // ── 阶段 2：在会话中切换到旅行助手 ──
    println!("── 在会话中切换人格... ──\n");

    let flight_tool = ToolDefinition {
        name: "search_flights".into(),
        description: Some("搜索城市之间的航班".into()),
        parameters: Some(json!({
            "type": "object",
            "properties": {
                "from": { "type": "string" },
                "to": { "type": "string" }
            },
            "required": ["from", "to"]
        })),
    };

    let update = SessionUpdateConfig(
        RealtimeConfig::default()
            .with_instruction(
                "你现在是一名旅行助手。帮助用户查找航班和规划行程。\
                 热情且乐于助人。1-2 句话。",
            )
            .with_tools(vec![flight_tool]),
    );

    runner.update_session(update).await?;
    println!("✅ 会话已更新 — 阶段 2：旅行助手\n");

    // 询问航班（新人格 + 新工具）
    let q2 = "我需要一张从西雅图到东京的机票";
    println!("👤 用户：{}\n", q2);
    runner.send_text(q2).await?;
    runner.create_response().await?;

    let response2 = collect_text_response(&runner).await;
    println!("🤖 旅行助手：{}\n", response2);

    runner.close().await?;

    println!("=== 会话更新特性 ===");
    println!("• session.update 切换人格和工具，无需重新连接");
    println!("• WebSocket 保持打开 — 无延迟损耗");
    println!("• 工具原子性地替换（天气 → 航班）");
    println!("• 适用于 OpenAI Realtime；Gemini 使用会话恢复");
    Ok(())
}

async fn collect_text_response(runner: &RealtimeRunner) -> String {
    let mut text = String::new();
    let mut count = 0;
    while let Some(event) = runner.next_event().await {
        count += 1;
        match event {
            Ok(ServerEvent::TextDelta { delta, .. }) => text.push_str(&delta),
            Ok(ServerEvent::TranscriptDelta { delta, .. }) => text.push_str(&delta),
            Ok(ServerEvent::ResponseDone { .. }) => break,
            Ok(ServerEvent::FunctionCallDone { .. }) => {} // 由 runner 处理
            Ok(ServerEvent::Error { error, .. }) => {
                text = format!("错误：{}", error.message);
                break;
            }
            Err(e) => {
                text = format!("流错误：{}", e);
                break;
            }
            _ => {}
        }
        if count > 200 { break; }
    }
    text
}
