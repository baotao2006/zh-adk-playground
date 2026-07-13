// 实时工具 — 语音对话中的函数调用
//
// 演示使用 OpenAI Realtime API 的工具调用：
// Agent 拥有天气和计算器工具。当被问到需要工具的问题时，
// 它在对话中调用工具并将结果整合到回复中 — 全部通过单个 WebSocket。
//
// 需要：OPENAI_API_KEY

use adk_realtime::config::{RealtimeConfig, ToolDefinition};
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

    println!("=== 实时工具 — 语音中的函数调用 ===\n");

    // ── 定义工具 ──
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

    let calc_tool = ToolDefinition {
        name: "calculate".into(),
        description: Some("计算一个数学表达式".into()),
        parameters: Some(json!({
            "type": "object",
            "properties": {
                "expression": { "type": "string", "description": "数学表达式，如 '15 + 25'" }
            },
            "required": ["expression"]
        })),
    };

    let time_tool = ToolDefinition {
        name: "get_time".into(),
        description: Some("获取某个时区的当前时间".into()),
        parameters: Some(json!({
            "type": "object",
            "properties": {
                "timezone": { "type": "string", "description": "时区，如 'PST'、'JST'、'UTC'" }
            },
            "required": ["timezone"]
        })),
    };

    // ── 构建带工具的 runner ──
    let model = adk_realtime::openai::OpenAIRealtimeModel::new(&api_key, model_id);

    let runner = RealtimeRunner::builder()
        .model(Arc::new(model))
        .config(
            RealtimeConfig::default()
                .with_instruction(
                    "你是一个乐于助人的助手，拥有天气、计算器和时间工具。\
                     需要时使用它们。简洁回答 — 最多 2-3 句话。",
                )
                .with_voice("shimmer")
                .with_modalities(vec!["text".to_string()]),
        )
        .tool(
            weather_tool,
            FnToolHandler::new(|call| {
                let city = call.arguments["city"].as_str().unwrap_or("unknown");
                println!("  🌤️ get_weather(\"{}\")", city);
                let (temp, cond) = match city.to_lowercase().as_str() {
                    "tokyo" => (75, "Partly cloudy"),
                    "london" => (58, "Overcast"),
                    "paris" => (63, "Light rain"),
                    "new york" => (68, "Clear"),
                    _ => (70, "Fair"),
                };
                Ok(json!({"city": city, "temp_f": temp, "condition": cond}))
            }),
        )
        .tool(
            calc_tool,
            FnToolHandler::new(|call| {
                let expr = call.arguments["expression"].as_str().unwrap_or("0");
                println!("  🧮 calculate(\"{}\")", expr);
                // 简单演示计算
                let result = match expr {
                    "75 - 58" => "17",
                    "75 - 63" => "12",
                    _ => "42",
                };
                Ok(json!({"expression": expr, "result": result}))
            }),
        )
        .tool(
            time_tool,
            FnToolHandler::new(|call| {
                let tz = call.arguments["timezone"].as_str().unwrap_or("UTC");
                println!("  🕐 get_time(\"{}\")", tz);
                let time = match tz.to_uppercase().as_str() {
                    "PST" => "4:30 PM",
                    "JST" => "8:30 AM (+1)",
                    "GMT" | "UTC" => "12:30 AM",
                    "CET" => "1:30 AM",
                    _ => "12:00 PM",
                };
                Ok(json!({"timezone": tz, "current_time": time}))
            }),
        )
        .build()?;

    println!("📡 正在连接到 OpenAI Realtime API...");
    runner.connect().await?;
    println!("✅ 已连接\n");
    println!("工具：get_weather, calculate, get_time\n");

    // ── 第 1 轮：单个工具调用 ──
    let q1 = "东京现在天气怎么样？";
    println!("── 第 1 轮：单个工具 ──\n");
    println!("👤 {}\n", q1);
    runner.send_text(q1).await?;
    runner.create_response().await?;
    let r1 = collect_response(&runner).await;
    println!("🤖 {}\n", r1);

    // ── 第 2 轮：多工具（天气 + 时间） ──
    let q2 = "伦敦天气怎么样，那边现在几点了？";
    println!("── 第 2 轮：多工具 ──\n");
    println!("👤 {}\n", q2);
    runner.send_text(q2).await?;
    runner.create_response().await?;
    let r2 = collect_response(&runner).await;
    println!("🤖 {}\n", r2);

    runner.close().await?;

    println!("=== 实时工具特性 ===");
    println!("• ToolDefinition 带 JSON Schema 参数");
    println!("• FnToolHandler — 基于闭包的工具执行");
    println!("• RealtimeRunner 自动分发工具调用并发送结果回来");
    println!("• 单轮对话中可调用多个工具");
    println!("• 通过 WebSocket 工作 — 无需工具调用的 HTTP 往返");
    Ok(())
}

async fn collect_response(runner: &RealtimeRunner) -> String {
    let mut text = String::new();
    let mut count = 0;
    while let Some(event) = runner.next_event().await {
        count += 1;
        match event {
            Ok(ServerEvent::TextDelta { delta, .. }) => text.push_str(&delta),
            Ok(ServerEvent::TranscriptDelta { delta, .. }) => text.push_str(&delta),
            Ok(ServerEvent::ResponseDone { .. }) => break,
            Ok(ServerEvent::FunctionCallDone { .. }) => {}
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
        if count > 300 { break; }
    }
    text
}
