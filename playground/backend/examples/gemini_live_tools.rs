// Gemini Live — 支持工具调用的语音 Agent
//
// 演示 Gemini Live API 的函数调用功能：
// Agent 配备天气和时间工具。当用户提问时，
// Gemini 会在对话中途调用这些工具，并将结果
// 融入语音回复中——所有操作都在单个 WebSocket 上完成。
//
// 与 OpenAI 的关键区别：Gemini Live 使用 Google AI Studio
// 后端（GOOGLE_API_KEY）并支持原生音频输出。
//
// 需要：GOOGLE_API_KEY

use adk_realtime::config::{RealtimeConfig, ToolDefinition};
use adk_realtime::events::{ServerEvent, ToolResponse};
use adk_realtime::gemini::{GeminiLiveBackend, GeminiRealtimeModel};
use adk_realtime::{RealtimeModel, RealtimeSessionExt};
use serde_json::json;

fn get_weather(city: &str) -> String {
    let (temp, cond, humidity) = match city.to_lowercase().as_str() {
        "nairobi" => (22, "Partly cloudy", 65),
        "san francisco" => (15, "Foggy", 80),
        "tokyo" => (28, "Sunny", 55),
        "london" => (12, "Overcast", 75),
        "paris" => (17, "Light rain", 70),
        _ => (20, "Clear", 50),
    };
    json!({"city": city, "temperature_c": temp, "condition": cond, "humidity_pct": humidity}).to_string()
}

fn get_time(timezone: &str) -> String {
    let (offset, label) = match timezone.to_lowercase().as_str() {
        "eat" | "africa/nairobi" => ("+03:00", "East Africa Time"),
        "pst" | "america/los_angeles" => ("-08:00", "Pacific Standard Time"),
        "jst" | "asia/tokyo" => ("+09:00", "Japan Standard Time"),
        "gmt" | "europe/london" => ("+00:00", "Greenwich Mean Time"),
        "cet" | "europe/paris" => ("+01:00", "Central European Time"),
        _ => ("+00:00", "UTC"),
    };
    json!({"timezone": label, "utc_offset": offset, "current_time": "2026-03-29T14:30:00"}).to_string()
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key = std::env::var("GOOGLE_API_KEY")?;

    println!("=== Gemini Live — 带工具的语音 Agent ===\n");

    let backend = GeminiLiveBackend::studio(&api_key);
    let model = GeminiRealtimeModel::new(backend, "gemini-2.0-flash-live-001");

    let weather_tool = ToolDefinition::new("get_weather")
        .with_description("获取某个城市的当前天气")
        .with_parameters(json!({
            "type": "object",
            "properties": {
                "city": { "type": "string", "description": "城市名称" }
            },
            "required": ["city"]
        }));

    let time_tool = ToolDefinition::new("get_current_time")
        .with_description("获取某个时区的当前时间")
        .with_parameters(json!({
            "type": "object",
            "properties": {
                "timezone": { "type": "string", "description": "IANA 时区或缩写（EAT、PST、JST）" }
            },
            "required": ["timezone"]
        }));

    let config = RealtimeConfig::default()
        .with_instruction(
            "你是一个有用的语音助手，配备了天气和时间工具。\
             当被问及天气或时间时，使用相应的工具。\
             回答保持简洁口语化——2-3 句话。",
        )
        .with_tool(weather_tool)
        .with_tool(time_tool);

    println!("📡 正在连接 Gemini Live API...");
    let session = model.connect(config).await?;
    println!("✅ 已连接 — 会话: {}\n", session.session_id());
    println!("工具: get_weather, get_current_time\n");

    // ── 第 1 轮：询问天气和时间（应触发两个工具）──
    let prompt = "内罗毕现在的天气怎么样，当地是什么时间？";
    println!("👤 用户: {}\n", prompt);
    session.send_text(prompt).await?;

    let mut full_text = String::new();
    let mut event_count = 0;

    loop {
        let event = match session.next_event().await {
            Some(Ok(ev)) => ev,
            Some(Err(e)) => { println!("❌ 错误: {}", e); break; }
            None => break,
        };
        event_count += 1;

        match event {
            ServerEvent::FunctionCallDone { name, arguments, call_id, .. } => {
                println!("🔧 工具: {}({})", name, &arguments[..arguments.floor_char_boundary(60)]);
                let result = match name.as_str() {
                    "get_weather" => {
                        let args: serde_json::Value = serde_json::from_str(&arguments).unwrap_or(json!({}));
                        get_weather(args["city"].as_str().unwrap_or("unknown"))
                    }
                    "get_current_time" => {
                        let args: serde_json::Value = serde_json::from_str(&arguments).unwrap_or(json!({}));
                        get_time(args["timezone"].as_str().unwrap_or("UTC"))
                    }
                    _ => json!({"error": "unknown tool"}).to_string(),
                };
                println!("   → {}", &result[..result.floor_char_boundary(80)]);
                session.send_tool_response(ToolResponse::from_string(call_id, result)).await?;
            }
            ServerEvent::TextDelta { delta, .. } => {
                print!("{}", delta);
                full_text.push_str(&delta);
            }
            ServerEvent::TranscriptDelta { delta, .. } => {
                print!("{}", delta);
                full_text.push_str(&delta);
            }
            ServerEvent::AudioDelta { delta, .. } => {
                // 在实际应用中，你会播放这段音频
                let _ = delta.len();
            }
            ServerEvent::ResponseDone { .. } => {
                println!();
                break;
            }
            ServerEvent::Error { error, .. } => {
                println!("\n❌ {}: {}", error.error_type, error.message);
                break;
            }
            _ => {}
        }
        if event_count > 300 { break; }
    }

    println!("\n🤖 回复: {}", &full_text[..full_text.floor_char_boundary(200)]);

    session.close().await?;

    println!("\n=== Gemini Live 特性 ===");
    println!("• GeminiLiveBackend::studio() — 使用 API 密钥的 Google AI Studio");
    println!("• ToolDefinition::new() — 声明式工具架构");
    println!("• FunctionCallDone → 执行 → send_tool_response 循环");
    println!("• 原生音频输出（AudioDelta 事件）");
    println!("• 基于 WebSocket — 低延迟双向流式传输");
    Ok(())
}
