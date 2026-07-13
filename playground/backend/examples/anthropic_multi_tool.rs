use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

// ── Anthropic 多工具 Agent — 并行工具调用 ──
// Claude 可以在单次响应中调用多个工具。该 Agent 配备了天气、计算器和单位换算工具。
// 当被问到复杂问题时，Claude 会编排多个工具调用来构建答案。

#[derive(Deserialize, JsonSchema)]
struct WeatherArgs {
    /// 要查询天气的城市名称
    city: String,
}

/// 获取指定城市的当前天气。
#[tool]
async fn get_weather(args: WeatherArgs) -> adk_tool::Result<serde_json::Value> {
    let (temp_c, condition) = match args.city.to_lowercase().as_str() {
        "tokyo" => (22, "Partly cloudy"),
        "london" => (14, "Overcast"),
        "new york" => (18, "Clear"),
        "sydney" => (26, "Sunny"),
        "paris" => (16, "Light rain"),
        "berlin" => (12, "Foggy"),
        "mumbai" => (33, "Humid"),
        _ => (20, "Fair"),
    };
    println!("  🌤️ {} 的天气: {}°C, {}", args.city, temp_c, condition);
    Ok(serde_json::json!({
        "city": args.city,
        "temperature_celsius": temp_c,
        "condition": condition,
        "humidity": "65%",
        "wind_kmh": 12
    }))
}

#[derive(Deserialize, JsonSchema)]
struct CalcArgs {
    /// 要计算的数学表达式（例如 "25 * 4"）
    expression: String,
}

/// 计算数学表达式的结果。
#[tool]
async fn calculate(args: CalcArgs) -> adk_tool::Result<serde_json::Value> {
    // 用于演示的简易表达式求值器
    let result = eval_simple(&args.expression);
    println!("  🧮 计算: {} = {}", args.expression, result);
    Ok(serde_json::json!({
        "expression": args.expression,
        "result": result
    }))
}

fn eval_simple(expr: &str) -> f64 {
    let parts: Vec<&str> = expr.split_whitespace().collect();
    if parts.len() == 3 {
        let a: f64 = parts[0].parse().unwrap_or(0.0);
        let b: f64 = parts[2].parse().unwrap_or(0.0);
        match parts[1] {
            "+" => a + b,
            "-" => a - b,
            "*" => a * b,
            "/" if b != 0.0 => a / b,
            _ => 0.0,
        }
    } else {
        expr.parse().unwrap_or(0.0)
    }
}

#[derive(Deserialize, JsonSchema)]
struct ConvertArgs {
    /// 要转换的值
    value: f64,
    /// 源单位（celsius, fahrenheit, km, miles, kg, lbs）
    from_unit: String,
    /// 目标单位
    to_unit: String,
}

/// 在单位之间进行换算。
#[tool]
async fn convert_units(args: ConvertArgs) -> adk_tool::Result<serde_json::Value> {
    let result = match (args.from_unit.as_str(), args.to_unit.as_str()) {
        ("celsius", "fahrenheit") => args.value * 9.0 / 5.0 + 32.0,
        ("fahrenheit", "celsius") => (args.value - 32.0) * 5.0 / 9.0,
        ("km", "miles") => args.value * 0.621371,
        ("miles", "km") => args.value * 1.60934,
        ("kg", "lbs") => args.value * 2.20462,
        ("lbs", "kg") => args.value * 0.453592,
        _ => args.value,
    };
    println!("  🔄 换算: {} {} → {:.1} {}", args.value, args.from_unit, result, args.to_unit);
    Ok(serde_json::json!({
        "original": args.value,
        "from": args.from_unit,
        "result": result,
        "to": args.to_unit
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key =
        std::env::var("ANTHROPIC_API_KEY").expect("请在 .env 文件中设置 ANTHROPIC_API_KEY");

    let model = Arc::new(AnthropicClient::new(
        AnthropicConfig::new(&api_key, "claude-sonnet-4-20250514")
            .with_base_url("http://127.0.0.1:8000")
            .with_max_tokens(1024),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("travel_assistant")
            .instruction(
                "你是一个旅行规划助手，拥有天气查询、计算器和单位换算工具。\
                 在比较城市时，请查询所有城市的天气并换算温度，方便用户对比。\
                 使用计算器进行任何费用估算。请全面处理——使用多个工具。",
            )
            .model(model)
            .tool(Arc::new(GetWeather))
            .tool(Arc::new(Calculate))
            .tool(Arc::new(ConvertUnits))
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

    println!("=== Anthropic 多工具 Agent — 旅行助手 ===\n");
    println!("工具: get_weather, calculate, convert_units\n");

    let message = Content::new("user").with_text(
        "我正决定下周去东京还是巴黎旅行。\
         请比较两个城市的天气，将温度换算为华氏度，\
         并计算如果东京费用为 2400 美元、巴黎费用为 1850 美元的价格差。",
    );

    println!("👤 用户: 比较东京和巴黎的旅行选择\n");
    println!("🤖 Agent 正在处理...\n");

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
    }

    println!("\n\n=== 多工具能力 ===");
    println!("• Claude 按序调用多个工具以构建全面答案");
    println!("• 工具结果反馈回对话中以进行综合汇总");
    println!("• #[tool] 宏自动从 Rust 类型生成 JSON Schema");
    Ok(())
}
