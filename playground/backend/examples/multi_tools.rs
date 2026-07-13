use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Deserialize, JsonSchema)]
struct WeatherArgs {
    /// 要查询的城市
    city: String,
}

/// 获取某个城市的当前天气。
#[tool]
async fn get_weather(args: WeatherArgs) -> adk_tool::Result<serde_json::Value> {
    Ok(serde_json::json!({ "city": args.city, "temperature": "22°C", "condition": "sunny" }))
}

#[derive(Deserialize, JsonSchema)]
struct CalcArgs {
    /// 第一个数字
    a: f64,
    /// 第二个数字
    b: f64,
    /// 运算：add（加法）, subtract（减法）, multiply（乘法）, divide（除法）
    operation: String,
}

/// 对两个数字执行算术运算。
#[tool]
async fn calculate(args: CalcArgs) -> adk_tool::Result<serde_json::Value> {
    let result = match args.operation.as_str() {
        "add" => args.a + args.b,
        "subtract" => args.a - args.b,
        "multiply" => args.a * args.b,
        "divide" if args.b != 0.0 => args.a / args.b,
        _ => 0.0,
    };
    Ok(serde_json::json!({ "result": result }))
}

#[derive(Deserialize, JsonSchema)]
struct ConvertArgs {
    /// 要转换的数值
    value: f64,
    /// 源单位（celsius, fahrenheit, km, miles, kg, lbs）
    from: String,
    /// 目标单位
    to: String,
}

/// 在单位之间进行转换（温度、距离、重量）。
#[tool]
async fn convert_units(args: ConvertArgs) -> adk_tool::Result<serde_json::Value> {
    let result = match (args.from.as_str(), args.to.as_str()) {
        ("celsius", "fahrenheit") => args.value * 9.0 / 5.0 + 32.0,
        ("fahrenheit", "celsius") => (args.value - 32.0) * 5.0 / 9.0,
        ("km", "miles") => args.value * 0.621371,
        ("miles", "km") => args.value / 0.621371,
        ("kg", "lbs") => args.value * 2.20462,
        ("lbs", "kg") => args.value / 2.20462,
        _ => args.value,
    };
    Ok(
        serde_json::json!({ "value": args.value, "from": args.from, "to": args.to, "result": result }),
    )
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("multi_tool_agent")
            .instruction(
                "你是一个拥有多种工具的助手：\n\
                 - get_weather：天气查询\n\
                 - calculate：算术运算\n\
                 - convert_units：单位转换（摄氏度/华氏度、公里/英里、千克/磅）\n\
                 对用户请求的每个部分使用适当的工具。",
            )
            .model(model)
            .tool(Arc::new(GetWeather))
            .tool(Arc::new(Calculate))
            .tool(Arc::new(ConvertUnits))
            .build()?,
    );

    let sessions = Arc::new(InMemorySessionService::new());
    sessions
        .create(CreateRequest {
            app_name: "playground".into(),
            user_id: "user".into(),
            session_id: Some("s1".into()),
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

    let message = Content::new("user").with_text(
        "东京的天气怎么样？把22°C转换为华氏度。还有，250的15%是多少？",
    );
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, message)
        .await?;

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
    println!();
    Ok(())
}
