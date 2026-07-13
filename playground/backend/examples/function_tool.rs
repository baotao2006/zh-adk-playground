use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;
use serde_json::{Value, json};

#[derive(Deserialize, JsonSchema)]
struct SearchArgs {
    /// 搜索查询，例如 "Rust 编程语言"
    query: String,
}

/// 使用 Serper API 进行 Web 搜索。
#[tool]
async fn serper_search(args: SearchArgs) -> adk_tool::Result<serde_json::Value> {
    let api_key = match std::env::var("SERPER_API_KEY") {
        Ok(k) => k,
        Err(_) => {
            return Ok(json!({
                "status": "error",
                "message": "请设置 SERPER_API_KEY 环境变量"
            }));
        }
    };

    let client = reqwest::Client::new();
    let resp = client
        .post("https://google.serper.dev/search")
        .header("X-API-KEY", api_key)
        .header("Content-Type", "application/json")
        .json(&json!({"q": args.query}))
        .send()
        .await;

    match resp {
        Ok(response) => {
            let results: serde_json::Value = match response.json().await {
                Ok(v) => v,
                Err(e) => {
                    return Ok(json!({
                        "status": "error",
                        "message": format!("解析响应失败: {e}")
                    }));
                }
            };

            let organic = results.get("organic").and_then(|v| v.as_array());
            if organic.is_none() || organic.unwrap().is_empty() {
                return Ok(json!({
                    "status": "info",
                    "message": "在该主题上未找到相关搜索结果。"
                }));
            }

            let organic_slice: Vec<_> = organic.unwrap().iter().take(5).cloned().collect();
            let knowledge_graph = results.get("knowledgeGraph").cloned();
            let related = results.get("relatedSearches")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().take(3).cloned().collect::<Vec<_>>());
            let people_ask = results.get("peopleAlsoAsk")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().take(3).cloned().collect::<Vec<_>>());

            Ok(json!({
                "status": "success",
                "organic": organic_slice,
                "knowledgeGraph": knowledge_graph,
                "relatedSearches": related,
                "peopleAlsoAsk": people_ask,
            }))
        }
        Err(e) => Ok(json!({
            "status": "error",
            "message": format!("API 请求失败: {e}")
        })),
    }
}


#[derive(Deserialize, JsonSchema)]
struct WeatherArgs {
    /// 要查询的城市
    city: String,
}

/// 获取指定城市的当前天气。
#[tool]
async fn get_weather(args: WeatherArgs) -> adk_tool::Result<serde_json::Value> {
    Ok(serde_json::json!({
        "city": args.city,
        "temp_c": 22,
        "condition": "晴天",
        "humidity": "45%"
    }))
}

#[derive(Deserialize, JsonSchema)]
struct TimeArgs {
    /// 要查询的时区（例如 "UTC"、"JST"、"EST"）
    timezone: String,
}

/// 获取指定时区的当前时间。
#[tool]
async fn get_time(args: TimeArgs) -> adk_tool::Result<serde_json::Value> {
    Ok(serde_json::json!({
        "timezone": args.timezone,
        "time": "14:30",
        "date": "2026-03-17"
    }))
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
        LlmAgentBuilder::new("weather_time_agent")
            .instruction(
                "你帮助用户查询天气和时间。使用 get_weather 查询天气，使用 get_time 查询时间。回答要简洁。你可以使用serper_search",
            )
            .model(model)
            .tool(Arc::new(GetWeather))
            .tool(Arc::new(GetTime))
        .tool(Arc::new(SerperSearch))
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

    let message =
        Content::new("user").with_text("你查一下网络，深圳明天可以到哪里玩，南京的天气怎么样？现在美国那边几点了？");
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
