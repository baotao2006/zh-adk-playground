use adk_core::{GenerateContentConfig, SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::model::openrouter::{
    OpenRouterApiMode, OpenRouterClient, OpenRouterConfig, OpenRouterProviderPreferences,
    OpenRouterRequestOptions,
};
use adk_model::openai::{OpenAIResponsesClient, OpenAIResponsesConfig};
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

// ── OpenRouter — 多提供者 AI 网关 ──
// OpenRouter 将请求路由到 200+ 个模型，来自 OpenAI、Anthropic、
// Google、Meta、Mistral 等——全部通过一个 API 密钥实现。
//
// 关键概念：
//   - `OpenRouterConfig::new(key, model)` — 使用任何模型 ID 进行配置
//   - `OpenRouterApiMode::ChatCompletions` — 标准对话模式
//   - `OpenRouterRequestOptions` — 提供者路由、回退、偏好设置
//   - 模型 ID 使用 `provider/model` 格式（例如 "openai/gpt-4.1-mini"）
//
// 此示例演示：
//   1. 使用函数工具的基础对话
//   2. 带自动回退的提供者路由

#[derive(Deserialize, JsonSchema)]
struct LookupArgs {
    /// 要查询的技术或概念
    topic: String,
}

/// 查询一项技术的关键事实。
#[tool]
async fn tech_lookup(args: LookupArgs) -> adk_tool::Result<serde_json::Value> {
    let info = match args.topic.to_lowercase() {
        t if t.contains("rust") => serde_json::json!({
            "topic": "Rust",
            "category": "Systems Programming Language",
            "created_by": "Graydon Hoare / Mozilla Research",
            "first_stable": "2015",
            "key_features": ["Memory safety without GC", "Zero-cost abstractions", "Fearless concurrency"],
            "use_cases": ["Systems programming", "WebAssembly", "CLI tools", "Embedded systems"]
        }),
        t if t.contains("openrouter") => serde_json::json!({
            "topic": "OpenRouter",
            "category": "AI Gateway / Model Router",
            "key_features": ["200+ models", "Automatic fallback", "Provider routing", "Usage-based pricing"],
            "supported_providers": ["OpenAI", "Anthropic", "Google", "Meta", "Mistral", "xAI"]
        }),
        _ => serde_json::json!({
            "topic": args.topic,
            "category": "Unknown",
            "note": "No detailed info available for this topic"
        }),
    };
    Ok(info)
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key =
        std::env::var("DEEPSEEK_API_KEY").expect("请在 .env 文件中设置 DEEPSEEK_API_KEY");

    let model_name = std::env::var("OPENROUTER_MODEL")
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "nvidia/nemotron-3-super-120b-a12b:free".into());

    // ── 第 1 部分：带工具使用的基础对话 ──
    println!("## 🌐 OpenRouter — 多提供者 AI 网关\n");
    println!("模型：{model_name}\n");

    // let config = OpenRouterConfig::new(&api_key, &model_name)
    //     .with_http_referer("https://github.com/zavora-ai/adk-rust")
    //     .with_title("ADK-Rust Playground");
    // let model = Arc::new(OpenRouterClient::new(config)?);
    let model = Arc::new(OpenAIResponsesClient::new(OpenAIResponsesConfig::new(
        &api_key,
        &model_name,
    ).with_base_url("http://127.0.0.1:8000/v1"))?);


    let agent = Arc::new(
        LlmAgentBuilder::new("tech_researcher")
            .instruction(
                "你是一名简洁的技术研究员。使用 tech_lookup 工具查找信息，\
                 然后清晰地总结关键要点。回复保持简短。",
            )
            .model(model)
            .tool(Arc::new(TechLookup))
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
        agent: agent.clone(),
        session_service: sessions.clone(),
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

    let message = Content::new("user")
        .with_text("查询 Rust 和 OpenRouter，然后在简要总结中比较它们。");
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
    println!("\n");

    // ── 第 2 部分：带回退的提供者路由 ──
    println!("---\n## 🔀 带回退的提供者路由\n");

    // let options = OpenRouterRequestOptions::default()
    //     .with_models(vec![model_name.clone(), "google/gemma-3-4b-it:free".into()])
    //     .with_route("fallback")
    //     .with_provider_preferences(OpenRouterProviderPreferences {
    //         allow_fallbacks: Some(true),
    //         ..Default::default()
    //     });

    // let mut gen_config = GenerateContentConfig {
    //     max_output_tokens: Some(256),
    //     ..Default::default()
    // };
    // options.insert_into_config(&mut gen_config)?;

    // let routing_config = OpenRouterConfig::new(&api_key, &model_name)
    //     .with_http_referer("https://github.com/zavora-ai/adk-rust")
    //     .with_title("ADK-Rust Playground")
    //     .with_default_api_mode(OpenRouterApiMode::ChatCompletions);
    // let routing_model = Arc::new(OpenRouterClient::new(routing_config)?);
    let routing_model = Arc::new(OpenAIResponsesClient::new(OpenAIResponsesConfig::new(
        &api_key,
        &model_name,
    ).with_base_url("http://127.0.0.1:8000/v1"))?);

    let routing_agent = Arc::new(
        LlmAgentBuilder::new("routing_demo")
            .instruction("用一句简洁的话回答。")
            .model(routing_model)
            // .generate_content_config(gen_config)
            .build()?,
    );

    sessions
        .create(CreateRequest {
            app_name: "playground".into(),
            user_id: "user".into(),
            session_id: Some("s2".into()),
            state: HashMap::new(),
        })
        .await?;

    let routing_runner = Runner::new(RunnerConfig {
        app_name: "playground".into(),
        agent: routing_agent,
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

    println!("回退链：[{model_name}, google/gemma-3-4b-it:free]");
    println!("如果主模型不可用，OpenRouter 会自动回退。\n");

    let message = Content::new("user")
        .with_text("为什么自动模型回退对生产环境 AI 系统很重要？");
    let mut stream = routing_runner
        .run(UserId::new("user")?, SessionId::new("s2")?, message)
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
