use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

// ── 通过 OpenAI 兼容 API 使用 Mistral Medium ──
// 展示 Mistral 的多语言能力和函数调用能力。
// 使用 `OpenAICompatibleConfig::mistral()` 预设 — 一行代码即可连接。
// Mistral 模型在欧洲语言和结构化工具使用方面表现出色。

#[derive(Deserialize, JsonSchema)]
struct TranslateArgs {
    /// 要翻译的文本
    text: String,
    /// 目标语言代码（例如 "fr"、"de"、"es"、"ja"）
    target_language: String,
}

/// 将文本翻译成目标语言。
#[tool]
async fn translate(args: TranslateArgs) -> adk_tool::Result<serde_json::Value> {
    // 模拟翻译服务
    let translated = match args.target_language.as_str() {
        "fr" => format!(
            "[FR] {}",
            args.text
                .replace("Hello", "Bonjour")
                .replace("world", "monde")
        ),
        "de" => format!(
            "[DE] {}",
            args.text.replace("Hello", "Hallo").replace("world", "Welt")
        ),
        "es" => format!(
            "[ES] {}",
            args.text.replace("Hello", "Hola").replace("world", "mundo")
        ),
        "ja" => format!(
            "[JA] {}",
            args.text
                .replace("Hello", "こんにちは")
                .replace("world", "世界")
        ),
        _ => format!("[{}] {}", args.target_language.to_uppercase(), args.text),
    };
    Ok(serde_json::json!({
        "original": args.text,
        "translated": translated,
        "target_language": args.target_language,
    }))
}

#[derive(Deserialize, JsonSchema)]
struct SentimentArgs {
    /// 要分析的文本
    text: String,
}

/// 分析文本的情感倾向。
#[tool]
async fn analyze_sentiment(args: SentimentArgs) -> adk_tool::Result<serde_json::Value> {
    let score = if args.text.contains("love")
        || args.text.contains("great")
        || args.text.contains("excellent")
    {
        0.9
    } else if args.text.contains("hate") || args.text.contains("terrible") {
        -0.8
    } else {
        0.1
    };
    Ok(serde_json::json!({
        "text": args.text,
        "sentiment": if score > 0.5 { "positive" } else if score < -0.3 { "negative" } else { "neutral" },
        "score": score,
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key = std::env::var("OPENAI_API_KEY").expect("请在 .env 文件中设置 OPENAI_API_KEY");

    // Mistral Medium：强大的多语言能力 + 工具调用
    let model = Arc::new(OpenAICompatible::new(OpenAICompatibleConfig::mistral(
        api_key,
        "mistral-medium-latest",
    ).with_base_url("http://127.0.0.1:8000/v1"))?);

    let agent = Arc::new(
        LlmAgentBuilder::new("multilingual_assistant")
            .instruction(
                "你是一个多语言助手。你可以翻译文本和分析情感。\
                 当被要求处理多种语言的文本时，使用适当的工具。\
                 始终用简短摘要回应你所做的工作。",
            )
            .model(model)
            .tool(Arc::new(Translate))
            .tool(Arc::new(AnalyzeSentiment))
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

    println!("🌍 Mistral Medium —— 多语言工具\n");

    let message = Content::new("user").with_text(
        "将 'Hello world, Rust is great!' 翻译成法语和西班牙语，\
             然后分析原文的情感倾向。",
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
