use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

// ── Agentic Web Protocol (AWP) — 智能体发现与能力 ──
// 演示 AWP v0.7 协议：
//
// AWP 使智能体能够在 Web 上发现并与其他智能体交互。
// 可以将其视为 AI 智能体的 DNS + REST —— 每个智能体发布一个清单，
// 描述其能力、信任级别和速率限制。
//
// 本示例展示了：
// 1. 构建一个暴露 AWP 兼容能力的智能体
// 2. 带有信任级别和速率限制的能力清单
// 3. 智能体间发现与调用模式
//
// 在生产环境中，AWP 智能体在 /.well-known/awp.json 提供服务以供发现。

#[derive(Deserialize, JsonSchema)]
struct TranslateArgs {
    /// 要翻译的文本
    text: String,
    /// 目标语言代码（例如："es"、"fr"、"de"、"ja"）
    target_lang: String,
}

/// 将文本翻译成目标语言。
#[tool]
async fn translate(args: TranslateArgs) -> adk_tool::Result<serde_json::Value> {
    println!("  🌐 翻译至 {}: \"{}\"", args.target_lang, args.text);
    let translated = match args.target_lang.as_str() {
        "es" => format!("[ES] {}", args.text),
        "fr" => format!("[FR] {}", args.text),
        "de" => format!("[DE] {}", args.text),
        "ja" => format!("[JA] {}", args.text),
        _ => format!("[{}] {}", args.target_lang.to_uppercase(), args.text),
    };
    Ok(serde_json::json!({
        "original": args.text,
        "translated": translated,
        "target_lang": args.target_lang,
        "confidence": 0.95
    }))
}

#[derive(Deserialize, JsonSchema)]
struct SentimentArgs {
    /// 要分析情感倾向的文本
    text: String,
}

/// 分析文本的情感倾向。
#[tool]
async fn analyze_sentiment(args: SentimentArgs) -> adk_tool::Result<serde_json::Value> {
    println!("  💭 分析情感: \"{}\"", &args.text[..args.text.floor_char_boundary(50)]);
    Ok(serde_json::json!({
        "text": args.text,
        "sentiment": "positive",
        "score": 0.87,
        "emotions": ["enthusiasm", "curiosity"]
    }))
}

#[derive(Deserialize, JsonSchema)]
struct SummarizeArgs {
    /// 要摘要的文本
    text: String,
    /// 摘要中最多包含的句子数
    max_sentences: Option<u32>,
}

/// 将文本摘要为关键要点。
#[tool]
async fn summarize_text(args: SummarizeArgs) -> adk_tool::Result<serde_json::Value> {
    let max = args.max_sentences.unwrap_or(3);
    println!("  📋 摘要（最多 {} 句）", max);
    Ok(serde_json::json!({
        "summary": format!("文本的关键要点（最多 {} 句）", max),
        "sentence_count": max.min(2),
        "compression_ratio": 0.3
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== Agentic Web Protocol (AWP) — 发现与能力 ===\n");

    // ── 第 1 部分：定义 AWP 能力清单 ──
    println!("── 第 1 部分：AWP 能力清单 ──\n");

    // 在生产环境中，这将通过 /.well-known/awp.json 提供服务
    let manifest = serde_json::json!({
        "name": "language-services",
        "version": "1.0.0",
        "description": "多语言文本处理智能体",
        "capabilities": [
            {
                "name": "translate",
                "description": "在语言之间翻译文本",
                "input_schema": {"type": "object", "properties": {"text": {"type": "string"}, "target_lang": {"type": "string"}}},
                "trust_level": "public",
                "rate_limit": {"requests_per_minute": 60}
            },
            {
                "name": "sentiment",
                "description": "分析文本情感倾向和情绪",
                "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}},
                "trust_level": "authenticated",
                "rate_limit": {"requests_per_minute": 30}
            },
            {
                "name": "summarize",
                "description": "将文本摘要为关键要点",
                "input_schema": {"type": "object", "properties": {"text": {"type": "string"}, "max_sentences": {"type": "integer"}}},
                "trust_level": "public",
                "rate_limit": {"requests_per_minute": 45}
            }
        ],
        "health_endpoint": "/health",
        "events_endpoint": "/events",
        "consent_required": false
    });

    println!("  📄 AWP 清单: language-services v1.0.0");
    println!("     能力:");
    if let Some(caps) = manifest["capabilities"].as_array() {
        for cap in caps {
            println!("       • {} — 信任级别={}, 速率={}rpm",
                cap["name"].as_str().unwrap_or("?"),
                cap["trust_level"].as_str().unwrap_or("?"),
                cap["rate_limit"]["requests_per_minute"]);
        }
    }
    println!("\n     发现:   GET /.well-known/awp.json");
    println!("     健康:   GET /health");
    println!("     事件:   SSE /events");

    // ── 第 2 部分：构建支持 AWP 的智能体 ──
    println!("\n── 第 2 部分：带工具的 AWP 智能体 ──\n");

    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("language_services")
            .instruction(
                "你是一个语言服务智能体，提供翻译、情感分析和摘要功能。\
                 当用户请求语言处理时，请使用相应的工具。你可以链式调用\
                 工具 —— 例如，先翻译再分析翻译结果的情感倾向。",
            )
            .model(model)
            .tool(Arc::new(Translate))
            .tool(Arc::new(AnalyzeSentiment))
            .tool(Arc::new(SummarizeText))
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

    // ── 第 3 部分：调用智能体 ──
    println!("  🤖 智能体: language_services");
    println!("     工具: translate, analyze_sentiment, summarize_text\n");

    let message = Content::new("user").with_text(
        "将 'Rust makes systems programming accessible and safe' 翻译成西班牙语，\
         然后分析原文的情感倾向。",
    );

    print!("🤖 ");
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

    println!("\n\n=== 关键特性 ===");
    println!("• AWP 清单 — 机器可读的能力声明");
    println!("• 信任级别 — public（公开）、authenticated（已认证）、verified（已验证）（按能力设置）");
    println!("• 速率限制 — 按能力的请求配额");
    println!("• 健康监控 — /health 端点用于在线检查");
    println!("• 事件流 — SSE /events 用于实时智能体活动");
    println!("• 发现 — /.well-known/awp.json 用于智能体间查找");
    println!("• 同意 — 调用能力前的可选同意流程");
    Ok(())
}
