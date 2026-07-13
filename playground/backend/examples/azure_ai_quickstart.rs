use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

// ── Azure AI 推理 ──
// 通过 Azure AI REST API 访问部署在 Azure AI 端点上的模型（Llama、Mistral、Cohere 等）。
// 每个端点托管一个特定的模型部署。
// 需要环境变量：AZURE_AI_ENDPOINT 和 AZURE_AI_API_KEY。

#[derive(Deserialize, JsonSchema)]
struct ClassifyArgs {
    /// 要分类的文本
    text: String,
}

/// 将文本分类为不同类别，并给出置信度分数。
#[tool]
async fn classify_text(args: ClassifyArgs) -> adk_tool::Result<serde_json::Value> {
    let word_count = args.text.split_whitespace().count();
    let has_question = args.text.contains('?');
    let has_code =
        args.text.contains("fn ") || args.text.contains("def ") || args.text.contains("class ");

    let category = if has_code {
        "code"
    } else if has_question {
        "question"
    } else if word_count > 50 {
        "article"
    } else {
        "statement"
    };

    Ok(serde_json::json!({
        "text_preview": if args.text.len() > 80 { format!("{}...", &args.text[..args.text.floor_char_boundary(80)]) } else { args.text.clone() },
        "category": category,
        "word_count": word_count,
        "confidence": 0.87,
        "tags": match category {
            "code" => vec!["technical", "programming"],
            "question" => vec!["inquiry", "interactive"],
            "article" => vec!["long-form", "informational"],
            _ => vec!["general"],
        }
    }))
}

#[derive(Deserialize, JsonSchema)]
struct SummarizeArgs {
    /// 要摘要的文本
    text: String,
    /// 摘要中最多包含的句子数量
    max_sentences: Option<u32>,
}

/// 将文本摘要为关键要点。
#[tool]
async fn summarize_text(args: SummarizeArgs) -> adk_tool::Result<serde_json::Value> {
    let sentences: Vec<&str> = args.text.split(". ").filter(|s| !s.is_empty()).collect();
    let limit = args.max_sentences.unwrap_or(3) as usize;

    Ok(serde_json::json!({
        "original_sentences": sentences.len(),
        "summary_sentences": limit.min(sentences.len()),
        "key_points": sentences.iter().take(limit).collect::<Vec<_>>(),
        "compression_ratio": format!("{:.0}%", (1.0 - limit.min(sentences.len()) as f64 / sentences.len().max(1) as f64) * 100.0)
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    let endpoint = std::env::var("AZURE_AI_ENDPOINT")
        .expect("请设置 AZURE_AI_ENDPOINT（例如 https://my-endpoint.eastus.inference.ai.azure.com）");
    let api_key =
        std::env::var("AZURE_AI_API_KEY").expect("请在 .env 文件中设置 AZURE_AI_API_KEY");
    let model_name =
        std::env::var("AZURE_AI_MODEL").unwrap_or_else(|_| "meta-llama-3.1-8b-instruct".into());

    let model = Arc::new(AzureAIClient::new(AzureAIConfig::new(
        &endpoint,
        &api_key,
        &model_name,
    ))?);

    let agent = Arc::new(
        LlmAgentBuilder::new("azure_text_analyst")
            .instruction(
                "你是部署在 Azure AI 上的文本分析助手。\n\
                 使用 classify_text 对输入进行分类，使用 summarize_text 进行摘要。\n\
                 始终先分类，如果文本足够长再进行摘要。\n\
                 清晰地呈现结果，包含类别、标签和关键要点。",
            )
            .model(model)
            .tool(Arc::new(ClassifyText))
            .tool(Arc::new(SummarizeText))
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

    println!("☁️  Azure AI 推理 — {} 运行于 Azure\n", model_name);

    let message = Content::new("user")
        .with_text(
            "分类并摘要以下内容：Rust 是一种专注于安全性、速度和并发的系统编程语言。\
             它通过所有权系统实现内存安全，无需垃圾回收。借用检查器在编译时强制执行严格规则。\
             Rust 被用于网页浏览器、操作系统、游戏引擎和嵌入式设备。\
             Mozilla、Microsoft、Google 和 Amazon 等公司在生产环境中使用 Rust。"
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
