use adk_core::{Content, Part, SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

// ── Anthropic 视觉 Agent — 结合工具的图像分析 ──
// Claude 可以通过 URL 查看图像。该 Agent 分析图像并使用工具
// 记录结构化观察结果。演示 Part::FileData 图像输入与函数工具在
// Runner 驱动的 Agent 中的结合使用。

#[derive(Deserialize, JsonSchema)]
struct LogObservationArgs {
    /// 观察结果的类别（例如 "animal", "scene", "object"）
    category: String,
    /// 置信度，范围 0.0 到 1.0
    confidence: f64,
    /// 观察内容的详细描述
    description: String,
}

/// 记录关于图像的结构化观察结果。
#[tool]
async fn log_observation(args: LogObservationArgs) -> adk_tool::Result<serde_json::Value> {
    println!(
        "  📝 已记录观察: [{}] {:.0}% — {}",
        args.category,
        args.confidence * 100.0,
        args.description
    );
    Ok(serde_json::json!({
        "status": "logged",
        "category": args.category,
        "confidence": args.confidence
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key =
        std::env::var("ANTHROPIC_API_KEY").expect("请在 .env 文件中设置 ANTHROPIC_API_KEY");

    // let model = Arc::new(AnthropicClient::new(
    //     AnthropicConfig::new(&api_key, "claude-sonnet-4-20250514")
    //         .with_base_url("http://127.0.0.1:8000")
    //         .with_max_tokens(1024),
    // )?);
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("vision_analyst")
            .instruction(
                "你是一个图像分析 Agent。当给定图像时，仔细分析它，\
                 并使用 log_observation 工具记录每个不同的观察结果，\
                 包括类别和置信度分数。记录观察后，提供简短的\
                 自然语言总结。",
            )
            .model(model)
            .tool(Arc::new(LogObservation))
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

    println!("=== Anthropic 视觉 Agent — 图像分析 ===\n");

    // 发送图像 URL + 文本提示作为多部分消息
    // 去这里查看其它图片：https://commons.wikimedia.org/wiki/Commons:Picture_of_the_day
    let image_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/1200px-Cat03.jpg";
    println!("🖼️  正在分析图像: {}\n", image_url);

    let message = Content {
        role: "user".to_string(),
        parts: vec![
            Part::FileData {
                mime_type: "image/jpeg".to_string(),
                file_uri: image_url.to_string(),
            },
            Part::Text {
                text: "分析这张图像。使用工具记录每个观察结果，然后总结。".to_string(),
            },
        ],
    };

    let mut stream = runner.run(uid, sid, message).await?;
    println!("🔍 Agent 正在分析...\n");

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

    println!("\n\n=== 视觉能力 ===");
    println!("• Part::FileData 配合图像 URL → Claude 分析图像");
    println!("• 工具与视觉协同工作——从图像中结构化提取信息");
    println!("• 支持 JPEG、PNG、GIF、WebP，可通过 URL 或 base64 内联数据");
    Ok(())
}
