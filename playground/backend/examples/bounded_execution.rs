use adk_core::{Content, RunConfig, SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

// ── 有界执行 — RunConfig 控制 ──
// 演示 v0.8 RunConfig 扩展用于生产环境安全：
//
// 1. `history_max_events` — 限制加载到上下文中的历史事件数量
// 2. `max_tool_concurrency` — 限制并行工具执行以防止过载
//
// 这些控制措施防止失控智能体消耗无限制的资源。
// 对于具有成本和延迟约束的生产部署至关重要。

#[derive(Deserialize, JsonSchema)]
struct ResearchArgs {
    /// 要研究的主题
    topic: String,
}

/// 研究一个主题并返回发现结果。
#[tool]
async fn research_topic(args: ResearchArgs) -> adk_tool::Result<serde_json::Value> {
    tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;
    println!("  📚 研究中: {}", args.topic);
    Ok(serde_json::json!({
        "topic": args.topic,
        "findings": format!("关于 {} 的关键见解：广泛采用，不断增长的生态系统", args.topic),
        "sources": 3
    }))
}

#[derive(Deserialize, JsonSchema)]
struct AnalyzeArgs {
    /// 要分析的数据
    data: String,
}

/// 分析数据并返回结构化洞察。
#[tool]
async fn analyze_data(args: AnalyzeArgs) -> adk_tool::Result<serde_json::Value> {
    tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;
    println!("  🔬 分析中: {}...", &args.data[..args.data.floor_char_boundary(40)]);
    Ok(serde_json::json!({
        "sentiment": "positive",
        "confidence": 0.92,
        "key_themes": ["performance", "safety", "ergonomics"]
    }))
}

#[derive(Deserialize, JsonSchema)]
struct SummarizeArgs {
    /// 要摘要的内容
    content: String,
}

/// 简洁地摘要内容。
#[tool]
async fn summarize(args: SummarizeArgs) -> adk_tool::Result<serde_json::Value> {
    tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;
    println!("  📝 摘要中...");
    Ok(serde_json::json!({
        "summary": format!("摘要：{}", &args.content[..args.content.floor_char_boundary(60)]),
        "word_count": 25
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 有界执行 — RunConfig 生产控制 ===\n");

    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    // ── 第 1 部分：配置有界执行 ──
    println!("── 第 1 部分：带边界的 RunConfig ──\n");

    let run_config = RunConfig {
        // 仅加载最近 20 个事件到上下文中（防止无限制增长）
        history_max_events: Some(20),
        ..Default::default()
    };

    println!("  ⚙️  RunConfig:");
    println!("     history_max_events: 20（较旧的事件从上下文中裁剪）");
    println!("     tool_concurrency: default（使用 ToolConcurrencyConfig 设置限制）");
    println!();
    println!("  为何这很重要：");
    println!("     • 长时间的对话会累积数千个事件");
    println!("     • 没有边界，上下文会不断增长直至达到令牌限制");
    println!("     • 并行工具调用可能压垮下游 API");
    println!("     • 这些边界提供了可预测的延迟和成本");

    // ── 第 2 部分：构建带多个工具的智能体 ──
    println!("\n── 第 2 部分：多工具智能体 ──\n");

    let agent = Arc::new(
        LlmAgentBuilder::new("research_analyst")
            .instruction(
                "你是一个研究分析师。当被问及某个主题时，使用你的工具\
                 进行研究、分析发现结果并提供摘要。\
                 你可以调用多个工具来收集全面的信息。",
            )
            .model(model)
            .tool(Arc::new(ResearchTopic))
            .tool(Arc::new(AnalyzeData))
            .tool(Arc::new(Summarize))
            .build()?,
    );

    println!("  🤖 智能体: research_analyst");
    println!("     工具: research_topic, analyze_data, summarize");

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
        run_config: Some(run_config),
        compaction_config: None,
        context_cache_config: None,
        cache_capable: None,
        request_context: None,
        cancellation_token: None,
        intra_compaction_config: None,
        intra_compaction_summarizer: None,
    })?;

    // ── 第 3 部分：有界执行 ──
    println!("\n── 第 3 部分：有界执行 ──\n");

    let message = Content::new("user").with_text(
        "研究 Rust 编程语言，分析其采用趋势，\
         并简要总结它为何受欢迎。",
    );

    println!("  📨 用户：研究 Rust，分析趋势，总结受欢迎原因");
    println!("  ⏱️  工具调用最多 2 个并发：\n");

    print!("🤖 ");
    let mut stream = runner.run(uid, sid, message).await?;
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = event.content() {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{}", text);
                }
            }
        }
    }

    println!("\n\n=== 关键特性 ===");
    println!("• RunConfig::history_max_events — 限制上下文窗口增长");
    println!("• RunConfig::tool_concurrency — 控制并行工具执行");
    println!("• ToolConcurrencyConfig — max_concurrent、按工具覆盖、背压");
    println!("• 防止无限制的历史累积导致失控成本");
    println!("• 保护下游 API 免受并发请求洪峰");
    println!("• 对于具有成本/延迟 SLA 的生产智能体至关重要");
    println!("• 适用于所有智能体类型（LLM、Sequential、Parallel、Graph）");
    Ok(())
}
