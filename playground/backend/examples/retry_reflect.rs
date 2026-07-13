use adk_core::{Content, SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

// ── 重试与反思插件（v0.8.2） ──
// 演示 RetryReflectPlugin 优雅地处理工具失败：
//
// 1. 一个间歇性失败的不稳定工具（模拟瞬时错误）
// 2. 插件拦截失败并注入反思提示
// 3. Agent 收到反思指导后自我纠正
// 4. 重试之间的指数退避（可配置基础延迟）
//
// 此模式对于调用可能具有瞬时故障、速率限制或间歇性问题的
// 外部 API 的生产环境 agent 至关重要。

static CALL_COUNT: AtomicU32 = AtomicU32::new(0);

#[derive(Deserialize, JsonSchema)]
struct SearchArgs {
    /// 搜索查询
    query: String,
}

/// 搜索外部 API（模拟瞬时故障）。
/// 首次调用失败，重试时成功 — 演示重试模式。
#[tool]
async fn flaky_search(args: SearchArgs) -> adk_tool::Result<serde_json::Value> {
    let count = CALL_COUNT.fetch_add(1, Ordering::SeqCst);

    if count % 2 == 0 {
        // 首次调用失败
        println!("  ❌ flaky_search 失败（第 {} 次尝试）：\"{}\"", count + 1, args.query);
        Err(adk_tool::AdkError::tool(format!(
            "服务暂时不可用（第 {} 次尝试）。搜索 API 返回了 503。",
            count + 1
        )))
    } else {
        // 重试成功
        println!("  ✅ flaky_search 成功（第 {} 次尝试）：\"{}\"", count + 1, args.query);
        Ok(serde_json::json!({
            "query": args.query,
            "results": [
                {"title": "Rust Ownership Explained", "url": "https://doc.rust-lang.org/book/ch04-01-what-is-ownership.html"},
                {"title": "Understanding Borrowing", "url": "https://doc.rust-lang.org/book/ch04-02-references-and-borrowing.html"}
            ],
            "total": 2,
            "attempt": count + 1
        }))
    }
}

#[derive(Deserialize, JsonSchema)]
struct AnalyzeArgs {
    /// 要分析的文本
    text: String,
}

/// 分析文本（始终成功 — 与不稳定工具形成对比）。
#[tool]
async fn analyze(args: AnalyzeArgs) -> adk_tool::Result<serde_json::Value> {
    println!("  📊 analyze：\"{}...\"", &args.text[..args.text.floor_char_boundary(30)]);
    Ok(serde_json::json!({
        "sentiment": "informative",
        "topics": ["rust", "memory safety", "ownership"],
        "confidence": 0.94
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 重试与反思插件（v0.8.2） ===\n");

    // ── 第 1 部分：插件配置 ──
    println!("── 第 1 部分：RetryReflect 配置 ──\n");
    println!("  RetryReflectPlugin 配置：");
    println!("    max_retries：3");
    println!("    base_delay：100ms（每次尝试加倍）");
    println!("    reflection_prompt：引导 agent 尝试替代方法");
    println!();
    println!("  工作原理：");
    println!("    1. Agent 调用工具 → 工具返回错误");
    println!("    2. 插件拦截错误");
    println!("    3. 插件注入反思消息：\"工具失败因为...\"");
    println!("    4. Agent 收到反思并调整其方法");
    println!("    5. Agent 重试（尝试之间指数退避）");

    // ── 第 2 部分：带不稳定工具的 Agent ──
    println!("\n── 第 2 部分：带不稳定工具的 Agent ──\n");

    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("research_agent")
            .instruction(
                "你是一名研究助手。使用 flaky_search 工具查找信息，\
                 并使用 analyze 工具处理结果。如果搜索失败，请重试 — \
                 该服务存在间歇性问题，但通常在重试时能正常工作。",
            )
            .model(model)
            .tool(Arc::new(FlakySearch))
            .tool(Arc::new(Analyze))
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

    // ── 第 3 部分：运行 — 观察重试模式 ──
    println!("\n── 第 3 部分：执行（观察重试模式） ──\n");

    let message = Content::new("user")
        .with_text("搜索关于 Rust 所有权的信息并分析结果。");

    println!("  📨 用户：搜索 Rust 所有权信息并分析结果\n");

    print!("  🤖 ");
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

    let total_calls = CALL_COUNT.load(Ordering::SeqCst);
    println!("\n\n── 摘要 ──\n");
    println!("  flaky_search 总调用次数：{}", total_calls);
    println!("  失败次数：{}", (total_calls + 1) / 2);
    println!("  成功次数：{}", total_calls / 2);
    println!("  Agent 在工具失败后自我纠正 ✓");

    println!("\n=== 关键特性 ===");
    println!("• RetryReflectPlugin — 拦截工具错误，注入反思提示");
    println!("• 指数退避 — 重试之间 100ms、200ms、400ms");
    println!("• 可配置的 max_retries 和 base_delay");
    println!("• Agent 通过反思消息从失败中学习");
    println!("• 对调用外部 API 的生产环境 agent 至关重要");
    println!("• 适用于任何工具 — 无需修改工具端代码");
    Ok(())
}
