use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

// ── Anthropic 流式 Agent — 实时工具调用 ──
// 演示 Claude 的流式输出：Agent 逐 token 流式响应，同时在流式过程中进行工具调用。
// 展示流式传输如何与 Runner 模式协作——每个 SSE 事件在生成时立即到达。

#[derive(Deserialize, JsonSchema)]
struct LookupArgs {
    /// 要查询的编程概念
    concept: String,
}

/// 查询编程概念并返回简短定义。
#[tool]
async fn lookup_concept(args: LookupArgs) -> adk_tool::Result<serde_json::Value> {
    println!("  🔍 正在查询: {}", args.concept);
    let definition = match args.concept.to_lowercase().as_str() {
        s if s.contains("ownership") => "Rust 的所有权系统确保无需垃圾回收器即可实现内存安全。每个值只有一个所有者，当所有者离开作用域时该值会被释放。",
        s if s.contains("borrow") => "借用允许引用数据而不获取所有权。不可变借用 (&T) 允许多个读取者；可变借用 (&mut T) 仅允许一个写入者。",
        s if s.contains("lifetime") => "生命周期是 Rust 确保引用不会超过其指向数据的存活时间的方式。编译器在编译时使用生命周期注解来验证引用的有效性。",
        s if s.contains("trait") => "Trait 定义共享行为。它们类似于其他语言中的接口，但支持默认实现、关联类型，并可用作泛型上的约束。",
        s if s.contains("async") => "Rust 中的 async/await 支持非阻塞 I/O。异步函数返回 Future，这些 Future 是惰性求值的——它们直到被 Tokio 等运行时轮询时才会执行。",
        _ => "Rust 类型系统中的一个基础编程概念。",
    };
    Ok(serde_json::json!({
        "concept": args.concept,
        "definition": definition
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
        LlmAgentBuilder::new("rust_tutor")
            .instruction(
                "你是一位 Rust 编程导师。使用 lookup_concept 工具查询你所提及的概念的定义，\
                 然后将它们组织成清晰的解释。每次回复至少查询 2 个概念。",
            )
            .model(model)
            .tool(Arc::new(LookupConcept))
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

    println!("=== Anthropic 流式传输 — 实时工具调用 ===\n");
    println!("逐 token 流式输出 + 流式过程中工具调用\n");

    let message = Content::new("user").with_text(
        "请解释 Rust 的所有权和借用如何协同工作。\
         查询每个概念并提供适合初学者的解释。",
    );

    let start = std::time::Instant::now();
    let mut stream = runner.run(uid, sid, message).await?;
    let mut token_count = 0;
    let mut first_token_ms = None;

    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    if first_token_ms.is_none() {
                        first_token_ms = Some(start.elapsed().as_millis());
                    }
                    token_count += 1;
                    print!("{}", text);
                }
            }
        }
        if let Some(usage) = &event.llm_response.usage_metadata {
            if usage.total_token_count > 0 {
                println!("\n\n📊 Token — 输入: {}, 输出: {}",
                    usage.prompt_token_count, usage.candidates_token_count);
            }
        }
    }

    let total_ms = start.elapsed().as_millis();
    println!("\n\n⏱️  计时:");
    if let Some(ttft) = first_token_ms {
        println!("   首个 token 用时: {}ms", ttft);
    }
    println!("   总响应时间: {}ms", total_ms);
    println!("   流式数据块数: {}", token_count);

    Ok(())
}
