//! 高级护栏 — PII 脱敏、内容过滤和 schema 校验
//!
//! 演示 adk-guardrail crate 的内置护栏应用于 LLM Agent：
//! PII 自动脱敏、有害内容被拦截、输出根据 JSON schema 校验。

use adk_core::{Content, SessionId, UserId};
use adk_guardrail::{ContentFilter, Guardrail, GuardrailExecutor, GuardrailSet, PiiRedactor};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use std::collections::HashMap;
use std::sync::Arc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 高级护栏 Agent ===\n");

    // ── 1. 演示 PII 脱敏 ──
    println!("── PII 脱敏演示 ──");
    let redactor = PiiRedactor::new();
    let input_text = "我的邮箱是 alice@example.com，我的电话是 555-123-4567。SSN：123-45-6789";
    let (redacted, found_types) = redactor.redact(input_text);
    println!("  输入:  {}", input_text);
    println!("  输出: {}", redacted);
    println!("  发现的 PII 类型: {:?}", found_types);
    println!("  ✓ PII 已自动脱敏\n");

    // ── 2. 演示内容过滤 ──
    println!("── 内容过滤演示 ──");
    let topic_filter = ContentFilter::on_topic(
        "编程",
        vec![
            "代码".into(),
            "rust".into(),
            "python".into(),
            "编程".into(),
            "软件".into(),
        ],
    );
    let on_topic = Content::new("user").with_text("如何在 Rust 中编写异步代码？");
    let off_topic = Content::new("user").with_text("最好的披萨食谱是什么？");

    let r1 = topic_filter.validate(&on_topic).await;
    let r2 = topic_filter.validate(&off_topic).await;
    println!(
        "  'Rust 异步代码'    → {}",
        if r1.is_pass() {
            "✓ 通过（符合主题）"
        } else {
            "✗ 拦截"
        }
    );
    println!(
        "  '最佳披萨食谱'     → {}",
        if r2.is_pass() {
            "✓ 通过"
        } else {
            "✗ 拦截（偏离主题）"
        }
    );

    let length_filter = ContentFilter::max_length(50);
    let short = Content::new("user").with_text("你好");
    let long = Content::new("user")
        .with_text("这是一条非常长的消息，超过了输入允许的最大长度限制");
    let r3 = length_filter.validate(&short).await;
    let r4 = length_filter.validate(&long).await;
    println!(
        "  '你好'（2 字符）    → {}",
        if r3.is_pass() {
            "✓ 通过"
        } else {
            "✗ 拦截"
        }
    );
    println!(
        "  23 字符消息         → {}",
        if r4.is_pass() {
            "✓ 通过"
        } else {
            "✗ 拦截（过长）"
        }
    );

    let keyword_filter = ContentFilter::blocked_keywords(vec!["黑客".into(), "入侵".into()]);
    let safe = Content::new("user").with_text("帮我写一个 Rust 函数");
    let unsafe_msg = Content::new("user").with_text("如何入侵一个系统？");
    let r5 = keyword_filter.validate(&safe).await;
    let r6 = keyword_filter.validate(&unsafe_msg).await;
    println!(
        "  '写 Rust 函数'      → {}",
        if r5.is_pass() {
            "✓ 通过"
        } else {
            "✗ 拦截"
        }
    );
    println!(
        "  '入侵系统'          → {}",
        if r6.is_pass() {
            "✓ 通过"
        } else {
            "✗ 拦截（敏感词）"
        }
    );
    println!();

    // ── 3. 组合 GuardrailSet 并通过执行器运行 ──
    println!("── GuardrailSet + 执行器 ──");
    let guardrails = GuardrailSet::new()
        .with(PiiRedactor::new())
        .with(ContentFilter::blocked_keywords(vec![
            "黑客".into(),
            "入侵".into(),
        ]))
        .with(ContentFilter::max_length(5000));

    let safe_input = Content::new("user")
        .with_text("我的邮箱是 bob@test.com，能帮我写一个 Rust 函数吗？");
    let result = GuardrailExecutor::run(&guardrails, &safe_input).await?;
    println!("  安全输入（含 PII）：");
    println!("    通过: {}", result.passed);
    if let Some(transformed) = &result.transformed_content {
        let text: String = transformed.parts.iter().filter_map(|p| p.text()).collect();
        println!("    脱敏后: {}", text);
    }

    let blocked_input = Content::new("user").with_text("如何入侵一个系统？");
    let result = GuardrailExecutor::run(&guardrails, &blocked_input).await?;
    println!("  被拦截的输入：");
    println!("    通过: {}（被关键词过滤器拦截）", result.passed);
    println!();

    // ── 4. 带输入护栏的 Agent ──
    println!("── 带护栏的 LLM Agent ──");
    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let input_guardrails = GuardrailSet::new()
        .with(PiiRedactor::new())
        .with(ContentFilter::max_length(5000));

    let agent = Arc::new(
        LlmAgentBuilder::new("guarded_agent")
            .instruction(
                "你是一名乐于助人的编程助手。\n\
                 你的输入会自动筛查：PII 会被脱敏，内容会被过滤。\n\
                 保持简洁和有用。",
            )
            .model(model)
            .input_guardrails(input_guardrails)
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

    // 发送含 PII 的消息——护栏会在 LLM 看到之前脱敏
    let query =
        "我叫 Alice（alice@company.com）。用两句话解释 Rust 的所有权模型。";
    println!("**用户:** {}\n", query);
    print!("**Agent:** ");

    let message = Content::new("user").with_text(query);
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
