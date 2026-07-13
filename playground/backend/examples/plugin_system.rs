//! 插件系统 — 包装真实 Agent 运行的生命周期钩子
//!
//! 创建带 before/after 回调的插件，将它们组合成 PluginManager，
//! 并在插件管道激活的情况下运行 LLM agent。
//! 观察 LLM 调用周围的生命周期事件触发过程。

use adk_core::callbacks::BeforeModelResult;
use adk_core::{SessionId, UserId};
use adk_plugin::{Plugin, PluginBuilder, PluginConfig, PluginManager};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 插件系统 — 实时 Agent 生命周期 ===\n");

    // ── 1. 日志插件 ──
    // 流式输出期间抑制 on_event 日志，避免 token 与事件日志交错
    let streaming = Arc::new(AtomicBool::new(false));
    let streaming_for_events = streaming.clone();
    let logging = Plugin::new(PluginConfig {
        name: "logging".to_string(),
        on_user_message: Some(Box::new(|_ctx, content| {
            Box::pin(async move {
                let text = content
                    .parts
                    .iter()
                    .filter_map(|p| p.text())
                    .collect::<Vec<_>>()
                    .join(" ");
                println!(
                    "  📝 [日志] 用户消息：\"{}\"",
                    &text[..text.floor_char_boundary(60)]
                );
                Ok(None)
            })
        })),
        on_event: Some(Box::new(move |_ctx, event| {
            let is_streaming = streaming_for_events.load(Ordering::Relaxed);
            Box::pin(async move {
                // 流式输出期间跳过逐 token 的事件日志
                if !is_streaming {
                    println!("  📝 [日志] 事件 '{}' 由 {} 产生", event.id, event.author);
                }
                Ok(None)
            })
        })),
        ..Default::default()
    });
    println!("✓ 日志插件已注册（on_user_message + on_event）");

    // ── 2. 指标插件 ──
    // after_run 在流结束前触发，用 streaming 标志抑制，改为流结束后手动打印
    let streaming_for_metrics = streaming.clone();
    let metrics = Plugin::new(PluginConfig {
        name: "metrics".to_string(),
        before_run: Some(Box::new(|_ctx| {
            Box::pin(async move {
                println!("  📊 [指标] 运行开始...");
                Ok(None)
            })
        })),
        after_run: Some(Box::new(move |_ctx| {
            let is_streaming = streaming_for_metrics.load(Ordering::Relaxed);
            Box::pin(async move {
                // 流式输出期间抑制，避免打印在 token 同一行
                if !is_streaming {
                    println!("  📊 [指标] 运行完成");
                }
            })
        })),
        ..Default::default()
    });
    println!("✓ 指标插件已注册（before_run + after_run）");

    // ── 3. 通过构建器实现的模型拦截器 ──
    let interceptor = PluginBuilder::new("model-interceptor")
        .before_model(Box::new(|_ctx, request| {
            Box::pin(async move {
                println!("  🔍 [拦截器] LLM 请求被拦截 — 直接放行");
                Ok(BeforeModelResult::Continue(request))
            })
        }))
        .after_model(Box::new(|_ctx, _response| {
            Box::pin(async move {
                println!("  🔍 [拦截器] 已收到 LLM 响应");
                Ok(None)
            })
        }))
        .build();
    println!("✓ 模型拦截器已注册（before_model + after_model）");

    // ── 4. 组合成 PluginManager ──
    let manager = PluginManager::new(vec![logging, metrics, interceptor]);
    println!("✓ PluginManager：已组合 {} 个插件\n", 3);

    // ── 5. 使用插件管理器构建 agent ──
    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    let model = Arc::new(adk_model::deepseek::DeepSeekClient::new(
        adk_model::deepseek::DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("plugged_agent")
            .instruction("你是一名乐于助人的助手。请简洁回答（2-3 句话）。")
            .model(model)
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
        plugin_manager: Some(Arc::new(manager)),
        run_config: None,
        compaction_config: None,
        context_cache_config: None,
        cache_capable: None,
        request_context: None,
        cancellation_token: None,
        intra_compaction_config: None,
        intra_compaction_summarizer: None,
    })?;

    // ── 6. 运行 — 观察生命周期事件触发 ──
    println!("--- 正在运行启用了插件的 agent ---\n");

    let message = Content::new("user")
        .with_text("插件架构在软件系统中的好处是什么？");
    println!("**Agent：**");
    streaming.store(true, Ordering::Relaxed);
    let mut full_response = String::new();
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, message)
        .await?;
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{}", text);
                    full_response.push_str(text);
                }
            }
        }
    }
    streaming.store(false, Ordering::Relaxed);
    // after_run 在流期间被抑制，在此处手动打印
    println!("\n\n  📊 [指标] 运行完成");
    println!("\n--- 完整回复 ({} 字) ---\n{}", full_response.len(), full_response);

    println!("--- 插件生命周期完成 ---");
    Ok(())
}
