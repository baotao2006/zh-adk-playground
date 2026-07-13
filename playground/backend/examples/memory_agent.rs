//! 记忆增强 Agent —— 跨会话召回
//!
//! 存储对话记忆并在新会话中召回，
//! 让 agent 拥有关于用户的持久知识。

use adk_core::{Content, SessionId, UserId};
use adk_memory::{InMemoryMemoryService, MemoryEntry, MemoryService, SearchRequest};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

static MEMORY_SVC: OnceLock<Arc<InMemoryMemoryService>> = OnceLock::new();

#[derive(Deserialize, JsonSchema)]
struct RecallArgs {
    /// 要在记忆中搜索的内容
    query: String,
}

/// 在长期记忆中搜索相关的过往对话。
#[tool]
async fn recall_memory(args: RecallArgs) -> adk_tool::Result<serde_json::Value> {
    let svc = MEMORY_SVC.get().unwrap();
    match svc
        .search(SearchRequest {
            query: args.query.clone(),
            user_id: "user".into(),
            app_name: "playground".into(),
            limit: Some(5),
            min_score: None, project_id: None,
        })
        .await
    {
        Ok(resp) => {
            let memories: Vec<_> = resp
                .memories
                .iter()
                .map(|m| {
                    let text: String = m.content.parts.iter().filter_map(|p| p.text()).collect();
                    serde_json::json!({
                        "author": m.author,
                        "text": text,
                    })
                })
                .collect();
            Ok(serde_json::json!({
                "query": args.query,
                "found": memories.len(),
                "memories": memories,
            }))
        }
        Err(e) => Ok(serde_json::json!({ "error": e.to_string() })),
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 记忆增强 Agent ===\n");

    let memory_svc = Arc::new(InMemoryMemoryService::new());

    // 预填充"过往会话"记忆
    memory_svc.add_session("playground", "user", "old-session-1", vec![
        MemoryEntry {
            content: Content::new("user").with_text("我正在用 Rust 的 reqwest 和 tokio 构建一个网络爬虫"),
            author: "user".into(),
            timestamp: chrono::Utc::now(),
        },
        MemoryEntry {
            content: Content::new("assistant").with_text("好选择！reqwest 配合 tokio 提供了异步 HTTP 能力。可以考虑使用 select! 来处理并发请求。"),
            author: "assistant".into(),
            timestamp: chrono::Utc::now(),
        },
    ]).await?;

    memory_svc.add_session("playground", "user", "old-session-2", vec![
        MemoryEntry {
            content: Content::new("user").with_text("我最喜欢的语言是 Rust，我更喜欢 async/await 而不是线程"),
            author: "user".into(),
            timestamp: chrono::Utc::now(),
        },
        MemoryEntry {
            content: Content::new("assistant").with_text("已记录！async/await 配合 tokio 确实对 I/O 密集型工作更符合人体工程学。"),
            author: "assistant".into(),
            timestamp: chrono::Utc::now(),
        },
    ]).await?;
    println!("✓ 已将 2 个过往会话预加载到记忆中\n");

    let _ = MEMORY_SVC.set(memory_svc.clone());

    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("memory_agent")
            .instruction(
                "你是一个拥有长期记忆的有帮助的编程助手。\n\
                 在回答之前，使用 recall_memory 工具搜索过往对话。\n\
                 这有助于你记住用户的偏好、项目和之前的讨论。\n\
                 始终先检查记忆，然后将找到的内容融入你的回复中。\n\
                 如果记忆中有相关上下文，自然地提及它（例如‘我记得你提到过……’）。"
            )
            .model(model)
            .tool(Arc::new(RecallMemory))
            .build()?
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

    let query = "我需要在我的项目中处理错误。哪种方法最适合我？";
    println!("**用户：** {}\n", query);
    print!("**Agent：** ");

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
