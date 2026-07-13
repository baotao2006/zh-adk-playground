// PostgreSQL 会话 — 符合 ACID 的会话持久化
//
// 通过 `PostgresSessionService` 连接到真实的 PostgreSQL 实例。
// 演示：自动迁移、三层状态（应用/用户/会话）、
// CRUD 操作、事件持久化和多轮 Agent 记忆。
//
// 需要：POSTGRES_URL（+ GOOGLE_API_KEY 用于 agent 演示）

use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{
    CreateRequest, DeleteRequest, GetRequest, ListRequest, PostgresSessionService, SessionService,
};
use std::collections::HashMap;
use std::sync::Arc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    let db_url = std::env::var("POSTGRES_URL")
        .unwrap_or_else(|_| "postgres://adk:adk_playground@localhost:5433/adk_sessions".into());

    println!("# PostgreSQL 会话后端\n");
    println!("正在连接到 `{}`...\n", db_url);

    // ── 连接并迁移 ──
    let service = PostgresSessionService::new(&db_url).await?;
    service.migrate().await?;
    println!("✅ 已连接并完成迁移（sessions、events、app_states、user_states）\n");

    // ── 创建三层状态的会话 ──
    println!("## 创建会话\n");

    let mut state1 = HashMap::new();
    state1.insert("app:version".to_string(), serde_json::json!("2.1.0"));
    state1.insert(
        "app:environment".to_string(),
        serde_json::json!("playground"),
    );
    state1.insert("user:plan".to_string(), serde_json::json!("enterprise"));
    state1.insert(
        "user:timezone".to_string(),
        serde_json::json!("America/New_York"),
    );
    state1.insert("context".to_string(), serde_json::json!("onboarding"));

    let session1 = service
        .create(CreateRequest {
            app_name: "pg-demo".into(),
            user_id: "alice".into(),
            session_id: Some("pg-session-1".into()),
            state: state1,
        })
        .await?;
    println!("✅ 会话 1：`{}`", session1.id());
    println!("   app:version=2.1.0  user:plan=enterprise  context=onboarding");

    let mut state2 = HashMap::new();
    state2.insert("app:version".to_string(), serde_json::json!("2.1.0"));
    state2.insert("user:plan".to_string(), serde_json::json!("free"));
    state2.insert("context".to_string(), serde_json::json!("support"));

    let session2 = service
        .create(CreateRequest {
            app_name: "pg-demo".into(),
            user_id: "bob".into(),
            session_id: Some("pg-session-2".into()),
            state: state2,
        })
        .await?;
    println!("✅ 会话 2：`{}`\n", session2.id());

    // ── 按用户列出会话 ──
    println!("## 列出会话\n");
    let alice_sessions = service
        .list(ListRequest {
            app_name: "pg-demo".into(),
            user_id: "alice".into(),
            limit: None,
            offset: None,
        })
        .await?;
    println!("Alice：{} 个会话", alice_sessions.len());

    let bob_sessions = service
        .list(ListRequest {
            app_name: "pg-demo".into(),
            user_id: "bob".into(),
            limit: None,
            offset: None,
        })
        .await?;
    println!("Bob：   {} 个会话\n", bob_sessions.len());

    // ── 运行使用 PostgreSQL 持久化会话的 agent ──
    println!("## 使用 PostgreSQL 持久化记忆的 Agent\n");

    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    let model = Arc::new(adk_model::deepseek::DeepSeekClient::new(
        adk_model::deepseek::DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("pg_agent")
            .instruction(
                "你是一名乐于助人的助手。记住之前消息中的上下文。\
                 简洁回答（1-2 句话）。",
            )
            .model(model)
            .build()?,
    );

    let sessions_arc: Arc<dyn SessionService> = Arc::new(service);

    let runner = Runner::new(RunnerConfig {
        app_name: "pg-demo".into(),
        agent,
        session_service: sessions_arc.clone(),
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

    // 第 1 轮
    let msg1 =
        Content::new("user").with_text("我叫 Alice，我喜欢 PostgreSQL。请记住这一点！");
    print!("**用户：**我叫 Alice，我喜欢 PostgreSQL。\n\n**Agent：**");
    let mut stream = runner
        .run(UserId::new("alice")?, SessionId::new("pg-session-1")?, msg1)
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
    println!("\n");

    // 第 2 轮 — agent 应能回忆 PostgreSQL 持久化的历史记录
    let msg2 = Content::new("user").with_text("我的名字是什么，我喜欢什么数据库？");
    print!("**用户：**我的名字是什么，我喜欢什么数据库？\n\n**Agent（回忆）：**");
    let mut stream2 = runner
        .run(UserId::new("alice")?, SessionId::new("pg-session-1")?, msg2)
        .await?;
    while let Some(event) = stream2.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{}", text);
                }
            }
        }
    }
    println!("\n");

    // ── 检查持久化状态 ──
    println!("## 会话状态检查\n");
    let retrieved = sessions_arc
        .get(GetRequest {
            app_name: "pg-demo".into(),
            user_id: "alice".into(),
            session_id: "pg-session-1".into(),
            num_recent_events: None,
            after: None,
        })
        .await?;
    println!(
        "会话 `{}` — 已持久化 {} 个事件",
        retrieved.id(),
        retrieved.events().len()
    );
    let state_keys: Vec<_> = retrieved.state().all().keys().cloned().collect();
    println!("状态键：{:?}\n", state_keys);

    // ── 清理 ──
    println!("## 清理\n");
    sessions_arc
        .delete(DeleteRequest {
            app_name: "pg-demo".into(),
            user_id: "alice".into(),
            session_id: "pg-session-1".into(),
        })
        .await?;
    sessions_arc
        .delete(DeleteRequest {
            app_name: "pg-demo".into(),
            user_id: "bob".into(),
            session_id: "pg-session-2".into(),
        })
        .await?;
    println!("✅ 所有测试会话已删除（CASCADE 也移除了事件）\n");

    println!("---\n");
    println!("**PostgreSQL 优势：**ACID 事务、JSONB 状态查询、advisory-lock 迁移、CASCADE 删除、连接池。");

    Ok(())
}
