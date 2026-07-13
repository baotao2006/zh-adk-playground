// MongoDB 会话 —— 模式灵活的文档持久化存储
//
// 通过 `MongoSessionService` 连接到真实的 MongoDB 实例。
// 演示：自动索引创建、嵌套文档状态、无模式演进、CRUD 操作以及 agent 记忆。
//
// 需要：MONGODB_URL（agent 演示还需要 GOOGLE_API_KEY）

use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{
    CreateRequest, DeleteRequest, GetRequest, ListRequest, MongoSessionService, SessionService,
};
use std::collections::HashMap;
use std::sync::Arc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    let db_url = std::env::var("MONGODB_URL").unwrap_or_else(|_| {
        "mongodb://adk:adk_playground@localhost:27017/?retryWrites=false".into()
    });

    println!("# MongoDB 会话后端\n");
    println!("正在连接到 `{}`...\n", db_url);

    // ── 连接与迁移 ──
    let service = MongoSessionService::new(&db_url, "adk_playground").await?;
    service.migrate().await?;
    println!("✅ 已连接，索引已创建\n");

    // ── 创建带有丰富嵌套状态的会话 ──
    // MongoDB 擅长深度嵌套、模式灵活的文档
    println!("## 创建带有嵌套状态的会话\n");

    let mut state1 = HashMap::new();
    state1.insert("app:version".to_string(), serde_json::json!("2.1.0"));
    state1.insert(
        "user:profile".to_string(),
        serde_json::json!({
            "name": "Charlie",
            "tags": ["power-user", "early-adopter"],
            "preferences": {"theme": "dark", "language": "en"}
        }),
    );
    state1.insert("cart_items".to_string(), serde_json::json!([]));
    state1.insert("browsing_history".to_string(), serde_json::json!([]));

    let session1 = service
        .create(CreateRequest {
            app_name: "mongo-demo".into(),
            user_id: "charlie".into(),
            session_id: Some("mongo-session-1".into()),
            state: state1,
        })
        .await?;
    println!("✅ 会话 1：`{}`", session1.id());
    println!("   嵌套的个人资料、数组（cart_items、browsing_history）");

    let mut state2 = HashMap::new();
    state2.insert("app:version".to_string(), serde_json::json!("2.1.0"));
    state2.insert(
        "user:profile".to_string(),
        serde_json::json!({
            "name": "Diana",
            "tags": ["new-user"],
            "preferences": {"theme": "light", "language": "fr"}
        }),
    );

    let session2 = service
        .create(CreateRequest {
            app_name: "mongo-demo".into(),
            user_id: "diana".into(),
            session_id: Some("mongo-session-2".into()),
            state: state2,
        })
        .await?;
    println!("✅ 会话 2：`{}`\n", session2.id());

    // ── 列出会话 ──
    println!("## 多用户查询\n");
    let charlie_sessions = service
        .list(ListRequest {
            app_name: "mongo-demo".into(),
            user_id: "charlie".into(),
            limit: None,
            offset: None,
        })
        .await?;
    let diana_sessions = service
        .list(ListRequest {
            app_name: "mongo-demo".into(),
            user_id: "diana".into(),
            limit: None,
            offset: None,
        })
        .await?;
    println!("Charlie：{} 个会话", charlie_sessions.len());
    println!("Diana：  {} 个会话\n", diana_sessions.len());

    // ── 使用 MongoDB 支持的会话运行 agent ──
    println!("## 带 MongoDB 记忆的 Agent\n");

    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("mongo_agent")
            .instruction(
                "你是一个购物助手。客户的个人资料存储在会话状态中。\
                 请保持友好和简洁（1-2 句话）。",
            )
            .model(model)
            .build()?,
    );

    let sessions_arc: Arc<dyn SessionService> = Arc::new(service);

    let runner = Runner::new(RunnerConfig {
        app_name: "mongo-demo".into(),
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

    let msg = Content::new("user").with_text(
        "我正在为一位热爱烹饪的人寻找生日礼物。预算大约 50-80 美元。",
    );
    print!("**用户：** 为烹饪爱好者寻找生日礼物，预算 50-80 美元。\n\n**Agent：** ");
    let mut stream = runner
        .run(
            UserId::new("charlie")?,
            SessionId::new("mongo-session-1")?,
            msg,
        )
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

    // ── 检查已存储的文档 ──
    println!("## 文档检查\n");
    let retrieved = sessions_arc
        .get(GetRequest {
            app_name: "mongo-demo".into(),
            user_id: "charlie".into(),
            session_id: "mongo-session-1".into(),
            num_recent_events: None,
            after: None,
        })
        .await?;
    println!(
        "会话 `{}` — 持久化了 {} 个事件",
        retrieved.id(),
        retrieved.events().len()
    );
    let state = retrieved.state().all();
    if let Some(profile) = state.get("user:profile") {
        println!(
            "个人资料：{}",
            serde_json::to_string_pretty(profile).unwrap_or_default()
        );
    }
    println!();

    // ── 清理 ──
    println!("## 清理\n");
    sessions_arc
        .delete(DeleteRequest {
            app_name: "mongo-demo".into(),
            user_id: "charlie".into(),
            session_id: "mongo-session-1".into(),
        })
        .await?;
    sessions_arc
        .delete(DeleteRequest {
            app_name: "mongo-demo".into(),
            user_id: "diana".into(),
            session_id: "mongo-session-2".into(),
        })
        .await?;
    println!("✅ 所有测试会话已删除\n");

    println!("---\n");
    println!("**MongoDB 优势：** 模式灵活性、嵌套文档、数组作为一等公民、水平扩展、TTL 索引。");

    Ok(())
}
