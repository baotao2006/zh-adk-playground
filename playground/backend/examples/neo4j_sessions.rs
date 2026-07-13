// Neo4j 会话 —— 基于图的会话关系
//
// 通过 `Neo4jSessionService` 连接到真实的 Neo4j 实例。
// 演示：约束/索引迁移、图节点会话、
// 三层状态作为节点属性、CRUD 以及 Agent 记忆。
//
// 需要环境变量：NEO4J_URL + NEO4J_USER + NEO4J_PASS（Agent 演示还需要 GOOGLE_API_KEY）

use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{
    CreateRequest, DeleteRequest, GetRequest, ListRequest, Neo4jSessionService, SessionService,
};
use std::collections::HashMap;
use std::sync::Arc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    let neo4j_url = std::env::var("NEO4J_URL").unwrap_or_else(|_| "bolt://localhost:7687".into());
    let neo4j_user = std::env::var("NEO4J_USER").unwrap_or_else(|_| "neo4j".into());
    let neo4j_pass = std::env::var("NEO4J_PASS").unwrap_or_else(|_| "adk_playground".into());

    println!("# Neo4j 会话后端\n");
    println!("正在连接到 `{}`...\n", neo4j_url);

    // ── 连接与迁移 ──
    let service = Neo4jSessionService::new(&neo4j_url, &neo4j_user, &neo4j_pass).await?;
    service.migrate().await?;
    println!("✅ 已连接，约束已创建\n");
    println!("图模式：");
    println!("  (:Session)-[:HAS_EVENT]->(:Event)");
    println!("  (:Session)-[:HAS_APP_STATE]->(:AppState)");
    println!("  (:Session)-[:HAS_USER_STATE]->(:UserState)\n");

    // ── 将会话创建为图节点 ──
    println!("## 创建会话节点\n");

    let mut state1 = HashMap::new();
    state1.insert("app:version".to_string(), serde_json::json!("2.1.0"));
    state1.insert("user:role".to_string(), serde_json::json!("researcher"));
    state1.insert(
        "user:department".to_string(),
        serde_json::json!("engineering"),
    );
    state1.insert("topic".to_string(), serde_json::json!("graph-databases"));

    let session1 = service
        .create(CreateRequest {
            app_name: "neo4j-demo".into(),
            user_id: "eve".into(),
            session_id: Some("neo4j-session-1".into()),
            state: state1,
        })
        .await?;
    println!("✅ 会话节点 1：`{}`", session1.id());
    println!("   user:role=researcher  topic=graph-databases");

    let mut state2 = HashMap::new();
    state2.insert("app:version".to_string(), serde_json::json!("2.1.0"));
    state2.insert("user:role".to_string(), serde_json::json!("analyst"));
    state2.insert("topic".to_string(), serde_json::json!("knowledge-graphs"));

    let session2 = service
        .create(CreateRequest {
            app_name: "neo4j-demo".into(),
            user_id: "frank".into(),
            session_id: Some("neo4j-session-2".into()),
            state: state2,
        })
        .await?;
    println!("✅ 会话节点 2：`{}`\n", session2.id());

    // ── 列出会话 ──
    println!("## 图查询\n");
    let eve_sessions = service
        .list(ListRequest {
            app_name: "neo4j-demo".into(),
            user_id: "eve".into(),
            limit: None,
            offset: None,
        })
        .await?;
    let frank_sessions = service
        .list(ListRequest {
            app_name: "neo4j-demo".into(),
            user_id: "frank".into(),
            limit: None,
            offset: None,
        })
        .await?;
    println!("Eve：{} 个会话节点", eve_sessions.len());
    println!("Frank：{} 个会话节点\n", frank_sessions.len());

    // ── 使用 Neo4j 后端的会话运行 Agent ──
    println!("## 使用 Neo4j 记忆的 Agent\n");

    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("neo4j_agent")
            .instruction(
                "你是一名知识图谱专家。帮助用户理解图数据库及其应用。回复简洁（1-2句话）。",
            )
            .model(model)
            .build()?,
    );

    let sessions_arc: Arc<dyn SessionService> = Arc::new(service);

    let runner = Runner::new(RunnerConfig {
        app_name: "neo4j-demo".into(),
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

    // 第1轮
    let msg1 = Content::new("user").with_text(
        "我叫 Eve，我正在研究图数据库如何建模关系。请记住这一点！"
    );
    print!("**用户：** 我叫 Eve，正在研究图数据库关系。\n\n**Agent（回答）：** ");
    let mut stream = runner
        .run(
            UserId::new("eve")?,
            SessionId::new("neo4j-session-1")?,
            msg1,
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

    // 第2轮 —— 从 Neo4j 持久化的历史记录中召回
    let msg2 = Content::new("user").with_text("我叫什么名字？我在研究什么？");
    print!("**用户：** 我叫什么名字？我在研究什么？\n\n**Agent（召回）：** ");
    let mut stream2 = runner
        .run(
            UserId::new("eve")?,
            SessionId::new("neo4j-session-1")?,
            msg2,
        )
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

    // ── 检查图节点 ──
    println!("## 节点检查\n");
    let retrieved = sessions_arc
        .get(GetRequest {
            app_name: "neo4j-demo".into(),
            user_id: "eve".into(),
            session_id: "neo4j-session-1".into(),
            num_recent_events: None,
            after: None,
        })
        .await?;
    println!(
        "会话节点 `{}` —— 关联了 {} 个事件节点",
        retrieved.id(),
        retrieved.events().len()
    );
    let state_keys: Vec<_> = retrieved.state().all().keys().cloned().collect();
    println!("状态属性：{:?}\n", state_keys);

    // ── 清理 ──
    println!("## 清理\n");
    sessions_arc
        .delete(DeleteRequest {
            app_name: "neo4j-demo".into(),
            user_id: "eve".into(),
            session_id: "neo4j-session-1".into(),
        })
        .await?;
    sessions_arc
        .delete(DeleteRequest {
            app_name: "neo4j-demo".into(),
            user_id: "frank".into(),
            session_id: "neo4j-session-2".into(),
        })
        .await?;
    println!("✅ 所有测试会话节点已删除\n");

    println!("---\n");
    println!("**Neo4j 优势：** 原生图关系、Cypher 查询、基于约束的模式、关系遍历、知识图谱集成。");

    Ok(())
}
