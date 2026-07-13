//! RBAC Agent — 基于角色的工具访问控制
//!
//! 演示 adk-auth 的 AccessControl 系统：定义带有允许/拒绝权限的角色，
//! 将用户分配到角色，并对工具访问进行门控。
//! Agent 的工具在执行前检查权限。

use adk_auth::{AccessControl, Permission, Role};
use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

static ACCESS_CONTROL: OnceLock<Arc<AccessControl>> = OnceLock::new();
static CURRENT_USER: &str = "analyst@company.com";

#[derive(Deserialize, JsonSchema)]
struct SearchArgs {
    /// 搜索查询
    query: String,
}

/// 搜索公司数据库。需要 'search' 工具权限。
#[tool]
async fn search_database(args: SearchArgs) -> adk_tool::Result<serde_json::Value> {
    let ac = ACCESS_CONTROL.get().unwrap();
    if let Err(e) = ac.check(CURRENT_USER, &Permission::Tool("search_database".into())) {
        return Ok(serde_json::json!({ "error": format!("访问被拒绝: {}", e) }));
    }
    Ok(serde_json::json!({
        "query": args.query,
        "results": [
            {"id": 1, "title": "第一季度营收报告", "summary": "营收同比增长 15%"},
            {"id": 2, "title": "第二季度预测", "summary": "预计增长 12%"},
        ]
    }))
}

#[derive(Deserialize, JsonSchema)]
struct DeleteArgs {
    /// 要删除的记录 ID
    record_id: u32,
}

/// 从数据库中删除记录。需要 'admin_delete' 工具权限。
#[tool]
async fn admin_delete(args: DeleteArgs) -> adk_tool::Result<serde_json::Value> {
    let ac = ACCESS_CONTROL.get().unwrap();
    if let Err(e) = ac.check(CURRENT_USER, &Permission::Tool("admin_delete".into())) {
        return Ok(serde_json::json!({ "error": format!("访问被拒绝: {}", e) }));
    }
    Ok(serde_json::json!({
        "deleted": args.record_id,
        "status": "success",
    }))
}

#[derive(Deserialize, JsonSchema)]
struct SummarizeArgs {
    /// 要总结的文本
    text: String,
}

/// 总结文本。需要 'summarize' 工具权限。
#[tool]
async fn summarize(args: SummarizeArgs) -> adk_tool::Result<serde_json::Value> {
    let ac = ACCESS_CONTROL.get().unwrap();
    if let Err(e) = ac.check(CURRENT_USER, &Permission::Tool("summarize".into())) {
        return Ok(serde_json::json!({ "error": format!("访问被拒绝: {}", e) }));
    }
    Ok(serde_json::json!({
        "summary": format!("{} 字符文本的摘要", args.text.len()),
        "status": "success",
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== RBAC Agent — 基于角色的访问控制 ===\n");

    // ── 1. 定义角色 ──
    let admin = Role::new("admin")
        .allow(Permission::AllTools)
        .allow(Permission::AllAgents);

    let analyst = Role::new("analyst")
        .allow(Permission::Tool("search_database".into()))
        .allow(Permission::Tool("summarize".into()))
        .deny(Permission::Tool("admin_delete".into()));

    let viewer = Role::new("viewer")
        .allow(Permission::Tool("search_database".into()))
        .deny(Permission::Tool("admin_delete".into()))
        .deny(Permission::Tool("summarize".into()));

    println!("已定义角色:");
    println!("  admin   → AllTools（完全访问）");
    println!("  analyst → search_database + summarize（无删除）");
    println!("  viewer  → 仅 search_database\n");

    // ── 2. 将用户分配到角色 ──
    let ac = AccessControl::builder()
        .role(admin)
        .role(analyst)
        .role(viewer)
        .assign("admin@company.com", "admin")
        .assign("analyst@company.com", "analyst")
        .assign("viewer@company.com", "viewer")
        .build()?;

    // ── 3. 演示权限检查 ──
    println!("analyst@company.com 的权限检查:");
    let checks = [
        (
            "search_database",
            ac.check(
                "analyst@company.com",
                &Permission::Tool("search_database".into()),
            ),
        ),
        (
            "summarize",
            ac.check("analyst@company.com", &Permission::Tool("summarize".into())),
        ),
        (
            "admin_delete",
            ac.check(
                "analyst@company.com",
                &Permission::Tool("admin_delete".into()),
            ),
        ),
    ];
    for (tool_name, result) in &checks {
        let status = if result.is_ok() {
            "✓ 允许"
        } else {
            "✗ 拒绝"
        };
        println!("  {} → {}", tool_name, status);
    }
    println!();

    let ac = Arc::new(ac);
    let _ = ACCESS_CONTROL.set(ac.clone());

    // ── 4. 构建带有 RBAC 门控工具的 Agent ──
    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("rbac_agent")
            .instruction(
                "你是一个数据助手。你有三个工具：\n\
                 - search_database：搜索公司记录\n\
                 - summarize：总结文本\n\
                 - admin_delete：删除记录（仅管理员）\n\n\
                 当前用户是分析师，权限有限。\n\
                 如果工具返回访问被拒绝，请解释用户缺少权限。\n\
                 尝试使用你有权访问的工具来完成请求。",
            )
            .model(model)
            .tool(Arc::new(SearchDatabase))
            .tool(Arc::new(AdminDelete))
            .tool(Arc::new(Summarize))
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

    let query = "搜索营收报告，总结结果，然后删除记录 #1。";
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
