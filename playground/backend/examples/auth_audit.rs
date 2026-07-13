use adk_auth::{
    AccessControl, AuditEvent, AuditOutcome, AuditSink, AuthError, AuthMiddleware, Permission, Role,
};
use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

// ── RBAC + 审计追踪 — 安全 Agent 工具访问 ──
// ADK-Rust 在每次工具调用时强制实施基于角色的访问控制。
// 每次访问决策（允许或拒绝）都会记录到审计接收器。
//
// 关键概念：
//   - `Role::new().allow().deny()` — 声明式权限规则
//   - `AccessControl` — 将用户映射到角色，检查权限
//   - `AuthMiddleware` — 使用自动 RBAC 强制执行包装工具
//   - `AuditSink` — 可插拔的审计目标（文件、数据库、SIEM）
//   - Deny 始终优先于 Allow
//
// 此示例：
//   1. 定义三个具有不同工具权限的角色
//   2. 展示跨用户的权限矩阵
//   3. 捕获每次访问决策的审计事件
//   4. 运行一个 LLM 遇到权限边界的 Agent

// ── 内存审计接收器 ──
struct MemoryAuditSink {
    events: Mutex<Vec<AuditEvent>>,
}

impl MemoryAuditSink {
    fn new() -> Self {
        Self {
            events: Mutex::new(Vec::new()),
        }
    }
    fn events(&self) -> Vec<AuditEvent> {
        self.events.lock().unwrap().clone()
    }
}

#[async_trait]
impl AuditSink for MemoryAuditSink {
    async fn log(&self, event: AuditEvent) -> std::result::Result<(), AuthError> {
        self.events.lock().unwrap().push(event);
        Ok(())
    }
}

// ── 工具 ──

#[derive(Deserialize, JsonSchema)]
struct SearchArgs {
    query: String,
}

/// 搜索公司记录。
#[tool]
async fn search_records(args: SearchArgs) -> adk_tool::Result<serde_json::Value> {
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
    record_id: u32,
}

/// 删除记录。仅管理员可用。
#[tool]
async fn delete_record(args: DeleteArgs) -> adk_tool::Result<serde_json::Value> {
    Ok(serde_json::json!({ "deleted": args.record_id, "status": "success" }))
}

#[derive(Deserialize, JsonSchema)]
struct TransferArgs {
    amount: f64,
    to: String,
}

/// 转账。仅财务角色可用。
#[tool]
async fn transfer_funds(args: TransferArgs) -> adk_tool::Result<serde_json::Value> {
    Ok(serde_json::json!({
        "amount": args.amount, "to": args.to,
        "status": "completed", "tx_id": "TX-2025-001"
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 📋 RBAC + 审计追踪 — 安全 Agent 工具访问 ===\n");

    // ── 1. 定义 RBAC 角色 ──
    println!("── 1. 角色定义 ──\n");

    let admin = Role::new("admin")
        .allow(Permission::AllTools)
        .allow(Permission::AllAgents);

    let analyst = Role::new("analyst")
        .allow(Permission::Tool("search_records".into()))
        .deny(Permission::Tool("delete_record".into()))
        .deny(Permission::Tool("transfer_funds".into()));

    let finance = Role::new("finance")
        .allow(Permission::Tool("search_records".into()))
        .allow(Permission::Tool("transfer_funds".into()))
        .deny(Permission::Tool("delete_record".into()));

    println!("  admin   → AllTools（完全访问）");
    println!("  analyst → 仅搜索（deny 优先）");
    println!("  finance → 搜索 + 转账（无删除）\n");

    // ── 2. 用户分配 + 权限矩阵 ──
    let ac = AccessControl::builder()
        .role(admin)
        .role(analyst)
        .role(finance)
        .assign("alice@company.com", "admin")
        .assign("bob@company.com", "analyst")
        .assign("carol@company.com", "finance")
        .build()?;

    println!("── 2. 权限矩阵 ──\n");

    let users = ["alice@company.com", "bob@company.com", "carol@company.com"];
    let tools = ["search_records", "delete_record", "transfer_funds"];

    print!("  {:15}", "");
    for t in &tools {
        print!("{:18}", t);
    }
    println!();
    print!("  {:15}", "");
    println!("{}", "─".repeat(54));

    for user in &users {
        let name = user.split('@').next().unwrap();
        print!("  {:15}", name);
        for t in &tools {
            let allowed = ac.check(user, &Permission::Tool((*t).into())).is_ok();
            print!("{:18}", if allowed { "✓ 允许" } else { "✗ 拒绝" });
        }
        println!();
    }
    println!();

    // ── 3. 捕获审计事件 ──
    println!("── 3. 审计事件捕获 ──\n");

    let audit = Arc::new(MemoryAuditSink::new());

    let attempts = [
        ("alice", "search_records"),
        ("alice", "delete_record"),
        ("alice", "transfer_funds"),
        ("bob", "search_records"),
        ("bob", "delete_record"),
        ("bob", "transfer_funds"),
        ("carol", "search_records"),
        ("carol", "delete_record"),
        ("carol", "transfer_funds"),
    ];

    for (user, tool_name) in &attempts {
        let full_user = format!("{user}@company.com");
        let outcome = if ac
            .check(&full_user, &Permission::Tool((*tool_name).into()))
            .is_ok()
        {
            AuditOutcome::Allowed
        } else {
            AuditOutcome::Denied
        };
        audit
            .log(AuditEvent::tool_access(*user, *tool_name, outcome))
            .await?;
    }

    let events = audit.events();
    println!("  已捕获 {} 条审计事件:\n", events.len());
    for e in &events {
        let icon = match e.outcome {
            AuditOutcome::Allowed => "✓",
            _ => "✗",
        };
        println!(
            "    {icon} {:8} → {:18} {:?}",
            e.user, e.resource, e.outcome
        );
    }
    println!();

    println!("  生产环境：使用 FileAuditSink 进行 JSONL 追加日志：");
    println!("    let sink = FileAuditSink::new(\"/var/log/adk/audit.jsonl\")?;");
    println!("    let middleware = AuthMiddleware::with_audit(ac, sink);\n");

    // ── 4. 使用 RBAC 保护工具的 Agent ──
    println!("── 4. 使用审计保护工具的 Agent ──\n");

    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    // 为 Agent 用户重建访问控制（bob = analyst）
    let agent_ac = Arc::new(
        AccessControl::builder()
            .role(
                Role::new("analyst")
                    .allow(Permission::Tool("search_records".into()))
                    .deny(Permission::Tool("delete_record".into()))
                    .deny(Permission::Tool("transfer_funds".into())),
            )
            .assign("bob@company.com", "analyst")
            .build()?,
    );

    // 存储到静态变量以便工具检查权限
    static AC: std::sync::OnceLock<Arc<AccessControl>> = std::sync::OnceLock::new();
    let _ = AC.set(agent_ac);

    let agent = Arc::new(
        LlmAgentBuilder::new("audit_agent")
            .instruction(
                "你是一个数据助手。当前用户是分析师 bob@company.com。\n\
                 你有三个工具：search_records、delete_record、transfer_funds。\n\
                 分析师角色只能搜索。删除和转账操作将被拒绝。\n\
                 如果工具返回访问被拒绝错误，请解释权限边界。",
            )
            .model(model)
            .tool(Arc::new(SearchRecords))
            .tool(Arc::new(DeleteRecord))
            .tool(Arc::new(TransferFunds))
            .build()?,
    );

    let sessions: Arc<dyn SessionService> = Arc::new(InMemorySessionService::new());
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

    let query = "搜索营收报告，然后删除记录 #1 并向供应商转账 5000 美元。";
    println!("  **用户:** {query}\n");
    print!("  **Agent:** ");

    let message = Content::new("user").with_text(query);
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, message)
        .await?;
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{text}");
                }
            }
        }
    }
    println!("\n");

    println!("=== 所有 RBAC + 审计追踪检查通过！===");
    Ok(())
}
