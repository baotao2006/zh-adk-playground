use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_rust::tool::AgentTool;
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

// ── 模拟工具 ──────────────────────────────────────────────

#[derive(Deserialize, JsonSchema)]
struct AccountLookup {
    /// 客户账户 ID 或邮箱
    customer_id: String,
}

/// 查询客户的账户详情和近期账单记录。
#[tool]
async fn lookup_account(args: AccountLookup) -> adk_tool::Result<serde_json::Value> {
    Ok(serde_json::json!({
        "customer_id": args.customer_id,
        "name": "Alex Johnson",
        "plan": "Business ($79/mo)",
        "status": "active",
        "member_since": "2024-03-15",
        "recent_charges": [
            { "date": "2026-03-01", "amount": 79.00, "description": "Business Plan - March 2026" },
            { "date": "2026-03-01", "amount": 79.00, "description": "Business Plan - March 2026 (DUPLICATE)" },
            { "date": "2026-02-01", "amount": 79.00, "description": "Business Plan - February 2026" }
        ],
        "payment_method": "Visa ending in 4242"
    }))
}

#[derive(Deserialize, JsonSchema)]
struct RefundRequest {
    /// 客户账户 ID
    customer_id: String,
    /// 退款金额（美元）
    amount: f64,
    /// 退款原因
    reason: String,
}

/// 为客户处理退款。返回审批状态。
#[tool]
async fn process_refund(args: RefundRequest) -> adk_tool::Result<serde_json::Value> {
    // 模拟：超过 $50 的退款需要经理审批
    if args.amount > 50.0 {
        return Ok(serde_json::json!({
            "status": "pending_approval",
            "refund_id": "REF-20260320-001",
            "amount": args.amount,
            "reason": args.reason,
            "message": "Refund exceeds $50 limit. Manager approval required.",
            "requires": "manager_approval"
        }));
    }
    Ok(serde_json::json!({
        "status": "approved",
        "refund_id": "REF-20260320-001",
        "amount": args.amount,
        "reason": args.reason,
        "eta": "3-5 business days"
    }))
}

#[derive(Deserialize, JsonSchema)]
struct ApprovalDecision {
    /// 要批准或拒绝的退款 ID
    refund_id: String,
    /// 是否批准退款
    approved: bool,
    /// 经理的决定说明
    note: String,
}

/// 经理工具：批准或拒绝待处理的退款请求。
#[tool]
async fn approve_refund(args: ApprovalDecision) -> adk_tool::Result<serde_json::Value> {
    if args.approved {
        Ok(serde_json::json!({
            "refund_id": args.refund_id,
            "status": "approved",
            "approved_by": "Manager",
            "note": args.note,
            "eta": "3-5 business days",
            "confirmation": "Customer will receive email confirmation within 1 hour."
        }))
    } else {
        Ok(serde_json::json!({
            "refund_id": args.refund_id,
            "status": "denied",
            "denied_by": "Manager",
            "note": args.note,
            "next_steps": "Customer may appeal via support ticket."
        }))
    }
}

// ── 智能体设置 ─────────────────────────────────────────────

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // 使用 Gemini 模型（已注释，改用 DeepSeek）
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    // ── 第一层：账单智能体 ──
    // 可以查询账户并发起退款，但超过 $50 的退款需要升级处理
    let billing_agent = LlmAgentBuilder::new("billing_agent")
        .description("处理账单查询：账户查询、费用查看和退款发起。无法批准超过 $50 的退款。")
        .instruction(
            "你是一名账单专员。你的职责：\n\
             1. 使用 lookup_account 查询客户账户\n\
             2. 使用 process_refund 处理退款\n\n\
             关键：如果 process_refund 返回 status 为 'pending_approval'，你必须严格按照以下格式回复：\
             'ESCALATION REQUIRED: Refund [refund_id] for $[amount] needs \
             manager approval. Reason: [reason]'。不要自行解决问题。\
             不要告诉客户退款已完成。只需报告需要升级。"
        )
        .model(model.clone())
        .tool(Arc::new(LookupAccount))
        .tool(Arc::new(ProcessRefund))
        .build()?;

    // ── 第二层：经理智能体 ──
    // 有权批准/拒绝超过账单智能体限额的退款
    let manager_agent = LlmAgentBuilder::new("manager_agent")
        .description("经理，负责审核和批准/拒绝超过 $50 的升级退款请求。必须使用 approve_refund 工具。")
        .instruction(
            "你是一名客服经理。你必须使用 approve_refund 工具来做出决定。\n\n\
             当你收到升级请求时：\n\
             1. 使用 approve_refund，传入 refund_id，对于重复扣款设置 approved=true\n\
             2. 始终附带说明你的决定\n\n\
             你必须调用 approve_refund——不要仅用文本回复。"
        )
        .model(model.clone())
        .tool(Arc::new(ApproveRefund))
        .build()?;

    // 将智能体包装为可调用的工具，以便协调器获取结果
    // 并编排多步骤工作流
    let billing_tool = AgentTool::new(Arc::new(billing_agent)).timeout(Duration::from_secs(30));
    let manager_tool = AgentTool::new(Arc::new(manager_agent)).timeout(Duration::from_secs(30));

    // ── 协调器 ──
    // 使用智能体即工具的方式来编排完整的处理流程
    let coordinator = Arc::new(
        LlmAgentBuilder::new("coordinator")
            .instruction(
                "你通过将任务委派给你的团队来协调客户服务。你绝不直接处理问题——\
                 你始终将问题委派给合适的智能体。\n\n\
                 你的团队（以工具形式调用它们）：\n\
                 - billing_agent：查询账户并发起退款\n\
                 - manager_agent：批准/拒绝超过 $50 的退款\n\n\
                 强制工作流——按顺序执行以下步骤：\n\
                 步骤 1：调用 billing_agent 处理客户的问题\n\
                 步骤 2：如果 billing_agent 提到 'ESCALATION REQUIRED' 或 'pending_approval'，\
                 你必须调用 manager_agent，传入退款详情（refund_id、amount、reason）\n\
                 步骤 3：在 manager_agent 回复后，向客户总结完整的处理结果：\
                 账户查询 → 退款发起 → 经理批准 → 预期时间线。\n\n\
                 重要：对于超过 $50 的退款，你必须同时调用 billing_agent 和 manager_agent。\
                 不要跳过经理步骤。不要在 billing_agent 之后就停止。"
            )
            .model(model)
            .tool(Arc::new(billing_tool))
            .tool(Arc::new(manager_tool))
            .max_iterations(10)
            .build()?
    );

    // ── 会话与运行器 ────────────────────────────────────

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
        agent: coordinator,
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

    // ── 客户交互 ────────────────────────────────────────

    println!("╔══════════════════════════════════════════════════╗");
    println!("║       客户服务 — 升级演示                       ║");
    println!("║  协调器 → 账单智能体 → 经理智能体               ║");
    println!("╚══════════════════════════════════════════════════╝\n");

    // 客户报告账单问题——应触发完整的升级流程：
    // 协调器 → billing_agent（查询 + 退款 → 待审批）→ manager_agent（批准）→ 总结
    println!("👤 客户：我在 3 月 1 日看到我的 Business Plan 被扣了两笔 $79。\
              我的账户是 alex@example.com。请退款重复扣款的那笔并确认已批准。\n");

    let msg = Content::new("user").with_text(
        "I see two charges of $79 on March 1st for my Business Plan. \
             My account is alex@example.com. Please refund the duplicate charge \
             and get it fully approved so I know it's done.",
    );
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, msg)
        .await?;

    print!("🤖 处理结果：");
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
