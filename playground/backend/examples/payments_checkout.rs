use adk_core::{SessionId, UserId};
use adk_payments::domain::{
    Cart, CartLine, CommerceActor, CommerceActorRole, CommerceMode, EvidenceReference,
    FulfillmentKind, FulfillmentSelection, MerchantRef, Money, OrderSnapshot, OrderState,
    ProtocolDescriptor, ProtocolExtensionEnvelope, ProtocolExtensions, ReceiptState,
    SafeTransactionSummary, TransactionId, TransactionRecord, TransactionState,
};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

// ── 结账 Agent — AI 驱动的支付生命周期 ──
// 一个 LLM agent，驱动完整的 ACP 结账生命周期：
//   创建会话 → 更新购物车 → 选择配送方式 → 完成 → 验证状态
//
// 该 agent 通过规范化的 adk-payments 领域模型运行。
// 每个工具仅返回 SafeTransactionSummary — 原始支付制品
// 作为证据存储，永远不会泄露到对话中。
//
// 关键概念：
//   - TransactionRecord 带有强制状态机（Draft → ... → Completed）
//   - 协议扩展在 ACP 和 AP2 之间无损保留
//   - 用于不可变审计线索的证据引用
//   - 最小单位货币计算（无浮点漂移）

// ── 共享交易存储 ──
struct TxStore {
    current: Option<TransactionRecord>,
}

static STORE: std::sync::OnceLock<Arc<Mutex<TxStore>>> = std::sync::OnceLock::new();

fn store() -> std::result::Result<Arc<Mutex<TxStore>>, serde_json::Value> {
    STORE
        .get()
        .cloned()
        .ok_or_else(|| serde_json::json!({ "error": "交易存储未初始化" }))
}

fn lock_store(
    binding: &Arc<Mutex<TxStore>>,
) -> std::result::Result<std::sync::MutexGuard<'_, TxStore>, serde_json::Value> {
    binding
        .lock()
        .map_err(|e| serde_json::json!({ "error": format!("内部锁错误：{e}") }))
}

fn format_money(m: &Money) -> String {
    format!(
        "${:.2} {}",
        m.amount_minor as f64 / 10f64.powi(m.scale as i32),
        m.currency
    )
}

// ── 工具 ──

#[derive(Deserialize, JsonSchema)]
struct CreateSessionArgs {
    /// 此次结账的商户名称
    merchant_name: String,
    /// 逗号分隔的商品列表及数量，例如 "Laptop Pro x1, USB-C Hub x2"
    items: String,
}

/// 创建新的结账会话，包含购物车。返回脱敏的交易摘要。
#[tool]
async fn create_checkout_session(args: CreateSessionArgs) -> adk_tool::Result<serde_json::Value> {
    // 从描述中解析商品
    let mut lines = Vec::new();
    let mut total_minor: i64 = 0;

    let known_prices: HashMap<&str, i64> = HashMap::from([
        ("laptop pro", 249_999),
        ("usb-c hub", 4_999),
        ("wireless mouse", 4_999),
        ("mechanical keyboard", 14_999),
        ("4k monitor", 59_999),
        ("headset", 29_999),
        ("phone case", 1_999),
        ("charger", 3_499),
    ]);

    for (i, segment) in args.items.split(',').enumerate() {
        let segment = segment.trim().to_lowercase();
        let (name, qty) = if let Some(pos) = segment.rfind(" x") {
            let q: u32 = segment[pos + 2..].trim().parse().unwrap_or(1);
            (segment[..pos].trim().to_string(), q)
        } else {
            (segment.clone(), 1)
        };

        let unit_price = known_prices
            .iter()
            .find(|(k, _)| name.contains(*k))
            .map(|(_, v)| *v)
            .unwrap_or(9_999);

        let line_total = unit_price * qty as i64;
        total_minor += line_total;

        lines.push(CartLine {
            line_id: format!("line-{}", i + 1),
            merchant_sku: Some(format!("SKU-{}", i + 1)),
            title: name.clone(),
            quantity: qty,
            unit_price: Money::new("USD", unit_price, 2),
            total_price: Money::new("USD", line_total, 2),
            product_class: Some("electronics".to_string()),
            extensions: ProtocolExtensions::default(),
        });
    }

    let cart = Cart {
        cart_id: Some("cart-checkout-1".to_string()),
        lines,
        subtotal: Some(Money::new("USD", total_minor, 2)),
        adjustments: Vec::new(),
        total: Money::new("USD", total_minor, 2),
        affiliate_attribution: None,
        extensions: ProtocolExtensions::default(),
    };

    let tx_id = format!("tx-{}", chrono::Utc::now().timestamp_millis());
    let mut record = TransactionRecord::new(
        TransactionId::from(tx_id.as_str()),
        CommerceActor {
            actor_id: "checkout-agent".to_string(),
            role: CommerceActorRole::AgentSurface,
            display_name: Some("结账 Agent".to_string()),
            tenant_id: Some("tenant-demo".to_string()),
            extensions: ProtocolExtensions::default(),
        },
        MerchantRef {
            merchant_id: "merchant-1".to_string(),
            legal_name: format!("{} LLC", args.merchant_name),
            display_name: Some(args.merchant_name.clone()),
            statement_descriptor: Some(format!("{}*ONLINE", args.merchant_name.to_uppercase())),
            country_code: Some("US".to_string()),
            website: None,
            extensions: ProtocolExtensions::default(),
        },
        CommerceMode::HumanPresent,
        cart,
        chrono::Utc::now(),
    );

    // 附加 ACP 协议扩展
    record.attach_extension(
        ProtocolExtensionEnvelope::new(ProtocolDescriptor::acp("2026-01-30"))
            .with_field("checkoutMode", serde_json::json!("agent-initiated")),
    );

    // 进入 Negotiating 状态
    record
        .transition_to(TransactionState::Negotiating, chrono::Utc::now())
        .ok();

    let summary = SafeTransactionSummary::from_record(&record);
    let binding = match store() {
        Ok(b) => b,
        Err(e) => return Ok(e),
    };
    let mut guard = match lock_store(&binding) {
        Ok(g) => g,
        Err(e) => return Ok(e),
    };
    guard.current = Some(record);

    Ok(serde_json::json!({
        "status": "SESSION_CREATED",
        "transaction_id": summary.transaction_id.as_str(),
        "merchant": summary.merchant_name,
        "items": summary.item_titles,
        "total": format_money(&summary.total),
        "state": format!("{:?}", summary.state),
        "next_action": summary.next_required_action,
        "protocols": summary.protocol_tags,
    }))
}

#[derive(Deserialize, JsonSchema)]
struct FulfillmentArgs {
    /// 配送方式："shipping"、"digital"、"pickup"
    method: String,
}

/// 选择当前结账会话的配送方式。
#[tool]
async fn select_fulfillment(args: FulfillmentArgs) -> adk_tool::Result<serde_json::Value> {
    let binding = match store() {
        Ok(b) => b,
        Err(e) => return Ok(e),
    };
    let mut s = match lock_store(&binding) {
        Ok(g) => g,
        Err(e) => return Ok(e),
    };
    let Some(record) = s.current.as_mut() else {
        return Ok(serde_json::json!({ "error": "没有活跃的结账会话" }));
    };

    let kind = match args.method.to_lowercase().as_str() {
        "digital" => FulfillmentKind::Digital,
        "pickup" => FulfillmentKind::Pickup,
        _ => FulfillmentKind::Shipping,
    };
    let shipping_cost = match kind {
        FulfillmentKind::Shipping => Some(Money::new("USD", 999, 2)),
        _ => None,
    };

    record.fulfillment = Some(FulfillmentSelection {
        fulfillment_id: "ful-1".to_string(),
        kind: kind.clone(),
        label: args.method.clone(),
        amount: shipping_cost.clone(),
        destination: None,
        requires_user_selection: false,
        extensions: ProtocolExtensions::default(),
    });

    // 进入等待支付状态
    record
        .transition_to(TransactionState::AwaitingPaymentMethod, chrono::Utc::now())
        .ok();

    let summary = SafeTransactionSummary::from_record(record);
    Ok(serde_json::json!({
        "status": "FULFILLMENT_SELECTED",
        "method": args.method,
        "shipping_cost": shipping_cost.as_ref().map(|m| format_money(m)),
        "state": format!("{:?}", summary.state),
        "next_action": summary.next_required_action,
    }))
}

#[derive(Deserialize, JsonSchema)]
struct CompleteArgs {
    /// 支付方式提示："card"、"delegated"、"wallet"
    payment_method: String,
}

/// 完成结账 — 授权并最终确定交易。
#[tool]
async fn complete_checkout(args: CompleteArgs) -> adk_tool::Result<serde_json::Value> {
    let binding = match store() {
        Ok(b) => b,
        Err(e) => return Ok(e),
    };
    let mut s = match lock_store(&binding) {
        Ok(g) => g,
        Err(e) => return Ok(e),
    };
    let Some(record) = s.current.as_mut() else {
        return Ok(serde_json::json!({ "error": "没有活跃的结账会话" }));
    };

    // 授权
    record
        .transition_to(TransactionState::Authorized, chrono::Utc::now())
        .ok();

    // 附加证据引用（模拟支付收据）
    record.attach_evidence_ref(EvidenceReference {
        evidence_id: format!("ev-pay-{}", chrono::Utc::now().timestamp_millis()),
        protocol: ProtocolDescriptor::acp("2026-01-30"),
        artifact_kind: "payment_authorization".to_string(),
        digest: Some("sha256:a1b2c3d4e5f6...".to_string()),
    });

    // 完成
    record
        .transition_to(TransactionState::Completed, chrono::Utc::now())
        .ok();

    // 附加订单信息
    let tx_id = record.transaction_id.as_str().to_string();
    record.order = Some(OrderSnapshot {
        order_id: Some(format!("order-{}", &tx_id)),
        receipt_id: Some(format!("rcpt-{}", &tx_id)),
        state: OrderState::Completed,
        receipt_state: ReceiptState::Settled,
        extensions: ProtocolExtensions::default(),
    });
    record.recompute_safe_summary();

    let summary = SafeTransactionSummary::from_record(record);
    Ok(serde_json::json!({
        "status": "COMPLETED",
        "transaction_id": summary.transaction_id.as_str(),
        "merchant": summary.merchant_name,
        "items": summary.item_titles,
        "total": format_money(&summary.total),
        "payment_method": args.payment_method,
        "order_state": summary.order_state.map(|s| format!("{s:?}")),
        "receipt_state": summary.receipt_state.map(|s| format!("{s:?}")),
        "evidence_count": record.evidence_refs.len(),
        "note": "原始支付制品作为证据存储，不在对话中",
    }))
}

#[derive(Deserialize, JsonSchema)]
struct StatusArgs {
    /// 关于当前交易的任何问题
    question: String,
}

/// 检查当前交易状态和摘要。
#[tool]
async fn check_status(_args: StatusArgs) -> adk_tool::Result<serde_json::Value> {
    let binding = match store() {
        Ok(b) => b,
        Err(e) => return Ok(e),
    };
    let s = match lock_store(&binding) {
        Ok(g) => g,
        Err(e) => return Ok(e),
    };
    let Some(record) = s.current.as_ref() else {
        return Ok(serde_json::json!({ "error": "没有活跃的结账会话" }));
    };

    let summary = SafeTransactionSummary::from_record(record);
    Ok(serde_json::json!({
        "transaction_id": summary.transaction_id.as_str(),
        "merchant": summary.merchant_name,
        "items": summary.item_titles,
        "total": format_money(&summary.total),
        "state": format!("{:?}", summary.state),
        "order_state": summary.order_state.map(|s| format!("{s:?}")),
        "receipt_state": summary.receipt_state.map(|s| format!("{s:?}")),
        "next_action": summary.next_required_action,
        "protocols": summary.protocol_tags,
        "evidence_refs": record.evidence_refs.len(),
        "transcript_summary": summary.transcript_text(),
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 💳 结账 Agent — AI 驱动的支付生命周期 ===\n");

    let _ = STORE.set(Arc::new(Mutex::new(TxStore { current: None })));

    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    let model = Arc::new(adk_model::deepseek::DeepSeekClient::new(
        adk_model::deepseek::DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("checkout_agent")
            .instruction(
                "你是一名结账 agent，驱动完整的支付生命周期。\n\n\
                 你的工具：\n\
                 - create_checkout_session：使用商户和商品启动新结账\n\
                 - select_fulfillment：选择配送、数字或自提方式\n\
                 - complete_checkout：授权并最终确定支付\n\
                 - check_status：查看当前交易摘要\n\n\
                 逐步完成完整的结账流程：\n\
                 1. 使用所请求的商品创建结账会话\n\
                 2. 选择适当的配送方式\n\
                 3. 使用支付方式完成结账\n\
                 4. 验证最终交易状态\n\n\
                 每一步之后，简要说明发生的情况和当前状态。\n\
                 工具输出仅显示安全的脱敏摘要 — 原始支付凭证\
                 和授权令牌作为证据制品存储，绝不会出现在对话中。",
            )
            .model(model)
            .tool(Arc::new(CreateCheckoutSession))
            .tool(Arc::new(SelectFulfillment))
            .tool(Arc::new(CompleteCheckout))
            .tool(Arc::new(CheckStatus))
            .build()?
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

    let query = "我想从 TechStore 购买一台 Laptop Pro 和 2 个 USB-C Hub。\
                 请运送给我，用卡支付。";
    println!("  **用户：**{query}\n");
    print!("  **Agent：**");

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

    println!("=== 结账生命周期完成！===");
    Ok(())
}
