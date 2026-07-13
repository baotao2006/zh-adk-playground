use adk_core::{SessionId, UserId};
use adk_payments::domain::{
    Cart, CartLine, CommerceActor, CommerceActorRole, CommerceMode, FulfillmentKind,
    FulfillmentSelection, MerchantRef, Money, OrderSnapshot, OrderState, ProtocolDescriptor,
    ProtocolExtensions, ReceiptState, SafeTransactionSummary, TransactionId, TransactionRecord,
    TransactionState,
};
use adk_payments::guardrail::{
    AmountThresholdGuardrail, MerchantAllowlistGuardrail, PaymentPolicySet,
};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

// ── 购物 Agent — 带支付工具的 Agent 化电商 ──
// 一个 LLM agent，可以浏览产品、将商品加入购物车、结账、
// 以及查询交易状态——全部通过 adk-payments 领域模型实现。
//
// 关键概念：
//   - Agent 工具仅返回 `SafeTransactionSummary`（脱敏、对话安全）
//   - 原始支付凭证永远不会出现在工具输出中
//   - 支付护栏强制金额限制和商户白名单
//   - 规范化的交易状态机防止无效状态转换
//
// 此示例使用内存状态模拟购物流程。

// ── 共享状态 ──
struct ShopState {
    cart_items: Vec<CartLine>,
    transactions: HashMap<String, TransactionRecord>,
    policy_set: PaymentPolicySet,
}

static SHOP: std::sync::OnceLock<Arc<Mutex<ShopState>>> = std::sync::OnceLock::new();

fn shop() -> std::result::Result<Arc<Mutex<ShopState>>, serde_json::Value> {
    SHOP.get()
        .cloned()
        .ok_or_else(|| serde_json::json!({ "error": "商店状态未初始化" }))
}

fn lock_shop(
    binding: &Arc<Mutex<ShopState>>,
) -> std::result::Result<std::sync::MutexGuard<'_, ShopState>, serde_json::Value> {
    binding
        .lock()
        .map_err(|e| serde_json::json!({ "error": format!("内部锁错误：{e}") }))
}

// ── 产品目录 ──
fn catalog() -> Vec<(&'static str, &'static str, i64)> {
    vec![
        ("SKU-LAPTOP", "Laptop Pro 16\"", 249_999),
        ("SKU-MOUSE", "Wireless Mouse", 4_999),
        ("SKU-KEYBOARD", "Mechanical Keyboard", 14_999),
        ("SKU-MONITOR", "4K Monitor 27\"", 59_999),
        ("SKU-HEADSET", "Noise-Canceling Headset", 29_999),
    ]
}

// ── 工具 ──

#[derive(Deserialize, JsonSchema)]
struct BrowseArgs {
    /// 可选的搜索词，用于过滤产品
    query: Option<String>,
}

/// 浏览产品目录。返回可用商品及其价格。
#[tool]
async fn browse_products(args: BrowseArgs) -> adk_tool::Result<serde_json::Value> {
    let products: Vec<serde_json::Value> = catalog()
        .iter()
        .filter(|(_, name, _)| {
            args.query
                .as_ref()
                .map_or(true, |q| name.to_lowercase().contains(&q.to_lowercase()))
        })
        .map(|(sku, name, price)| {
            serde_json::json!({
                "sku": sku, "name": name,
                "price": format!("${:.2}", *price as f64 / 100.0)
            })
        })
        .collect();
    Ok(serde_json::json!({ "products": products, "count": products.len() }))
}

#[derive(Deserialize, JsonSchema)]
struct AddToCartArgs {
    /// 要添加的产品 SKU
    sku: String,
    /// 要添加的数量
    quantity: u32,
}

/// 将产品加入购物车。
#[tool]
async fn add_to_cart(args: AddToCartArgs) -> adk_tool::Result<serde_json::Value> {
    let products = catalog();
    let product = products.iter().find(|(s, _, _)| *s == args.sku);
    let Some((sku, name, price)) = product else {
        return Ok(serde_json::json!({ "error": format!("SKU {} 未找到", args.sku) }));
    };

    let line = CartLine {
        line_id: format!("line-{}", args.sku.to_lowercase()),
        merchant_sku: Some(sku.to_string()),
        title: name.to_string(),
        quantity: args.quantity,
        unit_price: Money::new("USD", *price, 2),
        total_price: Money::new("USD", price * args.quantity as i64, 2),
        product_class: Some("electronics".to_string()),
        extensions: ProtocolExtensions::default(),
    };

    let binding = match shop() {
        Ok(b) => b,
        Err(e) => return Ok(e),
    };
    let mut state = match lock_shop(&binding) {
        Ok(g) => g,
        Err(e) => return Ok(e),
    };
    state.cart_items.push(line);

    let total: i64 = state
        .cart_items
        .iter()
        .map(|l| l.total_price.amount_minor)
        .sum();
    let items: Vec<String> = state
        .cart_items
        .iter()
        .map(|l| format!("{} × {}", l.quantity, l.title))
        .collect();

    Ok(serde_json::json!({
        "added": name, "quantity": args.quantity,
        "cart_items": items,
        "cart_total": format!("${:.2}", total as f64 / 100.0)
    }))
}

#[derive(Deserialize, JsonSchema)]
struct CheckoutArgs {
    /// 配送方式："shipping" 或 "digital"
    fulfillment: String,
}

/// 开始结账。创建规范化的交易，运行支付护栏。
#[tool]
async fn checkout(args: CheckoutArgs) -> adk_tool::Result<serde_json::Value> {
    let binding = match shop() {
        Ok(b) => b,
        Err(e) => return Ok(e),
    };
    let mut state = match lock_shop(&binding) {
        Ok(g) => g,
        Err(e) => return Ok(e),
    };

    if state.cart_items.is_empty() {
        return Ok(serde_json::json!({ "error": "购物车为空" }));
    }

    let total: i64 = state
        .cart_items
        .iter()
        .map(|l| l.total_price.amount_minor)
        .sum();
    let cart = Cart {
        cart_id: Some("cart-agent-1".to_string()),
        lines: state.cart_items.clone(),
        subtotal: Some(Money::new("USD", total, 2)),
        adjustments: Vec::new(),
        total: Money::new("USD", total, 2),
        affiliate_attribution: None,
        extensions: ProtocolExtensions::default(),
    };

    let tx_id = format!("tx-{}", chrono::Utc::now().timestamp_millis());
    let mut record = TransactionRecord::new(
        TransactionId::from(tx_id.as_str()),
        CommerceActor {
            actor_id: "shopping-agent".to_string(),
            role: CommerceActorRole::AgentSurface,
            display_name: Some("购物助手".to_string()),
            tenant_id: Some("tenant-demo".to_string()),
            extensions: ProtocolExtensions::default(),
        },
        MerchantRef {
            merchant_id: "merchant-techstore".to_string(),
            legal_name: "TechStore Inc.".to_string(),
            display_name: Some("TechStore".to_string()),
            statement_descriptor: Some("TECHSTORE*ONLINE".to_string()),
            country_code: Some("US".to_string()),
            website: Some("https://techstore.example".to_string()),
            extensions: ProtocolExtensions::default(),
        },
        CommerceMode::HumanPresent,
        cart,
        chrono::Utc::now(),
    );

    // 运行支付护栏
    let protocol = ProtocolDescriptor::acp("2026-01-30");
    let decision = state.policy_set.evaluate(&record, &protocol);

    if decision.is_deny() {
        let reasons: Vec<String> = decision
            .findings()
            .iter()
            .map(|f| f.reason.clone())
            .collect();
        return Ok(serde_json::json!({
            "status": "DENIED",
            "reasons": reasons,
            "transaction_id": tx_id,
        }));
    }

    let escalation = if decision.is_escalate() {
        let reasons: Vec<String> = decision
            .findings()
            .iter()
            .map(|f| f.reason.clone())
            .collect();
        Some(reasons)
    } else {
        None
    };

    // 推进状态机
    record
        .transition_to(TransactionState::Negotiating, chrono::Utc::now())
        .ok();
    record
        .transition_to(TransactionState::AwaitingPaymentMethod, chrono::Utc::now())
        .ok();
    record
        .transition_to(TransactionState::Authorized, chrono::Utc::now())
        .ok();
    record
        .transition_to(TransactionState::Completed, chrono::Utc::now())
        .ok();

    // 附加配送信息
    record.fulfillment = Some(FulfillmentSelection {
        fulfillment_id: "ful-1".to_string(),
        kind: if args.fulfillment == "digital" {
            FulfillmentKind::Digital
        } else {
            FulfillmentKind::Shipping
        },
        label: args.fulfillment.clone(),
        amount: if args.fulfillment == "shipping" {
            Some(Money::new("USD", 999, 2))
        } else {
            None
        },
        destination: None,
        requires_user_selection: false,
        extensions: ProtocolExtensions::default(),
    });

    record.order = Some(OrderSnapshot {
        order_id: Some(format!("order-{}", &tx_id[3..])),
        receipt_id: Some(format!("rcpt-{}", &tx_id[3..])),
        state: OrderState::Completed,
        receipt_state: ReceiptState::Settled,
        extensions: ProtocolExtensions::default(),
    });
    record.recompute_safe_summary();

    let summary = SafeTransactionSummary::from_record(&record);
    state.transactions.insert(tx_id.clone(), record);
    state.cart_items.clear();

    Ok(serde_json::json!({
        "status": "COMPLETED",
        "transaction_id": summary.transaction_id.as_str(),
        "merchant": summary.merchant_name,
        "items": summary.item_titles,
        "total": format!("${:.2}", summary.total.amount_minor as f64 / 100.0),
        "fulfillment": args.fulfillment,
        "escalation_warnings": escalation,
    }))
}

#[derive(Deserialize, JsonSchema)]
struct StatusArgs {
    /// 要查询的交易 ID
    transaction_id: String,
}

/// 查询交易状态。仅返回安全的脱敏摘要。
#[tool]
async fn transaction_status(args: StatusArgs) -> adk_tool::Result<serde_json::Value> {
    let binding = match shop() {
        Ok(b) => b,
        Err(e) => return Ok(e),
    };
    let state = match lock_shop(&binding) {
        Ok(g) => g,
        Err(e) => return Ok(e),
    };
    match state.transactions.get(&args.transaction_id) {
        Some(record) => {
            let summary = SafeTransactionSummary::from_record(record);
            Ok(serde_json::json!({
                "transaction_id": summary.transaction_id.as_str(),
                "merchant": summary.merchant_name,
                "items": summary.item_titles,
                "total": format!("${:.2}", summary.total.amount_minor as f64 / 100.0),
                "state": format!("{:?}", summary.state),
                "order_state": summary.order_state.map(|s| format!("{s:?}")),
                "receipt_state": summary.receipt_state.map(|s| format!("{s:?}")),
                "next_action": summary.next_required_action,
                "protocols": summary.protocol_tags,
            }))
        }
        None => Ok(serde_json::json!({ "error": "交易未找到" })),
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 🛒 购物 Agent — 带支付工具的 Agent 化电商 ===\n");

    // 使用护栏初始化共享状态
    let policy_set = PaymentPolicySet::new()
        .with(AmountThresholdGuardrail::new(Some(50_000), Some(500_000)))
        .with(MerchantAllowlistGuardrail::new(["merchant-techstore"]));

    let _ = SHOP.set(Arc::new(Mutex::new(ShopState {
        cart_items: Vec::new(),
        transactions: HashMap::new(),
        policy_set,
    })));

    println!("  支付护栏配置：");
    println!("    金额：超过 $500 需审核，超过 $5,000 拒绝");
    println!("    商户白名单：[merchant-techstore]\n");

    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    let model = Arc::new(adk_model::deepseek::DeepSeekClient::new(
        adk_model::deepseek::DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("shopping_agent")
            .instruction(
                "你是 TechStore 的购物助手。你帮助用户浏览产品、\
                 将商品加入购物车并完成结账。\n\n\
                 可用工具：\n\
                 - browse_products：搜索产品目录\n\
                 - add_to_cart：按 SKU 和数量添加商品\n\
                 - checkout：完成购买（fulfillment：'shipping' 或 'digital'）\n\
                 - transaction_status：查询已完成交易\n\n\
                 支付护栏会自动强制执行金额限制和商户限制。\
                 如果结账返回 DENIED 或升级警告，请向用户解释。\n\
                 工具输出仅显示安全的脱敏摘要 — 原始支付数据永不暴露。",
            )
            .model(model)
            .tool(Arc::new(BrowseProducts))
            .tool(Arc::new(AddToCart))
            .tool(Arc::new(Checkout))
            .tool(Arc::new(TransactionStatus))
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

    let query = "我想购买一台 Laptop Pro 和一个无线鼠标。请将它们运送给我。";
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

    println!("=== 购物 agent 结账完成！===");
    Ok(())
}
