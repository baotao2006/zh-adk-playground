use adk_guardrail::Severity;
use adk_payments::domain::{
    Cart, CartLine, CommerceActor, CommerceActorRole, CommerceMode, EvidenceReference, MerchantRef,
    Money, ProtocolDescriptor, ProtocolExtensions, TransactionId, TransactionRecord,
};
use adk_payments::guardrail::{
    redact_payment_text, redact_payment_value, AmountThresholdGuardrail,
    MerchantAllowlistGuardrail, PaymentPolicyGuardrail, PaymentPolicySet,
    SensitivePaymentDataGuardrail,
};
use chrono::{TimeZone, Utc};

// ── 支付护栏 — 策略执行与数据脱敏 ──
// ADK-Rust 在任何支付持久化之前强制执行电商特定的护栏。
//
// 关键概念：
//   - `AmountThresholdGuardrail` — 交易总额的软审核 + 硬限制
//   - `MerchantAllowlistGuardrail` — 将支付限制在批准的商户
//   - `PaymentPolicySet` — 有序评估，deny > escalate > allow
//   - `SensitivePaymentDataGuardrail` — 脱敏卡号、CVC、账单 PII
//   - `redact_payment_text` / `redact_payment_value` — 独立脱敏辅助函数
//
// 无需 LLM — 这直接演示策略引擎。

fn make_record(merchant_id: &str, merchant_name: &str, amount_minor: i64) -> TransactionRecord {
    TransactionRecord::new(
        TransactionId::from(format!("tx-{merchant_id}").as_str()),
        CommerceActor {
            actor_id: "shopper-agent".to_string(),
            role: CommerceActorRole::AgentSurface,
            display_name: Some("购物助手".to_string()),
            tenant_id: Some("tenant-1".to_string()),
            extensions: ProtocolExtensions::default(),
        },
        MerchantRef {
            merchant_id: merchant_id.to_string(),
            legal_name: merchant_name.to_string(),
            display_name: Some(merchant_name.to_string()),
            statement_descriptor: None,
            country_code: Some("US".to_string()),
            website: None,
            extensions: ProtocolExtensions::default(),
        },
        CommerceMode::HumanPresent,
        Cart {
            cart_id: Some("cart-1".to_string()),
            lines: vec![CartLine {
                line_id: "line-1".to_string(),
                merchant_sku: Some("sku-1".to_string()),
                title: "购买".to_string(),
                quantity: 1,
                unit_price: Money::new("USD", amount_minor, 2),
                total_price: Money::new("USD", amount_minor, 2),
                product_class: None,
                extensions: ProtocolExtensions::default(),
            }],
            subtotal: Some(Money::new("USD", amount_minor, 2)),
            adjustments: Vec::new(),
            total: Money::new("USD", amount_minor, 2),
            affiliate_attribution: None,
            extensions: ProtocolExtensions::default(),
        },
        Utc.with_ymd_and_hms(2026, 3, 23, 12, 0, 0)
            .single()
            .expect("有效的常量日期"),
    )
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 🛡️ 支付护栏 — 策略执行与数据脱敏 ===\n");

    let protocol = ProtocolDescriptor::acp("2026-01-30");

    // ── 1. 金额阈值护栏 ──
    println!("── 1. 金额阈值护栏 ──\n");

    let amount_guard = AmountThresholdGuardrail::new(
        Some(10_000),  // $100.00 审核阈值
        Some(100_000), // $1,000.00 硬性限制
    );

    let test_amounts = [
        ("小额购买", 5_000),   // $50.00
        ("中额购买", 25_000), // $250.00
        ("大额购买", 150_000), // $1,500.00
    ];

    for (label, amount) in &test_amounts {
        let record = make_record("merchant-1", "TechStore", *amount);
        let decision = amount_guard.evaluate(&record, &protocol);
        let dollars = *amount as f64 / 100.0;
        let icon = if decision.is_allow() {
            "✓"
        } else if decision.is_escalate() {
            "⚠"
        } else {
            "✗"
        };
        let status = if decision.is_allow() {
            "ALLOW".to_string()
        } else if decision.is_escalate() {
            format!("ESCALATE — {}", decision.findings()[0].reason)
        } else {
            format!("DENY — {}", decision.findings()[0].reason)
        };
        println!("  {icon} {label}（${dollars:.2}）：{status}");
    }
    println!();

    // ── 2. 商户白名单护栏 ──
    println!("── 2. 商户白名单护栏 ──\n");

    let merchant_guard =
        MerchantAllowlistGuardrail::new(["merchant-approved-1", "merchant-approved-2"]);

    let merchants = [
        ("merchant-approved-1", "批准商店"),
        ("merchant-blocked-99", "被阻止商店"),
    ];

    for (id, name) in &merchants {
        let record = make_record(id, name, 5_000);
        let decision = merchant_guard.evaluate(&record, &protocol);
        let icon = if decision.is_allow() { "✓" } else { "✗" };
        let status = if decision.is_allow() {
            "ALLOW".to_string()
        } else {
            format!("DENY — {}", decision.findings()[0].reason)
        };
        println!("  {icon} {name}（{id}）：{status}");
    }
    println!();

    // ── 3. 组合策略集（deny > escalate > allow） ──
    println!("── 3. 组合策略集 — 拒绝优先 ──\n");

    let policy_set = PaymentPolicySet::new()
        .with(AmountThresholdGuardrail::new(Some(10_000), Some(100_000)))
        .with(MerchantAllowlistGuardrail::new(["merchant-approved-1"]));

    let scenarios = [
        (
            "批准+小额",
            "merchant-approved-1",
            "批准商店",
            5_000,
        ),
        (
            "批准+中额",
            "merchant-approved-1",
            "批准商店",
            25_000,
        ),
        (
            "批准+巨额",
            "merchant-approved-1",
            "批准商店",
            150_000,
        ),
        (
            "阻止+小额",
            "merchant-blocked-99",
            "被阻止商店",
            5_000,
        ),
        (
            "阻止+巨额",
            "merchant-blocked-99",
            "被阻止商店",
            150_000,
        ),
    ];

    for (label, id, name, amount) in &scenarios {
        let record = make_record(id, name, *amount);
        let decision = policy_set.evaluate(&record, &protocol);
        let dollars = *amount as f64 / 100.0;
        let icon = if decision.is_allow() {
            "✓"
        } else if decision.is_escalate() {
            "⚠"
        } else {
            "✗"
        };
        let status = if decision.is_allow() {
            "ALLOW".to_string()
        } else {
            let findings: Vec<String> = decision
                .findings()
                .iter()
                .map(|f| format!("[{}] {}", f.guardrail, f.reason))
                .collect();
            let kind = if decision.is_deny() {
                "DENY"
            } else {
                "ESCALATE"
            };
            format!("{kind} — {}", findings.join("; "))
        };
        println!("  {icon} {label:<20}（${dollars:.2}）：{status}");
    }

    println!(
        "\n  严重级别排序：{:?} < {:?} < {:?} < {:?}",
        Severity::Low,
        Severity::Medium,
        Severity::High,
        Severity::Critical
    );
    println!();

    // ── 4. 敏感数据脱敏 ──
    println!("── 4. 敏感支付数据脱敏 ──\n");

    let redactor = SensitivePaymentDataGuardrail::new();

    let sensitive_texts = [
        "卡号：4111111111111111，CVC：123，有效期：12/28",
        "支付令牌：sk_live_abc123def456，账单地址：123 Main St, Springfield IL 62701",
        "交易已授权，卡号 5500000000000004",
    ];

    for text in &sensitive_texts {
        let redacted = redactor.redact_text(text);
        println!("  原文：    {text}");
        println!("  脱敏后：  {redacted}\n");
    }

    // 独立辅助函数
    println!("  独立脱敏辅助函数：");
    let card_text = "请用 4242424242424242 支付";
    println!(
        "    redact_payment_text：\"{}\"",
        redact_payment_text(card_text)
    );

    let json_val = serde_json::json!({
        "card_number": "4111111111111111",
        "amount": 2500,
        "cvc": "456"
    });
    let redacted_val = redact_payment_value(&json_val);
    println!(
        "    redact_payment_value：{}\n",
        serde_json::to_string_pretty(&redacted_val)?
    );

    // ── 5. 证据引用（不可变审计线索） ──
    println!("── 5. 证据引用 — 不可变审计线索 ──\n");

    let mut record = make_record("merchant-approved-1", "TechStore", 50_000);

    let evidence = EvidenceReference {
        evidence_id: "ev-checkout-001".to_string(),
        protocol: ProtocolDescriptor::acp("2026-01-30"),
        artifact_kind: "checkout_session".to_string(),
        digest: Some("sha256:a1b2c3d4e5f6".to_string()),
    };
    record.attach_evidence_ref(evidence);

    let evidence2 = EvidenceReference {
        evidence_id: "ev-receipt-001".to_string(),
        protocol: ProtocolDescriptor::acp("2026-01-30"),
        artifact_kind: "payment_receipt".to_string(),
        digest: Some("sha256:f6e5d4c3b2a1".to_string()),
    };
    record.attach_evidence_ref(evidence2);

    println!(
        "  已附加 {} 个证据引用：",
        record.evidence_refs.len()
    );
    for ev in &record.evidence_refs {
        println!(
            "    {} — {}（{}）",
            ev.evidence_id,
            ev.artifact_kind,
            ev.digest.as_deref().unwrap_or("none")
        );
    }
    println!("  原始制品存储在 adk-artifact 中，不在 Agent 对话记录中");
    println!("  仅 SafeTransactionSummary 出现在对话中\n");

    println!("=== 所有支付护栏检查通过！===");
    Ok(())
}
