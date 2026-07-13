// Gemini Live — 通过会话恢复实现上下文变更
//
// 演示 Gemini Live 中会话内的上下文变更。
// 与 OpenAI（使用 session.update）不同，Gemini 使用会话恢复机制——
// runner 以透明的方式使用新配置重新建立连接。
//
// 阶段 1：技术支持 Agent，带有账户查找工具
// 阶段 2：切换为账单 Agent，带有发票工具
// 与 OpenAI 使用相同的 API——RealtimeRunner 处理底层差异。
//
// 需要：GOOGLE_API_KEY

use adk_realtime::config::{RealtimeConfig, SessionUpdateConfig, ToolDefinition};
use adk_realtime::events::ServerEvent;
use adk_realtime::runner::{FnToolHandler, RealtimeRunner};
use serde_json::json;
use std::sync::Arc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key = std::env::var("GOOGLE_API_KEY")?;

    println!("=== Gemini Live — 上下文变更（会话恢复） ===\n");

    let backend = adk_realtime::gemini::GeminiLiveBackend::studio(&api_key);
    let model = adk_realtime::gemini::GeminiRealtimeModel::new(
        backend,
        "gemini-2.0-flash-live-001",
    );

    // ── 阶段 1：技术支持 Agent ──
    let lookup_tool = ToolDefinition::new("lookup_account")
        .with_description("根据客户 ID 查询客户账户")
        .with_parameters(json!({
            "type": "object",
            "properties": {
                "account_id": { "type": "string", "description": "客户账户 ID" }
            },
            "required": ["account_id"]
        }));

    let runner = RealtimeRunner::builder()
        .model(Arc::new(model))
        .config(
            RealtimeConfig::default()
                .with_instruction(
                    "你是一名技术支持代理。帮助用户排查问题。\
                     当用户提到账户时，使用 lookup_account 工具。回答保持简洁——2-3 句话。",
                )
                .with_modalities(vec!["text".to_string()]),
        )
        .tool(
            lookup_tool,
            FnToolHandler::new(|call| {
                let id = call.arguments["account_id"].as_str().unwrap_or("?");
                println!("  🔍 lookup_account(\"{}\")", id);
                Ok(json!({
                    "account_id": id,
                    "plan": "premium",
                    "status": "active",
                    "open_tickets": 2,
                    "last_login": "2026-03-28"
                }))
            }),
        )
        .build()?;

    println!("📡 正在连接 Gemini Live...");
    runner.connect().await?;
    println!("✅ 已连接 — 阶段 1：技术支持\n");

    // 询问账户信息
    let q1 = "我的账户 ABC-123 遇到问题了，你能帮我查一下吗？";
    println!("👤 用户: {}\n", q1);
    runner.send_text(q1).await?;
    runner.create_response().await?;

    let r1 = collect_response(&runner).await;
    println!("🤖 支持回复: {}\n", r1);

    // ── 阶段 2：切换为账单 Agent ──
    println!("── 切换到账单代理（会话恢复）──\n");

    let invoice_tool = ToolDefinition::new("get_invoice")
        .with_description("根据发票编号查询发票")
        .with_parameters(json!({
            "type": "object",
            "properties": {
                "invoice_number": { "type": "string", "description": "发票编号" }
            },
            "required": ["invoice_number"]
        }));

    let update = SessionUpdateConfig(
        RealtimeConfig::default()
            .with_instruction(
                "你是一名账单专员。帮助用户处理发票和付款事宜。\
                 当用户询问发票时，使用 get_invoice 工具。回答中数字要准确。2-3 句话。",
            )
            .with_tools(vec![invoice_tool]),
    );

    match runner.update_session(update).await {
        Ok(()) => println!("✅ 上下文已更新 — 阶段 2：账单 Agent\n"),
        Err(e) => println!("⚠️ 上下文更新失败: {} — 继续使用原始配置\n", e),
    }

    // 询问发票信息
    let q2 = "能帮我查一下发票 INV-2026-0042 吗？";
    println!("👤 用户: {}\n", q2);
    runner.send_text(q2).await?;
    runner.create_response().await?;

    let r2 = collect_response(&runner).await;
    println!("🤖 账单回复: {}\n", r2);

    runner.close().await?;

    println!("=== 上下文变更特性 ===");
    println!("• Gemini 使用会话恢复（以新配置重新连接）");
    println!("• OpenAI 使用原地 session.update——通过 RealtimeRunner 使用相同 API");
    println!("• 工具原子性切换（lookup_account → get_invoice）");
    println!("• 角色设定和指令变更，对话上下文不丢失");
    println!("• RealtimeRunner 抽象了各提供商的差异");
    Ok(())
}

async fn collect_response(runner: &RealtimeRunner) -> String {
    let mut text = String::new();
    let mut count = 0;
    while let Some(event) = runner.next_event().await {
        count += 1;
        match event {
            Ok(ServerEvent::TextDelta { delta, .. }) => text.push_str(&delta),
            Ok(ServerEvent::TranscriptDelta { delta, .. }) => text.push_str(&delta),
            Ok(ServerEvent::ResponseDone { .. }) => break,
            Ok(ServerEvent::FunctionCallDone { .. }) => {}
            Ok(ServerEvent::Error { error, .. }) => {
                text = format!("错误: {}", error.message);
                break;
            }
            Err(e) => {
                text = format!("流错误: {}", e);
                break;
            }
            _ => {}
        }
        if count > 300 { break; }
    }
    text
}
