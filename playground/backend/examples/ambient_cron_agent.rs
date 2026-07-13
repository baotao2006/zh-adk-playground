//! Ambient Cron Agent 示例
//!
//! 演示使用 CronTrigger 和真实 LLM 集成的 **Ambient Agent**。
//! 该代理包装了一个由 Gemini 驱动的励志语录生成器，并包含完整的生命周期
//! 控制（启动 → 暂停 → 恢复 → 停止）。
//!
//! 为演示目的，CronTrigger 每 2 秒触发一次。Ambient Agent 生命周期完整演示：
//!   - 启动 ambient agent → 状态: Running
//!   - 观察触发事件（3-4 次触发）
//!   - 暂停 → 状态: Paused（触发事件被缓冲）
//!   - 恢复 → 状态: Running（触发事件恢复处理）
//!   - 停止 → 状态: Stopped
//!
//! 注意：当前的 `AmbientAgent` 实现仅记录触发事件，尚未通过 Runner 调用代理
//! （需要 Runner 引用）。此示例演示事件源模式和生命周期管理。
//!
//! # 用法
//!
//! ```bash
//! cargo run --manifest-path examples/ambient_cron_agent/Cargo.toml
//! ```
//!
//! 无需 API 密钥，因为 ambient agent 当前仅记录触发事件而不调用 LLM。
//! 如果设置了 `GOOGLE_API_KEY`，示例会提示该代理*将在*完整生产环境中被调用。

use std::sync::Arc;

use adk_agent::{AmbientAgent, AmbientAgentStatus, CronTrigger, LlmAgentBuilder};
use adk_core::Agent;
// use adk_model::GeminiModel;
use tracing_subscriber::EnvFilter;

// ─── 常量 ──────────────────────────────────────────────────────────────────────

const MODEL_NAME: &str = "gemini-2.5-flash";

// ─── 辅助函数 ──────────────────────────────────────────────────────────────────

fn api_key() -> Option<String> {
    std::env::var("GOOGLE_API_KEY")
        .ok()
        .or_else(|| std::env::var("GEMINI_API_KEY").ok())
        .filter(|key| !key.trim().is_empty())
}

fn print_banner() {
    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║       Ambient Cron Agent — 事件驱动型后台代理                   ║");
    println!("║                                                              ║");
    println!("║  演示: CronTrigger, AmbientAgent 生命周期                      ║");
    println!("║  模式: start → observe → pause → resume → stop               ║");
    println!("╚══════════════════════════════════════════════════════════════╝");
    println!();
}

fn print_section(title: &str) {
    println!("\n┌─────────────────────────────────────────────────────────────┐");
    println!("│ {title:<60}│");
    println!("└─────────────────────────────────────────────────────────────┘");
}

fn status_emoji(status: AmbientAgentStatus) -> &'static str {
    match status {
        AmbientAgentStatus::Running => "🟢",
        AmbientAgentStatus::Paused => "🟡",
        AmbientAgentStatus::Stopped => "🔴",
    }
}

// ─── 入口点 ────────────────────────────────────────────────────────────────────

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    // tracing_subscriber::fmt()
    //     .with_env_filter(
    //         EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
    //     )
    //     .with_target(false)
    //     .init();

    print_banner();

    // ─── 步骤 1: 创建底层 LlmAgent ─────────────────────────────────────────
    print_section("步骤 1: 创建由 Gemini 驱动的语录代理");

    let has_key = api_key().is_some();

    // AmbientAgent 需要一个 Arc<dyn Agent>。如果密钥可用则构建真实的 Gemini 代理；
    // 否则使用占位密钥（在此演示中代理实际上不会通过 Runner 被调用——只有触发事件会触发）。
    let key = api_key().unwrap_or_else(|| "not-set".to_string());

    if has_key {
        println!("  🔑 检测到 GOOGLE_API_KEY — 正在构建真实 Gemini 代理");
        println!("  📡 模型: {MODEL_NAME}");
    } else {
        println!("  ℹ️  未设置 GOOGLE_API_KEY — 使用占位密钥创建代理");
        println!("  💡 设置 GOOGLE_API_KEY 以启用真实 LLM 调用");
        println!("  💡 无需密钥即可运行触发器/生命周期演示");
    }

    // let model = Arc::new(GeminiModel::new(&key, MODEL_NAME)?);
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(adk_model::deepseek::DeepSeekClient::new(
        adk_model::deepseek::DeepSeekConfig::v4_flash(&key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);
    
    let agent: Arc<dyn Agent> = Arc::new(
        LlmAgentBuilder::new("motivational-quote-generator")
            .model(model)
            .instruction(
                "你是一个励志语录生成器。每次被调用时，回复一条独特的励志名言。\
                 保持简短——最多一到两句话。不要重复引用。",
            )
            .build()?,
    );

    println!("  ✓ 代理已创建: \"{}\"", agent.name());

    // ─── 步骤 2: 创建 CronTrigger ─────────────────────────────────────────
    print_section("步骤 2: 创建 CronTrigger（每 2 秒）");

    let trigger = CronTrigger::new("*/2 * * * * *")?;
    println!("  ✓ CronTrigger 已创建: \"*/2 * * * * *\"（每 2 秒触发一次）");
    println!("  📋 生产环境示例: \"0 9 * * *\"（每天上午 9 点），\"0 */6 * * *\"（每 6 小时）");

    // ─── 步骤 3: 创建 AmbientAgent ────────────────────────────────────────
    print_section("步骤 3: 创建 AmbientAgent");

    let mut ambient = AmbientAgent::new(agent, Arc::new(trigger));
    let status = ambient.status().await;
    println!(
        "  ✓ AmbientAgent 已创建（初始状态: {} {:?}）",
        status_emoji(status),
        status
    );

    // ─── 步骤 4: 启动 — 观察触发器事件 ──────────────────────────────────
    print_section("步骤 4: 启动 ambient agent（观察约 3 次触发）");

    ambient.start().await?;
    let status = ambient.status().await;
    println!(
        "  ✓ 代理已启动（状态: {} {:?}）",
        status_emoji(status),
        status
    );

    if has_key {
        println!("  📡 使用真实模型时，每次触发都会调用 LLM");
    } else {
        println!("  📋 触发事件已记录（请查看上方的 tracing 输出）");
    }

    println!("  ⏳ 休眠 7 秒以观察触发事件...");
    tokio::time::sleep(tokio::time::Duration::from_secs(7)).await;
    println!("  ✓ 约 3 次触发应已发生（请查看上方的 INFO 日志）");

    // ─── 步骤 5: 暂停 ──────────────────────────────────────────────────────
    print_section("步骤 5: 暂停 ambient agent");

    ambient.pause().await?;
    let status = ambient.status().await;
    println!(
        "  ✓ 代理已暂停（状态: {} {:?}）",
        status_emoji(status),
        status
    );
    println!("  📋 订阅仍存活但事件被缓冲，不进行处理");

    println!("  ⏳ 暂停状态下休眠 4 秒（不处理任何触发）...");
    tokio::time::sleep(tokio::time::Duration::from_secs(4)).await;
    println!("  ✓ 暂停期间未处理任何触发");

    // ─── 步骤 6: 恢复 ──────────────────────────────────────────────────────
    print_section("步骤 6: 恢复 ambient agent");

    ambient.resume().await?;
    let status = ambient.status().await;
    println!(
        "  ✓ 代理已恢复（状态: {} {:?}）",
        status_emoji(status),
        status
    );

    println!("  ⏳ 休眠 5 秒以观察恢复后的触发事件...");
    tokio::time::sleep(tokio::time::Duration::from_secs(5)).await;
    println!("  ✓ 约 2 次触发应已发生");

    // ─── 步骤 7: 停止 ──────────────────────────────────────────────────────
    print_section("步骤 7: 停止 ambient agent");

    ambient.stop().await?;
    let status = ambient.status().await;
    println!(
        "  ✓ 代理已停止（状态: {} {:?}）",
        status_emoji(status),
        status
    );
    println!("  📋 后台任务已取消，资源已清理");

    // ─── 总结 ────────────────────────────────────────────────────────────────
    print_section("生命周期总结");

    println!("  ┌──────────────────────────────────────────────────────┐");
    println!("  │  🔴 已停止  →  start()  →  🟢 运行中               │");
    println!("  │  🟢 运行中  →  pause()  →  🟡 已暂停               │");
    println!("  │  🟡 已暂停  →  resume() →  🟢 运行中               │");
    println!("  │  🟢 运行中  →  stop()   →  🔴 已停止               │");
    println!("  └──────────────────────────────────────────────────────┘");
    println!();
    println!("  Ambient Agent 适用于:");
    println!("    • 定时任务（基于 cron 的报告、摘要、提醒）");
    println!("    • 事件驱动处理（Webhook、文件监听）");
    println!("    • 后台监控与自动化");
    println!();
    println!("  可用触发器:");
    println!("    • CronTrigger     — 基于时间的调度");
    println!("    • WebhookTrigger  — HTTP POST 事件");
    println!("    • FileWatchTrigger — 文件系统变更事件");
    println!();

    Ok(())
}
