//! # DeepSeek V4 示例
//!
//! 演示 ADK-Rust 中的 DeepSeek V4 API 特性：
//!
//! 1. **V4 Flash** — 快速推理，无思维链
//! 2. **V4 Pro 带思维链** — `high` 推理强度的思维链推理
//! 3. **V4 Pro 最大推理强度** — 针对难题的最深推理
//! 4. **思维链 + 工具调用** — 带函数调用的推理
//! 5. **思维链开关** — 在 V4 模型上显式禁用思维链
//! 6. **多轮对话带思维链** — 跨对话轮次的推理
//! 7. **遗留向后兼容** — 旧的 `deepseek-chat` 仍然可用
//!
//! ## V4 最佳实践
//!
//! - 对于快速、成本高效的任务使用 `v4_flash`（默认无思维链）
//! - 对于标准推理使用 `v4_pro` 配合 `ReasoningEffort::High`
//! - 对于复杂的智能体任务使用 `v4_pro` 配合 `ReasoningEffort::Max`
//! - 在思维链模式下，`temperature`/`top_p` 会被 API 静默忽略
//! - 当思维链期间发生工具调用时，`reasoning_content` 会自动通过 ADK 的事件系统跨轮次保留
//!
//! ## 运行
//!
//! ```bash
//! cd examples/deepseek_v4
//! cp .env.example .env   # 添加你的 DEEPSEEK_API_KEY
//! cargo run
//! ```

use std::sync::Arc;

use adk_agent::LlmAgentBuilder;
use adk_core::{Agent, Content, Llm};
use adk_model::deepseek::{DeepSeekClient, DeepSeekConfig, ReasoningEffort, ThinkingMode};
use adk_runner::Runner;
use adk_session::{CreateRequest, InMemorySessionService, SessionService};
use adk_tool::{tool, AdkError};
use futures::StreamExt;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use tracing_subscriber::EnvFilter;

fn preview_chars(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let preview: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{preview}...")
    } else {
        preview
    }
}

// ---------------------------------------------------------------------------
// 智能体工具
// ---------------------------------------------------------------------------

#[derive(Deserialize, JsonSchema)]
struct CalculateArgs {
    /// 要计算的数学表达式（例如 "2 + 2"、"sqrt(144)"）
    expression: String,
}

/// 计算数学表达式并返回结果。
#[tool]
async fn calculate(args: CalculateArgs) -> Result<Value, AdkError> {
    // 简单求值用于演示——生产环境应使用正确的数学解析器
    let result = match args.expression.trim() {
        "2^10" => "1024",
        "sqrt(144)" => "12",
        "15 * 23" => "345",
        "factorial(7)" => "5040",
        "2^32" => "4294967296",
        expr => {
            return Ok(json!({
                "error": format!("无法计算: {expr}"),
                "hint": "支持的表达式: 2^10, sqrt(144), 15*23, factorial(7), 2^32"
            }));
        }
    };
    Ok(json!({ "expression": args.expression, "result": result }))
}

#[derive(Deserialize, JsonSchema)]
struct LookupArgs {
    /// 要查询的主题
    topic: String,
}

/// 查询某个主题的事实。
#[tool]
async fn lookup_fact(args: LookupArgs) -> Result<Value, AdkError> {
    let fact = match args.topic.to_lowercase().as_str() {
        t if t.contains("mars") => "火星拥有太阳系中最高的火山：奥林匹斯山，高 21.9 公里。",
        t if t.contains("ocean") => "马里亚纳海沟是海洋中最深点，深度 10,994 米。",
        t if t.contains("light") => "光在真空中的传播速度为 299,792,458 米/秒。",
        t if t.contains("dna") => "任何两个人之间的 DNA 约有 99.9% 是相同的。",
        _ => "未找到该主题的具体事实。",
    };
    Ok(json!({ "topic": args.topic, "fact": fact }))
}

// ---------------------------------------------------------------------------
// 辅助函数：运行智能体并打印响应
// ---------------------------------------------------------------------------

async fn run_and_print(
    runner: &Runner,
    session_service: &Arc<InMemorySessionService>,
    session_id: &str,
    input: &str,
) -> anyhow::Result<()> {
    // 如果会话不存在则创建
    let _ = session_service
        .create(CreateRequest {
            app_name: "deepseek-v4-demo".into(),
            user_id: "user".into(),
            session_id: Some(session_id.into()),
            state: Default::default(),
        })
        .await;

    let content = Content::new("user").with_text(input);
    let mut stream = runner.run_str("user", session_id, content).await?;

    let mut saw_thinking = false;
    let mut full_text = String::new();

    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = event.content() {
            for part in &content.parts {
                match part {
                    adk_core::Part::Thinking { thinking, .. } => {
                        if !saw_thinking {
                            print!("  💭 思维链：");
                            saw_thinking = true;
                        }
                        // 展示推理输出的简洁、字符安全预览。
                        let preview = preview_chars(thinking, 120);
                        print!("{preview}");
                    }
                    adk_core::Part::Text { text } => {
                        full_text.push_str(text);
                    }
                    adk_core::Part::FunctionCall { name, args, .. } => {
                        println!("  🔧 工具调用：{name}({args})");
                    }
                    _ => {}
                }
            }
        }
    }

    if saw_thinking {
        println!();
    }
    // 截断长响应
    let display = preview_chars(&full_text, 300);
    if !display.is_empty() {
        println!("  📝 响应：{display}");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 辅助函数：从模型 + 可选工具构建运行器
// ---------------------------------------------------------------------------

fn build_runner(
    model: Arc<dyn Llm>,
    name: &str,
    instruction: &str,
    tools: bool,
    session_service: Arc<InMemorySessionService>,
) -> anyhow::Result<Runner> {
    let mut builder = LlmAgentBuilder::new(name)
        .description("DeepSeek V4 演示智能体")
        .model(model)
        .instruction(instruction);

    if tools {
        builder = builder
            .tool(Arc::new(Calculate))
            .tool(Arc::new(LookupFact));
    }

    let agent = builder.build()?;

    Ok(Runner::builder()
        .app_name("deepseek-v4-demo")
        .agent(Arc::new(agent) as Arc<dyn Agent>)
        .session_service(session_service)
        .build()?)
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    // tracing_subscriber::fmt()
    //     .with_env_filter(
    //         EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
    //     )
    //     .init();

    let api_key =
        std::env::var("DEEPSEEK_API_KEY").expect("必须设置 DEEPSEEK_API_KEY——参见 .env.example");

    println!("╔══════════════════════════════════════════════╗");
    println!("║  DeepSeek V4 示例 — ADK-Rust                 ║");
    println!("╚══════════════════════════════════════════════╝\n");

    // ── 1. V4 Flash — 快速，无思维链 ─────────────────────
    println!("── 1. V4 Flash（快速，无思维链）──────────────────");
    // let flash = Arc::new(DeepSeekClient::v4_flash(&api_key)?);
    // DeepSeek 推理模型：启用思维链模式
    let flash = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    println!("  模型：{}", flash.name());

    let sessions = Arc::new(InMemorySessionService::new());
    let runner = build_runner(
        flash.clone(),
        "flash-agent",
        "你是一个简洁的助手。用一句话回答。",
        false,
        sessions.clone(),
    )?;
    run_and_print(&runner, &sessions, "flash-1", "肯尼亚的首都是什么？").await?;
    println!();

    // ── 2. V4 Pro 带思维链（高推理强度）────────────────
    println!("── 2. V4 Pro + 思维链（高推理强度）──────────────");
    // let pro_high = Arc::new(DeepSeekClient::new(
    //     DeepSeekConfig::v4_pro(&api_key).with_reasoning_effort(ReasoningEffort::High),
    // )?);
    // DeepSeek 推理模型：启用思维链模式
    let pro_high = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_reasoning_effort(ReasoningEffort::High)
            .with_max_tokens(4096),
    )?);

    
    println!("  模型：{}（reasoning_effort=high）", pro_high.name());

    let sessions2 = Arc::new(InMemorySessionService::new());
    let runner2 = build_runner(
        pro_high,
        "pro-high-agent",
        "你是一个推理助手。简要展示你的推导过程。",
        false,
        sessions2.clone(),
    )?;
    run_and_print(
        &runner2,
        &sessions2,
        "pro-high-1",
        "9.11 比 9.8 大吗？解释你的推理。",
    )
    .await?;
    println!();

    // ── 3. V4 Pro 最大推理强度 ──────────────────────────
    println!("── 3. V4 Pro + 思维链（最大推理强度）────────────");
    // let pro_max = Arc::new(DeepSeekClient::new(
    //     DeepSeekConfig::v4_pro(&api_key).with_reasoning_effort(ReasoningEffort::Max),
    // )?);
    // DeepSeek 推理模型：启用思维链模式
    let pro_max = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_reasoning_effort(ReasoningEffort::Max)
            .with_max_tokens(4096),
    )?);

    println!("  模型：{}（reasoning_effort=max）", pro_max.name());

    let sessions3 = Arc::new(InMemorySessionService::new());
    let runner3 = build_runner(
        pro_max,
        "pro-max-agent",
        "你是一个数学专家。逐步解决问题。",
        false,
        sessions3.clone(),
    )?;
    run_and_print(
        &runner3,
        &sessions3,
        "pro-max-1",
        "单词 'strawberry' 中有几个字母 R？",
    )
    .await?;
    println!();

    // ── 4. 思维链 + 工具调用 ───────────────────────────
    println!("── 4. V4 Pro + 思维链 + 工具调用 ───────────────");
    // let pro_tools = Arc::new(DeepSeekClient::new(
    //     DeepSeekConfig::v4_pro(&api_key).with_reasoning_effort(ReasoningEffort::High),
    // )?);
    // DeepSeek 推理模型：启用思维链模式
    let pro_tools = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_reasoning_effort(ReasoningEffort::High)
            .with_max_tokens(4096),
    )?);

    println!("  模型：{} 附带 calculate + lookup_fact 工具", pro_tools.name());

    let sessions4 = Arc::new(InMemorySessionService::new());
    let runner4 = build_runner(
        pro_tools,
        "tool-agent",
        "你是一个有用的助手，可以使用计算器和事实查询工具。需要时请使用工具。",
        true,
        sessions4.clone(),
    )?;
    run_and_print(
        &runner4,
        &sessions4,
        "tools-1",
        "2^10 等于多少？关于火星有什么有趣的事实？",
    )
    .await?;
    println!();

    // ── 5. 显式禁用思维链 ──────────────────────────────
    println!("── 5. V4 Pro 禁用思维链 ────────────────────────");
    // let pro_no_think = Arc::new(DeepSeekClient::new(
    //     DeepSeekConfig::v4_pro(&api_key).with_thinking_mode(ThinkingMode::Disabled),
    // )?);
    // DeepSeek 推理模型：启用思维链模式
    let pro_no_think = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_thinking_mode(ThinkingMode::Disabled)
            .with_max_tokens(4096),
    )?);

    println!(
        "  模型：{}（thinking=disabled）",
        pro_no_think.name()
    );

    let sessions5 = Arc::new(InMemorySessionService::new());
    let runner5 = build_runner(
        pro_no_think,
        "no-think-agent",
        "你是一个简洁的助手。直接回答。",
        false,
        sessions5.clone(),
    )?;
    run_and_print(
        &runner5,
        &sessions5,
        "no-think-1",
        "光速是多少公里/秒？",
    )
    .await?;
    println!();

    // ── 6. 多轮对话带思维链 ────────────────────────────
    println!("── 6. 多轮对话带思维链 ────────────────────────");
    // let pro_multi = Arc::new(DeepSeekClient::new(
    //     DeepSeekConfig::v4_pro(&api_key).with_reasoning_effort(ReasoningEffort::High),
    // )?);
    // DeepSeek 推理模型：启用思维链模式
    let pro_multi = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_reasoning_effort(ReasoningEffort::High)
            .with_max_tokens(4096),
    )?);
    let sessions6 = Arc::new(InMemorySessionService::new());
    let runner6 = build_runner(
        pro_multi,
        "multi-agent",
        "你是一个有用的导师。基于之前的回答继续。",
        false,
        sessions6.clone(),
    )?;

    println!("  轮次 1：");
    run_and_print(
        &runner6,
        &sessions6,
        "multi-1",
        "什么是斐波那契数列？",
    )
    .await?;

    println!("  轮次 2：");
    run_and_print(
        &runner6,
        &sessions6,
        "multi-1", // 同一个会话——多轮对话
        "第 10 个斐波那契数是多少？",
    )
    .await?;
    println!();

    // ── 7. 遗留向后兼容 ──────────────────────────────────
    println!("── 7. 遗留 deepseek-chat（向后兼容）──────────────");
    // let legacy = Arc::new(DeepSeekClient::chat(&api_key)?);
    let legacy = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::chat(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);
    println!("  模型：{}（遗留构造器）", legacy.name());

    let sessions7 = Arc::new(InMemorySessionService::new());
    let runner7 = build_runner(
        legacy,
        "legacy-agent",
        "你是一个有用的助手。",
        false,
        sessions7.clone(),
    )?;
    run_and_print(
        &runner7,
        &sessions7,
        "legacy-1",
        "用三种语言打招呼。",
    )
    .await?;
    println!();

    println!("✅ DeepSeek V4 示例运行成功。");
    println!("   演示的特性：");
    println!("   ✓ V4 Flash（快速，无思维链）");
    println!("   ✓ V4 Pro 带思维链（高推理强度）");
    println!("   ✓ V4 Pro 带思维链（最大推理强度）");
    println!("   ✓ 思维链 + 工具调用（reasoning_content 已保留）");
    println!("   ✓ 显式禁用思维链");
    println!("   ✓ 多轮对话带思维链");
    println!("   ✓ 遗留 deepseek-chat 向后兼容");

    Ok(())
}
