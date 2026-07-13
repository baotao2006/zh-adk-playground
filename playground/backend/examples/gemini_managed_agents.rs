//! Gemini 托管 Agent — 带流式传输的实用示例
//!
//! 四个专注于实际工作的 Agent，支持实时 SSE 流式传输，让你能够
//! 实时观察 Agent 的思考、代码执行和输出生成过程。
//!
//! 基于：https://ai.google.dev/gemini-api/docs/managed-agents-quickstart
//!
//! # 使用方式
//!
//! ```bash
//! export GOOGLE_API_KEY=your-key-here
//! cargo run -p gemini-managed-agents             # 运行所有 agent
//! cargo run -p gemini-managed-agents -- code     # 仅运行 code agent
//! cargo run -p gemini-managed-agents -- research # 仅运行 research agent
//! cargo run -p gemini-managed-agents -- dev      # 仅运行多轮开发 agent
//! cargo run -p gemini-managed-agents -- custom   # 仅运行保存的 agent CRUD
//! ```

use std::env;
use std::time::{Duration, Instant};

use adk_gemini::Gemini;
use adk_gemini::interactions::{
    Environment, EnvironmentConfig, EnvironmentSource, InteractionSseEvent,
    NetworkConfig, NetworkRule, StepDelta,
};
use futures::StreamExt;
use tracing_subscriber::EnvFilter;

// ─────────────────────────────────────────────────────────────────────────────
// 辅助函数
// ─────────────────────────────────────────────────────────────────────────────

fn api_key() -> Option<String> {
    env::var("GOOGLE_API_KEY")
        .ok()
        .or_else(|| env::var("GEMINI_API_KEY").ok())
        .filter(|k| !k.trim().is_empty())
}

fn banner(title: &str) {
    let line = "=".repeat(60);
    println!("\n{line}");
    println!("  {title}");
    println!("{line}\n");
}

/// 单次交互的最大等待时间，超时则取消。
const TIMEOUT: Duration = Duration::from_secs(120);

/// 流式传输一次交互，实时打印进度。返回最终的输出文本。
///
/// 演示官方文档推荐的模式：
/// - 监听 `step.start` 了解 agent 正在做什么（思考、代码执行、搜索）
/// - 累积 `step.delta` 文本片段以获取最终输出
/// - 如果 agent 运行超过超时时间则取消
async fn stream_interaction(
    gemini: &Gemini,
    builder: adk_gemini::interactions::InteractionBuilder,
) -> anyhow::Result<String> {
    let start = Instant::now();
    let mut stream = builder.stream().await?;

    let mut output = String::new();
    let mut interaction_id: Option<String> = None;
    #[allow(unused_assignments)]
    let mut current_step_type = String::new();
    let mut step_count = 0u32;
    let mut token_total = 0i64;

    while let Some(event) = stream.next().await {
        // 检查超时
        if start.elapsed() > TIMEOUT {
            if let Some(id) = &interaction_id {
                eprintln!("\n⏱️  超时 ({TIMEOUT:?}) — 正在取消交互 {id}...");
                if let Err(e) = gemini.cancel_interaction(id).await {
                    eprintln!("   取消失败: {e}");
                }
            }
            break;
        }

        let event = match event {
            Ok(e) => e,
            Err(e) => {
                eprintln!("\n⚠️  流错误: {e}");
                break;
            }
        };

        match event {
            InteractionSseEvent::InteractionCreated { interaction, .. } => {
                interaction_id = Some(interaction.id.clone());
                println!("🆔 交互: {}", interaction.id);
                if let Some(env_id) = &interaction.environment_id {
                    println!("📦 环境: {env_id}");
                }
                println!("⏳ 状态: {:?}\n", interaction.status);
            }

            InteractionSseEvent::StepStart { index, step, .. } => {
                step_count += 1;
                // 从 Step 枚举中提取步骤类型
                current_step_type = match &step {
                    adk_gemini::interactions::Step::Thought { .. } => "💭 思考中".to_string(),
                    adk_gemini::interactions::Step::ModelOutput { .. } => {
                        "📝 生成输出".to_string()
                    }
                    adk_gemini::interactions::Step::FunctionCall { name, .. } => {
                        format!("🔧 调用 {name}")
                    }
                    adk_gemini::interactions::Step::Other(v) => {
                        // 服务端工具：code_execution_call、google_search_call 等
                        let t = v
                            .get("type")
                            .and_then(|t| t.as_str())
                            .unwrap_or("unknown");
                        match t {
                            "code_execution_call" => "💻 执行代码".to_string(),
                            "code_execution_result" => "📋 代码结果".to_string(),
                            "google_search_call" => "🔍 搜索网络".to_string(),
                            "google_search_result" => "📰 搜索结果".to_string(),
                            "url_context_call" => "🌐 获取 URL".to_string(),
                            "url_context_result" => "📄 URL 内容".to_string(),
                            other => format!("⚙️  {other}"),
                        }
                    }
                    _ => "▶️  步骤".to_string(),
                };
                print!("  [{index}] {current_step_type}");
                // 刷新输出，使 delta 显示在同一行
                use std::io::Write;
                std::io::stdout().flush().ok();
            }

            InteractionSseEvent::StepDelta { delta, .. } => match &delta {
                StepDelta::Text { text } => {
                    output.push_str(text);
                    // 每个文本块显示一个点表示进度
                    print!(".");
                    use std::io::Write;
                    std::io::stdout().flush().ok();
                }
                StepDelta::Other(v) => {
                    // 处理 thought_summary、thought_signature 等
                    let delta_type = v
                        .get("type")
                        .and_then(|t| t.as_str())
                        .unwrap_or("unknown");
                    if delta_type == "thought_summary" {
                        print!(".");
                        use std::io::Write;
                        std::io::stdout().flush().ok();
                    }
                    // 静默跳过签名和其他内部 delta
                }
                _ => {}
            },

            InteractionSseEvent::StepStop { .. } => {
                println!(" ✓");
            }

            InteractionSseEvent::InteractionCompleted { interaction, .. } => {
                if let Some(usage) = &interaction.usage {
                    token_total = usage.total_tokens;
                }
                println!(
                    "\n✅ 完成，耗时 {:.1}s | {step_count} 个步骤 | {token_total} 个 token",
                    start.elapsed().as_secs_f64()
                );
            }

            InteractionSseEvent::InteractionStatusUpdate { status, .. } => {
                if status.is_terminal() && status != adk_gemini::interactions::InteractionStatus::Completed {
                    println!("\n⚠️  状态: {status:?}");
                }
            }

            InteractionSseEvent::Error { error, .. } => {
                eprintln!("\n❌ 错误: {} (code: {:?})", error.message, error.code);
                anyhow::bail!("交互失败: {}", error.message);
            }

            InteractionSseEvent::Other(_) => {
                // 按照文档优雅地跳过未知事件类型
            }
        }
    }

    Ok(output)
}

// ─────────────────────────────────────────────────────────────────────────────
// Agent 1: 代码 Agent
//
// 官方快速入门等效： "运行你的第一个 agent 交互"
// Agent 编写代码，在沙箱中执行，并返回结果。
// ─────────────────────────────────────────────────────────────────────────────

async fn agent_code(gemini: &Gemini) -> anyhow::Result<()> {
    banner("Agent 1: 代码 Agent — 在沙箱中编写和执行");

    println!("任务: 生成斐波那契数列，保存到文件，打印文件内容\n");

    let builder = gemini
        .create_interaction()
        .antigravity()
        .environment(Environment::remote())
        .input_text(
            "编写一个 Python 脚本，生成前 20 个斐波那契数列数字，\
             并保存到 fibonacci.txt。然后读取该文件并打印其内容。",
        );

    let output = stream_interaction(gemini, builder).await?;

    println!("\n--- 最终输出 ---");
    println!("{output}");
    println!("--- 结束 ---");

    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// Agent 2: 研究 Agent
//
// 使用内置的 google_search + url_context 进行研究和总结。
// ─────────────────────────────────────────────────────────────────────────────

async fn agent_research(gemini: &Gemini) -> anyhow::Result<()> {
    banner("Agent 2: 研究 Agent — 搜索与总结");

    println!("任务: 阅读 Hacker News，总结前 5 篇热门文章\n");

    let builder = gemini
        .create_interaction()
        .antigravity()
        .environment(Environment::remote())
        .input_text(
            "阅读 Hacker News (https://news.ycombinator.com)，总结今日前 5 篇热门文章，\
             每篇包含标题、URL 和一句话摘要。\
             将结果保存为工作区中的 summary.md。",
        );

    let output = stream_interaction(gemini, builder).await?;

    println!("\n--- 最终输出 ---");
    println!("{output}");
    println!("--- 结束 ---");

    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// Agent 3: 多轮开发 Agent
//
// 官方快速入门等效： "继续对话（多轮）"
// 两个独立的状态维度：
//   - 对话上下文（previous_interaction_id）
//   - 环境状态（environment ID）
// ─────────────────────────────────────────────────────────────────────────────

async fn agent_dev(gemini: &Gemini) -> anyhow::Result<()> {
    banner("Agent 3: 多轮开发 — 沙箱恢复的迭代编码");

    // 第一轮：搭建项目框架
    println!("── 第一轮：创建一个 Rust 库 ──\n");

    let turn1 = gemini
        .create_interaction()
        .antigravity()
        .environment(Environment::remote())
        .input_text(
            "使用 `cargo init --lib` 创建一个名为 'string_utils' 的 Rust 库项目。\
             实现 `pub fn reverse_words(s: &str) -> String` 函数，反转单词顺序。\
             运行 `cargo check` 验证编译通过。",
        )
        .send()
        .await?;

    let env_id = turn1
        .environment_id
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("未返回 environment_id"))?;

    println!("✅ 第一轮完成");
    println!("   交互: {}", turn1.id);
    println!("   环境: {env_id}");
    println!(
        "   输出: {}...",
        turn1
            .output_text()
            .unwrap_or_default()
            .chars()
            .take(150)
            .collect::<String>()
    );

    // 第二轮：恢复沙箱 + 对话，添加测试并运行
    println!("\n── 第二轮：添加测试（同一沙箱，同一对话）──\n");

    let builder = gemini
        .create_interaction()
        .antigravity()
        .environment(Environment::resume(env_id))
        .previous_interaction_id(turn1.id.clone())
        .input_text(
            "为 reverse_words 添加单元测试，覆盖：空字符串、单个单词、\
             多个单词、多余空白。运行 `cargo test` 并显示结果。",
        );

    let output = stream_interaction(gemini, builder).await?;

    println!("\n--- 第二轮输出 ---");
    println!("{output}");
    println!("--- 结束 ---");

    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// Agent 4: 自定义保存的 Agent
//
// 官方快速入门等效： "保存托管 agent" + "调用托管 agent"
// 完整的 CRUD 生命周期：创建 → 列出 → 调用 → 删除
// ─────────────────────────────────────────────────────────────────────────────

async fn agent_custom(gemini: &Gemini) -> anyhow::Result<()> {
    banner("Agent 4: 自定义保存的 Agent — CRUD + 调用");

    let agent_id = "adk-rust-code-reviewer";

    // 使用基础环境创建（AGENTS.md 作为指令）
    println!("📝 正在创建保存的 agent '{agent_id}'...");

    let base_env = EnvironmentConfig::new()
        .with_sources(vec![EnvironmentSource::Inline {
            content: "# 代码审查 Agent\n\n\
                      对于每段代码：\n\
                      1. 检查正确性和边界情况\n\
                      2. 提出性能改进建议\n\
                      3. 标记安全问题\n\
                      4. 给出 1-10 评分并附理由\n\
                      \n\
                      保持建设性、具体、简洁。"
                .to_string(),
            target: ".agents/AGENTS.md".to_string(),
        }])
        .with_network(NetworkConfig::allowlist(vec![
            NetworkRule::new("crates.io"),
            NetworkRule::new("docs.rs"),
        ]));

    let saved = gemini
        .create_agent()
        .id(agent_id)
        .base_agent("antigravity-preview-05-2026")
        .system_instruction(
            "你是一名高级代码审查员。严格遵守 .agents/AGENTS.md 的规范。",
        )
        .base_environment(base_env)
        .build_and_save()
        .await?;

    println!("   ✓ 已创建: {:?}", saved.id);

    // 列出
    let list = gemini.list_agents().await?;
    println!(
        "   📋 账户上的 agent: [{}]",
        list.agents
            .iter()
            .filter_map(|a| a.id.as_deref())
            .collect::<Vec<_>>()
            .join(", ")
    );

    // 调用
    println!("\n🚀 正在调用保存的 agent 进行代码审查...\n");

    let builder = gemini
        .create_interaction()
        .agent(agent_id)
        .store(true)
        .environment(Environment::remote())
        .input_text(
            "审查这段 Rust 函数：\n\n\
             ```rust\n\
             fn find_duplicates(items: Vec<String>) -> Vec<String> {\n\
                 let mut seen = Vec::new();\n\
                 let mut dupes = Vec::new();\n\
                 for item in items {\n\
                     if seen.contains(&item) {\n\
                         dupes.push(item.clone());\n\
                     } else {\n\
                         seen.push(item);\n\
                     }\n\
                 }\n\
                 dupes\n\
             }\n\
             ```",
        );

    let output = stream_interaction(gemini, builder).await?;

    println!("\n--- 代码审查 ---");
    println!("{output}");
    println!("--- 结束 ---");

    // 清理
    println!("\n🗑️  正在删除 agent '{agent_id}'...");
    gemini.delete_agent(agent_id).await?;
    println!("   ✓ 已删除。");

    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// 入口点
// ─────────────────────────────────────────────────────────────────────────────

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    // tracing_subscriber::fmt()
    //     .with_env_filter(
    //         EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn")),
    //     )
    //     .init();

    println!("Gemini 托管 Agent — 实用示例");
    println!("================================");
    println!("流式传输已启用：实时观察 agent 工作。");
    println!("超时: {TIMEOUT:?} 每次交互（卡住时自动取消）。\n");

    let Some(key) = api_key() else {
        eprintln!(
            "错误: 未找到 API 密钥。\n\n\
             请在环境变量中设置 GOOGLE_API_KEY 或 GEMINI_API_KEY。\n\
             密钥需要交互 API（Beta）访问权限。\n\n\
             参见 .env.example 了解详情。"
        );
        std::process::exit(1);
    };

    let gemini = Gemini::new(&key)?;

    let args: Vec<String> = env::args().collect();
    let filter = args.get(1).map(|s| s.as_str());

    match filter {
        Some("code") => agent_code(&gemini).await?,
        Some("research") => agent_research(&gemini).await?,
        Some("dev") | Some("multiturn") => agent_dev(&gemini).await?,
        Some("custom") => agent_custom(&gemini).await?,
        Some("all") | None => {
            agent_code(&gemini).await?;
            agent_research(&gemini).await?;
            agent_dev(&gemini).await?;
            agent_custom(&gemini).await?;
        }
        Some(other) => {
            eprintln!("未知 agent: '{other}'");
            eprintln!("可用选项: code, research, dev, custom, all");
            std::process::exit(1);
        }
    }

    println!("\n✓ 完成。");
    Ok(())
}
