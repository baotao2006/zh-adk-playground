//! # 用户角色示例
//!
//! 演示 `adk-eval` 的用户角色功能——从 JSON 文件加载角色
//! 定义，并使用 `UserSimulator` 驱动反映不同用户风格的多轮对话。
//!
//! ## 展示内容
//!
//! - 通过 `PersonaRegistry` 从目录加载角色配置文件
//! - 为每个角色创建一个 `UserSimulator`，附带独立的 LLM 实例
//! - 在每个角色与待测试智能体之间运行 5 轮多轮对话
//! - 比较同一智能体对不同角色风格的不同响应
//!   （简洁的专家 vs 冗长的初学者）
//!
//! ## 前置条件
//!
//! - 设置 `GOOGLE_API_KEY` 环境变量（用于 Gemini LLM 提供商）
//!
//! ## 运行
//!
//! ```bash
//! cargo run --manifest-path examples/user_personas/Cargo.toml
//! ```

use std::path::Path;
use std::sync::Arc;

use adk_core::model::Llm;
use adk_core::types::Content;
use adk_eval::personas::{PersonaRegistry, UserSimulator};
use adk_model::GeminiModel;
use futures::StreamExt;
use tracing_subscriber::EnvFilter;

const NUM_TURNS: usize = 5;

// ----------------------------------------------
// 助手：需要一个环境变量或带有描述性消息的退出
// ----------------------------------------------

fn require_env(name: &str) -> anyhow::Result<String> {
    std::env::var(name).map_err(|_| {
        anyhow::anyhow!(
            "缺少必需的环境变量：{name}\n\
             请在 .env 文件中设置或在 shell 中导出。\n\
             查看 .env.example 了解所有必需的变量。"
        )
    })
}

// --------------------------------------------------
// 辅助函数：在 UserSimulator 和智能体之间运行多轮对话
// --------------------------------------------------

async fn run_conversation(
    simulator: &UserSimulator,
    agent_model: Arc<dyn Llm>,
    agent_instructions: &str,
) -> anyhow::Result<()> {
    let mut history: Vec<Content> = Vec::new();

    for turn in 1..=NUM_TURNS {
        // --- 用户轮次：模拟器根据角色生成消息 ---
        let user_message = simulator.generate_message(&history).await.map_err(|e| {
            anyhow::anyhow!(
                "角色 '{}' 生成消息失败：{e}",
                simulator.persona().name
            )
        })?;

        let user_text =
            user_message.parts.iter().filter_map(|p| p.text()).collect::<Vec<_>>().join("");

        println!("  [第 {turn} 轮] 🧑 用户 ({}):", simulator.persona().name);
        println!("    {user_text}\n");

        history.push(user_message);

        // --- 智能体轮次：将历史记录发送给智能体模型并收集响应 ---
        let mut agent_contents = vec![
            Content::new("user")
                .with_text(format!("你是一个有用的编程助手。{agent_instructions}")),
            Content::new("model").with_text("明白了，我已准备好提供帮助。"),
        ];
        agent_contents.extend(history.iter().cloned());

        let request = adk_core::model::LlmRequest::new(agent_model.name(), agent_contents);

        let mut stream = agent_model.generate_content(request, false).await?;

        let mut response_text = String::new();
        while let Some(result) = stream.next().await {
            let response = result?;
            if let Some(content) = &response.content {
                for part in &content.parts {
                    if let Some(text) = part.text() {
                        response_text.push_str(text);
                    }
                }
            }
        }

        println!("  [第 {turn} 轮] 🤖 智能体：");
        println!("    {response_text}\n");

        history.push(Content::new("model").with_text(&response_text));
    }

    Ok(())
}

// ----------------------------------
// Main
// ----------------------------------

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // --- Environment Setup ---
    dotenvy::dotenv().ok();
    // tracing_subscriber::fmt()
    //     .with_env_filter(
    //         EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
    //     )
    //     .init();

    println!("╔══════════════════════════════════════════╗");
    println!("║  用户角色 — ADK-Rust v0.8.0              ║");
    println!("╚══════════════════════════════════════════╝\n");

    let api_key = require_env("GOOGLE_API_KEY")?;

    // --------------------------------------
    // 从 personas/ 目录加载角色配置文件
    // --------------------------------------

    // 相对于示例 crate 根目录解析角色目录。
    // 当通过 `cargo run --manifest-path` 运行时，CWD 是工作空间根目录，
    // 所以我们使用 CARGO_MANIFEST_DIR 或回退到相对路径。
    // let personas_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("personas");
    let personas_dir = std::env::home_dir().unwrap().join("uz2026/adk-rust/examples/user_personas/personas");
    let registry = PersonaRegistry::load_directory(&personas_dir).map_err(|e| {
        anyhow::anyhow!("从 {} 加载角色失败：{e}", personas_dir.display())
    })?;

    let personas = registry.list();
    println!("📋 已加载 {} 个角色：\n", personas.len());
    for persona in &personas {
        println!(
            "  • {} — {}（专业水平：{:?}，冗长度：{:?}）",
            persona.name,
            persona.description,
            persona.traits.expertise_level,
            persona.traits.verbosity,
        );
    }
    println!();

    // ----------------------------------------
    // 智能体指令（对所有角色相同，以展示对比）
    // ----------------------------------------

    let agent_instructions = "回答关于 Rust 编程的问题。\
         调整你的回复风格以匹配用户的知识水平。\
         如果用户看起来有经验，保持简洁并专注于代码。\
         如果用户看起来是新手，保持耐心并逐步解释概念。";

    // ------------------------------------
    // 为每个角色persona进行多轮对话
    // ------------------------------------

    for persona in &personas {
        println!("═══════════════════════════════════════════");
        println!("  角色：{} — {}", persona.name, persona.description);
        println!(
            "  风格：{}，冗长度：{:?}，专业水平：{:?}",
            persona.traits.communication_style,
            persona.traits.verbosity,
            persona.traits.expertise_level,
        );
        println!("═══════════════════════════════════════════\n");

        // 每个角色都有自己的胃模拟器的LLM实例
        // let simulator_llm: Arc<dyn Llm> = Arc::new(GeminiModel::new(&api_key, "gemini-2.0-flash")?);
        let simulator_llm: Arc<dyn Llm>  = Arc::new(adk_model::deepseek::DeepSeekClient::new(
            adk_model::deepseek::DeepSeekConfig::v4_flash(&api_key)
                .with_base_url("http://127.0.0.1:8000/v1")
                .with_max_tokens(4096),
        )?);
        let simulator = UserSimulator::new(simulator_llm, (*persona).clone());

        // 被测代理也会获得自己的LLM实例
        // let agent_llm: Arc<dyn Llm> = Arc::new(GeminiModel::new(&api_key, "gemini-2.0-flash")?);
        let agent_llm: Arc<dyn Llm>  = Arc::new(adk_model::deepseek::DeepSeekClient::new(
            adk_model::deepseek::DeepSeekConfig::v4_flash(&api_key)
                .with_base_url("http://127.0.0.1:8000/v1")
                .with_max_tokens(4096),
        )?);
        run_conversation(&simulator, agent_llm, agent_instructions).await?;

        println!();
    }

    // ----------------------------------------
    // 总结
    // ----------------------------------------

    println!("═══════════════════════════════════════════");
    println!("  总结");
    println!("═══════════════════════════════════════════\n");
    println!("  同一智能体已使用 {} 个不同角色进行测试。", personas.len());
    println!("  注意对话风格的不同：");
    println!("    • 专家角色提出简洁、专注于代码的问题");
    println!("    • 初学者角色提出冗长、探索性的问题");
    println!("  这展示了用户角色如何帮助评估智能体");
    println!("  在不同用户类型之间的适应性。\n");

    println!("✅ 用户角色示例成功完成。");
    Ok(())
}
