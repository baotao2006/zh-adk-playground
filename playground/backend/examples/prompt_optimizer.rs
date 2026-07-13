//! # 提示词优化器示例
//!
//! 演示来自 `adk-eval` 的提示词优化工作流 — 使用优化器 LLM 和评估集
//! 迭代改进 agent 的系统指令。
//!
//! ## 内容说明
//!
//! - 定义初始 agent，使用故意不理想的指令
//! - 从 JSON 文件加载评估集测试用例
//! - 配置 `PromptOptimizer`，包含独立的优化器 LLM、评估器
//!   和优化参数（`max_iterations`、`target_threshold`）
//! - 运行优化循环，打印每轮分数和建议的更改
//! - 达到目标阈值时提前停止
//! - 将表现最佳的指令写入 `optimized_instructions.txt`
//!
//! ## 前提条件
//!
//! - 设置 `GOOGLE_API_KEY` 环境变量（用于 Gemini LLM 提供者）
//!
//! ## 运行
//!
//! ```bash
//! cargo run --manifest-path examples/prompt_optimizer/Cargo.toml
//! ```

use std::path::PathBuf;
use std::sync::Arc;

use adk_core::model::Llm;
use adk_eval::evaluator::{EvaluationConfig, Evaluator};
use adk_eval::optimizer::{OptimizerConfig, PromptOptimizer};
use adk_eval::schema::{EvalCase, EvalSet, Turn};
use adk_eval::schema::ContentData;
// use adk_model::GeminiModel;
use serde::Deserialize;
use tracing_subscriber::EnvFilter;

// ---------------------------------------------------------------------------
// 辅助工具：获取环境变量，否则退出并显示描述性消息
// ---------------------------------------------------------------------------

fn require_env(name: &str) -> anyhow::Result<String> {
    std::env::var(name).map_err(|_| {
        anyhow::anyhow!(
            "缺少必需的环境变量：{name}\n\
             请在 .env 文件中设置或在 shell 中导出。\n\
             查看 .env.example 了解所有必需的变量。"
        )
    })
}

// ---------------------------------------------------------------------------
// 评估集测试用例格式（从 eval_set/ 目录下的 JSON 文件加载）
// ---------------------------------------------------------------------------

/// 从 eval_set/ 目录加载的单个测试用例。
///
/// 每个 JSON 文件包含一个输入提示和预期输出标准，
/// 优化器使用这些标准来给 agent 的性能打分。
#[derive(Debug, Deserialize)]
struct TestCaseFile {
    /// 发送给 agent 的用户提示
    input: String,
    /// 良好响应应包含内容的描述
    expected: String,
    /// 测试用例的可选分类标签
    #[serde(default)]
    tags: Vec<String>,
}

// ---------------------------------------------------------------------------
// 从 eval_set/ 目录加载评估集
// ---------------------------------------------------------------------------

/// 从 `eval_set/` 目录加载测试用例 JSON 文件，并将其转换为
/// 优化器可评估的 `EvalSet`。
fn load_eval_set(dir: &str) -> anyhow::Result<EvalSet> {
    let path = std::path::Path::new(dir);
    if !path.is_dir() {
        anyhow::bail!("评估集目录未找到：{dir}");
    }

    let mut eval_cases = Vec::new();
    let mut entries: Vec<_> = std::fs::read_dir(path)?
        .filter_map(|e| e.ok())
        .filter(|e| {
            e.path()
                .extension()
                .is_some_and(|ext| ext == "json")
        })
        .collect();

    // 按文件名排序以保证确定性顺序
    entries.sort_by_key(|e| e.file_name());

    for (idx, entry) in entries.iter().enumerate() {
        let file_path = entry.path();
        let content = std::fs::read_to_string(&file_path)?;
        let test_case: TestCaseFile = serde_json::from_str(&content).map_err(|e| {
            anyhow::anyhow!("无法解析 {}：{e}", file_path.display())
        })?;

        // 将测试用例文件转换为单轮对话的 EvalCase：
        // 用户发送输入，agent 应产生符合预期标准的响应。
        let eval_case = EvalCase {
            eval_id: format!("test_case_{}", idx + 1),
            description: format!("测试：{}", test_case.input),
            conversation: vec![Turn {
                invocation_id: format!("inv_{}", idx + 1),
                user_content: ContentData::text(&test_case.input),
                final_response: Some(ContentData::model_response(&test_case.expected)),
                intermediate_data: None,
            }],
            session_input: Default::default(),
            tags: test_case.tags,
            metadata: None,
        };

        eval_cases.push(eval_case);
    }

    Ok(EvalSet {
        eval_set_id: "prompt_optimizer_eval_set".to_string(),
        name: "提示词优化器评估集".to_string(),
        description: "用于评估和优化 agent 指令的测试用例".to_string(),
        test_files: vec![],
        eval_cases,
    })
}

// ---------------------------------------------------------------------------
// 主函数
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // --- 环境设置 ---
    dotenvy::dotenv().ok();
    // tracing_subscriber::fmt()
    //     .with_env_filter(
    //         EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
    //     )
    //     .init();

    println!("╔══════════════════════════════════════════╗");
    println!("║  提示词优化器 — ADK-Rust v0.8.0         ║");
    println!("╚══════════════════════════════════════════╝\n");

    let api_key = require_env("GOOGLE_API_KEY")?;

    // -----------------------------------------------------------------------
    // 1. 使用故意不理想的指令定义初始 agent
    // -----------------------------------------------------------------------
    // 以下指令故意含糊其辞 — "回答问题" 没有给 agent 提供语气、深度
    // 或领域重点方面的指导。优化器将迭代改进这些指令。

    let initial_instructions = "回答问题";

    println!("📝 初始 agent 指令：");
    println!("   \"{initial_instructions}\"\n");
    println!("   （故意含糊 — 优化器将改进这些指令）\n");

    // 使用 LlmAgent 构建待测试的 agent
    // let agent_model: Arc<dyn Llm> = Arc::new(GeminiModel::new(&api_key, "gemini-2.0-flash")?);
    let agent_model: Arc<dyn Llm> = Arc::new(adk_model::deepseek::DeepSeekClient::new(
        adk_model::deepseek::DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);
    let agent: Arc<dyn adk_core::Agent> = Arc::new(
        adk_agent::LlmAgentBuilder::new("rust-tutor")
            .model(agent_model)
            .instruction(initial_instructions)
            .description(initial_instructions)
            .build()?,
    );

    // -----------------------------------------------------------------------
    // 2. 从 eval_set/ 目录加载评估集
    // -----------------------------------------------------------------------

    // let eval_set_dir = format!("{}/eval_set", env!("CARGO_MANIFEST_DIR"));
    let eval_set_dir_path = std::env::home_dir().unwrap().join("uz2026/adk-rust/examples/prompt_optimizer/eval_set");
    let eval_set_dir = eval_set_dir_path.to_str().unwrap();
    let eval_set = load_eval_set(&eval_set_dir)?;
    println!(
        "📋 从 eval_set/ 加载了 {} 个测试用例：\n",
        eval_set.eval_cases.len()
    );
    for case in &eval_set.eval_cases {
        let input_text = case
            .conversation
            .first()
            .map(|t| t.user_content.get_text())
            .unwrap_or_default();
        let tags = case.tags.join(", ");
        println!("   • {} — {}", case.eval_id, input_text);
        if !tags.is_empty() {
            println!("     标签：[{tags}]");
        }
    }
    println!();

    // -----------------------------------------------------------------------
    // 3. 配置 PromptOptimizer
    // -----------------------------------------------------------------------
    // 优化器使用独立的 LLM 实例来提出指令改进建议。
    // 评估器根据评估集对 agent 进行评分。

    // let optimizer_llm: Arc<dyn Llm> =
    //     Arc::new(GeminiModel::new(&api_key, "gemini-2.0-flash")?);
    let optimizer_llm: Arc<dyn Llm> = Arc::new(adk_model::deepseek::DeepSeekClient::new(
        adk_model::deepseek::DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let evaluator = Evaluator::new(EvaluationConfig {
        criteria: adk_eval::EvaluationCriteria {
            response_similarity: Some(0.5),
            ..Default::default()
        },
        continue_on_failure: true,
        ..Default::default()
    });

    let config = OptimizerConfig {
        max_iterations: 3,
        target_threshold: 0.8,
        output_path: PathBuf::from("optimized_instructions.txt"),
    };

    println!("⚙️  优化器配置：");
    println!("   最大迭代次数：    {}", config.max_iterations);
    println!("   目标阈值：       {}", config.target_threshold);
    println!("   输出路径：       {}\n", config.output_path.display());

    let optimizer = PromptOptimizer::new(optimizer_llm, evaluator, config);

    // -----------------------------------------------------------------------
    // 4. 运行优化循环
    // -----------------------------------------------------------------------
    // 优化器评估 agent，通过优化器 LLM 提出改进后的指令，
    // 应用最佳改进，然后重复。如果达到目标阈值则提前停止。

    println!("🚀 正在启动优化循环...\n");
    println!("═══════════════════════════════════════════");

    let result = optimizer.optimize(agent, &eval_set).await.map_err(|e| {
        anyhow::anyhow!("优化失败：{e}")
    })?;

    println!("═══════════════════════════════════════════\n");

    // -----------------------------------------------------------------------
    // 5. 打印结果
    // -----------------------------------------------------------------------

    println!("📊 优化结果：");
    println!("   初始分数：       {:.2}", result.initial_score);
    println!("   最终分数：       {:.2}", result.final_score);
    println!("   运行迭代次数：   {}", result.iterations_run);
    println!();

    if result.iterations_run == 0 {
        println!("   ⚡ 无需优化 — 初始分数已达目标阈值。");
    } else if result.final_score >= 0.8 {
        println!("   🎯 达到目标阈值！触发提前停止。");
    } else {
        println!(
            "   ⏱️  达到最大迭代次数。最佳分数：{:.2}",
            result.final_score
        );
    }
    println!();

    // -----------------------------------------------------------------------
    // 6. 显示优化后的指令
    // -----------------------------------------------------------------------

    println!("📝 找到的最佳指令：");
    println!("   ────────────────────────────────────────");
    for line in result.best_instructions.lines() {
        println!("   {line}");
    }
    println!("   ────────────────────────────────────────\n");

    println!(
        "💾 优化后的指令已写入：optimized_instructions.txt"
    );

    // -----------------------------------------------------------------------
    // 摘要
    // -----------------------------------------------------------------------

    println!();
    println!("═══════════════════════════════════════════");
    println!("  摘要");
    println!("═══════════════════════════════════════════\n");
    println!("  提示词优化器从模糊的起点迭代改进了 agent 的");
    println!("  系统指令：");
    println!("    优化前：\"回答问题\"");
    println!(
        "    优化后：（参见 optimized_instructions.txt）"
    );
    println!(
        "    分数：  {:.2} → {:.2}",
        result.initial_score, result.final_score
    );
    println!();
    println!("  演示的关键概念：");
    println!("    • 带独立优化器 LLM 的 PromptOptimizer");
    println!("    • 从 JSON 文件加载的评估集");
    println!("    • 可配置的 max_iterations 和 target_threshold");
    println!("    • 达到目标分数时提前停止");
    println!("    • 最佳指令持久化到输出文件\n");

    println!("✅ 提示词优化器示例执行成功。");
    Ok(())
}
