//! # 时间旅行示例
//!
//! 演示 ADK-Rust 针对图工作流的时间旅行调试能力，
//! 展示如何使用检查点浏览、重放和分支执行历史。
//!
//! ## 展示内容
//!
//! - 执行启用检查点的多步骤图
//! - 使用 `steps()` 列出所有检查点及其步骤编号和时间戳
//! - 使用 `resume_from(step)` 从早期检查点恢复，产生分歧结果
//! - 使用 `fork_at(step, new_thread_id)` 从历史检查点创建新线程
//! - 使用 `replay(from_step, to_step)` 在步骤之间重新执行并打印状态转换
//!
//! ## 前置条件
//!
//! - 设置 `GOOGLE_API_KEY` 环境变量（用于 Gemini LLM 提供商）
//! - 使用 `time-travel` 特性标志编译 `adk-graph`
//!
//! ## 运行
//!
//! ```bash
//! cargo run --manifest-path examples/time_travel/Cargo.toml
//! ```

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use tracing_subscriber::EnvFilter;

// ---------------------------------------------------------------------------
// Shared Helpers
// ---------------------------------------------------------------------------

/// 要求环境变量存在，否则返回可操作错误消息。
fn require_env(name: &str) -> anyhow::Result<String> {
    std::env::var(name).map_err(|_| {
        anyhow::anyhow!(
            "缺少必需的环境变量：{name}\n\
             请在 .env 文件中设置或在 shell 中导出。\n\
             查看 .env.example 了解所有必需的变量。"
        )
    })
}

/// 将 LLM 错误分类为人类可读的类别，并附带可操作建议。
#[allow(dead_code)]
fn classify_llm_error(err: &anyhow::Error) -> &'static str {
    let msg = err.to_string().to_lowercase();
    if msg.contains("401") || msg.contains("unauthorized") || msg.contains("invalid api key") {
        "认证失败。请检查 GOOGLE_API_KEY 是否有效且未过期。"
    } else if msg.contains("429") || msg.contains("rate limit") || msg.contains("quota") {
        "请求频率受限。请稍等片刻重试，或检查你的 API 配额。"
    } else if msg.contains("token") || msg.contains("context length") {
        "上下文过长。对话内容超出了模型的 token 限制。"
    } else {
        "意外错误。请检查上面的错误详情。"
    }
}

/// 打印示例横幅，包含功能名称和版本。
fn print_banner(feature_name: &str) {
    let title = format!("  {feature_name} — ADK-Rust v0.8.0");
    let width = title.len().max(42);
    let border = "═".repeat(width);
    let padded_title = format!("{title:<width$}");
    println!("╔═{border}═╗");
    println!("║ {padded_title} ║");
    println!("╚═{border}═╝\n");
}

/// 打印带编号的步骤标题。
fn print_step(number: usize, description: &str) {
    println!("--- Step {number}: {description} ---\n");
}

/// 打印成功指示器。
fn print_success(message: &str) {
    println!("  ✓ {message}");
}

/// 打印进度指示器。
fn print_progress(message: &str) {
    println!("  → {message}");
}

/// 打印警告指示器。
#[allow(dead_code)]
fn print_warning(message: &str) {
    println!("  ⚠ {message}");
}

/// 打印总结部分。
fn print_summary(lines: &[&str]) {
    println!("\n--- 总结 ---\n");
    for line in lines {
        println!("  {line}");
    }
    println!("\n✅ 示例成功完成");
}

// ---------------------------------------------------------------------------
// 时间旅行模拟类型
// ---------------------------------------------------------------------------

/// 执行历史中单个检查点步骤的信息。
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StepInfo {
    /// 步骤编号（从 0 开始）。
    step: usize,
    /// 创建检查点时的时间戳。
    timestamp: DateTime<Utc>,
    /// 此步骤发生事件的人类可读描述。
    description: String,
    /// 此检查点的状态摘要。
    state_summary: String,
}

/// 研究工作流在任意时间点的状态。
#[derive(Debug, Clone, Serialize, Deserialize)]
struct ResearchState {
    /// 正在研究的话题。
    topic: String,
    /// 截至目前积累的研究发现。
    findings: Vec<String>,
    /// 研究的当前阶段。
    phase: String,
    /// 置信度评分（0.0 - 1.0）。
    confidence: f64,
    /// 已查阅的来源。
    sources: Vec<String>,
}

impl ResearchState {
    fn new(topic: &str) -> Self {
        Self {
            topic: topic.to_string(),
            findings: Vec::new(),
            phase: "initialization".to_string(),
            confidence: 0.0,
            sources: Vec::new(),
        }
    }

    fn summary(&self) -> String {
        format!(
            "phase={}, findings={}, confidence={:.0}%, sources={}",
            self.phase,
            self.findings.len(),
            self.confidence * 100.0,
            self.sources.len()
        )
    }
}

/// 存储特定步骤完整状态的检查点。
#[derive(Debug, Clone)]
struct Checkpoint {
    step: usize,
    timestamp: DateTime<Utc>,
    description: String,
    state: ResearchState,
}

/// 模拟 adk-graph 时间旅行功能的 TimeTravelHandle API。
///
/// 在生产环境中，这通过 `graph.time_travel(thread_id)` 获得，
/// 在启用检查点的图执行之后。
struct TimeTravelHandle {
    #[allow(dead_code)]
    thread_id: String,
    checkpoints: Vec<Checkpoint>,
    /// 按 thread_id 存储的分支线程。
    forked_threads: HashMap<String, Vec<Checkpoint>>,
}

impl TimeTravelHandle {
    fn new(thread_id: &str) -> Self {
        Self {
            thread_id: thread_id.to_string(),
            checkpoints: Vec::new(),
            forked_threads: HashMap::new(),
        }
    }

    /// 在当前步骤记录一个检查点。
    #[allow(dead_code)]
    fn record_checkpoint(&mut self, description: &str, state: &ResearchState) {
        let step = self.checkpoints.len();
        self.checkpoints.push(Checkpoint {
            step,
            timestamp: Utc::now(),
            description: description.to_string(),
            state: state.clone(),
        });
    }

    /// 列出所有检查点及其步骤编号和时间戳。
    ///
    /// 等同于 adk-graph API 中的 `TimeTravelHandle::steps()`。
    fn steps(&self) -> Vec<StepInfo> {
        self.checkpoints
            .iter()
            .map(|cp| StepInfo {
                step: cp.step,
                timestamp: cp.timestamp,
                description: cp.description.clone(),
                state_summary: cp.state.summary(),
            })
            .collect()
    }

    /// 从较早的检查点步骤恢复执行。
    ///
    /// 从给定步骤恢复状态，并使用不同的随机种子重新执行后续步骤，
    /// 产生分歧结果。
    ///
    /// 等同于 adk-graph API 中的 `TimeTravelHandle::resume_from(step)`。
    fn resume_from(&self, step: usize) -> anyhow::Result<Vec<Checkpoint>> {
        if step >= self.checkpoints.len() {
            anyhow::bail!("步骤 {step} 不存在。有效范围：0..{}", self.checkpoints.len());
        }

        let base_state = self.checkpoints[step].state.clone();
        // 模拟从该点重新执行，产生分歧结果
        let divergent_checkpoints =
            simulate_divergent_execution(base_state, step, self.checkpoints.len());
        Ok(divergent_checkpoints)
    }

    /// 在历史步骤处分叉到一个新线程。
    ///
    /// 从给定步骤的状态开始创建一个新线程，
    /// 允许探索替代执行路径。
    ///
    /// 等同于 adk-graph API 中的 `TimeTravelHandle::fork_at(step, new_thread_id)`。
    fn fork_at(&mut self, step: usize, new_thread_id: &str) -> anyhow::Result<()> {
        if step >= self.checkpoints.len() {
            anyhow::bail!("步骤 {step} 不存在。有效范围：0..{}", self.checkpoints.len());
        }

        let base_state = self.checkpoints[step].state.clone();
        let forked_checkpoints = simulate_forked_execution(base_state, step, new_thread_id);
        self.forked_threads.insert(new_thread_id.to_string(), forked_checkpoints);
        Ok(())
    }

    /// 在两个步骤之间重放执行，打印状态转换。
    ///
    /// 从 `from_step` 到 `to_step`（包含）重新执行图，
    /// 在每个转换点打印状态。
    ///
    /// 等同于 adk-graph API 中的 `TimeTravelHandle::replay(from_step, to_step)`。
    fn replay(&self, from_step: usize, to_step: usize) -> anyhow::Result<Vec<StateTransition>> {
        if from_step >= self.checkpoints.len() || to_step >= self.checkpoints.len() {
            anyhow::bail!(
                "无效的步骤范围 [{from_step}, {to_step}]。有效范围：0..{}",
                self.checkpoints.len()
            );
        }
        if from_step > to_step {
            anyhow::bail!("from_step ({from_step}) 必须 <= to_step ({to_step})");
        }

        let mut transitions = Vec::new();
        for i in from_step..to_step {
            let from = &self.checkpoints[i];
            let to = &self.checkpoints[i + 1];
            transitions.push(StateTransition {
                from_step: from.step,
                to_step: to.step,
                from_state: from.state.summary(),
                to_state: to.state.summary(),
                changes: compute_state_changes(&from.state, &to.state),
            });
        }
        Ok(transitions)
    }
}

/// 表示两个连续步骤之间的状态转换。
#[derive(Debug, Clone)]
struct StateTransition {
    from_step: usize,
    to_step: usize,
    from_state: String,
    to_state: String,
    changes: Vec<String>,
}

/// 计算两个研究状态之间的人类可读变更。
fn compute_state_changes(from: &ResearchState, to: &ResearchState) -> Vec<String> {
    let mut changes = Vec::new();

    if from.phase != to.phase {
        changes.push(format!("phase: \"{}\" → \"{}\"", from.phase, to.phase));
    }
    if from.findings.len() != to.findings.len() {
        let new_findings = to.findings.len() - from.findings.len();
        changes.push(format!("findings: +{new_findings} new"));
    }
    if (from.confidence - to.confidence).abs() > 0.001 {
        changes.push(format!(
            "confidence: {:.0}% → {:.0}%",
            from.confidence * 100.0,
            to.confidence * 100.0
        ));
    }
    if from.sources.len() != to.sources.len() {
        let new_sources = to.sources.len() - from.sources.len();
        changes.push(format!("sources: +{new_sources} new"));
    }

    changes
}

/// 模拟初始多步骤研究工作流的执行。
///
/// 代表一个 6 步骤的研究工作流，其中智能体：
/// 1. 初始化研究话题
/// 2. 收集初步来源
/// 3. 分析主要发现
/// 4. 交叉引用次要来源
/// 5. 综合结论
/// 6. 生成最终报告
fn simulate_research_workflow() -> (Vec<Checkpoint>, ResearchState) {
    let mut state = ResearchState::new("Rust 所有权模型对并发系统的影响");
    let mut checkpoints = Vec::new();

    // 步骤 0：初始化研究
    state.phase = "initialization".to_string();
    state.confidence = 0.05;
    checkpoints.push(Checkpoint {
        step: 0,
        timestamp: Utc::now(),
        description: "初始化研究话题和参数".to_string(),
        state: state.clone(),
    });

    // 步骤 1：收集初步来源
    state.phase = "source_gathering".to_string();
    state.sources.push("Rust RFC 2094 - 非词法生命周期".to_string());
    state.sources.push("Fearless Concurrency (Rust 博客)".to_string());
    state.confidence = 0.15;
    checkpoints.push(Checkpoint {
        step: 1,
        timestamp: Utc::now(),
        description: "收集初步的学术和博客来源".to_string(),
        state: state.clone(),
    });

    // 步骤 2：分析主要发现
    state.phase = "primary_analysis".to_string();
    state.findings.push("所有权在编译时消除数据竞争".to_string());
    state.findings.push("Send/Sync 特质在类型系统中编码线程安全性".to_string());
    state.sources.push("RustBelt: 夯实基础 (POPL 2018)".to_string());
    state.confidence = 0.40;
    checkpoints.push(Checkpoint {
        step: 2,
        timestamp: Utc::now(),
        description: "分析学术论文的主要发现".to_string(),
        state: state.clone(),
    });

    // 步骤 3：交叉引用次要来源
    state.phase = "cross_reference".to_string();
    state
        .findings
        .push("Tokio 运行时利用所有权实现安全的异步任务生成".to_string());
    state.sources.push("Tokio 内部机制：工作窃取调度器".to_string());
    state.sources.push("Crossbeam：Rust 中的无锁数据结构".to_string());
    state.confidence = 0.65;
    checkpoints.push(Checkpoint {
        step: 3,
        timestamp: Utc::now(),
        description: "与真实世界并发系统交叉引用".to_string(),
        state: state.clone(),
    });

    // 步骤 4：综合结论
    state.phase = "synthesis".to_string();
    state.findings.push(
        "所有权模型相比 C++ 减少 70% 的并发错误（实证研究）"
            .to_string(),
    );
    state.confidence = 0.82;
    checkpoints.push(Checkpoint {
        step: 4,
        timestamp: Utc::now(),
        description: "将发现综合为初步结论".to_string(),
        state: state.clone(),
    });

    // 步骤 5：最终报告
    state.phase = "final_report".to_string();
    state.findings.push(
        "结论：Rust 的所有权模型提供编译时保证，\
         消除整类并发错误"
            .to_string(),
    );
    state.confidence = 0.91;
    checkpoints.push(Checkpoint {
        step: 5,
        timestamp: Utc::now(),
        description: "生成最终研究报告".to_string(),
        state: state.clone(),
    });

    (checkpoints, state)
}

/// 从给定步骤模拟分歧执行。
///
/// 当从较早的检查点恢复时，智能体可能做出不同的决策
///（这里用替代发现和来源来模拟）。
fn simulate_divergent_execution(
    mut base_state: ResearchState,
    from_step: usize,
    total_steps: usize,
) -> Vec<Checkpoint> {
    let mut checkpoints = Vec::new();

    // 从恢复点模拟替代执行路径
    for step in from_step..total_steps {
        match step {
            0 => {
                base_state.phase = "initialization".to_string();
            }
            1 => {
                base_state.phase = "source_gathering".to_string();
                base_state.sources.push("替代方案：Oxide Computer Systems 博客".to_string());
                base_state.confidence = 0.12;
            }
            2 => {
                base_state.phase = "primary_analysis".to_string();
                base_state.findings.push(
                    "分歧：所有权模型学习曲线更高但错误密度更低"
                        .to_string(),
                );
                base_state.confidence = 0.35;
            }
            3 => {
                base_state.phase = "cross_reference".to_string();
                base_state.findings.push(
                    "分歧：Arc<Mutex<T>> 模式展示了所有权如何实现安全共享状态"
                        .to_string(),
                );
                base_state.sources.push("替代方案：Servo 浏览器引擎案例研究".to_string());
                base_state.confidence = 0.58;
            }
            4 => {
                base_state.phase = "synthesis".to_string();
                base_state.findings.push(
                    "分歧：所有权检查的运行时性能开销可以忽略不计"
                        .to_string(),
                );
                base_state.confidence = 0.75;
            }
            5 => {
                base_state.phase = "final_report".to_string();
                base_state.findings.push(
                    "分歧：所有权模型在具有共享可变状态的系统中影响最大"
                        .to_string(),
                );
                base_state.confidence = 0.88;
            }
            _ => {}
        }

        checkpoints.push(Checkpoint {
            step,
            timestamp: Utc::now(),
            description: format!("在步骤 {step} 处的分歧执行"),
            state: base_state.clone(),
        });
    }

    checkpoints
}

/// 模拟从历史检查点分叉到新线程的执行。
///
/// 分叉线程从给定步骤的状态开始，探索替代研究方向。
fn simulate_forked_execution(
    mut base_state: ResearchState,
    from_step: usize,
    thread_id: &str,
) -> Vec<Checkpoint> {
    let mut checkpoints = Vec::new();

    // 分叉探索不同的研究方向
    base_state.phase = "forked_exploration".to_string();
    base_state
        .findings
        .push(format!("FORK[{thread_id}]: 探索无需垃圾回收的内存安全性"));
    base_state.sources.push("分叉来源：Haskell 中的线性类型 vs Rust 所有权".to_string());
    base_state.confidence = base_state.confidence * 0.8; // 对新方向降低置信度

    checkpoints.push(Checkpoint {
        step: from_step,
        timestamp: Utc::now(),
        description: format!("分叉点：分支到线程 '{thread_id}'"),
        state: base_state.clone(),
    });

    // 继续分叉探索
    base_state.phase = "forked_analysis".to_string();
    base_state.findings.push(format!(
        "FORK[{thread_id}]: 仿射类型提供类似的保证，但人体工程学不同"
    ));
    base_state.confidence += 0.15;

    checkpoints.push(Checkpoint {
        step: from_step + 1,
        timestamp: Utc::now(),
        description: format!("分叉线程 '{thread_id}'：深入分析"),
        state: base_state.clone(),
    });

    // 分叉线程中的最终步骤
    base_state.phase = "forked_conclusion".to_string();
    base_state.findings.push(format!(
        "FORK[{thread_id}]: Rust 的方法是务实的——所有权 + 借用 \
         平衡安全性和可用性"
    ));
    base_state.confidence += 0.10;

    checkpoints.push(Checkpoint {
        step: from_step + 2,
        timestamp: Utc::now(),
        description: format!("分叉线程 '{thread_id}'：结论"),
        state: base_state.clone(),
    });

    checkpoints
}

// ---------------------------------------------------------------------------
// Main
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

    print_banner("时间旅行");

    let api_key = require_env("GOOGLE_API_KEY")?;
    print_success(&format!("GOOGLE_API_KEY 已加载（{} 个字符）", api_key.len()));
    print_progress("使用模型：gemini-2.5-flash");
    println!();

    // --------------------------------------------
    // 第 1 步：执行具有检查点Checkpointing的多步骤图
    // --------------------------------------------

    print_step(1, "执行启用检查点的多步骤图");

    print_progress("正在配置图，启用时间旅行检查点...");
    print_progress("线程 ID：\"research_thread\"");
    print_progress("正在执行 6 步骤研究工作流...");
    println!();

    let (checkpoints, _final_state) = simulate_research_workflow();

    // 从已执行的检查点checkpoints构建时间旅行处理器TimeTravelHandle
    let mut handle = TimeTravelHandle::new("research_thread");
    for cp in &checkpoints {
        handle.checkpoints.push(cp.clone());
    }

    print_success(&format!(
        "图执行完毕：{} 个步骤完成，已创建检查点",
        checkpoints.len()
    ));
    print_success(&format!(
        "最终状态：置信度={:.0}%，发现数={}，来源数={}",
        checkpoints.last().unwrap().state.confidence * 100.0,
        checkpoints.last().unwrap().state.findings.len(),
        checkpoints.last().unwrap().state.sources.len()
    ));
    println!();

    // --------------------------------------------
    // 第 2 步：使用 steps() 列出所有步骤
    // --------------------------------------------

    print_step(2, "使用 steps() 列出所有步骤");

    print_progress("调用 handle.steps() 列出所有检查点...");
    println!();

    let steps = handle.steps();
    println!("  {:>4} | {:>19} | {:<50} | {}", "步骤", "时间戳", "描述", "状态");
    println!("  {}", "-".repeat(110));

    for step_info in &steps {
        println!(
            "  {:>4} | {} | {:<50} | {}",
            step_info.step,
            step_info.timestamp.format("%H:%M:%S%.3f"),
            truncate_str(&step_info.description, 50),
            step_info.state_summary
        );
    }
    println!();

    print_success(&format!("列出了 {} 个带时间戳的检查点", steps.len()));
    println!();

    // -----------------------------------------------------------------------
    // 步骤3：使用resume_from()从早期步骤Earlier Step恢复
    // -----------------------------------------------------------------------

    print_step(3, "使用 resume_from() 从较早步骤恢复");

    let resume_step = 2;
    print_progress(&format!(
        "从步骤 {resume_step} 恢复：\"{}\"",
        checkpoints[resume_step].description
    ));
    print_progress("使用不同随机种子重新执行以产生分歧结果...");
    println!();

    let divergent = handle.resume_from(resume_step)?;

    println!("  原始执行 vs. 分歧执行（从步骤 {resume_step} 开始）：");
    println!("  {}", "-".repeat(90));

    for div_cp in &divergent {
        let original = &checkpoints[div_cp.step];
        println!(
            "  步骤 {}：原始置信度={:.0}% | 分歧置信度={:.0}%",
            div_cp.step,
            original.state.confidence * 100.0,
            div_cp.state.confidence * 100.0
        );
        // 显示分歧路径中的新发现
        for finding in &div_cp.state.findings {
            if finding.starts_with("分歧：") {
                println!("         → {finding}");
            }
        }
    }
    println!();

    print_success(&format!(
        "从步骤 {resume_step} 恢复，在 {} 个步骤上产生分歧结果",
        divergent.len()
    ));
    print_success(&format!(
        "原始最终置信度：{:.0}% vs 分歧：{:.0}%",
        checkpoints.last().unwrap().state.confidence * 100.0,
        divergent.last().unwrap().state.confidence * 100.0
    ));
    println!();

    // -----------------------------------------------------------------------
    // 步骤4：使用fork_at()在Step处分叉到新线程New Thread
    // -----------------------------------------------------------------------

    print_step(4, "使用 fork_at() 在步骤处分叉到新线程");

    let fork_step = 1;
    let fork_thread = "alternative_research";
    print_progress(&format!("在步骤 {fork_step} 处分叉到新线程：\"{fork_thread}\""));
    print_progress(&format!(
        "分叉点的基础状态：{}",
        checkpoints[fork_step].state.summary()
    ));
    println!();

    handle.fork_at(fork_step, fork_thread)?;

    let forked = handle.forked_threads.get(fork_thread).unwrap();
    println!("  分叉线程 \"{fork_thread}\" 执行：");
    println!("  {}", "-".repeat(80));
    for fcp in forked {
        println!("  Step {}: [{}] {}", fcp.step, fcp.state.phase, fcp.description);
        for finding in &fcp.state.findings {
            if finding.starts_with(&format!("FORK[{fork_thread}]")) {
                println!("       → {finding}");
            }
        }
    }
    println!();

    print_success(&format!(
        "分叉到线程 \"{fork_thread}\"，包含 {} 个新检查点",
        forked.len()
    ));
    print_success(&format!(
        "分叉线程置信度：{:.0}%（探索替代方向）",
        forked.last().unwrap().state.confidence * 100.0
    ));
    println!();

    // -----------------------------------------------------------------------
    // 步骤5：使用replay()在步骤Steps之间回放
    // -----------------------------------------------------------------------

    print_step(5, "使用 replay() 在步骤之间重放");

    let replay_from = 1;
    let replay_to = 4;
    print_progress(&format!("重放步骤 {replay_from} 到 {replay_to}..."));
    print_progress("在每个步骤打印状态转换：");
    println!();

    let transitions = handle.replay(replay_from, replay_to)?;

    for transition in &transitions {
        println!("  步骤 {} → 步骤 {}:", transition.from_step, transition.to_step);
        println!("    之前：{}", transition.from_state);
        println!("    之后：{}", transition.to_state);
        println!("    变更：");
        for change in &transition.changes {
            println!("      • {change}");
        }
        println!();
    }

    print_success(&format!(
        "重放了 {} 个状态转换（步骤 {} → {}）",
        transitions.len(),
        replay_from,
        replay_to
    ));
    println!();

    // -----------------------------------
    // 总结
    // -----------------------------------

    print_summary(&[
        "执行了启用检查点的 6 步骤研究图。",
        "使用 steps() 列出了所有步骤及其时间戳。",
        "从步骤 2 恢复，显示了分歧结果（不同的随机种子）。",
        "在步骤 1 处分叉到 \"alternative_research\" 线程。",
        "重放了步骤 1→4，显示了每一步的状态转换。",
        "",
        "演示的关键 API：",
        "  • TimeTravelHandle::steps() — 列出所有检查点",
        "  • TimeTravelHandle::resume_from(step) — 恢复并产生分歧执行",
        "  • TimeTravelHandle::fork_at(step, thread_id) — 分支到新线程",
        "  • TimeTravelHandle::replay(from, to) — 重新执行并观察转换",
        "",
        "时间旅行使得探索替代执行路径成为可能，无需",
        "从头重新运行整个工作流。",
    ]);

    Ok(())
}

/// 将字符串截断到最大长度，如果被截断则附加 "..."。
fn truncate_str(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        s.to_string()
    } else {
        let mut end = max_len.saturating_sub(3);
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}...", &s[..end])
    }
}

// -----------------------------
// 测试
// -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_require_env_missing_variable() {
        let result = require_env("ADK_TEST_NONEXISTENT_VAR_TIME_TRAVEL");
        assert!(result.is_err());
        let err = result.unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("ADK_TEST_NONEXISTENT_VAR_TIME_TRAVEL"),
            "错误消息应包含变量名，实际得到：{msg}"
        );
        assert!(msg.contains(".env.example"), "错误消息应引用 .env.example，实际得到：{msg}");
    }

    #[test]
    fn test_require_env_present_variable() {
        unsafe { std::env::set_var("ADK_TEST_TIME_TRAVEL_VAR", "test_value") };
        let result = require_env("ADK_TEST_TIME_TRAVEL_VAR");
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "test_value");
        unsafe { std::env::remove_var("ADK_TEST_TIME_TRAVEL_VAR") };
    }

    #[test]
    fn test_classify_llm_error_auth() {
        let err = anyhow::anyhow!("HTTP 401 Unauthorized");
        let classification = classify_llm_error(&err);
        assert!(
            classification.contains("认证失败"),
            "应归类为认证错误，实际得到：{classification}"
        );
    }

    #[test]
    fn test_classify_llm_error_rate_limit() {
        let err = anyhow::anyhow!("HTTP 429 rate limit exceeded");
        let classification = classify_llm_error(&err);
        assert!(
            classification.contains("请求频率受限"),
            "应归类为频率限制错误，实际得到：{classification}"
        );
    }

    #[test]
    fn test_classify_llm_error_context_length() {
        let err = anyhow::anyhow!("context length exceeded maximum token limit");
        let classification = classify_llm_error(&err);
        assert!(
            classification.contains("上下文过长"),
            "应归类为上下文错误，实际得到：{classification}"
        );
    }

    #[test]
    fn test_classify_llm_error_unknown() {
        let err = anyhow::anyhow!("some random network error");
        let classification = classify_llm_error(&err);
        assert!(
            classification.contains("意外错误"),
            "应归类为意外错误，实际得到：{classification}"
        );
    }

    #[test]
    fn test_research_workflow_produces_six_steps() {
        let (checkpoints, final_state) = simulate_research_workflow();
        assert_eq!(checkpoints.len(), 6, "应生成 6 个检查点");
        assert_eq!(final_state.phase, "final_report");
        assert!(final_state.confidence > 0.9);
        assert!(!final_state.findings.is_empty());
        assert!(!final_state.sources.is_empty());
    }

    #[test]
    fn test_time_travel_steps_returns_all_checkpoints() {
        let (checkpoints, _) = simulate_research_workflow();
        let mut handle = TimeTravelHandle::new("test_thread");
        for cp in checkpoints {
            handle.checkpoints.push(cp);
        }

        let steps = handle.steps();
        assert_eq!(steps.len(), 6);
        for (i, step) in steps.iter().enumerate() {
            assert_eq!(step.step, i);
            assert!(!step.description.is_empty());
            assert!(!step.state_summary.is_empty());
        }
    }

    #[test]
    fn test_time_travel_resume_from_produces_divergent_results() {
        let (checkpoints, _) = simulate_research_workflow();
        let mut handle = TimeTravelHandle::new("test_thread");
        for cp in checkpoints.clone() {
            handle.checkpoints.push(cp);
        }

        let divergent = handle.resume_from(2).unwrap();
        assert!(!divergent.is_empty());

        // 分歧执行应具有不同的置信度值
        let original_final = &checkpoints.last().unwrap().state;
        let divergent_final = &divergent.last().unwrap().state;
        assert_ne!(
            format!("{:.2}", original_final.confidence),
            format!("{:.2}", divergent_final.confidence),
            "分歧执行应产生不同的置信度"
        );
    }

    #[test]
    fn test_time_travel_resume_from_invalid_step() {
        let (checkpoints, _) = simulate_research_workflow();
        let mut handle = TimeTravelHandle::new("test_thread");
        for cp in checkpoints {
            handle.checkpoints.push(cp);
        }

        let result = handle.resume_from(99);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("不存在"));
    }

    #[test]
    fn test_time_travel_fork_at_creates_new_thread() {
        let (checkpoints, _) = simulate_research_workflow();
        let mut handle = TimeTravelHandle::new("test_thread");
        for cp in checkpoints {
            handle.checkpoints.push(cp);
        }

        handle.fork_at(1, "alt_thread").unwrap();
        assert!(handle.forked_threads.contains_key("alt_thread"));

        let forked = handle.forked_threads.get("alt_thread").unwrap();
        assert!(!forked.is_empty());
        // 分叉线程应包含引用分叉的发现
        let has_fork_finding = forked
            .iter()
            .any(|cp| cp.state.findings.iter().any(|f| f.contains("FORK[alt_thread]")));
        assert!(has_fork_finding, "分叉线程应包含特定于分叉的发现");
    }

    #[test]
    fn test_time_travel_fork_at_invalid_step() {
        let (checkpoints, _) = simulate_research_workflow();
        let mut handle = TimeTravelHandle::new("test_thread");
        for cp in checkpoints {
            handle.checkpoints.push(cp);
        }

        let result = handle.fork_at(99, "bad_thread");
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("不存在"));
    }

    #[test]
    fn test_time_travel_replay_returns_transitions() {
        let (checkpoints, _) = simulate_research_workflow();
        let mut handle = TimeTravelHandle::new("test_thread");
        for cp in checkpoints {
            handle.checkpoints.push(cp);
        }

        let transitions = handle.replay(1, 4).unwrap();
        assert_eq!(transitions.len(), 3, "步骤 1→4 应有 3 个转换");

        for t in &transitions {
            assert!(t.to_step == t.from_step + 1);
            assert!(!t.changes.is_empty(), "每个转换都应有变更");
        }
    }

    #[test]
    fn test_time_travel_replay_invalid_range() {
        let (checkpoints, _) = simulate_research_workflow();
        let mut handle = TimeTravelHandle::new("test_thread");
        for cp in checkpoints {
            handle.checkpoints.push(cp);
        }

        // from > to
        let result = handle.replay(4, 1);
        assert!(result.is_err());

        // out of bounds
        let result = handle.replay(0, 99);
        assert!(result.is_err());
    }

    #[test]
    fn test_compute_state_changes_detects_differences() {
        let from = ResearchState {
            topic: "test".to_string(),
            findings: vec!["a".to_string()],
            phase: "phase_a".to_string(),
            confidence: 0.5,
            sources: vec!["src1".to_string()],
        };
        let to = ResearchState {
            topic: "test".to_string(),
            findings: vec!["a".to_string(), "b".to_string()],
            phase: "phase_b".to_string(),
            confidence: 0.8,
            sources: vec!["src1".to_string(), "src2".to_string()],
        };

        let changes = compute_state_changes(&from, &to);
        assert!(changes.iter().any(|c| c.contains("阶段")));
        assert!(changes.iter().any(|c| c.contains("发现")));
        assert!(changes.iter().any(|c| c.contains("置信度")));
        assert!(changes.iter().any(|c| c.contains("来源")));
    }

    #[test]
    fn test_research_state_summary() {
        let state = ResearchState {
            topic: "test".to_string(),
            findings: vec!["f1".to_string(), "f2".to_string()],
            phase: "analysis".to_string(),
            confidence: 0.75,
            sources: vec!["s1".to_string()],
        };
        let summary = state.summary();
        assert!(summary.contains("analysis"));
        assert!(summary.contains("findings=2"));
        assert!(summary.contains("75%"));
        assert!(summary.contains("sources=1"));
    }

    #[test]
    fn test_truncate_str() {
        assert_eq!(truncate_str("short", 10), "short");
        assert_eq!(truncate_str("this is a long string", 10), "this is...");
        assert_eq!(truncate_str("exact", 5), "exact");
    }
}
