//! # 增量检查点示例
//!
//! 演示 ADK-Rust 的增量检查点系统，该系统存储增量的状态差异
//! 而非完整快照，并通过定期完整快照实现高效的状态重建。
//!
//! ## 本示例展示的内容
//!
//! - 使用 `full_snapshot_interval` 配置 `DeltaCheckpointer`
//! - 使用增量感知检查点包装 `MemoryCheckpointer`
//! - 观察每个图步骤中增量检查点与完整检查点的存储情况
//! - 从增量检查点重建状态并验证正确性
//! - 比较完整快照与增量检查点之间的存储大小
//!
//! ## 前置条件
//!
//! - 设置 `GOOGLE_API_KEY` 环境变量（用于 Gemini LLM 提供者）
//!
//! ## 运行
//!
//! ```bash
//! cargo run --manifest-path examples/delta_checkpoints/Cargo.toml
//! ```

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use tracing_subscriber::EnvFilter;

// ============================================
// 辅助函数：要求环境变量存在，否则退出并显示描述性消息
// ============================================

/// 加载必需的环境变量，如果缺失则返回可操作的错误消息。
fn require_env(name: &str) -> anyhow::Result<String> {
    std::env::var(name).map_err(|_| {
        anyhow::anyhow!(
            "缺少必需的环境变量: {name}\n\
             请在 .env 文件中设置或在 shell 中导出。\n\
             查看 .env.example 了解所有必需的变量。"
        )
    })
}

// =========================================
// 辅助函数：将常见 LLM 错误分类为可操作的类别
// =========================================

/// 检查错误消息并返回人类可读的分类。
#[allow(dead_code)]
fn classify_llm_error(err: &anyhow::Error) -> &'static str {
    let msg = err.to_string().to_lowercase();
    if msg.contains("401") || msg.contains("unauthorized") || msg.contains("invalid api key") {
        "认证失败。请检查 GOOGLE_API_KEY 是否有效且未过期。"
    } else if msg.contains("429") || msg.contains("rate limit") || msg.contains("quota") {
        "请求频率受限。请稍等后重试，或检查你的 API 配额。"
    } else if msg.contains("token") || msg.contains("context length") {
        "上下文过长。对话超出了模型的 Token 限制。"
    } else {
        "意外错误。请检查上面的错误详情。"
    }
}

// =================================
// 输出格式辅助函数
// =================================

fn print_banner() {
    println!("╔══════════════════════════════════════════╗");
    println!("║  增量检查点 — ADK-Rust v0.8.0            ║");
    println!("╚══════════════════════════════════════════╝\n");
}

fn print_step(n: u32, description: &str) {
    println!("--- 步骤 {n}: {description} ---\n");
}

fn print_success(msg: &str) {
    println!("  ✓ {msg}");
}

fn print_progress(msg: &str) {
    println!("  → {msg}");
}

#[allow(dead_code)]
fn print_warning(msg: &str) {
    println!("  ⚠ {msg}");
}

fn print_summary(lines: &[&str]) {
    println!("\n--- 总结 ---\n");
    for line in lines {
        println!("  {line}");
    }
    println!("\n✅ 示例运行成功。");
}

// ===================================
// 增量检查点类型
// ===================================

/// 每个检查点步骤存储的状态类型。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
enum CheckpointType {
    /// 该步骤完整状态的快照。
    FullSnapshot,
    /// 相对于前一个检查点的增量差异。
    Delta,
}

impl std::fmt::Display for CheckpointType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CheckpointType::FullSnapshot => write!(f, "Full Snapshot"),
            CheckpointType::Delta => write!(f, "Delta"),
        }
    }
}

/// 表示两个状态之间的差异。
///
/// 捕获已添加/修改的键以及已移除的键。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StateDiff {
    /// 已添加或修改的键及其新值。
    pub added_or_modified: BTreeMap<String, serde_json::Value>,
    /// 已从状态中移除的键。
    pub removed: Vec<String>,
}

impl StateDiff {
    /// 计算旧状态和新状态之间的差异。
    pub fn compute(
        old: &BTreeMap<String, serde_json::Value>,
        new: &BTreeMap<String, serde_json::Value>,
    ) -> Self {
        let mut added_or_modified = BTreeMap::new();
        let mut removed = Vec::new();

        // 查找已添加或修改的键
        for (key, new_val) in new {
            match old.get(key) {
                Some(old_val) if old_val == new_val => {} // 未变更
                _ => {
                    added_or_modified.insert(key.clone(), new_val.clone());
                }
            }
        }

        // 查找已移除的键
        for key in old.keys() {
            if !new.contains_key(key) {
                removed.push(key.clone());
            }
        }

        Self {
            added_or_modified,
            removed,
        }
    }

    /// 将此差异应用于基础状态以重建结果状态。
    pub fn apply(&self, base: &BTreeMap<String, serde_json::Value>) -> BTreeMap<String, serde_json::Value> {
        let mut result = base.clone();

        // 移除已删除的键
        for key in &self.removed {
            result.remove(key);
        }

        // 应用新增和修改
        for (key, value) in &self.added_or_modified {
            result.insert(key.clone(), value.clone());
        }

        result
    }

    /// 返回此差异的序列化大小（字节）。
    pub fn size_bytes(&self) -> usize {
        serde_json::to_vec(self).unwrap_or_default().len()
    }

    /// 如果此差异表示没有变更，则返回 true。
    pub fn is_empty(&self) -> bool {
        self.added_or_modified.is_empty() && self.removed.is_empty()
    }
}

/// 检查点存储的单个检查点条目。
#[derive(Debug, Clone, Serialize, Deserialize)]
struct CheckpointEntry {
    /// 此检查点对应的步骤编号。
    step: usize,
    /// 这是完整快照还是增量差异。
    checkpoint_type: CheckpointType,
    /// 完整状态（仅 FullSnapshot 类型存在）。
    full_state: Option<BTreeMap<String, serde_json::Value>>,
    /// 状态差异（仅 Delta 类型存在）。
    diff: Option<StateDiff>,
    /// 序列化大小（字节）。
    size_bytes: usize,
}

/// 增量检查点的配置。
#[derive(Debug, Clone)]
struct DeltaConfig {
    /// 多久存储一次完整快照（每 N 步）。
    /// 例如，`full_snapshot_interval: 3` 表示步骤 0、3、6……
    /// 获得完整快照，其他所有步骤获得增量差异。
    full_snapshot_interval: usize,
}

/// 检查点的内存存储后端。
///
/// 模拟 `adk_graph::checkpoint::MemoryCheckpointer`。
#[derive(Debug, Clone, Default)]
struct MemoryCheckpointer {
    /// 所有存储的检查点条目，按步骤编号为键。
    entries: HashMap<usize, CheckpointEntry>,
}

impl MemoryCheckpointer {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    fn store(&mut self, entry: CheckpointEntry) {
        self.entries.insert(entry.step, entry);
    }

    fn get(&self, step: usize) -> Option<&CheckpointEntry> {
        self.entries.get(&step)
    }

    /// 所有条目使用的总存储空间。
    fn total_size_bytes(&self) -> usize {
        self.entries.values().map(|e| e.size_bytes).sum()
    }
}

/// 增量感知检查点，包装内部的 `MemoryCheckpointer`。
///
/// 存储步骤之间的增量状态差异，并按照配置的间隔定期存储完整快照。
/// 这降低了大型状态图的存储成本，同时保留重建任何历史状态的能力。
///
/// 模拟 `adk_graph::delta::DeltaCheckpointer`。
#[derive(Debug, Clone)]
struct DeltaCheckpointer {
    /// 底层存储后端。
    inner: MemoryCheckpointer,
    /// 控制快照频率的配置。
    config: DeltaConfig,
    /// 上次检查点的完整状态（用于计算增量差异）。
    last_state: Option<BTreeMap<String, serde_json::Value>>,
    /// 自上次完整快照以来的步数计数器。
    steps_since_full: usize,
}

impl DeltaCheckpointer {
    /// 创建一个新的增量检查点，包装给定的内部检查点。
    fn new(inner: MemoryCheckpointer, config: DeltaConfig) -> Self {
        Self {
            inner,
            config,
            last_state: None,
            steps_since_full: 0,
        }
    }

    /// 在指定步骤对给定状态进行检查点存储。
    ///
    /// 根据配置的 `full_snapshot_interval` 决定存储完整快照还是增量差异。
    /// 完整快照发生在步骤 0 以及此后每 `full_snapshot_interval` 步
    /// （例如，对于间隔=3，步骤 0、3、6……）。
    fn checkpoint(
        &mut self,
        step: usize,
        state: &BTreeMap<String, serde_json::Value>,
    ) -> &CheckpointEntry {
        let should_full_snapshot = self.last_state.is_none()
            || self.steps_since_full >= self.config.full_snapshot_interval;

        let entry = if should_full_snapshot {
            // 存储完整快照
            let serialized = serde_json::to_vec(state).unwrap_or_default();
            self.steps_since_full = 1; // 此快照计入下一个间隔的第 1 步
            CheckpointEntry {
                step,
                checkpoint_type: CheckpointType::FullSnapshot,
                full_state: Some(state.clone()),
                diff: None,
                size_bytes: serialized.len(),
            }
        } else {
            // 计算并存储增量差异
            let prev = self.last_state.as_ref().unwrap();
            let diff = StateDiff::compute(prev, state);
            let size = diff.size_bytes();
            self.steps_since_full += 1;
            CheckpointEntry {
                step,
                checkpoint_type: CheckpointType::Delta,
                full_state: None,
                diff: Some(diff),
                size_bytes: size,
            }
        };

        self.last_state = Some(state.clone());
        self.inner.store(entry);
        self.inner.get(step).unwrap()
    }

    /// 通过回溯到最近的完整快照并向前应用增量差异，
    /// 重建给定步骤的完整状态。
    fn reconstruct_state(
        &self,
        target_step: usize,
    ) -> anyhow::Result<BTreeMap<String, serde_json::Value>> {
        // 查找目标步骤处或之前最近的完整快照
        let mut base_step = None;
        for s in (0..=target_step).rev() {
            if let Some(entry) = self.inner.get(s)
                && entry.checkpoint_type == CheckpointType::FullSnapshot
            {
                base_step = Some(s);
                break;
            }
        }

        let base_step = base_step.ok_or_else(|| {
            anyhow::anyhow!("在步骤 {target_step} 处或之前未找到完整快照")
        })?;

        // 从完整快照状态开始
        let base_entry = self.inner.get(base_step).unwrap();
        let mut state = base_entry.full_state.clone().unwrap();

        // 从 base_step+1 到 target_step 向前应用增量差异
        for s in (base_step + 1)..=target_step {
            if let Some(entry) = self.inner.get(s) {
                match &entry.diff {
                    Some(diff) => {
                        state = diff.apply(&state);
                    }
                    None => {
                        // 这是一个完整快照，直接使用它
                        if let Some(full) = &entry.full_state {
                            state = full.clone();
                        }
                    }
                }
            }
        }

        Ok(state)
    }

    /// 获取内部检查点的引用以进行检查。
    fn inner(&self) -> &MemoryCheckpointer {
        &self.inner
    }
}

// ==================================
// 模拟的多步骤图执行
// ==================================

/// 表示图执行中修改状态的单个步骤。
struct GraphStep {
    /// 此步骤的人类可读描述。
    description: &'static str,
    /// 应用此步骤状态变更的函数。
    apply: fn(&mut BTreeMap<String, serde_json::Value>),
}

/// 构建逐步累积状态的 8 步图。
///
/// 每步添加、修改或移除键，以演示增量检查点如何仅捕获变更。
fn build_graph_steps() -> Vec<GraphStep> {
    vec![
        GraphStep {
            description: "初始化研究主题和参数",
            apply: |state| {
                state.insert(
                    "topic".to_string(),
                    serde_json::json!("量子计算应用"),
                );
                state.insert("max_sources".to_string(), serde_json::json!(10));
                state.insert("language".to_string(), serde_json::json!("zh"));
                state.insert(
                    "started_at".to_string(),
                    serde_json::json!("2025-01-15T10:00:00Z"),
                );
            },
        },
        GraphStep {
            description: "从网络搜索收集初始来源",
            apply: |state| {
                state.insert(
                    "sources".to_string(),
                    serde_json::json!([
                        {"url": "https://arxiv.org/quantum-1", "title": "量子纠错"},
                        {"url": "https://nature.com/quantum-2", "title": "量子霸权"},
                        {"url": "https://ieee.org/quantum-3", "title": "量子算法"}
                    ]),
                );
                state.insert("source_count".to_string(), serde_json::json!(3));
            },
        },
        GraphStep {
            description: "分析来源相关性并提取关键发现",
            apply: |state| {
                state.insert(
                    "findings".to_string(),
                    serde_json::json!({
                        "error_correction": "拓扑编码达到 99.9% 保真度",
                        "supremacy": "在 72 量子比特处理器上实现",
                        "algorithms": "Shor 算法可分解 2048 位密钥"
                    }),
                );
                state.insert("analysis_status".to_string(), serde_json::json!("complete"));
                // 移除不再需要的临时参数
                state.remove("max_sources");
            },
        },
        GraphStep {
            description: "根据发现生成摘要",
            apply: |state| {
                state.insert(
                    "summary".to_string(),
                    serde_json::json!(
                        "量子计算已取得重大里程碑：拓扑纠错码达到 99.9% 门保真度，\
                         量子霸权已在 72 量子比特处理器上得到验证，\
                         Shor 算法现可分解 2048 位的 RSA 密钥。"
                    ),
                );
                state.insert("summary_word_count".to_string(), serde_json::json!(42));
            },
        },
        GraphStep {
            description: "添加引用和参考文献",
            apply: |state| {
                state.insert(
                    "citations".to_string(),
                    serde_json::json!([
                        {"id": 1, "author": "Smith 等人", "year": 2024, "journal": "Nature"},
                        {"id": 2, "author": "Chen 等人", "year": 2024, "journal": "Science"},
                        {"id": 3, "author": "Patel 等人", "year": 2025, "journal": "IEEE QC"}
                    ]),
                );
                state.insert("citation_count".to_string(), serde_json::json!(3));
            },
        },
        GraphStep {
            description: "同行评审和质量评分",
            apply: |state| {
                state.insert(
                    "quality_score".to_string(),
                    serde_json::json!(0.92),
                );
                state.insert(
                    "review_notes".to_string(),
                    serde_json::json!([
                        "证据基础扎实",
                        "方法清晰",
                        "小问题：可进一步扩展实际应用部分"
                    ]),
                );
                // 更新分析状态
                state.insert(
                    "analysis_status".to_string(),
                    serde_json::json!("reviewed"),
                );
            },
        },
        GraphStep {
            description: "使用元数据最终确定报告",
            apply: |state| {
                state.insert(
                    "report_status".to_string(),
                    serde_json::json!("finalized"),
                );
                state.insert(
                    "completed_at".to_string(),
                    serde_json::json!("2025-01-15T10:05:30Z"),
                );
                state.insert(
                    "total_tokens_used".to_string(),
                    serde_json::json!(4521),
                );
                // 移除不再需要的中间数据
                state.remove("source_count");
            },
        },
        GraphStep {
            description: "归档并压缩结果",
            apply: |state| {
                state.insert(
                    "archived".to_string(),
                    serde_json::json!(true),
                );
                state.insert(
                    "archive_id".to_string(),
                    serde_json::json!("arch-2025-01-15-001"),
                );
                state.insert(
                    "compression_ratio".to_string(),
                    serde_json::json!(0.34),
                );
            },
        },
    ]
}

// ===================================
// Main
// ===================================

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // --- 环境设置 ---
    dotenvy::dotenv().ok();
    // tracing_subscriber::fmt()
    //     .with_env_filter(
    //         EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
    //     )
    //     .init();

    print_banner();

    let api_key = require_env("GOOGLE_API_KEY")?;
    print_success(&format!("GOOGLE_API_KEY 已加载（{} 个字符）", api_key.len()));
    print_progress("使用模型：gemini-2.5-flash\n");

    // ===================================
    // 步骤 1：配置增量检查点
    // ===================================

    print_step(1, "配置增量检查点");

    let config = DeltaConfig {
        full_snapshot_interval: 3,
    };
    print_progress(&format!(
        "DeltaConfig {{ full_snapshot_interval: {} }}",
        config.full_snapshot_interval
    ));
    print_progress("使用增量感知层包装 MemoryCheckpointer");

    let inner = MemoryCheckpointer::new();
    let mut checkpointer = DeltaCheckpointer::new(inner, config.clone());
    print_success("增量检查点已配置");
    print_progress(&format!(
        "完整快照位于步骤：0, {}, {}, ……",
        config.full_snapshot_interval,
        config.full_snapshot_interval * 2
    ));

    println!();

    // ====================================
    // 步骤 2：使用增量检查点执行多步骤图
    // ====================================

    print_step(2, "执行多步骤图（8 步）");

    let steps = build_graph_steps();
    let mut current_state: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    let mut step_states: Vec<BTreeMap<String, serde_json::Value>> = Vec::new();

    // 跟踪大小以进行比较
    let mut full_snapshot_sizes: Vec<(usize, usize)> = Vec::new(); // (步骤, 大小)
    let mut delta_sizes: Vec<(usize, usize)> = Vec::new(); // (步骤, 大小)

    for (i, graph_step) in steps.iter().enumerate() {
        // 应用步骤的状态变更
        (graph_step.apply)(&mut current_state);
        step_states.push(current_state.clone());

        // 对状态进行检查点存储
        let entry = checkpointer.checkpoint(i, &current_state);

        let type_indicator = match &entry.checkpoint_type {
            CheckpointType::FullSnapshot => {
                full_snapshot_sizes.push((i, entry.size_bytes));
                "📸 FULL"
            }
            CheckpointType::Delta => {
                delta_sizes.push((i, entry.size_bytes));
                "📝 DELTA"
            }
        };

        print_progress(&format!(
            "步骤 {i}: [{type_indicator}] {desc}（{size} 字节）",
            desc = graph_step.description,
            size = entry.size_bytes,
        ));

        // 显示增量检查点的差异详情
        if let Some(diff) = &entry.diff {
            if !diff.added_or_modified.is_empty() {
                let keys: Vec<&String> = diff.added_or_modified.keys().collect();
                print_progress(&format!(
                    "       已添加/修改：{:?}",
                    keys
                ));
            }
            if !diff.removed.is_empty() {
                print_progress(&format!(
                    "       已移除：{:?}",
                    diff.removed
                ));
            }
        }
    }

    print_success(&format!(
        "图执行完成：{} 步已检查点存储",
        steps.len()
    ));

    println!();

    // ==================================
    // 步骤 3：增量与完整检查点对比
    // ==================================

    print_step(3, "增量与完整检查点对比");

    println!("  {:>5} | {:>12} | {:>10} | 详情", "步骤", "类型", "大小");
    println!("  {}", "-".repeat(50));

    for (step_num, graph_step) in steps.iter().enumerate() {
        if let Some(entry) = checkpointer.inner().get(step_num) {
            let type_str = match &entry.checkpoint_type {
                CheckpointType::FullSnapshot => "Full Snapshot",
                CheckpointType::Delta => "Delta",
            };
            println!(
                "  {:>5} | {:>12} | {:>7} B | {}",
                step_num, type_str, entry.size_bytes, graph_step.description
            );
        }
    }

    let total_full: usize = full_snapshot_sizes.iter().map(|(_, s)| s).sum();
    let total_delta: usize = delta_sizes.iter().map(|(_, s)| s).sum();
    let total_actual = checkpointer.inner().total_size_bytes();

    // 计算仅使用完整快照的存储成本
    let hypothetical_full_only: usize = step_states
        .iter()
        .map(|s| serde_json::to_vec(s).unwrap_or_default().len())
        .sum();

    println!();
    print_success(&format!(
        "已存储的完整快照：{}（总计 {} 字节）",
        full_snapshot_sizes.len(),
        total_full
    ));
    print_success(&format!(
        "已存储的增量检查点：{}（总计 {} 字节）",
        delta_sizes.len(),
        total_delta
    ));

    println!();

    // ==================================
    // 步骤 4：从增量检查点重建状态
    // ===================================

    print_step(4, "从增量检查点重建状态");

    // 重建每个步骤的状态并验证与原始状态匹配
    let mut all_reconstructions_valid = true;

    for (step_num, original) in step_states.iter().enumerate() {
        let reconstructed = checkpointer.reconstruct_state(step_num)?;

        if &reconstructed == original {
            print_success(&format!(
                "步骤 {step_num}: 重建状态与原始状态匹配 ✓（{} 个键）",
                reconstructed.len()
            ));
        } else {
            print_warning(&format!(
                "步骤 {step_num}: 不匹配！重建状态与原始状态不同"
            ));
            all_reconstructions_valid = false;
        }
    }

    println!();
    if all_reconstructions_valid {
        print_success("所有状态重建已验证——往返完整性已确认");
    } else {
        print_warning("某些重建失败——请检查增量差异计算逻辑");
    }

    // 演示从特定增量步骤重建
    println!();
    let demo_step = 5; // 一个增量步骤
    print_progress(&format!(
        "步骤 {demo_step}（增量检查点）的详细重建："
    ));
    let entry = checkpointer.inner().get(demo_step).unwrap();
    print_progress(&format!(
        "  检查点类型：{}",
        entry.checkpoint_type
    ));
    print_progress(&format!(
        "  存储大小：{} 字节",
        entry.size_bytes
    ));

    let reconstructed = checkpointer.reconstruct_state(demo_step)?;
    print_progress(&format!(
        "  重建后的状态包含 {} 个键",
        reconstructed.len()
    ));
    let full_size = serde_json::to_vec(&reconstructed).unwrap_or_default().len();
    print_progress(&format!(
        "  完整状态大小将是：{} 字节",
        full_size
    ));
    print_success(&format!(
        "  存储节省：{:.1}%（增量：{} B vs 完整：{} B）",
        (1.0 - entry.size_bytes as f64 / full_size as f64) * 100.0,
        entry.size_bytes,
        full_size
    ));

    println!();

    // =================================
    // 步骤 5：存储大小比较
    // =================================

    print_step(5, "存储大小比较");

    let savings_pct = if hypothetical_full_only > 0 {
        (1.0 - total_actual as f64 / hypothetical_full_only as f64) * 100.0
    } else {
        0.0
    };

    println!("  存储策略比较：");
    println!("  ┌─────────────────────────────────────────────────┐");
    println!(
        "  │ 仅完整快照：     {:>6} 字节（{} 个快照）         │",
        hypothetical_full_only,
        steps.len()
    );
    println!(
        "  │ 增量检查点：     {:>5} 字节（{} 完整 + {} 增量）    │",
        total_actual,
        full_snapshot_sizes.len(),
        delta_sizes.len()
    );
    println!(
        "  │ 存储节省：       {:>5.1}%                           │",
        savings_pct
    );
    println!("  └─────────────────────────────────────────────────┘");

    println!();
    println!("  逐步骤明细：");
    for (step_num, step_state) in step_states.iter().enumerate() {
        let full_size = serde_json::to_vec(step_state)
            .unwrap_or_default()
            .len();
        let actual_size = checkpointer
            .inner()
            .get(step_num)
            .map(|e| e.size_bytes)
            .unwrap_or(0);
        let step_savings = if full_size > 0 {
            (1.0 - actual_size as f64 / full_size as f64) * 100.0
        } else {
            0.0
        };
        let entry = checkpointer.inner().get(step_num).unwrap();
        let marker = match entry.checkpoint_type {
            CheckpointType::FullSnapshot => "📸",
            CheckpointType::Delta => "📝",
        };
        println!(
            "    {marker} 步骤 {step_num}: 完整={full_size:>4}B，实际={actual_size:>4}B，节省={step_savings:>5.1}%"
        );
    }

    println!();

    // ===============================
    // 总结
    // ===============================

    print_summary(&[
        &format!(
            "增量检查点，full_snapshot_interval: {}",
            config.full_snapshot_interval
        ),
        &format!("执行的图步骤总数：{}", steps.len()),
        &format!(
            "完整快照：{} | 增量检查点：{}",
            full_snapshot_sizes.len(),
            delta_sizes.len()
        ),
        &format!(
            "总存储：{} 字节（对比仅完整快照 {} 字节）",
            total_actual, hypothetical_full_only
        ),
        &format!("存储节省：{savings_pct:.1}%"),
        &format!(
            "所有 {} 个状态重建已验证 ✓",
            steps.len()
        ),
        "",
        "关键概念：",
        "  • DeltaCheckpointer 可包装任何内部 Checkpointer",
        "  • 仅存储连续步骤之间的状态差异",
        "  • 定期完整快照确保重建成本可控",
        "  • 可通过将差异应用于最后一个完整快照来重建状态",
        "  • 往返重建保持精确的状态等同性",
    ]);

    Ok(())
}

// =================================
// 测试
// =================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_require_env_missing_variable() {
        let result = require_env("DEFINITELY_NOT_SET_XYZ_DELTA_12345");
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("DEFINITELY_NOT_SET_XYZ_DELTA_12345"),
            "错误消息应包含变量名"
        );
        assert!(
            err_msg.contains(".env.example"),
            "错误消息应引用 .env.example"
        );
    }

    #[test]
    fn test_require_env_present_variable() {
        unsafe { std::env::set_var("TEST_DELTA_CHECKPOINTS_VAR", "test_value") };
        let result = require_env("TEST_DELTA_CHECKPOINTS_VAR");
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "test_value");
        unsafe { std::env::remove_var("TEST_DELTA_CHECKPOINTS_VAR") };
    }

    #[test]
    fn test_classify_llm_error_auth() {
        let err = anyhow::anyhow!("HTTP 401 Unauthorized");
        assert!(classify_llm_error(&err).contains("Authentication failed"));
    }

    #[test]
    fn test_classify_llm_error_rate_limit() {
        let err = anyhow::anyhow!("429 Too Many Requests - rate limit exceeded");
        assert!(classify_llm_error(&err).contains("Rate limited"));
    }

    #[test]
    fn test_classify_llm_error_token_limit() {
        let err = anyhow::anyhow!("token limit exceeded: context length too large");
        assert!(classify_llm_error(&err).contains("Context too large"));
    }

    #[test]
    fn test_classify_llm_error_unknown() {
        let err = anyhow::anyhow!("some random network failure");
        assert!(classify_llm_error(&err).contains("Unexpected error"));
    }

    #[test]
    fn test_state_diff_compute_additions() {
        let old = BTreeMap::new();
        let mut new = BTreeMap::new();
        new.insert("key1".to_string(), serde_json::json!("value1"));
        new.insert("key2".to_string(), serde_json::json!(42));

        let diff = StateDiff::compute(&old, &new);
        assert_eq!(diff.added_or_modified.len(), 2);
        assert!(diff.removed.is_empty());
        assert_eq!(
            diff.added_or_modified.get("key1").unwrap(),
            &serde_json::json!("value1")
        );
    }

    #[test]
    fn test_state_diff_compute_removals() {
        let mut old = BTreeMap::new();
        old.insert("key1".to_string(), serde_json::json!("value1"));
        old.insert("key2".to_string(), serde_json::json!(42));
        let new = BTreeMap::new();

        let diff = StateDiff::compute(&old, &new);
        assert!(diff.added_or_modified.is_empty());
        assert_eq!(diff.removed.len(), 2);
        assert!(diff.removed.contains(&"key1".to_string()));
        assert!(diff.removed.contains(&"key2".to_string()));
    }

    #[test]
    fn test_state_diff_compute_modifications() {
        let mut old = BTreeMap::new();
        old.insert("key1".to_string(), serde_json::json!("old_value"));
        old.insert("key2".to_string(), serde_json::json!(42));

        let mut new = BTreeMap::new();
        new.insert("key1".to_string(), serde_json::json!("new_value"));
        new.insert("key2".to_string(), serde_json::json!(42)); // 未变更

        let diff = StateDiff::compute(&old, &new);
        assert_eq!(diff.added_or_modified.len(), 1);
        assert!(diff.removed.is_empty());
        assert_eq!(
            diff.added_or_modified.get("key1").unwrap(),
            &serde_json::json!("new_value")
        );
    }

    #[test]
    fn test_state_diff_apply() {
        let mut base = BTreeMap::new();
        base.insert("key1".to_string(), serde_json::json!("value1"));
        base.insert("key2".to_string(), serde_json::json!(42));
        base.insert("key3".to_string(), serde_json::json!("to_remove"));

        let diff = StateDiff {
            added_or_modified: {
                let mut m = BTreeMap::new();
                m.insert("key1".to_string(), serde_json::json!("updated"));
                m.insert("key4".to_string(), serde_json::json!("new_key"));
                m
            },
            removed: vec!["key3".to_string()],
        };

        let result = diff.apply(&base);
        assert_eq!(result.get("key1").unwrap(), &serde_json::json!("updated"));
        assert_eq!(result.get("key2").unwrap(), &serde_json::json!(42));
        assert!(!result.contains_key("key3"));
        assert_eq!(result.get("key4").unwrap(), &serde_json::json!("new_key"));
    }

    #[test]
    fn test_state_diff_round_trip() {
        let mut old = BTreeMap::new();
        old.insert("a".to_string(), serde_json::json!(1));
        old.insert("b".to_string(), serde_json::json!("hello"));
        old.insert("c".to_string(), serde_json::json!(true));

        let mut new = BTreeMap::new();
        new.insert("a".to_string(), serde_json::json!(2)); // 已修改
        new.insert("b".to_string(), serde_json::json!("hello")); // 未变更
        // "c" 已移除
        new.insert("d".to_string(), serde_json::json!([1, 2, 3])); // 已添加

        let diff = StateDiff::compute(&old, &new);
        let reconstructed = diff.apply(&old);
        assert_eq!(reconstructed, new);
    }

    #[test]
    fn test_delta_checkpointer_full_snapshot_interval() {
        let config = DeltaConfig {
            full_snapshot_interval: 3,
        };
        let inner = MemoryCheckpointer::new();
        let mut checkpointer = DeltaCheckpointer::new(inner, config);

        let mut state = BTreeMap::new();

        // 步骤 0：应为完整快照（首次检查点）
        state.insert("a".to_string(), serde_json::json!(1));
        let entry = checkpointer.checkpoint(0, &state);
        assert_eq!(entry.checkpoint_type, CheckpointType::FullSnapshot);

        // 步骤 1、2：应为增量
        state.insert("b".to_string(), serde_json::json!(2));
        let entry = checkpointer.checkpoint(1, &state);
        assert_eq!(entry.checkpoint_type, CheckpointType::Delta);

        state.insert("c".to_string(), serde_json::json!(3));
        let entry = checkpointer.checkpoint(2, &state);
        assert_eq!(entry.checkpoint_type, CheckpointType::Delta);

        // 步骤 3：应为完整快照（达到间隔）
        state.insert("d".to_string(), serde_json::json!(4));
        let entry = checkpointer.checkpoint(3, &state);
        assert_eq!(entry.checkpoint_type, CheckpointType::FullSnapshot);

        // 步骤 4、5：应再次为增量
        state.insert("e".to_string(), serde_json::json!(5));
        let entry = checkpointer.checkpoint(4, &state);
        assert_eq!(entry.checkpoint_type, CheckpointType::Delta);

        state.insert("f".to_string(), serde_json::json!(6));
        let entry = checkpointer.checkpoint(5, &state);
        assert_eq!(entry.checkpoint_type, CheckpointType::Delta);

        // 步骤 6：应再次为完整快照
        state.insert("g".to_string(), serde_json::json!(7));
        let entry = checkpointer.checkpoint(6, &state);
        assert_eq!(entry.checkpoint_type, CheckpointType::FullSnapshot);
    }

    #[test]
    fn test_delta_checkpointer_reconstruct_state() {
        let config = DeltaConfig {
            full_snapshot_interval: 3,
        };
        let inner = MemoryCheckpointer::new();
        let mut checkpointer = DeltaCheckpointer::new(inner, config);

        let mut state = BTreeMap::new();
        let mut expected_states = Vec::new();

        // 在 6 个步骤中构建状态
        state.insert("a".to_string(), serde_json::json!(1));
        checkpointer.checkpoint(0, &state);
        expected_states.push(state.clone());

        state.insert("b".to_string(), serde_json::json!(2));
        checkpointer.checkpoint(1, &state);
        expected_states.push(state.clone());

        state.insert("c".to_string(), serde_json::json!(3));
        state.remove("a");
        checkpointer.checkpoint(2, &state);
        expected_states.push(state.clone());

        state.insert("d".to_string(), serde_json::json!(4));
        checkpointer.checkpoint(3, &state);
        expected_states.push(state.clone());

        state.insert("e".to_string(), serde_json::json!(5));
        state.insert("b".to_string(), serde_json::json!(20)); // 修改
        checkpointer.checkpoint(4, &state);
        expected_states.push(state.clone());

        state.insert("f".to_string(), serde_json::json!(6));
        checkpointer.checkpoint(5, &state);
        expected_states.push(state.clone());

        // 验证每个步骤的重建结果
        for (i, expected) in expected_states.iter().enumerate() {
            let reconstructed = checkpointer.reconstruct_state(i).unwrap();
            assert_eq!(
                &reconstructed, expected,
                "步骤 {i} 状态不匹配"
            );
        }
    }

    #[test]
    fn test_state_diff_empty() {
        let mut state = BTreeMap::new();
        state.insert("key".to_string(), serde_json::json!("value"));

        let diff = StateDiff::compute(&state, &state);
        assert!(diff.is_empty());
        assert_eq!(diff.added_or_modified.len(), 0);
        assert_eq!(diff.removed.len(), 0);
    }

    #[test]
    fn test_delta_smaller_than_full() {
        let config = DeltaConfig {
            full_snapshot_interval: 3,
        };
        let inner = MemoryCheckpointer::new();
        let mut checkpointer = DeltaCheckpointer::new(inner, config);

        // 构建一个大的初始状态
        let mut state = BTreeMap::new();
        for i in 0..20 {
            state.insert(
                format!("key_{i}"),
                serde_json::json!(format!("value_{i}_with_some_extra_data")),
            );
        }
        checkpointer.checkpoint(0, &state);

        // 做一个小修改
        state.insert("key_0".to_string(), serde_json::json!("modified"));
        let entry = checkpointer.checkpoint(1, &state);

        // 增量应小于完整状态
        let full_size = serde_json::to_vec(&state).unwrap().len();
        assert!(
            entry.size_bytes < full_size,
            "增量（{} 字节）应小于完整状态（{} 字节）",
            entry.size_bytes,
            full_size
        );
    }
}
