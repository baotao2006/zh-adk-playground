//! # 延迟节点示例
//!
//! 演示 ADK-Rust 的散布-收集扇入屏障——并行的上游路径
//! 馈入到一个延迟节点，该节点等待所有（或部分）结果
//! 完成后再执行其聚合逻辑。
//!
//! ## 本示例展示的内容
//!
//! - 配置具有多个并行上游路径的图
//! - 使用 `MergeStrategy::Collect` 将所有输出收集到向量中
//! - 使用 `MergeStrategy::MergeMap` 合并上游状态映射
//! - 配置 `fan_in_timeout` 以处理缓慢的上游路径
//! - 一个基于 LLM 分支的真实并行研究场景
//!
//! ## 前置条件
//!
//! - 设置 `GOOGLE_API_KEY` 环境变量（用于 Gemini LLM 提供者）
//!
//! ## 运行
//!
//! ```bash
//! cargo run --manifest-path examples/deferred_nodes/Cargo.toml
//! ```

use std::collections::HashMap;
use std::fmt;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tracing_subscriber::EnvFilter;

// ==========================================================
// 延迟节点 API 类型（模拟 runtime-reliability-sprint API）
// ==========================================================

/// 在扇入屏障处合并多个上游输出的策略。
///
/// 当延迟节点有多个上游路径时，此枚举决定
/// 在延迟节点执行自身逻辑之前，如何组合这些路径的输出。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MergeStrategy {
    /// 将所有上游输出收集到 `Vec<serde_json::Value>` 中。
    /// 顺序与上游路径完成顺序一致。
    Collect,

    /// 合并上游输出（每个输出预期为 JSON 对象/映射）
    /// 为单个扁平映射。后面的键覆盖前面的键。
    MergeMap,
}

impl fmt::Display for MergeStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MergeStrategy::Collect => write!(f, "Collect"),
            MergeStrategy::MergeMap => write!(f, "MergeMap"),
        }
    }
}

/// 图工作流中延迟（扇入）节点的配置。
///
/// 延迟节点等待所有（或部分）上游并行路径完成后才执行。
/// `merge_strategy` 决定如何组合上游输出，
/// `fan_in_timeout` 设置等待所有上游路径的最大时间。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeferredNodeConfig {
    /// 如何组合上游输出。
    pub merge_strategy: MergeStrategy,

    /// 等待所有上游路径完成的最大时间。
    /// 如果为 `None`，延迟节点无限等待。
    /// 如果为 `Some(duration)`，截止时间前未完成的路径
    /// 将从合并结果中排除。
    pub fan_in_timeout: Option<Duration>,
}

/// 跟踪馈入延迟节点的上游路径完成状态。
#[derive(Debug, Clone)]
pub struct FanInTracker {
    /// 所有预期上游路径的名称。
    pub expected_paths: Vec<String>,
    /// 目前已收到的结果，以路径名称作为键。
    pub received: HashMap<String, serde_json::Value>,
}

impl FanInTracker {
    /// 创建一个新的跟踪器，预期从给定路径获取结果。
    pub fn new(expected_paths: Vec<String>) -> Self {
        Self { expected_paths, received: HashMap::new() }
    }

    /// 记录来自上游路径的结果。
    pub fn record(&mut self, path_name: &str, value: serde_json::Value) {
        self.received.insert(path_name.to_string(), value);
    }

    /// 检查是否所有预期路径都已报告结果。
    pub fn is_complete(&self) -> bool {
        self.expected_paths.iter().all(|p| self.received.contains_key(p))
    }

    /// 应用配置的合并策略以生成最终的合并输出。
    pub fn merge(&self, strategy: &MergeStrategy) -> serde_json::Value {
        match strategy {
            MergeStrategy::Collect => {
                let values: Vec<serde_json::Value> = self
                    .expected_paths
                    .iter()
                    .filter_map(|p| self.received.get(p).cloned())
                    .collect();
                serde_json::Value::Array(values)
            }
            MergeStrategy::MergeMap => {
                let mut merged = serde_json::Map::new();
                for path in &self.expected_paths {
                    if let Some(serde_json::Value::Object(map)) = self.received.get(path) {
                        for (k, v) in map {
                            merged.insert(k.clone(), v.clone());
                        }
                    }
                }
                serde_json::Value::Object(merged)
            }
        }
    }
}

// ==================================================
// 模拟的研究分支
// =================================================

/// 模拟一个并行研究分支，查询"人工智能"的特定方面——
/// 代表一个由 LLM 驱动的研究任务。
///
/// 每个分支有不同的模拟延迟，以演示扇入时序行为。
async fn research_history(delay: Duration) -> serde_json::Value {
    let start = Instant::now();
    tokio::time::sleep(delay).await;
    let elapsed = start.elapsed();

    serde_json::json!({
        "branch": "history",
        "topic": "History of Artificial Intelligence",
        "findings": "AI research began in the 1950s with pioneers like Alan Turing, \
                     John McCarthy, and Marvin Minsky. The Dartmouth Conference of 1956 \
                     is widely considered the birth of AI as a field. Early work focused \
                     on symbolic reasoning and expert systems, followed by the neural \
                     network renaissance in the 1980s-90s, and the deep learning \
                     revolution from 2012 onward.",
        "elapsed_ms": elapsed.as_millis()
    })
}

async fn research_technology(delay: Duration) -> serde_json::Value {
    let start = Instant::now();
    tokio::time::sleep(delay).await;
    let elapsed = start.elapsed();

    serde_json::json!({
        "branch": "technology",
        "topic": "Current AI Technologies",
        "findings": "Modern AI is dominated by transformer architectures (GPT, BERT, \
                     Gemini), diffusion models for image generation, and reinforcement \
                     learning from human feedback (RLHF). Key capabilities include \
                     natural language understanding, code generation, multimodal \
                     reasoning, and agentic tool use. Hardware advances (TPUs, H100 \
                     GPUs) enable training at unprecedented scale.",
        "elapsed_ms": elapsed.as_millis()
    })
}

async fn research_economics(delay: Duration) -> serde_json::Value {
    let start = Instant::now();
    tokio::time::sleep(delay).await;
    let elapsed = start.elapsed();

    serde_json::json!({
        "branch": "economics",
        "topic": "Economic Impact of AI",
        "findings": "AI is projected to add $15.7 trillion to the global economy by \
                     2030 (PwC). Key sectors include healthcare (drug discovery, \
                     diagnostics), finance (algorithmic trading, fraud detection), \
                     manufacturing (predictive maintenance), and services (customer \
                     support automation). Labor market impacts include both job \
                     displacement and creation of new roles.",
        "elapsed_ms": elapsed.as_millis()
    })
}

// =======================================
// 延迟节点执行逻辑
// =======================================

/// 并行执行所有研究分支，并应用延迟节点的合并策略，
/// 同时遵守配置的扇入超时时间。
///
/// 返回合并结果和时序元数据。
async fn execute_deferred_node(
    config: &DeferredNodeConfig,
    branch_delays: &[(&str, Duration)],
) -> (serde_json::Value, Duration, Vec<String>) {
    let start = Instant::now();
    let path_names: Vec<String> = branch_delays.iter().map(|(n, _)| n.to_string()).collect();
    let mut tracker = FanInTracker::new(path_names.clone());
    let mut completed_paths: Vec<String> = Vec::new();

    // 将所有研究分支生成为并发任务
    let mut handles: Vec<(String, tokio::task::JoinHandle<serde_json::Value>)> = Vec::new();

    for (name, delay) in branch_delays {
        let delay = *delay;
        let name = name.to_string();
        let name_clone = name.clone();
        let handle = match name.as_str() {
            "history" => tokio::spawn(async move { research_history(delay).await }),
            "technology" => tokio::spawn(async move { research_technology(delay).await }),
            "economics" => tokio::spawn(async move { research_economics(delay).await }),
            _ => tokio::spawn(async move {
                tokio::time::sleep(delay).await;
                serde_json::json!({"branch": name_clone, "findings": "unknown branch"})
            }),
        };
        handles.push((name, handle));
    }

    // 等待结果，可选超时
    match config.fan_in_timeout {
        Some(timeout) => {
            // 使用 tokio::time::timeout 强制扇入截止时间
            let deadline = tokio::time::sleep(timeout);
            tokio::pin!(deadline);

            for (name, handle) in handles {
                tokio::select! {
                    result = handle => {
                        if let Ok(value) = result {
                            tracker.record(&name, value);
                            completed_paths.push(name);
                        }
                    }
                    _ = &mut deadline => {
                        // 超时已到——停止等待剩余路径
                        println!("  ⚠ 扇入超时已到（{timeout:?}），\
                                  路径 '{name}' 未能及时完成");
                        break;
                    }
                }
            }
        }
        None => {
            // 无超时——等待所有路径
            for (name, handle) in handles {
                if let Ok(value) = handle.await {
                    tracker.record(&name, value);
                    completed_paths.push(name);
                }
            }
        }
    }

    let merged = tracker.merge(&config.merge_strategy);
    let total_elapsed = start.elapsed();

    (merged, total_elapsed, completed_paths)
}

// ================================================
// 辅助函数：要求环境变量存在，否则退出并显示描述性消息
// ================================================

fn require_env(name: &str) -> anyhow::Result<String> {
    std::env::var(name).map_err(|_| {
        anyhow::anyhow!(
            "缺少必需的环境变量: {name}\n\
             请在 .env 文件中设置或在 shell 中导出。\n\
             查看 .env.example 了解所有必需的变量。"
        )
    })
}

// ===========================================================================
// 辅助函数：将常见 LLM 错误分类为可操作的类别
// ===========================================================================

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

// ====================================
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

    println!("╔══════════════════════════════════════════╗");
    println!("║  延迟节点 — ADK-Rust v0.8.0              ║");
    println!("╚══════════════════════════════════════════╝\n");

    let api_key = require_env("GOOGLE_API_KEY")?;

    // ---------------------------------
    // 步骤 1：配置并行研究分支
    // ---------------------------------

    println!("--- 步骤 1：配置并行研究分支 ---\n");
    println!("  → 主题：\"人工智能\"");
    println!("  → 分支 1：历史          （模拟延迟：500ms）");
    println!("  → 分支 2：技术          （模拟延迟：800ms）");
    println!("  → 分支 3：经济          （模拟延迟：1000ms）");
    println!("  ✓ API 密钥已加载（{} 个字符）", api_key.len());
    println!("  ✓ 已配置三个并行上游路径");

    // -----------------------------------------------------------------------
    // 步骤 2：使用 MergeStrategy::Collect 执行
    // -----------------------------------------------------------------------

    println!("\n--- 步骤 2：MergeStrategy::Collect ---\n");
    println!("  → 将所有上游输出收集到 Vec<Value> 中");

    let collect_config = DeferredNodeConfig {
        merge_strategy: MergeStrategy::Collect,
        fan_in_timeout: None, // 等待所有路径
    };

    let branch_delays = vec![
        ("history", Duration::from_millis(500)),
        ("technology", Duration::from_millis(800)),
        ("economics", Duration::from_millis(1000)),
    ];

    let (collect_result, collect_elapsed, collect_paths) =
        execute_deferred_node(&collect_config, &branch_delays).await;

    println!("  ✓ 全部 {} 条路径已完成，耗时 {:?}", collect_paths.len(), collect_elapsed);
    println!("  ✓ 已完成的路径：{:?}", collect_paths);
    println!("  ✓ 合并策略：{}", collect_config.merge_strategy);
    println!(
        "  → 结果类型：包含 {} 个元素的数组",
        collect_result.as_array().map_or(0, |a| a.len())
    );

    if let Some(arr) = collect_result.as_array() {
        for (i, item) in arr.iter().enumerate() {
            if let Some(branch) = item.get("branch").and_then(|b| b.as_str()) {
                let elapsed_ms = item.get("elapsed_ms").and_then(|e| e.as_u64()).unwrap_or(0);
                println!("    [{i}] branch=\"{branch}\"，完成耗时={elapsed_ms}ms");
            }
        }
    }

    // -----------------------------------------
    // 步骤 3：使用 MergeStrategy::MergeMap 执行
    // -----------------------------------------

    println!("\n--- 步骤 3：MergeStrategy::MergeMap ---\n");
    println!("  → 将上游状态映射合并为单个映射");

    let merge_config =
        DeferredNodeConfig { merge_strategy: MergeStrategy::MergeMap, fan_in_timeout: None };

    let branch_delays = vec![
        ("history", Duration::from_millis(500)),
        ("technology", Duration::from_millis(800)),
        ("economics", Duration::from_millis(1000)),
    ];

    let (merge_result, merge_elapsed, merge_paths) =
        execute_deferred_node(&merge_config, &branch_delays).await;

    println!("  ✓ 全部 {} 条路径已完成，耗时 {:?}", merge_paths.len(), merge_elapsed);
    println!("  ✓ 合并策略：{}", merge_config.merge_strategy);

    if let Some(obj) = merge_result.as_object() {
        println!("  → 结果类型：包含 {} 个键的对象", obj.len());
        for key in obj.keys() {
            let value_preview = obj
                .get(key)
                .map(|v| {
                    let s = v.to_string();
                    if s.len() > 60 {
                        let mut end = 60;
                        while end > 0 && !s.is_char_boundary(end) {
                            end -= 1;
                        }
                        format!("{}...", &s[..end])
                    } else {
                        s
                    }
                })
                .unwrap_or_default();
            println!("    \"{key}\": {value_preview}");
        }
    }

    // ---------------------------------
    // 步骤 4：演示 fan_in_timeout
    // ---------------------------------

    println!("\n--- 步骤 4：扇入超时 ---\n");
    println!("  → 配置 fan_in_timeout = 1200ms");
    println!("  → 分支 1（历史）：    延迟 = 500ms  （将完成）");
    println!("  → 分支 2（技术）：    延迟 = 800ms  （将完成）");
    println!("  → 分支 3（经济）：    延迟 = 3000ms （将超时）");

    let timeout_config = DeferredNodeConfig {
        merge_strategy: MergeStrategy::Collect,
        fan_in_timeout: Some(Duration::from_millis(1200)),
    };

    // 一个分支故意设置较慢（3s）以触发超时
    let branch_delays_with_slow = vec![
        ("history", Duration::from_millis(500)),
        ("technology", Duration::from_millis(800)),
        ("economics", Duration::from_millis(3000)), // 慢——将超时
    ];

    let (timeout_result, timeout_elapsed, timeout_paths) =
        execute_deferred_node(&timeout_config, &branch_delays_with_slow).await;

    println!("  ✓ 延迟节点已完成，耗时 {:?}", timeout_elapsed);
    println!("  ✓ 超时前完成的路径：{:?}", timeout_paths);
    println!(
        "  → 部分结果：包含 {} 个元素的数组（预期 3 个）",
        timeout_result.as_array().map_or(0, |a| a.len())
    );

    if let Some(arr) = timeout_result.as_array() {
        for (i, item) in arr.iter().enumerate() {
            if let Some(branch) = item.get("branch").and_then(|b| b.as_str()) {
                let elapsed_ms = item.get("elapsed_ms").and_then(|e| e.as_u64()).unwrap_or(0);
                println!("    [{i}] branch=\"{branch}\"，完成耗时={elapsed_ms}ms");
            }
        }
    }

    // 检查哪些路径缺失了
    let all_expected = ["history", "technology", "economics"];
    let missed: Vec<&str> =
        all_expected.iter().filter(|p| !timeout_paths.contains(&p.to_string())).copied().collect();
    if !missed.is_empty() {
        println!("  ⚠ 因超时被排除的路径：{:?}", missed);
    }

    // -------------------------------------
    // 总结
    // -------------------------------------

    println!("\n--- 总结 ---\n");
    println!("  并行分支配置数：         3（历史、技术、经济）");
    println!(
        "  MergeStrategy::Collect：  ✓ 收集了 {} 项到 Vec 中",
        collect_result.as_array().map_or(0, |a| a.len())
    );
    println!(
        "  MergeStrategy::MergeMap： ✓ 合并为包含 {} 个键的映射",
        merge_result.as_object().map_or(0, |o| o.len())
    );
    println!(
        "  扇入超时（1200ms）：      ✓ {}/{} 条路径在截止时间前完成",
        timeout_paths.len(),
        all_expected.len()
    );
    println!("  Collect 总耗时：           {:?}", collect_elapsed);
    println!("  MergeMap 总耗时：          {:?}", merge_elapsed);
    println!("  Timeout 总耗时：           {:?}", timeout_elapsed);
    println!("\n✅ 延迟节点示例运行成功。");

    Ok(())
}

// ==============================
// 测试
// ==============================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_require_env_missing_variable() {
        let result = require_env("__ADK_TEST_NONEXISTENT_VAR_12345__");
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(err_msg.contains("__ADK_TEST_NONEXISTENT_VAR_12345__"));
        assert!(err_msg.contains(".env.example"));
    }

    #[test]
    fn test_require_env_present_variable() {
        unsafe { std::env::set_var("__ADK_TEST_PRESENT_VAR__", "test_value") };
        let result = require_env("__ADK_TEST_PRESENT_VAR__");
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "test_value");
        unsafe { std::env::remove_var("__ADK_TEST_PRESENT_VAR__") };
    }

    #[test]
    fn test_classify_llm_error_auth() {
        let err = anyhow::anyhow!("HTTP 401 Unauthorized");
        assert!(classify_llm_error(&err).contains("Authentication"));
    }

    #[test]
    fn test_classify_llm_error_rate_limit() {
        let err = anyhow::anyhow!("HTTP 429 rate limit exceeded");
        assert!(classify_llm_error(&err).contains("Rate limited"));
    }

    #[test]
    fn test_classify_llm_error_context_length() {
        let err = anyhow::anyhow!("token limit exceeded: context length too large");
        assert!(classify_llm_error(&err).contains("Context too large"));
    }

    #[test]
    fn test_classify_llm_error_unknown() {
        let err = anyhow::anyhow!("some random network error");
        assert!(classify_llm_error(&err).contains("Unexpected error"));
    }

    #[test]
    fn test_merge_strategy_display() {
        assert_eq!(format!("{}", MergeStrategy::Collect), "Collect");
        assert_eq!(format!("{}", MergeStrategy::MergeMap), "MergeMap");
    }

    #[test]
    fn test_fan_in_tracker_new() {
        let tracker = FanInTracker::new(vec!["a".to_string(), "b".to_string(), "c".to_string()]);
        assert_eq!(tracker.expected_paths.len(), 3);
        assert!(tracker.received.is_empty());
        assert!(!tracker.is_complete());
    }

    #[test]
    fn test_fan_in_tracker_record_and_complete() {
        let mut tracker = FanInTracker::new(vec!["a".to_string(), "b".to_string()]);

        tracker.record("a", serde_json::json!({"result": "alpha"}));
        assert!(!tracker.is_complete());

        tracker.record("b", serde_json::json!({"result": "beta"}));
        assert!(tracker.is_complete());
    }

    #[test]
    fn test_merge_collect() {
        let mut tracker = FanInTracker::new(vec!["x".to_string(), "y".to_string()]);
        tracker.record("x", serde_json::json!({"val": 1}));
        tracker.record("y", serde_json::json!({"val": 2}));

        let result = tracker.merge(&MergeStrategy::Collect);
        let arr = result.as_array().unwrap();
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0], serde_json::json!({"val": 1}));
        assert_eq!(arr[1], serde_json::json!({"val": 2}));
    }

    #[test]
    fn test_merge_merge_map() {
        let mut tracker = FanInTracker::new(vec!["a".to_string(), "b".to_string()]);
        tracker.record("a", serde_json::json!({"key1": "val1", "key2": "val2"}));
        tracker.record("b", serde_json::json!({"key3": "val3", "key4": "val4"}));

        let result = tracker.merge(&MergeStrategy::MergeMap);
        let obj = result.as_object().unwrap();
        assert_eq!(obj.len(), 4);
        assert_eq!(obj.get("key1").unwrap(), "val1");
        assert_eq!(obj.get("key2").unwrap(), "val2");
        assert_eq!(obj.get("key3").unwrap(), "val3");
        assert_eq!(obj.get("key4").unwrap(), "val4");
    }

    #[test]
    fn test_merge_merge_map_overwrites_duplicates() {
        let mut tracker = FanInTracker::new(vec!["first".to_string(), "second".to_string()]);
        tracker.record("first", serde_json::json!({"shared": "from_first"}));
        tracker.record("second", serde_json::json!({"shared": "from_second"}));

        let result = tracker.merge(&MergeStrategy::MergeMap);
        let obj = result.as_object().unwrap();
        // "second" 在 expected_paths 中排在 "first" 之后，因此覆盖
        assert_eq!(obj.get("shared").unwrap(), "from_second");
    }

    #[test]
    fn test_merge_collect_partial() {
        // 当并非所有路径都报告时，Collect 仅包含已收到的路径
        let mut tracker =
            FanInTracker::new(vec!["a".to_string(), "b".to_string(), "c".to_string()]);
        tracker.record("a", serde_json::json!("result_a"));
        tracker.record("c", serde_json::json!("result_c"));
        // "b" 缺失

        let result = tracker.merge(&MergeStrategy::Collect);
        let arr = result.as_array().unwrap();
        // 只有 "a" 和 "c" 存在（按 expected_paths 顺序）
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0], serde_json::json!("result_a"));
        assert_eq!(arr[1], serde_json::json!("result_c"));
    }

    #[tokio::test]
    async fn test_execute_deferred_node_collect_all_complete() {
        let config =
            DeferredNodeConfig { merge_strategy: MergeStrategy::Collect, fan_in_timeout: None };
        let delays = vec![
            ("history", Duration::from_millis(50)),
            ("technology", Duration::from_millis(100)),
            ("economics", Duration::from_millis(150)),
        ];

        let (result, _elapsed, paths) = execute_deferred_node(&config, &delays).await;

        assert_eq!(paths.len(), 3);
        let arr = result.as_array().unwrap();
        assert_eq!(arr.len(), 3);
    }

    #[tokio::test]
    async fn test_execute_deferred_node_timeout_partial() {
        let config = DeferredNodeConfig {
            merge_strategy: MergeStrategy::Collect,
            fan_in_timeout: Some(Duration::from_millis(120)),
        };
        let delays = vec![
            ("history", Duration::from_millis(50)),
            ("technology", Duration::from_millis(80)),
            ("economics", Duration::from_millis(500)), // 将超时
        ];

        let (result, _elapsed, paths) = execute_deferred_node(&config, &delays).await;

        // 至少前两个应在 120ms 超时前完成
        assert!(paths.len() >= 2);
        let arr = result.as_array().unwrap();
        assert!(arr.len() >= 2);
    }
}
