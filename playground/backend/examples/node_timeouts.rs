//! # 节点超时示例
//!
//! 演示 ADK-Rust 的节点级超时策略，包括墙钟超时、
//! 空闲超时以及基于图的流程中的恢复动作（`OnTimeout::Fail`、`OnTimeout::Retry`、
//! `OnTimeout::Skip`）。
//!
//! ## 内容说明
//!
//! - 配置包含 `run_timeout`（墙钟）和 `idle_timeout` 的 `TimeoutPolicy`
//! - 使用 `OnTimeout::Fail` 中止超出时间预算的节点
//! - 使用 `OnTimeout::Retry { max_attempts }` 自动重试超时的节点
//! - 使用 `OnTimeout::Skip` 优雅地跳过停滞的可选节点
//! - 使用 `report_progress()` 在长时间操作期间保持节点活跃
//! - 打印超时事件和恢复动作以实现可观测性
//!
//! ## 前提条件
//!
//! - 设置 `GOOGLE_API_KEY` 环境变量（用于 Gemini LLM 提供者）
//!
//! ## 运行
//!
//! ```bash
//! cargo run --manifest-path examples/node_timeouts/Cargo.toml
//! ```

use std::time::{Duration, Instant};

use tokio::sync::mpsc;
use tokio::time::timeout;
use tracing_subscriber::EnvFilter;

// ===========================================================================
// 模拟的超时策略类型（演示规划的 ADK-Rust API）
// ===========================================================================

/// 节点超过其超时预算时的恢复动作。
#[derive(Debug, Clone)]
#[allow(dead_code)]
enum OnTimeout {
    /// 立即中止节点——图在此处失败。
    Fail,
    /// 在失败前最多重试节点 `max_attempts` 次。
    Retry { max_attempts: u32 },
    /// 跳过节点并以默认/空输出继续图执行。
    Skip,
}

/// 单个图节点的超时配置。
#[derive(Debug, Clone)]
struct TimeoutPolicy {
    /// 节点执行的最大墙钟时间。
    run_timeout: Option<Duration>,
    /// 没有进度报告时节点被视为停滞的最大持续时间。
    idle_timeout: Option<Duration>,
    /// 超时触发时的处理方式。
    on_timeout: OnTimeout,
}

/// 节点用于在长时间操作期间报告活跃度的进度句柄。
/// 发送消息会重置空闲超时计数器。
#[derive(Clone)]
struct ProgressHandle {
    sender: mpsc::Sender<()>,
}

impl ProgressHandle {
    /// 向超时监视器报告进度，重置空闲计时器。
    async fn report_progress(&self) {
        let _ = self.sender.send(()).await;
    }
}

/// 执行带有超时强制的节点的结果。
#[derive(Debug)]
enum NodeOutcome {
    /// 节点在其时间预算内成功完成。
    Success { result: String, elapsed: Duration },
    /// 节点因超出墙钟或空闲超时而中止。
    TimedOut { elapsed: Duration, action: String },
    /// 节点在超时后被跳过 (OnTimeout::Skip)。
    Skipped { reason: String, elapsed: Duration },
}

/// 一个模拟的图节点，包含名称、超时策略和异步工作函数。
struct GraphNode {
    name: String,
    policy: TimeoutPolicy,
}

// ===========================================================================
// 超时执行引擎（模拟 adk-graph 的 execute_with_timeout）
// ===========================================================================

/// 使用墙钟超时强制执行节点的任务函数。
/// 返回结果，包含计时信息和执行的恢复操作。
async fn execute_with_wall_clock_timeout<F, Fut>(
    node: &GraphNode,
    work: F,
) -> NodeOutcome
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = String>,
{
    let run_limit = node
        .policy
        .run_timeout
        .unwrap_or(Duration::from_secs(300));

    let start = Instant::now();
    match timeout(run_limit, work()).await {
        Ok(result) => NodeOutcome::Success {
            result,
            elapsed: start.elapsed(),
        },
        Err(_) => {
            let elapsed = start.elapsed();
            match &node.policy.on_timeout {
                OnTimeout::Fail => NodeOutcome::TimedOut {
                    elapsed,
                    action: "失败 — 节点已中止，图已停止".to_string(),
                },
                OnTimeout::Skip => NodeOutcome::Skipped {
                    reason: format!("墙钟超时，已耗时 {elapsed:.2?}"),
                    elapsed,
                },
                OnTimeout::Retry { .. } => NodeOutcome::TimedOut {
                    elapsed,
                    action: "重试 — 将再次尝试".to_string(),
                },
            }
        }
    }
}

/// 使用空闲超时强制执行节点的任务函数。
/// 节点必须定期调用 `progress_handle.report_progress()` 以保持活跃。
/// 如果在 `idle_timeout` 内没有报告进度，节点将被终止。
async fn execute_with_idle_timeout<F, Fut>(
    node: &GraphNode,
    work: F,
) -> NodeOutcome
where
    F: FnOnce(ProgressHandle) -> Fut,
    Fut: std::future::Future<Output = String> + Send + 'static,
{
    let idle_limit = node
        .policy
        .idle_timeout
        .unwrap_or(Duration::from_secs(300));

    let (tx, mut rx) = mpsc::channel::<()>(16);
    let handle = ProgressHandle { sender: tx };

    let start = Instant::now();

    // 将工作生成到任务中，以便独立监控进度
    let work_handle = tokio::spawn(work(handle));

    // 监控：等待进度报告；如果在 idle_limit 内没有收到，则取消
    loop {
        match timeout(idle_limit, rx.recv()).await {
            Ok(Some(())) => {
                // 已报告进度 — 重置空闲计时器（循环继续）
                continue;
            }
            Ok(None) => {
                // 通道已关闭 — 工作已完成
                break;
            }
            Err(_) => {
                // 空闲超时已触发 — 在限制内没有收到进度
                work_handle.abort();
                let elapsed = start.elapsed();
                return match &node.policy.on_timeout {
                    OnTimeout::Fail => NodeOutcome::TimedOut {
                        elapsed,
                        action: "失败 — 空闲超时，未收到进度报告".to_string(),
                    },
                    OnTimeout::Skip => NodeOutcome::Skipped {
                        reason: format!("空闲超时，已耗时 {elapsed:.2?}（无进度）"),
                        elapsed,
                    },
                    OnTimeout::Retry { .. } => NodeOutcome::TimedOut {
                        elapsed,
                        action: "重试 — 空闲超时".to_string(),
                    },
                };
            }
        }
    }

    // 工作正常完成
    match work_handle.await {
        Ok(result) => NodeOutcome::Success {
            result,
            elapsed: start.elapsed(),
        },
        Err(_) => NodeOutcome::TimedOut {
            elapsed: start.elapsed(),
            action: "失败 — 任务恐慌".to_string(),
        },
    }
}

/// 使用重试逻辑执行墙钟超时节点。
/// 最多重试 `max_attempts` 次，每次尝试逐渐加快
/// （模拟节点在重试时调整其工作）。
async fn execute_with_retry<F, Fut>(
    node: &GraphNode,
    max_attempts: u32,
    mut work_factory: F,
) -> (NodeOutcome, u32)
where
    F: FnMut(u32) -> Fut,
    Fut: std::future::Future<Output = String>,
{
    let run_limit = node
        .policy
        .run_timeout
        .unwrap_or(Duration::from_secs(300));

    let overall_start = Instant::now();

    for attempt in 1..=max_attempts {
        let start = Instant::now();
        match timeout(run_limit, work_factory(attempt)).await {
            Ok(result) => {
                return (
                    NodeOutcome::Success {
                        result,
                        elapsed: start.elapsed(),
                    },
                    attempt,
                );
            }
            Err(_) => {
                if attempt == max_attempts {
                    return (
                        NodeOutcome::TimedOut {
                            elapsed: overall_start.elapsed(),
                            action: format!(
                                "失败 — 已耗尽全部 {max_attempts} 次重试机会"
                            ),
                        },
                        attempt,
                    );
                }
                // 将在下一次迭代中重试
            }
        }
    }
    unreachable!()
}

// ===========================================================================
// 辅助工具：获取环境变量，否则退出并显示描述性消息
// ===========================================================================

/// 加载一个必需的环境变量，如果缺失则返回可操作错误。
fn require_env(name: &str) -> anyhow::Result<String> {
    std::env::var(name).map_err(|_| {
        anyhow::anyhow!(
            "缺少必需的环境变量：{name}\n\
             请在 .env 文件中设置或在 shell 中导出。\n\
             查看 .env.example 了解所有必需的变量。"
        )
    })
}

// ===========================================================================
// 辅助工具：将常见 LLM 错误分类为可操作类别
// ===========================================================================

/// 检查错误消息并返回人类可读的分类。
#[allow(dead_code)]
fn classify_llm_error(err: &anyhow::Error) -> &'static str {
    let msg = err.to_string().to_lowercase();
    if msg.contains("401") || msg.contains("unauthorized") || msg.contains("invalid api key") {
        "身份验证失败。请检查 GOOGLE_API_KEY 是否有效且未过期。"
    } else if msg.contains("429") || msg.contains("rate limit") || msg.contains("quota") {
        "请求频率受限。请稍后再试，或检查您的 API 配额。"
    } else if msg.contains("token") || msg.contains("context length") {
        "上下文过长。对话已超出模型的 token 限制。"
    } else {
        "意外错误。请查看上方错误详情。"
    }
}

// ===========================================================================
// 输出格式化辅助工具
// ===========================================================================

fn print_banner() {
    println!("╔══════════════════════════════════════════╗");
    println!("║  节点超时 — ADK-Rust v0.8.0              ║");
    println!("╚══════════════════════════════════════════╝\n");
}

fn print_step(n: u32, description: &str) {
    println!("--- 步骤 {n}：{description} ---\n");
}

fn print_success(msg: &str) {
    println!("  ✓ {msg}");
}

fn print_progress(msg: &str) {
    println!("  → {msg}");
}

fn print_warning(msg: &str) {
    println!("  ⚠ {msg}");
}

fn print_summary(lines: &[&str]) {
    println!("\n--- 摘要 ---\n");
    for line in lines {
        println!("  {line}");
    }
    println!("\n✅ 示例执行成功。");
}

// ===========================================================================
// 主函数
// ===========================================================================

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
    print_progress("使用的模型：gemini-2.5-flash（超时演示使用模拟节点）\n");

    // ===================================================================
    // 步骤 1：为三个节点配置超时策略
    // ===================================================================

    print_step(1, "配置超时策略");

    let fail_node = GraphNode {
        name: "fast_research".to_string(),
        policy: TimeoutPolicy {
            run_timeout: Some(Duration::from_secs(2)),
            idle_timeout: None,
            on_timeout: OnTimeout::Fail,
        },
    };
    print_success(&format!(
        "节点 '{}'：run_timeout=2s，on_timeout=Fail",
        fail_node.name
    ));

    let retry_node = GraphNode {
        name: "retry_analysis".to_string(),
        policy: TimeoutPolicy {
            run_timeout: Some(Duration::from_secs(3)),
            idle_timeout: None,
            on_timeout: OnTimeout::Retry { max_attempts: 3 },
        },
    };
    print_success(&format!(
        "节点 '{}'：run_timeout=3s，on_timeout=Retry(max_attempts=3)",
        retry_node.name
    ));

    let skip_node = GraphNode {
        name: "optional_enrichment".to_string(),
        policy: TimeoutPolicy {
            run_timeout: None,
            idle_timeout: Some(Duration::from_secs(2)),
            on_timeout: OnTimeout::Skip,
        },
    };
    print_success(&format!(
        "节点 '{}'：idle_timeout=2s，on_timeout=Skip",
        skip_node.name
    ));

    println!();

    // ===================================================================
    // 步骤 2：执行带有 OnTimeout::Fail 的节点（墙钟超时）
    // ===================================================================

    print_step(2, "执行 'fast_research' — 墙钟超时 → 失败");
    print_progress("节点有意休眠 4 秒，但墙钟限制为 2 秒...");

    let outcome = execute_with_wall_clock_timeout(&fail_node, || async {
        // 模拟耗时 4 秒的昂贵研究（超出 2 秒限制）
        tokio::time::sleep(Duration::from_secs(4)).await;
        "研究完成：找到 15 篇相关论文".to_string()
    })
    .await;

    match &outcome {
        NodeOutcome::TimedOut { elapsed, action } => {
            print_warning(&format!(
                "节点 '{}' 超时，已耗时 {elapsed:.2?}",
                fail_node.name
            ));
            print_warning(&format!("恢复操作：{action}"));
        }
        NodeOutcome::Success { result, elapsed } => {
            print_success(&format!(
                "节点 '{}' 在 {elapsed:.2?} 内完成：{result}",
                fail_node.name
            ));
        }
        NodeOutcome::Skipped { reason, .. } => {
            print_progress(&format!("节点 '{}' 已跳过：{reason}", fail_node.name));
        }
    }

    println!();

    // ===================================================================
    // 步骤 3：执行带有 OnTimeout::Retry 的节点（墙钟超时）
    // ===================================================================

    print_step(
        3,
        "执行 'retry_analysis' — 墙钟超时 → 重试（最多 3 次）",
    );
    print_progress("节点在每次重试尝试中调整工作持续时间...");
    print_progress("  尝试 1：休眠 5 秒（超出 3 秒限制 → 超时）");
    print_progress("  尝试 2：休眠 4 秒（超出 3 秒限制 → 超时）");
    print_progress("  尝试 3：休眠 2 秒（在 3 秒限制内 → 成功！)");

    let (outcome, attempts) = execute_with_retry(
        &retry_node,
        3,
        |attempt| async move {
            // 模拟每次重试时逐渐加快的工作：
            // 尝试 1：5 秒（太慢），尝试 2：4 秒（太慢），尝试 3：2 秒（足够快）
            let sleep_duration = match attempt {
                1 => Duration::from_millis(5000),
                2 => Duration::from_millis(4000),
                _ => Duration::from_millis(2000),
            };
            tokio::time::sleep(sleep_duration).await;
            format!("第 {attempt} 次尝试分析完成：情感=正面，置信度=0.87")
        },
    )
    .await;

    match &outcome {
        NodeOutcome::Success { result, elapsed } => {
            print_success(&format!(
                "节点 '{}' 在第 {attempts} 次尝试时成功，耗时 {elapsed:.2?}",
                retry_node.name
            ));
            print_success(&format!("结果：{result}"));
        }
        NodeOutcome::TimedOut { elapsed, action } => {
            print_warning(&format!(
                "节点 '{}' 在 {attempts} 次尝试后失败（已耗时 {elapsed:.2?}）",
                retry_node.name
            ));
            print_warning(&format!("恢复操作：{action}"));
        }
        _ => {}
    }

    println!();

    // ===================================================================
    // 步骤 4：执行带有 OnTimeout::Skip 的节点（空闲超时 — 停滞）
    // ===================================================================

    print_step(
        4,
        "执行 'optional_enrichment' — 空闲超时 → 跳过（节点停滞）",
    );
    print_progress("节点报告一次进度后停止 — 空闲超时将在 2 秒后触发...");

    let outcome = execute_with_idle_timeout(&skip_node, |handle| async move {
        // 报告初始进度
        handle.report_progress().await;

        // 做一些初始工作
        tokio::time::sleep(Duration::from_millis(500)).await;
        handle.report_progress().await;

        // 现在节点“停滞”——停止报告进度超过 idle_timeout 的时间
        // 这模拟了节点等待从不响应的外部资源的情况
        tokio::time::sleep(Duration::from_secs(10)).await;

        "富化数据：已添加 5 个元数据字段".to_string()
    })
    .await;

    match &outcome {
        NodeOutcome::Skipped { reason, elapsed } => {
            print_warning(&format!(
                "节点 '{}' 空闲超时，已耗时 {elapsed:.2?}",
                skip_node.name
            ));
            print_progress(&format!("恢复操作：跳过 — {reason}"));
            print_progress("图在没有富化数据的情况下继续执行（优雅降级）");
        }
        NodeOutcome::Success { result, elapsed } => {
            print_success(&format!(
                "节点 '{}' 在 {elapsed:.2?} 内完成：{result}",
                skip_node.name
            ));
        }
        NodeOutcome::TimedOut { elapsed, action } => {
            print_warning(&format!(
                "节点 '{}' 超时，已耗时 {elapsed:.2?}：{action}",
                skip_node.name
            ));
        }
    }

    println!();

    // ===================================================================
    // 步骤 5：演示 report_progress() 保持节点活跃
    // ===================================================================

    print_step(
        5,
        "演示 report_progress() — 节点避免空闲超时",
    );

    let progress_node = GraphNode {
        name: "active_enrichment".to_string(),
        policy: TimeoutPolicy {
            run_timeout: None,
            idle_timeout: Some(Duration::from_secs(2)),
            on_timeout: OnTimeout::Fail,
        },
    };
    print_progress(&format!(
        "节点 '{}'：idle_timeout=2s，但每秒报告一次进度",
        progress_node.name
    ));
    print_progress("总工作约需 4 秒 — 若无进度报告则会超时...");

    let outcome = execute_with_idle_timeout(&progress_node, |handle| async move {
        let mut collected = Vec::new();

        // 模拟 4 个工作阶段，每个约 1 秒，阶段间报告进度
        for phase in 1..=4 {
            tokio::time::sleep(Duration::from_millis(900)).await;
            handle.report_progress().await;
            collected.push(format!("阶段_{phase}"));
            // 在实际场景中会打印以增强可观测性
        }

        format!("富化完成：已处理 {} 个阶段", collected.len())
    })
    .await;

    match &outcome {
        NodeOutcome::Success { result, elapsed } => {
            print_success(&format!(
                "节点 '{}' 在 {elapsed:.2?} 内完成（成功渡过 4 个空闲窗口！）",
                progress_node.name
            ));
            print_success(&format!("结果：{result}"));
        }
        NodeOutcome::TimedOut { elapsed, action } => {
            print_warning(&format!(
                "节点 '{}' 意外超时，已耗时 {elapsed:.2?}：{action}",
                progress_node.name
            ));
        }
        NodeOutcome::Skipped { reason, .. } => {
            print_progress(&format!("节点 '{}' 已跳过：{reason}", progress_node.name));
        }
    }

    println!();

    // ===================================================================
    // 摘要
    // ===================================================================

    print_summary(&[
        "已配置超时策略：4 个节点具有不同的恢复动作",
        "",
        "节点 'fast_research'：       run_timeout=2s，OnTimeout::Fail",
        "  → 超时并被中止（故意超出限制）",
        "",
        "节点 'retry_analysis'：      run_timeout=3s，OnTimeout::Retry(3)",
        "  → 超时两次，在第 3 次尝试时成功（调整了工作）",
        "",
        "节点 'optional_enrichment'： idle_timeout=2s，OnTimeout::Skip",
        "  → 停滞（无进度），优雅跳过",
        "",
        "节点 'active_enrichment'：   idle_timeout=2s，report_progress()",
        "  → 每约 1 秒报告一次进度，完成 4 秒工作未超时",
        "",
        "关键要点：",
        "  • run_timeout 强制硬性墙钟截止时间",
        "  • idle_timeout 检测停止进度的停滞节点",
        "  • report_progress() 重置空闲计时器 — 保持活跃节点存活",
        "  • OnTimeout::Retry 为临时缓慢提供自动恢复能力",
        "  • OnTimeout::Skip 为可选工作启用优雅降级",
    ]);

    Ok(())
}

// ===========================================================================
// 测试
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_require_env_missing_variable() {
        let result = require_env("DEFINITELY_NOT_SET_XYZ_12345");
        assert!(result.is_err());
        let err_msg = result.unwrap_err().to_string();
        assert!(
            err_msg.contains("DEFINITELY_NOT_SET_XYZ_12345"),
            "错误消息应包含变量名称"
        );
        assert!(
            err_msg.contains(".env.example"),
            "错误消息应引用 .env.example"
        );
    }

    #[test]
    fn test_require_env_present_variable() {
        unsafe { std::env::set_var("TEST_NODE_TIMEOUTS_VAR", "test_value") };
        let result = require_env("TEST_NODE_TIMEOUTS_VAR");
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "test_value");
        unsafe { std::env::remove_var("TEST_NODE_TIMEOUTS_VAR") };
    }

    #[test]
    fn test_classify_llm_error_auth() {
        let err = anyhow::anyhow!("HTTP 401 Unauthorized");
        assert!(classify_llm_error(&err).contains("身份验证失败"));
    }

    #[test]
    fn test_classify_llm_error_rate_limit() {
        let err = anyhow::anyhow!("429 Too Many Requests - rate limit exceeded");
        assert!(classify_llm_error(&err).contains("请求频率受限"));
    }

    #[test]
    fn test_classify_llm_error_token_limit() {
        let err = anyhow::anyhow!("token limit exceeded: context length too large");
        assert!(classify_llm_error(&err).contains("上下文过长"));
    }

    #[test]
    fn test_classify_llm_error_unknown() {
        let err = anyhow::anyhow!("some random network failure");
        assert!(classify_llm_error(&err).contains("意外错误"));
    }

    #[tokio::test]
    async fn test_wall_clock_timeout_fires() {
        let node = GraphNode {
            name: "test_node".to_string(),
            policy: TimeoutPolicy {
                run_timeout: Some(Duration::from_millis(100)),
                idle_timeout: None,
                on_timeout: OnTimeout::Fail,
            },
        };

        let outcome = execute_with_wall_clock_timeout(&node, || async {
            tokio::time::sleep(Duration::from_secs(5)).await;
            "不应到达此处".to_string()
        })
        .await;

        assert!(matches!(outcome, NodeOutcome::TimedOut { .. }));
    }

    #[tokio::test]
    async fn test_wall_clock_timeout_success() {
        let node = GraphNode {
            name: "test_node".to_string(),
            policy: TimeoutPolicy {
                run_timeout: Some(Duration::from_secs(5)),
                idle_timeout: None,
                on_timeout: OnTimeout::Fail,
            },
        };

        let outcome = execute_with_wall_clock_timeout(&node, || async {
            tokio::time::sleep(Duration::from_millis(10)).await;
            "完成".to_string()
        })
        .await;

        assert!(matches!(outcome, NodeOutcome::Success { .. }));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_idle_timeout_fires_when_no_progress() {
        let node = GraphNode {
            name: "stalling_node".to_string(),
            policy: TimeoutPolicy {
                run_timeout: None,
                idle_timeout: Some(Duration::from_millis(200)),
                on_timeout: OnTimeout::Skip,
            },
        };

        let outcome = execute_with_idle_timeout(&node, |handle| async move {
            // 保持句柄存活但从不调用 report_progress()
            // 空闲超时应在 200 毫秒静默后触发
            let _keep_alive = handle;
            tokio::time::sleep(Duration::from_secs(10)).await;
            "不应到达此处".to_string()
        })
        .await;

        assert!(
            matches!(outcome, NodeOutcome::Skipped { .. }),
            "期望 Skipped，实际得到 {outcome:?}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_idle_timeout_avoided_with_progress() {
        let node = GraphNode {
            name: "active_node".to_string(),
            policy: TimeoutPolicy {
                run_timeout: None,
                idle_timeout: Some(Duration::from_millis(300)),
                on_timeout: OnTimeout::Fail,
            },
        };

        let outcome = execute_with_idle_timeout(&node, |handle| async move {
            for _ in 0..3 {
                tokio::time::sleep(Duration::from_millis(200)).await;
                handle.report_progress().await;
            }
            "通过进度报告完成".to_string()
        })
        .await;

        assert!(matches!(outcome, NodeOutcome::Success { .. }));
        if let NodeOutcome::Success { result, .. } = outcome {
            assert_eq!(result, "通过进度报告完成");
        }
    }

    #[tokio::test]
    async fn test_retry_succeeds_on_later_attempt() {
        let node = GraphNode {
            name: "retry_node".to_string(),
            policy: TimeoutPolicy {
                run_timeout: Some(Duration::from_millis(150)),
                idle_timeout: None,
                on_timeout: OnTimeout::Retry { max_attempts: 3 },
            },
        };

        let (outcome, attempts) = execute_with_retry(&node, 3, |attempt| async move {
            let delay = match attempt {
                1 => Duration::from_millis(500), // 太慢
                2 => Duration::from_millis(500), // 太慢
                _ => Duration::from_millis(50),  // 足够快
            };
            tokio::time::sleep(delay).await;
            format!("第 {attempt} 次尝试完成")
        })
        .await;

        assert_eq!(attempts, 3);
        assert!(matches!(outcome, NodeOutcome::Success { .. }));
    }
}
