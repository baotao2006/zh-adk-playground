//! # 工具并发示例
//!
//! 演示 ADK-Rust 的按工具并发限制和背压策略，
//! 展示如何独立限制昂贵工具，同时允许廉价工具
//! 以更高并发运行。
//!
//! ## 展示内容
//!
//! - 使用 `tool_concurrency_overrides` 配置 `RunConfig` 实现按工具限制
//! - `BackpressurePolicy::Queue` 行为：超出限制时排队执行
//! - `BackpressurePolicy::Fail` 行为：超出限制时立即拒绝
//! - 展示并发限制对执行时长影响的计时信息
//! - 包含昂贵（网页抓取器）和廉价（计算器）工具的真实智能体场景
//!
//! ## 前置条件
//!
//! - 设置 `GOOGLE_API_KEY` 环境变量（用于 Gemini LLM 提供商）
//!
//! ## 运行
//!
//! ```bash
//! cargo run --manifest-path examples/tool_concurrency/Cargo.toml
//! ```

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::future::join_all;
use tokio::sync::Semaphore;
use tracing_subscriber::EnvFilter;

// --------------------------------
// 共享的帮助器Shared Helpers
// --------------------------------

/// 要求环境变量存在，否则返回可操作错误消息。
///
/// 错误消息包含变量名和 `.env.example` 的引用，
/// 让用户确切知道需要设置什么以及在哪里找到模板。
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
///
/// 检查错误消息中的常见模式（HTTP 状态码、关键字）
/// 并返回用户友好的解释和建议修复方案。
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
fn print_warning(message: &str) {
    println!("  ⚠ {message}");
}

/// 打印总结部分。
fn print_summary(lines: &[&str]) {
    println!("\n--- Summary ---\n");
    for line in lines {
        println!("  {line}");
    }
    println!("\n✅ Example completed successfully.");
}

// --------------------------
// 背压政策Backpressure Policy
// ----------------------------

/// 定义当工具达到并发限制时的行为。
///
/// 模拟 ADK-Rust `BackpressurePolicy` 枚举，控制
/// 运行时如何处理过多的工具调用。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackpressurePolicy {
    /// 将调用排队，等待直到有空位。
    Queue,
    /// 立即拒绝调用并返回错误。
    Fail,
}

impl std::fmt::Display for BackpressurePolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BackpressurePolicy::Queue => write!(f, "Queue"),
            BackpressurePolicy::Fail => write!(f, "Fail"),
        }
    }
}

// ---------------------------------------
// 工具并发配置Tool Concurrency Configuration
// ---------------------------------------

/// 按工具并发配置，模拟 `ToolConcurrencyConfig`。
///
/// 将工具名称映射到最大并发执行槽位，并定义
/// 超出限制时的背压策略。
struct ToolConcurrencyConfig {
    /// 按工具并发限制（tool_name → max_concurrent）。
    per_tool: HashMap<String, usize>,
    /// 当工具达到限制时的处理方式。
    backpressure: BackpressurePolicy,
}

/// 模拟带有工具并发设置的 `RunConfig`。
#[allow(dead_code)]
struct RunConfig {
    tool_concurrency: ToolConcurrencyConfig,
    model: String,
}

// --------------------------------
// 并发限制器Concurrency Limiter
// --------------------------------

/// 使用 tokio 信号量的按工具并发限制器。
///
/// 每个工具都有自己的信号量，容量等于其配置的
/// 并发限制。限制器强制执行配置的 `BackpressurePolicy`。
struct ConcurrencyLimiter {
    semaphores: HashMap<String, Arc<Semaphore>>,
    policy: BackpressurePolicy,
}

impl ConcurrencyLimiter {
    /// 从并发配置创建新的限制器。
    fn new(config: &ToolConcurrencyConfig) -> Self {
        let semaphores = config
            .per_tool
            .iter()
            .map(|(name, &limit)| (name.clone(), Arc::new(Semaphore::new(limit))))
            .collect();
        Self {
            semaphores,
            policy: config.backpressure,
        }
    }

    /// 执行工具调用，遵守并发限制。
    ///
    /// 在 `Queue` 策略下，等待许可。在 `Fail` 策略下，
    /// 如果没有可用许可则立即返回错误。
    async fn execute<F, T>(
        &self,
        tool_name: &str,
        call_id: usize,
        func: F,
    ) -> Result<T, String>
    where
        F: std::future::Future<Output = T>,
    {
        let semaphore = self
            .semaphores
            .get(tool_name)
            .ok_or_else(|| format!("未配置工具 '{tool_name}' 的并发限制"))?;

        match self.policy {
            BackpressurePolicy::Queue => {
                // 等待许可（排队执行）
                let _permit = semaphore.acquire().await.map_err(|e| {
                    format!("工具 '{tool_name}' 调用 #{call_id} 的信号量已关闭：{e}")
                })?;
                Ok(func.await)
            }
            BackpressurePolicy::Fail => {
                // 尝试立即获取；如果不可用，则失败
                match semaphore.try_acquire() {
                    Ok(_permit) => Ok(func.await),
                    Err(_) => Err(format!(
                        "工具 '{tool_name}'（调用 #{call_id}）的并发限制已超出：\
                         在 Fail 策略下立即拒绝"
                    )),
                }
            }
        }
    }
}

// --------------------------------
// 模拟工具Simulated Tools
// --------------------------------

/// 模拟一个昂贵的 "web_scraper" 工具，带有 2 秒的人工延迟。
///
/// 在真实场景中，这将执行 HTTP 请求来抓取网页。
/// 延迟模拟网络延迟和页面处理时间。
async fn web_scraper(url: &str) -> String {
    tokio::time::sleep(Duration::from_secs(2)).await;
    format!("从 {url} 抓取的内容")
}

/// 模拟一个即时返回结果的廉价 "calculator" 工具。
///
/// 在真实场景中，这将执行数学计算。
/// 没有延迟，因为计算实际上是即时的。
async fn calculator(expression: &str) -> String {
    // Simple expression evaluation simulation
    let result = match expression {
        "2 + 2" => "4",
        "10 * 5" => "50",
        "100 / 4" => "25",
        "7 * 8" => "56",
        "15 + 27" => "42",
        "99 - 33" => "66",
        "12 * 12" => "144",
        "256 / 16" => "16",
        _ => "unknown",
    };
    format!("{expression} = {result}")
}

// ---------------------
// Main
// ---------------------

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // --- Environment Setup ---
    dotenvy::dotenv().ok();
    // tracing_subscriber::fmt()
    //     .with_env_filter(
    //         EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
    //     )
    //     .init();

    print_banner("工具并发");

    let api_key = require_env("GOOGLE_API_KEY")?;
    print_success(&format!("GOOGLE_API_KEY 已加载（{} 个字符）", api_key.len()));
    println!();

    // --------------------------------------------
    // 第 1 步：配置工具并发限制
    // --------------------------------------------

    print_step(1, "配置工具并发限制");

    let config = RunConfig {
        tool_concurrency: ToolConcurrencyConfig {
            per_tool: HashMap::from([
                ("web_scraper".to_string(), 2),
                ("calculator".to_string(), 8),
            ]),
            backpressure: BackpressurePolicy::Queue,
        },
        model: "gemini-2.5-flash".to_string(),
    };

    print_success("已创建带 tool_concurrency_overrides 的 RunConfig：");
    println!("      web_scraper: max_concurrency = 2（昂贵，速率受限）");
    println!("      calculator:  max_concurrency = 8（廉价，即时）");
    println!("      backpressure_policy: Queue（等待空位）");
    println!();

    // -------------------------------------------------
    // 第二步：演示背压政策::排队BackpressurePolicy::Queue
    // -------------------------------------------------

    print_step(2, "演示 BackpressurePolicy::Queue");
    print_progress("分发 6 个 web_scraper 调用，并发限制 = 2");
    print_progress("预期：3 批 × 2 秒 ≈ 6 秒总计（无限制则为 2 秒）\n");

    let queue_limiter = ConcurrencyLimiter::new(&config.tool_concurrency);

    let urls = [
        "https://example.com/page1",
        "https://example.com/page2",
        "https://example.com/page3",
        "https://example.com/page4",
        "https://example.com/page5",
        "https://example.com/page6",
    ];

    let start = Instant::now();

    // 同时调度所有6个调用 - 限制器将对它们进行排队
    let futures: Vec<_> = urls
        .iter()
        .enumerate()
        .map(|(i, url)| {
            let limiter = &queue_limiter;
            let url = *url;
            async move {
                let call_start = Instant::now();
                let result = limiter
                    .execute("web_scraper", i + 1, web_scraper(url))
                    .await;
                let elapsed = call_start.elapsed();
                (i + 1, result, elapsed)
            }
        })
        .collect();

    let results = join_all(futures).await;
    let total_elapsed = start.elapsed();

    for (call_id, result, elapsed) in &results {
        match result {
            Ok(content) => {
                print_success(&format!(
                    "Call #{call_id} completed in {:.2}s: {content}",
                    elapsed.as_secs_f64()
                ));
            }
            Err(e) => {
                print_warning(&format!("Call #{call_id} failed: {e}"));
            }
        }
    }

    println!();
    print_success(&format!(
        "6个排队的web_scraper调用的总时间：{:.2}s",
        total_elapsed.as_secs_f64()
    ));
    print_progress("无限制并发时，全部 6 个调用将在约 2 秒内完成");
    print_progress(&format!(
        "限制 = 2 时，它们以约 3 批 × 2 个执行：约 {:.0} 秒",
        total_elapsed.as_secs_f64()
    ));
    println!();

    // 同时演示计算器的高并发
    print_progress("分发 8 个 calculator 调用，并发限制 = 8");

    let expressions = [
        "2 + 2", "10 * 5", "100 / 4", "7 * 8", "15 + 27", "99 - 33", "12 * 12", "256 / 16",
    ];

    let calc_start = Instant::now();
    let calc_futures: Vec<_> = expressions
        .iter()
        .enumerate()
        .map(|(i, expr)| {
            let limiter = &queue_limiter;
            let expr = *expr;
            async move {
                limiter
                    .execute("calculator", i + 1, calculator(expr))
                    .await
            }
        })
        .collect();

    let calc_results = join_all(calc_futures).await;
    let calc_elapsed = calc_start.elapsed();

    for (i, result) in calc_results.iter().enumerate() {
        match result {
            Ok(content) => print_success(&format!("Calc #{}: {content}", i + 1)),
            Err(e) => print_warning(&format!("Calc #{}: {e}", i + 1)),
        }
    }

    println!();
    print_success(&format!(
        "8 个 calculator 调用的总时间：{:.4} 秒（全部并发，限制 = 8）",
        calc_elapsed.as_secs_f64()
    ));
    println!();

    // -----------------------------------------------------------------------
    // Step 3: Demonstrate BackpressurePolicy::Fail
    // -----------------------------------------------------------------------

    print_step(3, "演示 BackpressurePolicy::Fail");
    print_progress("分发 6 个 web_scraper 调用，并发限制 = 2");
    print_progress("预期：2 个调用立即成功，4 个被拒绝\n");

    let fail_config = ToolConcurrencyConfig {
        per_tool: HashMap::from([
            ("web_scraper".to_string(), 2),
            ("calculator".to_string(), 8),
        ]),
        backpressure: BackpressurePolicy::Fail,
    };

    let fail_limiter = Arc::new(ConcurrencyLimiter::new(&fail_config));

    let fail_start = Instant::now();

    // 在 Fail 策略下，我们需要孵化spawn任务，以便它们实际上会争夺许可
    let mut handles = Vec::new();
    for (i, url) in urls.iter().enumerate() {
        let limiter = Arc::clone(&fail_limiter);
        let url = url.to_string();
        let handle = tokio::spawn(async move {
            let call_start = Instant::now();
            let result = limiter
                .execute("web_scraper", i + 1, web_scraper(&url))
                .await;
            let elapsed = call_start.elapsed();
            (i + 1, result, elapsed)
        });
        handles.push(handle);
    }

    let fail_results: Vec<_> = join_all(handles)
        .await
        .into_iter()
        .map(|r| r.expect("task panicked"))
        .collect();

    let fail_elapsed = fail_start.elapsed();

    let mut succeeded = 0;
    let mut rejected = 0;

    for (call_id, result, elapsed) in &fail_results {
        match result {
            Ok(content) => {
                succeeded += 1;
                print_success(&format!(
                    "Call #{call_id} succeeded in {:.2}s: {content}",
                    elapsed.as_secs_f64()
                ));
            }
            Err(e) => {
                rejected += 1;
                print_warning(&format!(
                    "Call #{call_id} rejected in {:.4}s: {e}",
                    elapsed.as_secs_f64()
                ));
            }
        }
    }

    println!();
    print_success(&format!(
        "Fail 策略结果：{succeeded} 个成功，{rejected} 个被拒绝"
    ));
    print_success(&format!(
        "总时间：{:.2} 秒（被拒绝的调用立即返回）",
        fail_elapsed.as_secs_f64()
    ));
    println!();

    // --------------------------------
    // 总结
    // --------------------------------

    print_summary(&[
        &format!(
            "Queue 策略：6 个 web_scraper 调用，限制 = 2，耗时 {:.2} 秒（约 3 批 × 2 秒）",
            total_elapsed.as_secs_f64()
        ),
        &format!(
            "Queue 策略：8 个 calculator 调用，限制 = 8，耗时 {:.4} 秒（全部并发）",
            calc_elapsed.as_secs_f64()
        ),
        &format!(
            "Fail 策略：{succeeded} 个调用成功，{rejected} 个立即被拒绝"
        ),
        "按工具限制允许限制昂贵工具而不阻塞廉价工具。",
        "Queue 策略确保所有调用最终完成（延迟更高）。",
        "Fail 策略在系统过载时提供快速反馈。",
    ]);

    Ok(())
}

// --------------------------------
// 测试
// --------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_require_env_missing_variable() {
        // 使用保证不存在的变量名
        let result = require_env("ADK_TEST_NONEXISTENT_VAR_12345");
        assert!(result.is_err());
        let err = result.unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("ADK_TEST_NONEXISTENT_VAR_12345"),
            "错误消息应包含变量名，实际得到：{msg}"
        );
        assert!(
            msg.contains(".env.example"),
            "错误消息应引用 .env.example，实际得到：{msg}"
        );
    }

    #[test]
    fn test_require_env_present_variable() {
        // SAFETY: 此测试隔离运行，不会与其他线程竞争
        // 读取此特定环境变量。
        unsafe { std::env::set_var("ADK_TEST_PRESENT_VAR", "test_value") };
        let result = require_env("ADK_TEST_PRESENT_VAR");
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "test_value");
        unsafe { std::env::remove_var("ADK_TEST_PRESENT_VAR") };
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
    fn test_backpressure_policy_display() {
        assert_eq!(format!("{}", BackpressurePolicy::Queue), "Queue");
        assert_eq!(format!("{}", BackpressurePolicy::Fail), "Fail");
    }

    #[tokio::test]
    async fn test_queue_policy_all_calls_succeed() {
        let config = ToolConcurrencyConfig {
            per_tool: HashMap::from([("test_tool".to_string(), 2)]),
            backpressure: BackpressurePolicy::Queue,
        };
        let limiter = ConcurrencyLimiter::new(&config);

        // 分发 4 个调用，限制 = 2 — 全部应成功（排队）
        let futures: Vec<_> = (0..4)
            .map(|i| {
                limiter.execute("test_tool", i, async move {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                    format!("result_{i}")
                })
            })
            .collect();

        let results = join_all(futures).await;
        for result in &results {
            assert!(result.is_ok(), "所有排队的调用都应成功");
        }
        assert_eq!(results.len(), 4);
    }

    #[tokio::test]
    async fn test_fail_policy_rejects_excess_calls() {
        let config = ToolConcurrencyConfig {
            per_tool: HashMap::from([("test_tool".to_string(), 1)]),
            backpressure: BackpressurePolicy::Fail,
        };
        let limiter = Arc::new(ConcurrencyLimiter::new(&config));

        // 生成持有信号量一段时间的任务
        let limiter_clone = Arc::clone(&limiter);
        let hold_task = tokio::spawn(async move {
            limiter_clone
                .execute("test_tool", 1, async {
                    tokio::time::sleep(Duration::from_millis(200)).await;
                    "held"
                })
                .await
        });

        // 给第一个任务获取许可的时间
        tokio::time::sleep(Duration::from_millis(10)).await;

        // 此调用应立即被拒绝，因为限制 = 1 且已被占用
        let result = limiter
            .execute("test_tool", 2, async { "should_not_run" })
            .await;

        assert!(result.is_err(), "超额调用在 Fail 策略下应被拒绝");
        assert!(
            result.unwrap_err().contains("并发限制已超出"),
            "错误消息应提及并发限制"
        );

        // 清理
        let _ = hold_task.await;
    }

    #[tokio::test]
    async fn test_web_scraper_has_delay() {
        let start = Instant::now();
        let result = web_scraper("https://test.com").await;
        let elapsed = start.elapsed();

        assert!(elapsed >= Duration::from_secs(2), "web_scraper 应至少耗时 2 秒");
        assert!(result.contains("https://test.com"));
    }

    #[tokio::test]
    async fn test_calculator_is_instant() {
        let start = Instant::now();
        let result = calculator("2 + 2").await;
        let elapsed = start.elapsed();

        assert!(elapsed < Duration::from_millis(10), "calculator 应接近即时");
        assert_eq!(result, "2 + 2 = 4");
    }

    #[tokio::test]
    async fn test_concurrency_limit_enforces_batching() {
        // 限制 = 2，4 个调用各耗时 100ms，总计应为约 200ms（2 批）
        let config = ToolConcurrencyConfig {
            per_tool: HashMap::from([("slow_tool".to_string(), 2)]),
            backpressure: BackpressurePolicy::Queue,
        };
        let limiter = ConcurrencyLimiter::new(&config);

        let start = Instant::now();
        let futures: Vec<_> = (0..4)
            .map(|i| {
                limiter.execute("slow_tool", i, async move {
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    i
                })
            })
            .collect();

        let results = join_all(futures).await;
        let elapsed = start.elapsed();

        // 全部应成功
        assert!(results.iter().all(|r| r.is_ok()));
        // 应至少耗时 200ms（2 批 × 100ms），但少于 400ms
        assert!(
            elapsed >= Duration::from_millis(180),
            "2 批应至少耗时约 200ms，实际：{elapsed:?}"
        );
        assert!(
            elapsed < Duration::from_millis(400),
            "不应超过约 400ms，实际：{elapsed:?}"
        );
    }
}
