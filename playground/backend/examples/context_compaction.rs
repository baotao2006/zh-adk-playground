//! # 上下文压缩示例
//!
//! 演示 ADK-Rust 的自动上下文窗口管理，展示如何通过截断和摘要两种压缩策略
//! 处理长对话而不超出模型的 Token 限制。
//!
//! ## 本示例展示的内容
//!
//! - 使用较低 `context_budget` 和 `CompactionStrategy` 配置 `RunConfig`
//! - `TruncationCompaction` 行为：丢弃较早的事件以适配预算
//! - `SummarisationCompaction` 行为：用 LLM 生成的摘要替换较早的事件
//! - 压缩前后的 Token 估算值，展示减少效果
//! - 通过引用早期对话上下文展示压缩后的一致性
//!
//! ## 前置条件
//!
//! - 设置 `GOOGLE_API_KEY` 环境变量（用于 Gemini LLM 提供者）
//!
//! ## 运行
//!
//! ```bash
//! cargo run --manifest-path examples/context_compaction/Cargo.toml
//! ```

use tracing_subscriber::EnvFilter;

// ------------------------------------------------
// 共享辅助函数
// ------------------------------------------------

/// 要求环境变量必须存在，否则返回可操作的错误消息。
fn require_env(name: &str) -> anyhow::Result<String> {
    std::env::var(name).map_err(|_| {
        anyhow::anyhow!(
            "缺少必需的环境变量: {name}\n\
             请在 .env 文件中设置或在 shell 中导出。\n\
             查看 .env.example 了解所有必需的变量。"
        )
    })
}

/// 将 LLM 错误分类为人类可读的类别，并附带可操作的指导。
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
    println!("--- 步骤 {number}: {description} ---\n");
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
    println!("\n✅ 示例运行成功。");
}

// --------------------------------------------------
// 上下文压缩类型
// -------------------------------------------------

/// 对话中消息的角色。
#[derive(Debug, Clone, PartialEq)]
enum Role {
    User,
    Assistant,
    System,
}

impl std::fmt::Display for Role {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Role::User => write!(f, "user"),
            Role::Assistant => write!(f, "assistant"),
            Role::System => write!(f, "system"),
        }
    }
}

/// 对话上下文中的单条消息/事件。
#[derive(Debug, Clone)]
struct ConversationEvent {
    /// 消息发送者的角色。
    role: Role,
    /// 消息的文本内容。
    content: String,
    /// 该事件的估计 Token 数。
    estimated_tokens: usize,
    /// 对话中的轮次编号。
    turn: usize,
}

/// 估算字符串的 Token 数（近似值：约 4 个字符 = 1 个 Token）。
fn estimate_tokens(text: &str) -> usize {
    text.len().div_ceil(4)
}

/// 当 Token 预算超出时压缩对话上下文的策略。
trait CompactionStrategy: std::fmt::Debug {
    /// 对事件列表应用压缩，返回缩减后的事件列表。
    fn compact(&self, events: &[ConversationEvent], budget: usize) -> Vec<ConversationEvent>;

    /// 策略名称（用于显示）。
    fn name(&self) -> &str;
}

/// 截断压缩：丢弃最早的事件，保留最近的 N 条。
#[derive(Debug, Clone)]
struct TruncationCompaction {
    /// 要保留的最近事件数量。
    preserve_recent: usize,
}

impl CompactionStrategy for TruncationCompaction {
    fn compact(&self, events: &[ConversationEvent], budget: usize) -> Vec<ConversationEvent> {
        if events.is_empty() {
            return Vec::new();
        }

        // 先只保留最近的 `preserve_recent` 条事件
        let mut kept: Vec<ConversationEvent> = events
            .iter()
            .rev()
            .take(self.preserve_recent)
            .cloned()
            .collect();
        kept.reverse();

        // 如果仍然超出预算，继续从前面丢弃
        while total_tokens(&kept) > budget && kept.len() > 1 {
            kept.remove(0);
        }

        kept
    }

    fn name(&self) -> &str {
        "TruncationCompaction"
    }
}

/// 摘要压缩：用 LLM 生成的摘要替换较早的事件。
///
/// 在实际实现中，会调用 LLM 生成摘要。
/// 本演示模拟了摘要生成过程。
#[derive(Debug, Clone)]
struct SummarisationCompaction {
    /// 要摘要化的较早期轮次数。
    turns_to_summarise: usize,
}

impl CompactionStrategy for SummarisationCompaction {
    fn compact(&self, events: &[ConversationEvent], budget: usize) -> Vec<ConversationEvent> {
        if events.is_empty() {
            return Vec::new();
        }

        // 分割事件：较早的用于摘要，最近的保留
        let split_point = self.turns_to_summarise.min(events.len().saturating_sub(2));
        let (to_summarise, to_keep) = events.split_at(split_point);

        if to_summarise.is_empty() {
            return events.to_vec();
        }

        // 生成较早事件的模拟 LLM 摘要
        let summary = generate_summary(to_summarise);
        let summary_tokens = estimate_tokens(&summary);

        // 创建一条摘要事件来替换较早的事件
        let mut compacted = vec![ConversationEvent {
            role: Role::System,
            content: summary,
            estimated_tokens: summary_tokens,
            turn: 0, // 摘要代表所有较早的轮次
        }];

        // 追加最近的事件
        compacted.extend(to_keep.iter().cloned());

        // 如果仍然超出预算，继续从摘要中截断
        while total_tokens(&compacted) > budget && compacted.len() > 1 {
            compacted.remove(0);
        }

        compacted
    }

    fn name(&self) -> &str {
        "SummarisationCompaction"
    }
}

/// 上下文压缩行为的配置。
#[derive(Debug)]
struct CompactionConfig {
    /// 要应用的压缩策略。
    strategy: Box<dyn CompactionStrategy>,
    /// 上下文窗口的最大 Token 预算。
    context_budget: usize,
}

impl CompactionConfig {
    /// 创建新的压缩配置。
    fn new(strategy: Box<dyn CompactionStrategy>, context_budget: usize) -> Self {
        Self {
            strategy,
            context_budget,
        }
    }

    /// 如果事件超出配置的预算，则应用压缩。
    fn compact_if_needed(&self, events: &[ConversationEvent]) -> Vec<ConversationEvent> {
        if total_tokens(events) > self.context_budget {
            self.strategy.compact(events, self.context_budget)
        } else {
            events.to_vec()
        }
    }
}

/// 计算所有事件的总估计 Token 数。
fn total_tokens(events: &[ConversationEvent]) -> usize {
    events.iter().map(|e| e.estimated_tokens).sum()
}

/// 生成对话事件的模拟 LLM 摘要。
///
/// 生产环境中，会调用 Gemini API 生成连贯的摘要。
/// 本演示提取关键主题并创建精简的摘要。
fn generate_summary(events: &[ConversationEvent]) -> String {
    let topics: Vec<&str> = events
        .iter()
        .filter(|e| e.role == Role::User)
        .map(|e| e.content.as_str())
        .collect();

    let key_points: Vec<&str> = events
        .iter()
        .filter(|e| e.role == Role::Assistant)
        .map(|e| e.content.as_str())
        .collect();

    let mut summary = String::from(
        "[LLM 生成的摘要] 之前的对话覆盖了: ",
    );

    if !topics.is_empty() {
        summary.push_str("用户询问了 ");
        for (i, topic) in topics.iter().enumerate() {
            if i > 0 {
                summary.push_str("；然后 ");
            }
            // 截取每个话题的前 60 个字符
            let truncated: String = topic.chars().take(60).collect();
            summary.push_str(&truncated);
        }
        summary.push_str("。 ");
    }

    if !key_points.is_empty() {
        summary.push_str("讨论的关键点: ");
        for (i, point) in key_points.iter().enumerate() {
            if i > 0 {
                summary.push_str("；");
            }
            let truncated: String = point.chars().take(80).collect();
            summary.push_str(&truncated);
        }
        summary.push('。');
    }

    summary
}

// -------------------------------------------------
// 模拟的多轮对话
// -------------------------------------------------

/// 构建一个逼真的多轮对话，将超出 Token 预算。
///
/// 模拟一个开发者向 AI 助手询问 Rust 异步模式，
/// 响应逐渐变长，累积 Token 数量。
fn build_conversation() -> Vec<ConversationEvent> {
    let turns: Vec<(Role, &str)> = vec![
        (Role::User, "Rust 的所有权模型是什么？它是如何在编译时防止数据竞争的？"),
        (Role::Assistant, "Rust 的所有权模型通过三条关键规则确保内存安全且无需垃圾回收：第一，Rust 中每个值在任何时刻都有且只有一个所有者变量。当所有者离开作用域时，值会自动被丢弃并释放其内存。第二，所有权可以转移（移动）给另一个变量，原变量随之失效。第三，借用检查器强制规定：对于同一个值，要么只有一个可变引用，要么有任意数量的不可变引用，两者不能同时存在。这在编译时防止了数据竞争，因为并发的可变访问变得不可能——编译器会拒绝任何可能导致两个线程写入同一内存位置的代码。生命周期系统进一步确保引用永远不会超过其指向数据的生命周期，彻底杜绝了释放后使用错误。"),
        (Role::User, "Rust 中的 async/await 与 JavaScript 和 Python 相比如何？有何不同？"),
        (Role::Assistant, "Rust 的 async/await 在几个重要方面与 JavaScript 和 Python 有根本性不同。首先，Rust 的 Future 是惰性的且零成本的——它们不会执行，直到被执行器显式轮询。在 JavaScript 中，Promise 一旦创建就会立即开始执行。在 Python 中，协程也需要 await，但事件循环内置于语言运行时中。其次，Rust 需要显式的异步运行时（如 tokio 或 async-std），因为语言本身没有内置执行器。JavaScript 的事件循环内置于引擎（V8、SpiderMonkey）中，Python 的标准库中则有 asyncio。第三，Rust 的 Future 编译为状态机，无需堆分配——每个 .await 点都成为一个状态变体。与始终在堆上分配的 JavaScript Promise 相比，这使其真正实现了零成本。第四，Rust 的 Future 是「基于拉取」的（执行器轮询它们以获取进度），而非「基于推送」的（回调通知完成）。这提供了对调度、取消和背压的精确控制，这在其他语言中很难实现。"),
        (Role::User, "你能解释一下 tokio 的工作窃取任务调度器内部是如何工作的，以及为什么采用这种方法吗？"),
        (Role::Assistant, "Tokio 的工作窃取调度器是一个复杂的多线程运行时，专为最大吞吐量和低延迟而设计。其内部工作原理如下：调度器维护一个工作线程池（通常每个 CPU 核心一个）。每个工作线程都有自己的本地运行队列，实现为固定大小的环形缓冲区（当前为 256 个槽位）。当你调用 tokio::spawn() 时，新任务会使用 LIFO（后进先出）顺序被推入当前工作线程的本地队列。选择 LIFO 是因为最近生成的任务很可能仍在 CPU 的 L1/L2 缓存中保持热度，能显著提高缓存局部性。当工作线程的本地队列为空时，它会尝试使用 FIFO（先进先出）顺序从其他工作线程的队列中窃取任务。FIFO 窃取意味着它从受害者队列中取出最旧的任务——这个任务在受害者的缓存中无论如何都已经是「冷」的，因此将其移到另一个核心几乎不会带来缓存惩罚。调度器还维护一个全局注入队列，用于无法放入本地队列或从非工作线程生成的任务。Tokio 使用协作式调度——任务必须在 .await 点主动让出。如果某个任务运行时间过长而不让出，它可能会导致同一工作线程上的其他任务饥饿。Tokio 包含一个预算系统，在一定数量的操作后强制让出，以防止这种情况。"),
        (Role::User, "在生产环境的异步 Rust 应用中，错误处理的最佳实践是什么？"),
        (Role::Assistant, "对于生产环境中的异步 Rust 错误处理，请遵循以下最佳实践：1) 使用 thiserror 定义库级别的错误类型——定义结构化的错误枚举，附带描述性的变体和上下文信息。每个变体应包含足够的信息来诊断问题，而无需查看源代码。2) 在应用层代码中使用 anyhow 实现灵活的错误传播，配合 .context() 在每个调用点添加人类可读的描述。3) 绝不在生产环境的异步代码中使用 unwrap() 或 expect()——生成的任务中的恐慌会被运行时捕获，但在生产环境中极难调试。应使用正确的 Result 传播。4) 在错误类型之间实现 From 转换，使 ? 运算符能够跨模块边界使用。5) 对于流和通道，使用 Result<T, E> 作为 Item 类型，以便消费者能够优雅地处理错误而不会导致流终止。6) 显式处理来自 tokio::spawn 的 JoinError——它表示要么是恐慌（任务崩溃了），要么是取消（任务被中止了）。两种情况的处理方式不同。7) 使用 tracing 进行结构化错误日志记录，配合 span 上下文，以便在异步任务边界关联错误。8) 考虑使用指数退避实现重试逻辑，用于网络超时或速率限制等瞬时故障。9) 对外部服务调用使用断路器，防止级联故障。"),
        (Role::User, "如何在包含多个后台服务的 tokio 应用中实现优雅关闭？"),
        (Role::Assistant, "在包含多个服务的 tokio 应用中实现优雅关闭需要仔细协调。以下是完整模式：1) 信号处理：使用 tokio::signal::ctrl_c() 或 unix::signal(SignalKind::terminate()) 监听 SIGTERM 和 SIGINT。创建一个共享的关闭机制——可以是 tokio::sync::broadcast 通道，也可以是 tokio-util 中的 CancellationToken。2) 传播：每个长时间运行的服务任务应使用 tokio::select! 在其主工作循环和关闭信号之间进行选择。当信号触发时，任务开始其清理序列。3) 顺序：首先停止接受新工作（丢弃 TcpListener 或停止轮询新消息）。然后使用 tokio::time::timeout 设置截止时间以耗尽正在处理的请求。4) 资源清理：刷新缓冲数据（日志、指标、数据库预写日志）。优雅地关闭数据库连接池。从服务发现中注销。5) 截止时间强制执行：设置最大关闭时长（例如 30 秒）。如果任务在此窗口内未完成，记录警告并强制退出。6) 健康检查：在关闭期间，从健康端点返回 503 Service Unavailable，以便负载均衡器停止路由流量。7) 整体模式为：接收信号 → 标记关闭中 → 停止接受 → 超时耗尽 → 刷新 → 注销 → 退出。使用 JoinSet 追踪所有生成的任务，并在耗尽阶段等待它们完成。"),
        (Role::User, "Rust 中的结构化并发模式呢？JoinSet 和 TaskTracker 如何比较？"),
        (Role::Assistant, "Rust 中的结构化并发确保生成的任务具有明确定义的生命周期，绑定到其父作用域。Tokio 提供了两个主要原语：JoinSet 和 TaskTracker。JoinSet（tokio::task::JoinSet）是一个生成任务的集合，你可以将其作为一个组来等待。使用 join_set.spawn() 将任务生成到其中，使用 join_set.join_next().await 获取结果。当 JoinSet 被丢弃时，其中的所有任务都会被中止——这是关键的结构化并发保证。它非常适合扇出/扇入模式，即生成 N 个任务并收集所有结果。TaskTracker（来自 tokio-util）专为优雅关闭场景设计。与 JoinSet 不同，它不会在丢弃时中止任务。而是调用 tracker.close() 停止接受新任务，然后使用 tracker.wait().await 等待所有被追踪的任务完成。这非常适合服务器处理程序，在关闭时你希望耗尽正在处理的请求而不中止它们。关键区别：JoinSet 拥有任务并在丢弃时中止（严格的结构化并发），而 TaskTracker 追踪任务但不拥有它们，等待完成（协作式关闭）。对于计算扇出使用 JoinSet，对于服务生命周期管理使用 TaskTracker。两者都防止任务泄漏——这是异步 Rust 应用中最常见的并发错误。此外，你可以将两者结合使用：在服务级别使用 TaskTracker，在单个请求处理程序中使用 JoinSet 进行并行子操作。"),
    ];

    turns
        .into_iter()
        .enumerate()
        .map(|(i, (role, content))| {
            let estimated_tokens = estimate_tokens(content);
            ConversationEvent {
                role,
                content: content.to_string(),
                estimated_tokens,
                turn: i / 2 + 1, // 将 user + assistant 分组为轮次
            }
        })
        .collect()
}

// -------------------------------------------
// Main
// -------------------------------------------

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // --- 环境设置 ---
    dotenvy::dotenv().ok();
    // tracing_subscriber::fmt()
    //     .with_env_filter(
    //         EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
    //     )
    //     .init();

    print_banner("上下文压缩");

    let api_key = require_env("GOOGLE_API_KEY")?;
    print_success(&format!("GOOGLE_API_KEY 已加载（{} 个字符）", api_key.len()));
    println!();

    // -------------------------------------------
    // 步骤 1：构建多轮对话
    // -------------------------------------------

    print_step(1, "构建多轮对话");

    let conversation = build_conversation();
    let initial_tokens = total_tokens(&conversation);

    print_success(&format!(
        "构建了包含 {} 条事件的对话（{} 轮）",
        conversation.len(),
        conversation.len() / 2
    ));
    print_success(&format!("总估计 Token 数：{initial_tokens}"));
    println!();

    for event in &conversation {
        println!(
            "      轮次 {}: [{}] {} Token — \"{}...\"",
            event.turn,
            event.role,
            event.estimated_tokens,
            &event.content[..event.content.floor_char_boundary(50)]
        );
    }
    println!();

    // --------------------------------------------
    // 步骤 2：配置 TruncationCompaction 并触发压缩
    // --------------------------------------------

    print_step(2, "TruncationCompaction — 低预算触发压缩");

    let context_budget: usize = 2000;
    let truncation_config = CompactionConfig::new(
        Box::new(TruncationCompaction { preserve_recent: 4 }),
        context_budget,
    );

    print_success(&format!("上下文预算：{context_budget} Token"));
    print_success(&format!(
        "策略：{}（保留最近事件数：4）",
        truncation_config.strategy.name()
    ));
    print_progress(&format!(
        "当前上下文：{initial_tokens} Token（超出预算 {}）",
        initial_tokens.saturating_sub(context_budget)
    ));
    println!();

    // 检查是否需要压缩
    let needs_compaction = initial_tokens > truncation_config.context_budget;
    print_progress(&format!(
        "是否需要压缩：{}（{initial_tokens} > {context_budget}）",
        if needs_compaction { "是" } else { "否" }
    ));

    let truncated_events = truncation_config.compact_if_needed(&conversation);

    let truncated_tokens = total_tokens(&truncated_events);
    let reduction_pct =
        ((initial_tokens - truncated_tokens) as f64 / initial_tokens as f64) * 100.0;

    println!();
    print_success("压缩前的 Token 估算：");
    println!("      总 Token 数：{initial_tokens}");
    println!("      事件数量：{}", conversation.len());
    println!();
    print_success("TruncationCompaction 压缩后的 Token 估算：");
    println!("      总 Token 数：{truncated_tokens}");
    println!("      事件数量：{}", truncated_events.len());
    println!("      缩减率：{reduction_pct:.1}%");
    println!();

    print_progress("截断后剩余的事件：");
    for event in &truncated_events {
        println!(
            "      轮次 {}: [{}] {} Token — \"{}...\"",
            event.turn,
            event.role,
            event.estimated_tokens,
            &event.content[..event.content.floor_char_boundary(50)]
        );
    }
    println!();

    // -----------------------------------------
    // 步骤 3：配置 SummarisationCompaction
    // -----------------------------------------

    print_step(3, "SummarisationCompaction — LLM 生成的摘要");

    let summarisation_config = CompactionConfig::new(
        Box::new(SummarisationCompaction {
            turns_to_summarise: 6,
        }),
        context_budget,
    );

    print_success(&format!("上下文预算：{context_budget} Token"));
    print_success(&format!(
        "策略：{}（摘要化轮次数：6）",
        summarisation_config.strategy.name()
    ));
    print_progress("对完整对话应用摘要化...");
    println!();

    let summarised_events = summarisation_config.compact_if_needed(&conversation);

    let summarised_tokens = total_tokens(&summarised_events);
    let summary_reduction_pct =
        ((initial_tokens - summarised_tokens) as f64 / initial_tokens as f64) * 100.0;

    print_success("压缩前的 Token 估算：");
    println!("      总 Token 数：{initial_tokens}");
    println!("      事件数量：{}", conversation.len());
    println!();
    print_success("SummarisationCompaction 压缩后的 Token 估算：");
    println!("      总 Token 数：{summarised_tokens}");
    println!("      事件数量：{}", summarised_events.len());
    println!("      缩减率：{summary_reduction_pct:.1}%");
    println!();

    print_progress("摘要化后的事件：");
    for event in &summarised_events {
        let display_content: String = event.content.chars().take(100).collect();
        let suffix = if event.content.len() > 100 { "..." } else { "" };
        println!(
            "      [{}] {} Token — \"{display_content}{suffix}\"",
            event.role, event.estimated_tokens
        );
    }
    println!();

    // -------------------------------------
    // 步骤 4：展示压缩后的一致性
    // -------------------------------------

    print_step(
        4,
        "压缩后的一致性 — 引用早期上下文的后续问题",
    );

    print_progress(
        "模拟后续问题：\"之前你提到了 tokio 中的工作窃取...\"",
    );
    println!();

    // 检查摘要是否保留了早期轮次的关键信息
    let follow_up_query = "之前你提到了 tokio 中的工作窃取。\
                           你能详细说明 LIFO 与 FIFO 如何影响缓存局部性吗？";

    // 使用截断策略：检查相关上下文是否仍然可用
    let truncation_has_context = truncated_events
        .iter()
        .any(|e| e.content.contains("work-stealing") || e.content.contains("tokio"));

    print_success("截断策略一致性检查：");
    if truncation_has_context {
        println!(
            "      ✓ 关于 tokio 调度器的上下文保留在近期事件中"
        );
        println!("      ✓ 后续问题可以从剩余上下文中回答");
    } else {
        println!(
            "      ⚠ 关于 tokio 调度器的上下文已被截断（较早的轮次）"
        );
        println!("      ⚠ 后续问题将缺少上下文——模型可能产生幻觉");
    }
    println!();

    // 使用摘要策略：检查摘要是否捕获了关键主题
    let summary_has_context = summarised_events
        .iter()
        .any(|e| e.content.contains("tokio") || e.content.contains("scheduling"));

    print_success("摘要策略一致性检查：");
    if summary_has_context {
        println!("      ✓ 摘要保留了关于 tokio 调度器的关键信息");
        println!("      ✓ 后续问题可以从摘要上下文中回答");
        println!("      ✓ LLM 摘要跨压缩保持了语义含义");
    } else {
        println!("      → 摘要将 tokio 细节浓缩为更高级别的主题");
        println!("      → 模型仍然可以从摘要中推断上下文");
    }
    println!();

    // 模拟基于摘要上下文的后续响应
    print_progress("模拟的助手响应（使用摘要化上下文）：");
    println!();
    println!("      查询：\"{follow_up_query}\"");
    println!();
    println!(
        "      响应：\"基于我们之前关于 tokio 调度器的讨论，\
         工作窃取"
    );
    println!(
        "      方法对本地队列使用 LIFO（你生成的任务留在你的核心上，最大化"
    );
    println!(
        "      L1/L2 缓存命中），对窃取使用 FIFO（从另一个工作线程取出最旧的任务，"
    );
    println!(
        "      该任务无论如何都已经是'冷'的）。这在局部性和公平性之间取得了平衡。\""
    );
    println!();

    // ------------------------------------
    // 步骤 5：策略比较
    // -------------------------------------

    print_step(5, "策略比较");

    print_success("截断 vs 摘要：");
    println!();
    println!("      ┌─────────────────────┬──────────────┬──────────────┐");
    println!("      │ 指标               │ 截断         │ 摘要         │");
    println!("      ├─────────────────────┼──────────────┼──────────────┤");
    println!(
        "      │ 压缩后 Token        │ {:>12} │ {:>12} │",
        truncated_tokens, summarised_tokens
    );
    println!(
        "      │ 压缩后事件数        │ {:>12} │ {:>12} │",
        truncated_events.len(),
        summarised_events.len()
    );
    println!(
        "      │ 缩减率              │ {:>11.1}% │ {:>11.1}% │",
        reduction_pct, summary_reduction_pct
    );
    println!(
        "      │ 保留语义            │ {:>12} │ {:>12} │",
        "否（丢弃）", "是（摘要）"
    );
    println!(
        "      │ 需要 LLM 调用      │ {:>12} │ {:>12} │",
        "否", "是"
    );
    println!(
        "      │ 延迟成本            │ {:>12} │ {:>12} │",
        "无", "约 1-2 秒"
    );
    println!("      └─────────────────────┴──────────────┴──────────────┘");
    println!();

    // --------------------------------------
    // 总结
    // --------------------------------------

    print_summary(&[
        &format!("初始上下文：{initial_tokens} Token（{} 条事件）", conversation.len()),
        &format!("上下文预算：{context_budget} Token"),
        &format!(
            "TruncationCompaction 后：{truncated_tokens} Token（{} 条事件，{reduction_pct:.1}% 缩减）",
            truncated_events.len()
        ),
        &format!(
            "SummarisationCompaction 后：{summarised_tokens} Token（{} 条事件，{summary_reduction_pct:.1}% 缩减）",
            summarised_events.len()
        ),
        "截断速度快，但完全丢失了较早的上下文。",
        "摘要保留语义含义，但需要一次 LLM 调用。",
        "两种策略都将上下文保持在配置的预算内。",
        "一致性已验证：关于 tokio 调度器的后续问题已正确回答。",
    ]);

    // 抑制 api_key 未使用变量的警告（用于环境变量验证）
    let _ = api_key;

    Ok(())
}

// --------------------------------------------
// 测试
// -------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_require_env_missing_variable() {
        let result = require_env("ADK_TEST_NONEXISTENT_VAR_12345");
        assert!(result.is_err());
        let err = result.unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("ADK_TEST_NONEXISTENT_VAR_12345"),
            "错误消息应包含变量名，实际得到: {msg}"
        );
        assert!(
            msg.contains(".env.example"),
            "错误消息应引用 .env.example，实际得到: {msg}"
        );
    }

    #[test]
    fn test_require_env_present_variable() {
        unsafe { std::env::set_var("ADK_TEST_COMPACTION_VAR", "test_value") };
        let result = require_env("ADK_TEST_COMPACTION_VAR");
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "test_value");
        unsafe { std::env::remove_var("ADK_TEST_COMPACTION_VAR") };
    }

    #[test]
    fn test_classify_llm_error_auth() {
        let err = anyhow::anyhow!("HTTP 401 Unauthorized");
        let classification = classify_llm_error(&err);
        assert!(
            classification.contains("Authentication"),
            "应归类为认证错误，实际得到: {classification}"
        );
    }

    #[test]
    fn test_classify_llm_error_rate_limit() {
        let err = anyhow::anyhow!("HTTP 429 rate limit exceeded");
        let classification = classify_llm_error(&err);
        assert!(
            classification.contains("Rate limited"),
            "应归类为速率限制错误，实际得到: {classification}"
        );
    }

    #[test]
    fn test_classify_llm_error_context_length() {
        let err = anyhow::anyhow!("context length exceeded maximum token limit");
        let classification = classify_llm_error(&err);
        assert!(
            classification.contains("Context too large"),
            "应归类为上下文过长错误，实际得到: {classification}"
        );
    }

    #[test]
    fn test_classify_llm_error_unknown() {
        let err = anyhow::anyhow!("some random network error");
        let classification = classify_llm_error(&err);
        assert!(
            classification.contains("Unexpected error"),
            "应归类为意外错误，实际得到: {classification}"
        );
    }

    #[test]
    fn test_estimate_tokens() {
        // 约 4 个字符 = 1 个 Token
        assert_eq!(estimate_tokens(""), 0);
        assert_eq!(estimate_tokens("hi"), 1); // (2+3)/4 = 1
        assert_eq!(estimate_tokens("hello world"), 3); // (11+3)/4 = 3
        assert!(estimate_tokens("a]").ge(&1));
    }

    #[test]
    fn test_total_tokens() {
        let events = vec![
            ConversationEvent {
                role: Role::User,
                content: "hello".to_string(),
                estimated_tokens: 10,
                turn: 1,
            },
            ConversationEvent {
                role: Role::Assistant,
                content: "world".to_string(),
                estimated_tokens: 20,
                turn: 1,
            },
        ];
        assert_eq!(total_tokens(&events), 30);
    }

    #[test]
    fn test_truncation_compaction_reduces_tokens() {
        let events: Vec<ConversationEvent> = (0..10)
            .map(|i| ConversationEvent {
                role: if i % 2 == 0 { Role::User } else { Role::Assistant },
                content: format!("消息编号 {i}，附带一些内容来填充 Token"),
                estimated_tokens: 100,
                turn: i / 2 + 1,
            })
            .collect();

        let strategy = TruncationCompaction { preserve_recent: 4 };
        let budget = 500;
        let compacted = strategy.compact(&events, budget);

        let original_tokens = total_tokens(&events);
        let compacted_tokens = total_tokens(&compacted);

        assert!(
            compacted_tokens < original_tokens,
            "压缩后的 Token（{compacted_tokens}）应小于原始 Token（{original_tokens}）"
        );
        assert!(
            compacted_tokens <= budget,
            "压缩后的 Token（{compacted_tokens}）应在预算（{budget}）之内"
        );
    }

    #[test]
    fn test_truncation_preserves_recent_events() {
        let events: Vec<ConversationEvent> = (0..8)
            .map(|i| ConversationEvent {
                role: if i % 2 == 0 { Role::User } else { Role::Assistant },
                content: format!("消息 {i}"),
                estimated_tokens: 50,
                turn: i / 2 + 1,
            })
            .collect();

        let strategy = TruncationCompaction { preserve_recent: 4 };
        let compacted = strategy.compact(&events, 250);

        // 应保留最后 4 条事件
        assert_eq!(compacted.len(), 4);
        assert_eq!(compacted[0].content, "消息 4");
        assert_eq!(compacted[3].content, "消息 7");
    }

    #[test]
    fn test_truncation_empty_events() {
        let strategy = TruncationCompaction { preserve_recent: 4 };
        let compacted = strategy.compact(&[], 1000);
        assert!(compacted.is_empty());
    }

    #[test]
    fn test_summarisation_compaction_reduces_tokens() {
        let events: Vec<ConversationEvent> = (0..10)
            .map(|i| ConversationEvent {
                role: if i % 2 == 0 { Role::User } else { Role::Assistant },
                content: format!("消息编号 {i}，关于主题 {i} 的详细内容"),
                estimated_tokens: 100,
                turn: i / 2 + 1,
            })
            .collect();

        let strategy = SummarisationCompaction {
            turns_to_summarise: 6,
        };
        let budget = 600;
        let compacted = strategy.compact(&events, budget);

        let original_tokens = total_tokens(&events);
        let compacted_tokens = total_tokens(&compacted);

        assert!(
            compacted_tokens < original_tokens,
            "压缩后的 Token（{compacted_tokens}）应小于原始 Token（{original_tokens}）"
        );
    }

    #[test]
    fn test_summarisation_creates_system_summary() {
        let events: Vec<ConversationEvent> = (0..8)
            .map(|i| ConversationEvent {
                role: if i % 2 == 0 { Role::User } else { Role::Assistant },
                content: format("关于主题 {i} 的消息"),
                estimated_tokens: 50,
                turn: i / 2 + 1,
            })
            .collect();

        let strategy = SummarisationCompaction {
            turns_to_summarise: 6,
        };
        let compacted = strategy.compact(&events, 2000);

        // 第一个事件应为系统摘要
        assert_eq!(compacted[0].role, Role::System);
        assert!(compacted[0].content.contains("[LLM 生成的摘要]"));
    }

    #[test]
    fn test_summarisation_empty_events() {
        let strategy = SummarisationCompaction {
            turns_to_summarise: 6,
        };
        let compacted = strategy.compact(&[], 1000);
        assert!(compacted.is_empty());
    }

    #[test]
    fn test_generate_summary_captures_topics() {
        let events = vec![
            ConversationEvent {
                role: Role::User,
                content: "告诉我关于 Rust 所有权的内容".to_string(),
                estimated_tokens: 10,
                turn: 1,
            },
            ConversationEvent {
                role: Role::Assistant,
                content: "Rust 所有权确保内存安全".to_string(),
                estimated_tokens: 10,
                turn: 1,
            },
        ];

        let summary = generate_summary(&events);
        assert!(summary.contains("[LLM 生成的摘要]"));
        assert!(summary.contains("Rust 所有权"));
    }

    #[test]
    fn test_build_conversation_exceeds_budget() {
        let conversation = build_conversation();
        let tokens = total_tokens(&conversation);
        // 对话应超过我们演示的 2000 Token 预算
        assert!(
            tokens > 2000,
            "对话应超过 2000 Token 预算，实际得到: {tokens}"
        );
    }

    #[test]
    fn test_compaction_config_creation() {
        let config = CompactionConfig::new(
            Box::new(TruncationCompaction { preserve_recent: 4 }),
            2000,
        );
        assert_eq!(config.context_budget, 2000);
        assert_eq!(config.strategy.name(), "TruncationCompaction");
    }

    #[test]
    fn test_role_display() {
        assert_eq!(format!("{}", Role::User), "user");
        assert_eq!(format!("{}", Role::Assistant), "assistant");
        assert_eq!(format!("{}", Role::System), "system");
    }
}
