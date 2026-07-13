//! 功能工作流示例
//!
//! 演示 `adk-graph` 中的 Functional API：TaskContext、ReducedValue、
//! UntrackedValue、MessagesValue、StateSchemaValidator、ExecutionLog 以及
//! 用于循环检查点的迭代键。
//!
//! 此示例完全自包含 — 无需 API 密钥。

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::Result;
use serde_json::json;
use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;

use adk_graph::checkpoint::MemoryCheckpointer;
use adk_graph::functional::{
    ChatMessage, ExecutionLog, ExpectedType, MessagesValue, MessageRole, ReducedValue,
    StateSchemaValidator, TaskContext, UntrackedValue,
};
use adk_graph::state::{State, StateSchema};
use adk_graph::stream::StreamEvent;

fn print_banner() {
    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║        Functional Workflow API — 完整示例                      ║");
    println!("║                                                              ║");
    println!("║  演示内容：TaskContext、ReducedValue、UntrackedValue、          ║");
    println!("║  MessagesValue、StateSchemaValidator、ExecutionLog、            ║");
    println!("║  以及用于循环检查点的迭代键。                                    ║");
    println!("╚══════════════════════════════════════════════════════════════╝");
    println!();
}

fn print_section(title: &str) {
    println!("\n┌─────────────────────────────────────────────────────────────┐");
    println!("│ {title:<60}│");
    println!("└─────────────────────────────────────────────────────────────┘");
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter("info")
        .with_target(false)
        .init();

    print_banner();

    // ─── 步骤 1：创建带有 MemoryCheckpointer 的 TaskContext ─────────────
    print_section("步骤 1：创建带有 MemoryCheckpointer 的 TaskContext");

    let checkpointer = Arc::new(MemoryCheckpointer::new());
    let (event_tx, mut event_rx) = tokio::sync::broadcast::channel::<StreamEvent>(32);
    let execution_log = Arc::new(RwLock::new(ExecutionLog::new()));
    let cancel_token = CancellationToken::new();

    // 定义带通道的 schema
    let schema = StateSchema::builder()
        .channel("status")
        .counter_channel("step_count")
        .list_channel("results")
        .build();

    // 使用 schema 默认值初始化状态
    let mut initial_state = schema.initialize_state();
    initial_state.insert("status".to_string(), json!("initialized"));

    let ctx = TaskContext::new(
        "thread-example-001".to_string(),
        initial_state,
        checkpointer.clone(),
        event_tx.clone(),
        execution_log.clone(),
        cancel_token.clone(),
        Some(schema),
    );

    println!("  ✓ 已创建 TaskContext，thread_id = {:?}", ctx.thread_id());
    println!("  ✓ 已附加 MemoryCheckpointer");
    println!("  ✓ StateSchema：通道 [status, step_count, results]");
    println!("  ✓ 初始状态：{:?}", ctx.state());

    // ─── 步骤 2：ReducedValue — 跨步骤累积结果 ──────────────────────────
    print_section("步骤 2：ReducedValue — 累积结果");

    let mut results: ReducedValue<String> = ReducedValue::new();

    results.push("fetch_data: 已获取 42 条记录".to_string());
    results.push("validate: 所有记录通过 schema 检查".to_string());
    results.push("transform: 已规范化 42 条记录".to_string());

    println!("  ✓ 已将 3 条结果推入 ReducedValue");
    println!("  ✓ 长度：{}", results.len());
    println!("  ✓ 内容：");
    for (i, item) in results.iter().enumerate() {
        println!("      [{i}] {item}");
    }

    // 演示通过序列化往返实现持久化
    let serialized = serde_json::to_string(&results)?;
    let deserialized: ReducedValue<String> = serde_json::from_str(&serialized)?;
    println!("  ✓ 往返序列化：{} 项已保留", deserialized.len());
    assert_eq!(results.len(), deserialized.len());

    // ─── 步骤 3：UntrackedValue — 从检查点排除的临时数据 ────────────────
    print_section("步骤 3：UntrackedValue — 临时数据");

    let mut cache: UntrackedValue<Vec<String>> = UntrackedValue::new();
    println!("  ✓ 已创建 UntrackedValue<Vec<String>>，初始值：{:?}", cache.get());

    cache.set(vec![
        "temp_computation_1".to_string(),
        "temp_computation_2".to_string(),
    ]);
    println!("  ✓ 已设置临时数据：{:?}", cache.get());

    // 展示序列化产生 null（从检查点排除）
    let serialized = serde_json::to_string(&cache)?;
    println!("  ✓ 序列化形式：{serialized}（始终为 null — 已从检查点排除）");

    // 反序列化后，值重置为默认值
    let restored: UntrackedValue<Vec<String>> = serde_json::from_str(&serialized)?;
    println!("  ✓ 恢复后：{:?}（已重置为默认值）", restored.get());
    assert!(restored.get().is_empty());

    // ─── 步骤 4：MessagesValue — 带去重的聊天消息 ──────────────────────
    print_section("步骤 4：MessagesValue — 带去重的聊天消息");

    let mut messages = MessagesValue::new();

    messages.push(ChatMessage {
        id: "msg-001".to_string(),
        role: MessageRole::User,
        content: "分析季度报告".to_string(),
        metadata: None,
    });
    messages.push(ChatMessage {
        id: "msg-002".to_string(),
        role: MessageRole::Assistant,
        content: "我现在来分析第三季度的报告。".to_string(),
        metadata: Some(json!({"model": "gemini-2.5-flash"})),
    });
    println!("  ✓ 已推送 2 条消息（用户 + 助手）");
    println!("  ✓ 消息数量：{}", messages.len());

    // 演示去重：使用相同 ID 推送会替换内容
    messages.push(ChatMessage {
        id: "msg-002".to_string(),
        role: MessageRole::Assistant,
        content: "分析完成：收入环比增长 12%。".to_string(),
        metadata: Some(json!({"model": "gemini-2.5-flash", "updated": true})),
    });
    println!("  ✓ 已重新推送 msg-002（更新内容，去重生效）");
    println!("  ✓ 消息数量仍为：{}（去重成功！）", messages.len());
    assert_eq!(messages.len(), 2);

    // 按角色过滤
    let assistant_msgs = messages.by_role(MessageRole::Assistant);
    println!("  ✓ 助手消息数：{}", assistant_msgs.len());
    println!(
        "      内容：{:?}",
        assistant_msgs[0].content
    );

    // 序列化往返保留去重索引
    let json_messages = serde_json::to_string(&messages)?;
    let mut restored_messages: MessagesValue = serde_json::from_str(&json_messages)?;
    restored_messages.push(ChatMessage {
        id: "msg-002".to_string(),
        role: MessageRole::Assistant,
        content: "最终答案：收入增长了。".to_string(),
        metadata: None,
    });
    println!("  ✓ 往返序列化 + 去重推送后：count = {}", restored_messages.len());
    assert_eq!(restored_messages.len(), 2);

    // ─── 步骤 5：StateSchemaValidator — 验证状态 ────────────────────────
    print_section("步骤 5：StateSchemaValidator — 类型验证");

    let validator_schema = StateSchema::builder()
        .channel("status")
        .counter_channel("step_count")
        .list_channel("results")
        .build();

    let validator = StateSchemaValidator::new(validator_schema)
        .expect_type("status", ExpectedType::String)
        .expect_type("step_count", ExpectedType::Number)
        .expect_type("results", ExpectedType::Array)
        .require_field("status");

    // 验证当前上下文状态
    let valid_state = ctx.state().clone();
    match validator.validate_state(&valid_state) {
        Ok(()) => println!("  ✓ 当前状态通过验证"),
        Err(e) => println!("  ✗ 验证失败：{e}"),
    }

    // 展示验证失败：类型错误
    let mut bad_state: State = HashMap::new();
    bad_state.insert("status".to_string(), json!(42)); // 数字，不是字符串！
    bad_state.insert("step_count".to_string(), json!(0));

    match validator.validate_state(&bad_state) {
        Ok(()) => println!("  ✗ 本应失败！"),
        Err(e) => println!("  ✓ 捕获到类型违规：{e}"),
    }

    // 展示验证失败：缺少必填字段
    let empty_state: State = HashMap::new();
    match validator.validate_state(&empty_state) {
        Ok(()) => println!("  ✗ 本应失败！"),
        Err(e) => println!("  ✓ 捕获到缺少必填字段：{e}"),
    }

    // 在应用 reducer 之前验证任务输出
    let mut task_output: State = HashMap::new();
    task_output.insert("step_count".to_string(), json!(1));
    task_output.insert("results".to_string(), json!(["new_result"]));
    match validator.validate_task_output(&task_output) {
        Ok(()) => println!("  ✓ 任务输出通过验证"),
        Err(e) => println!("  ✗ 任务输出验证失败：{e}"),
    }

    // 将验证器附加到上下文
    let ctx = ctx.with_schema_validator(validator.clone());
    match ctx.validate_state() {
        Ok(()) => println!("  ✓ 通过附加验证器进行的上下文状态验证：通过"),
        Err(e) => println!("  ✗ 上下文验证失败：{e}"),
    }

    // ─── 步骤 6：ExecutionLog — 任务完成跟踪 ────────────────────────────
    print_section("步骤 6：ExecutionLog — 任务完成跟踪");

    let mut log = ExecutionLog::new();
    println!("  ✓ 已创建 ExecutionLog，current_step：{}", log.current_step());

    // 模拟任务生命周期
    log.record_start("fetch_data");
    println!("  ✓ 已记录开始：'fetch_data'");

    log.record_completion("fetch_data", json!({"records": 42}));
    println!("  ✓ 已记录完成：'fetch_data'");
    println!("    is_completed('fetch_data')：{}", log.is_completed("fetch_data"));
    println!("    get_result('fetch_data')：{:?}", log.get_result("fetch_data"));

    let step = log.advance_step();
    println!("  ✓ 已推进步骤至：{step}");

    log.record_start("validate");
    log.record_completion("validate", json!({"valid": true}));
    let step = log.advance_step();
    println!("  ✓ 已完成 'validate'，步骤：{step}");

    log.record_start("transform");
    log.record_failure("transform", "转换过程中网络超时");
    println!("  ✓ 已记录失败：'transform'");
    println!("    is_completed('transform')：{}", log.is_completed("transform"));

    // 展示恢复-跳过行为
    println!("\n  恢复-跳过演示：");
    let tasks = ["fetch_data", "validate", "transform", "finalize"];
    for task in tasks {
        if log.is_completed(task) {
            let cached = log.get_result(task);
            println!("    ⏭ 跳过 '{task}'（已完成，缓存：{cached:?}）");
        } else {
            println!("    ▶ 将执行 '{task}'（尚未完成）");
        }
    }

    // 展示序列化（用于检查点持久化）
    let _log_json = serde_json::to_value(&log)?;
    println!("  ✓ ExecutionLog 已序列化用于检查点");
    println!("    已跟踪任务数：{}", log.tasks.len());

    // ─── 步骤 7：迭代键 — 循环检查点 ──────────────────────────────────
    print_section("步骤 7：迭代键 — 循环检查点");

    // 为迭代键演示重新构造可变上下文
    let (event_tx2, _rx2) = tokio::sync::broadcast::channel::<StreamEvent>(8);
    let execution_log2 = Arc::new(RwLock::new(ExecutionLog::new()));
    let mut ctx2 = TaskContext::new(
        "thread-loop-demo".to_string(),
        HashMap::new(),
        checkpointer.clone(),
        event_tx2,
        execution_log2,
        CancellationToken::new(),
        None,
    );

    let items = vec!["item_a", "item_b", "item_c", "item_d"];
    println!("  在循环中处理 {} 个项目：", items.len());

    for item in &items {
        let key = ctx2.iteration_key("process_item");
        println!("    ✓ {item} → 检查点键：\"{key}\"");
    }

    println!(
        "  ✓ 'process_item' 的当前迭代：{:?}",
        ctx2.current_iteration("process_item")
    );

    // 重置并重新迭代（例如用于重试）
    ctx2.reset_iteration("process_item");
    println!("  ✓ 已重置 'process_item' 的迭代计数器");
    let key_after_reset = ctx2.iteration_key("process_item");
    println!("  ✓ 重置后的第一个键：\"{key_after_reset}\"");
    assert_eq!(key_after_reset, "process_item::iter_0");

    // ─── 步骤 8：事件流 ───────────────────────────────────────────────
    print_section("步骤 8：StreamEvent 发送");

    // 发送一些事件
    let _ = event_tx.send(StreamEvent::custom(
        "workflow",
        "progress",
        json!({"step": "fetch_data", "percent": 100}),
    ));
    let _ = event_tx.send(StreamEvent::node_start("validate", 1));
    let _ = event_tx.send(StreamEvent::node_end("validate", 1, 45));
    let _ = event_tx.send(StreamEvent::done(HashMap::new(), 3));

    // 清空已接收的事件
    let mut received = Vec::new();
    while let Ok(evt) = event_rx.try_recv() {
        received.push(evt);
    }
    println!("  ✓ 已发送并接收 {} 个流事件", received.len());
    for (i, evt) in received.iter().enumerate() {
        let evt_json = serde_json::to_string(evt)?;
        println!("    [{i}] {evt_json}");
    }

    // ─── 总结 ───────────────────────────────────────────────────────────
    print_section("总结");
    println!("  所有 Functional API 功能已成功演示：");
    println!("    ✓ TaskContext（带有 MemoryCheckpointer）");
    println!("    ✓ ReducedValue — 仅追加累加器");
    println!("    ✓ UntrackedValue — 临时数据（已从检查点排除）");
    println!("    ✓ MessagesValue — 基于 ID 去重的聊天消息");
    println!("    ✓ StateSchemaValidator — 状态和输出的类型验证");
    println!("    ✓ ExecutionLog — 任务完成跟踪和恢复-跳过");
    println!("    ✓ 迭代键 — 确定性循环检查点键");
    println!("    ✓ StreamEvent 发送与接收");
    println!();

    Ok(())
}
