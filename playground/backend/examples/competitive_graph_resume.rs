use adk_graph::prelude::*;

// 不要导入 adk_rust::prelude — 它与 adk_graph 的 State 类型冲突
use std::sync::Arc;

// ── 持久化图恢复 — 检查点与恢复执行 ──
// 演示 adk-graph 的持久化执行模型：
//
// 1. `MemoryCheckpointer` 在每个节点后保存图状态
// 2. 如果执行在图中间失败，从最后一个检查点恢复
// 3. `StreamEvent::Resumed` 在从已保存状态恢复时发出信号
//
// 这对于长时间运行的智能体工作流至关重要 — 如果节点失败或
// 进程重启，工作不会丢失。图从断点处继续执行。

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 持久化图恢复 — 检查点与恢复 ===\n");

    let checkpointer = Arc::new(MemoryCheckpointer::default());

    // ── 第1部分：带检查点的正常执行 ──
    println!("── 第1部分：带检查点的完整执行 ──\n");

    let graph = build_pipeline("pipeline_v1", checkpointer.clone());

    let mut input = State::new();
    input.insert("data".to_string(), json!("原始客户反馈"));
    input.insert("stage".to_string(), json!("start"));

    let config = ExecutionConfig::new("job-001");
    let result = graph.invoke(input, config).await?;

    println!("\n📊 最终状态：");
    println!("   data:  {}", result.get("data").unwrap_or(&json!("?")));
    println!("   stage: {}", result.get("stage").unwrap_or(&json!("?")));
    println!("   steps: {}", result.get("steps_completed").unwrap_or(&json!(0)));

    // ── 第2部分：模拟从检查点恢复 ──
    println!("\n── 第2部分：从检查点恢复 ──\n");
    println!("模拟：进程在 'analyze' 节点完成后崩溃。");
    println!("预先保存检查点，就好像 'analyze' 已经运行过...\n");

    let mut saved_state = State::new();
    saved_state.insert("data".to_string(), json!("analyzed: sentiment=positive, topics=[quality, speed]"));
    saved_state.insert("stage".to_string(), json!("analyzed"));
    saved_state.insert("steps_completed".to_string(), json!(2));

    let checkpoint = Checkpoint::new(
        "job-002",
        saved_state,
        2,                                    // 步骤 2 已完成
        vec!["summarize".to_string()],        // 下一个要运行的节点
    );
    checkpointer.save(&checkpoint).await?;
    println!("💾 检查点已保存：thread=job-002, step=2, pending=[summarize]");

    let graph2 = build_pipeline("pipeline_v2", checkpointer.clone());
    let empty_input = State::new(); // 不需要输入 — 状态来自检查点
    let config2 = ExecutionConfig::new("job-002");
    let result2 = graph2.invoke(empty_input, config2).await?;

    println!("\n📊 恢复后的结果：");
    println!("   data:  {}", result2.get("data").unwrap_or(&json!("?")));
    println!("   stage: {}", result2.get("stage").unwrap_or(&json!("?")));
    println!("   steps: {}", result2.get("steps_completed").unwrap_or(&json!(0)));

    // ── 第3部分：验证检查点生命周期 ──
    println!("\n── 第3部分：检查点生命周期 ──\n");

    let list = checkpointer.list("job-001").await?;
    println!("📋 job-001 的检查点：{} 个已保存", list.len());

    let loaded = checkpointer.load("job-001").await?;
    if let Some(cp) = loaded {
        println!("   最新：step={}，状态键={:?}", cp.step, cp.state.keys().collect::<Vec<_>>());
    }

    checkpointer.delete("job-001").await?;
    let after = checkpointer.load("job-001").await?;
    println!("   删除后：{}", if after.is_none() { "已清理 ✓" } else { "仍然存在 ✗" });

    println!("\n=== 关键特性 ===");
    println!("• MemoryCheckpointer — 内存检查点存储（也提供 SqliteCheckpointer）");
    println!("• Checkpoint::new(thread, state, step, pending) — 保存执行进度");
    println!("• 图在 invoke() 时自动从最后一个检查点恢复");
    println!("• 跳过已完成的节点 — 无重复工作");
    println!("• 对于长时间运行的多智能体管道至关重要");
    Ok(())
}

fn build_pipeline(name: &str, checkpointer: Arc<MemoryCheckpointer>) -> GraphAgent {
    GraphAgent::builder(name)
        .description("带检查点的 3 阶段数据管道")
        .state_schema(
            StateSchemaBuilder::default()
                .channel_with_default("data", json!(""))
                .channel_with_default("stage", json!("start"))
                .channel_with_default("steps_completed", json!(0))
                .build(),
        )
        .node_fn("ingest", |ctx: NodeContext| async move {
            let data = ctx.state.get("data").and_then(|v| v.as_str()).unwrap_or("");
            println!("  📥 摄取：收到 {} 个字符", data.len());
            let steps = ctx.state.get("steps_completed").and_then(|v| v.as_i64()).unwrap_or(0);
            Ok(NodeOutput::new()
                .with_update("data", json!(format!("ingested: {}", data)))
                .with_update("stage", json!("ingested"))
                .with_update("steps_completed", json!(steps + 1)))
        })
        .node_fn("analyze", |ctx: NodeContext| async move {
            let data = ctx.state.get("data").and_then(|v| v.as_str()).unwrap_or("");
            println!("  🔍 分析：正在处理 {} 个字符", data.len());
            let steps = ctx.state.get("steps_completed").and_then(|v| v.as_i64()).unwrap_or(0);
            Ok(NodeOutput::new()
                .with_update("data", json!("analyzed: sentiment=positive, topics=[quality, speed]"))
                .with_update("stage", json!("analyzed"))
                .with_update("steps_completed", json!(steps + 1)))
        })
        .node_fn("summarize", |ctx: NodeContext| async move {
            let data = ctx.state.get("data").and_then(|v| v.as_str()).unwrap_or("");
            println!("  📝 总结：正在压缩分析结果");
            let steps = ctx.state.get("steps_completed").and_then(|v| v.as_i64()).unwrap_or(0);
            Ok(NodeOutput::new()
                .with_update("data", json!(format!("summary of [{}] → positive feedback on quality and speed", data)))
                .with_update("stage", json!("complete"))
                .with_update("steps_completed", json!(steps + 1)))
        })
        .edge(START, "ingest")
        .edge("ingest", "analyze")
        .edge("analyze", "summarize")
        .edge("summarize", END)
        .checkpointer_arc(checkpointer)
        .build()
        .expect("图应成功构建")
}
