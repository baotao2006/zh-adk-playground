use adk_rust::prelude::*;
use adk_rust::run;

// ── 极简 Agent —— v0.8 轻量层级 ──
// 演示 v0.8 极简功能层级：
//
// 使用 `adk-rust = "0.8.0"`（无额外功能）时，你获得：
//   - Gemini 模型
//   - LlmAgent
//   - Runner
//   - InMemorySessionService
//   - `adk::run()` 单行调用
//
// 仅此而已。没有 CLI、没有服务器、没有工具、没有遥测。
// 结果是：构建体积缩小 32%，编译时间约 50 秒。
//
// 最简单的 ADK 程序就是一个函数调用：
//   `adk_rust::run(instructions, input).await?`
//
// 如需完整生产预设，添加：features = ["standard"]

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 极简 Agent —— 轻量 v0.8 层级 ===\n");

    // ── 第一部分：展示极简层级包含的内容 ──
    println!("── 第一部分：极简层级组件 ──\n");
    println!("  ✅ GeminiModel — Google 的 Gemini API");
    println!("  ✅ LlmAgentBuilder — 通过指令构建 agent");
    println!("  ✅ Runner — 以流式方式执行 agent");
    println!("  ✅ InMemorySessionService — 临时会话");
    println!("  ✅ adk_rust::run() — 单函数 agent 调用");
    println!("  ❌ CLI 启动器 — 需要 'cli' 功能");
    println!("  ❌ HTTP 服务器 — 需要 'server' 功能");
    println!("  ❌ OpenAI/Anthropic — 需要 'openai'/'anthropic' 功能");
    println!("  ❌ 遥测 — 需要 'telemetry' 功能");
    println!("  ❌ 记忆 — 需要 'memory' 功能");
    println!("\n  📦 结果：二进制体积缩小约 32%，编译时间约 50 秒");

    // ── 第二部分：最简单的 agent —— 一个函数调用 ──
    println!("\n── 第二部分：单行 Agent（adk::run）──\n");
    println!("  代码：adk_rust::run(instructions, input).await?");
    println!("  - 自动从环境变量检测 GOOGLE_API_KEY");
    println!("  - 创建临时会话，运行 agent，返回文本\n");

    let response = run(
        "你是一个简洁的助手。请用一句话回答。",
        "Rust 的所有权模型是什么？",
    )
    .await?;

    println!("  Q: Rust 的所有权模型是什么？");
    println!("  A: {}", response);

    // ── 第三部分：三个快速问题 ──
    println!("\n── 第三部分：多次调用 ──\n");

    let questions = [
        ("'零成本抽象'是什么意思？", "零成本抽象"),
        ("请说出 async/await 的一个优点。", "async/await"),
        ("Rust 中的 trait 是什么？", "trait"),
    ];

    for (q, topic) in &questions {
        let answer = run(
            "你是一位 Rust 专家。请用一句简洁的话回答。",
            q,
        )
        .await?;
        println!("  [{topic}] Q: {q}");
        println!("           A: {answer}\n");
    }

    // ── 第四部分：功能层级对比 ──
    println!("── 第四部分：功能层级对比 ──\n");
    println!("  ┌─────────────┬──────────────────────────────────────────────────┬──────────────────────┐");
    println!("  │ 层级        │ 包含内容                                         │ 使用场景             │");
    println!("  ├─────────────┼──────────────────────────────────────────────────┼──────────────────────┤");
    println!("  │ minimal     │ Gemini, agents, runner, sessions                 │ 快速启动 agent       │");
    println!("  │ standard    │ + OpenAI, Anthropic, tools, memory, telemetry... │ 生产部署             │");
    println!("  │ enterprise  │ + realtime, browser, RAG, payments, AWP          │ 全功能生产           │");
    println!("  │ full        │ + audio, code, sandbox                           │ 一切                │");
    println!("  └─────────────┴──────────────────────────────────────────────────┴──────────────────────┘");

    println!("\n=== 关键特性 ===");
    println!("• adk_rust::run(instructions, input) — 最简单的 agent");
    println!("• adk-rust = \"0.8.0\" — 默认使用极简层级（体积缩小 32%）");
    println!("• features = [\"standard\"] — 恢复完整生产预设");
    println!("• 适用于无服务器、边缘计算或嵌入式部署");
    println!("• 编译时间：约 50 秒（极简） vs 约 2 分钟（完整）");
    Ok(())
}
