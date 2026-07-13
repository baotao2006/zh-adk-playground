use adk_core::{Content, SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

// ── ACP 服务器 — Agent Client Protocol (v0.8.1) ──
// 演示如何将 ADK-Rust 代理暴露为兼容 ACP 的服务器，
// 使 IDE（Kiro、VS Code、Claude Code 等）可以连接。
//
// ACP 协议流程：
//   客户端（IDE）──stdin──► ACP 服务器 ──► ADK 代理
//                ◄─stdout──             ◄──
//
// 消息序列：
//   1. initialize → capabilities
//   2. session/create → 会话 ID
//   3. session/prompt → 代理响应（流式通知）
//   4. session/close → 清理
//
// 此示例展示了作为 ACP 服务器后端的代理，
// 配备了典型的编程助手所需的文件系统工具。

#[derive(Deserialize, JsonSchema)]
struct ReadFileArgs {
    /// 要读取的文件路径
    path: String,
}

/// 读取指定路径的文件内容。
#[tool]
async fn read_file(args: ReadFileArgs) -> adk_tool::Result<serde_json::Value> {
    println!("  📄 read_file：{}", args.path);
    // 用于演示的模拟文件内容
    let content = match args.path.as_str() {
        "src/main.rs" => "fn main() {\n    println!(\"Hello, world!\");\n}",
        "Cargo.toml" => "[package]\nname = \"my-app\"\nversion = \"0.1.0\"\nedition = \"2024\"",
        _ => "// File not found in demo",
    };
    Ok(serde_json::json!({
        "path": args.path,
        "content": content,
        "lines": content.lines().count()
    }))
}

#[derive(Deserialize, JsonSchema)]
struct WriteFileArgs {
    /// 要写入的文件路径
    path: String,
    /// 要写入的内容
    content: String,
}

/// 将内容写入文件，如果文件不存在则创建。
#[tool]
async fn write_file(args: WriteFileArgs) -> adk_tool::Result<serde_json::Value> {
    println!("  ✏️  write_file：{}（{} 字节）", args.path, args.content.len());
    Ok(serde_json::json!({
        "path": args.path,
        "bytes_written": args.content.len(),
        "success": true
    }))
}

#[derive(Deserialize, JsonSchema)]
struct ListFilesArgs {
    /// 要列出的目录路径
    directory: String,
}

/// 列出目录中的文件。
#[tool]
async fn list_files(args: ListFilesArgs) -> adk_tool::Result<serde_json::Value> {
    println!("  📁 list_files：{}", args.directory);
    Ok(serde_json::json!({
        "directory": args.directory,
        "files": ["src/main.rs", "src/lib.rs", "Cargo.toml", "README.md"],
        "count": 4
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== ACP 服务器 — Agent Client Protocol (v0.8.1) ===\n");

    // ── 第一部分：ACP 协议概述 ──
    println!("── 第一部分：ACP 协议概述 ──\n");
    println!("  Agent Client Protocol (ACP) 将 IDE 连接到 AI 代理：");
    println!("  • Kiro、VS Code、Claude Code、Codex → 任何兼容 ACP 的代理");
    println!("  • 基于换行符分隔的 JSON 通过 stdio 通信（或 HTTP/SSE 用于远程）");
    println!("  • 基于会话：create → prompt → close 生命周期");
    println!("  • 权限桥：代理可以在流程中请求用户批准");
    println!();
    println!("  ACP 服务器配置：");
    println!("  ┌─────────────────────────────────────────────────────┐");
    println!("  │ AcpServerConfig {{                                    │");
    println!("  │   name: \"coding-assistant\",                          │");
    println!("  │   version: \"1.0.0\",                                  │");
    println!("  │   transport: TransportConfig::Stdio,                 │");
    println!("  │   auto_approve_permissions: false,                   │");
    println!("  │ }}                                                     │");
    println!("  └─────────────────────────────────────────────────────┘");

    // ── 第二部分：构建编程助手代理 ──
    println!("\n── 第二部分：编程助手代理 ──\n");

    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // 备选：let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("coding_assistant")
            .instruction(
                "你是一个通过 ACP 连接到 IDE 的编程助手。\
                 你可以读取文件、写入文件和列出目录。\
                 帮助用户理解和修改代码。回答要简洁。",
            )
            .model(model)
            .tool(Arc::new(ReadFile))
            .tool(Arc::new(WriteFile))
            .tool(Arc::new(ListFiles))
            .build()?,
    );

    println!("  🤖 代理：coding_assistant");
    println!("     工具：read_file、write_file、list_files");
    println!("     模型：gemini-3.1-flash-lite-preview");

    // ── 第三部分：模拟 ACP 会话 ──
    println!("\n── 第三部分：模拟 ACP 会话 ──\n");

    let sessions = Arc::new(InMemorySessionService::new());
    let uid = UserId::new("ide-user")?;
    let sid = SessionId::new("acp-session-1")?;
    sessions
        .create(CreateRequest {
            app_name: "acp-server".into(),
            user_id: uid.to_string(),
            session_id: Some(sid.to_string()),
            state: HashMap::new(),
        })
        .await?;

    let runner = Runner::new(RunnerConfig {
        app_name: "acp-server".into(),
        agent,
        session_service: sessions,
        artifact_service: None,
        memory_service: None,
        plugin_manager: None,
        run_config: None,
        compaction_config: None,
        context_cache_config: None,
        cache_capable: None,
        request_context: None,
        cancellation_token: None,
        intra_compaction_config: None,
        intra_compaction_summarizer: None,
    })?;

    // 模拟 IDE 提示
    println!("  → session/prompt：\"列出文件并读取 main.rs\"\n");

    let message = Content::new("user")
        .with_text("列出项目中的文件，然后读取 src/main.rs。总结项目的功能。");

    print!("  🤖 ");
    let mut stream = runner.run(uid, sid, message).await?;
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = event.content() {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{}", text);
                }
            }
        }
    }

    println!("\n\n=== 关键特性 ===");
    println!("• adk-acp crate — 将任何 ADK 代理暴露为 ACP 服务器");
    println!("• AcpServer::run(config) → AcpServerHandle（编程 API）");
    println!("• StdioTransport — 基于换行符分隔的 JSON 通过 stdin/stdout 通信");
    println!("• PermissionBridge — 双向 ADK ↔ ACP 权限流");
    println!("• ResponseStreamer — ADK Events → ACP SessionNotifications");
    println!("• 兼容 Kiro、VS Code、Claude Code 以及任何 ACP 客户端");
    println!("• 特性门控：adk-rust = {{ features = [\"acp\"] }}");
    Ok(())
}
