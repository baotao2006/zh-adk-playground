use adk_core::{Content, SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::mcp::manager::{McpServerConfig, McpServerManager};
use std::collections::HashMap;
use std::sync::Arc;

// ── MCP 服务器生命周期管理器 ──
// 演示 v0.7 版本的 `McpServerManager`：
//
// 1. 从 JSON 加载 MCP 服务器配置（格式与 mcp.json 相同）
// 2. 启动所有服务器，自动管理进程
// 3. 查询已管理服务器的健康状态
// 4. 将所有服务器的工具聚合为统一的工具集
// 5. 优雅关闭并清理资源
//
// 在生产环境中，McpServerManager 负责：
// - 崩溃后自动重启，可配置重试策略
// - 跨多服务器的工具聚合
// - 健康监控与状态报告

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== MCP 服务器生命周期管理器 ===\n");

    // ── 第一部分：从 JSON 加载配置 ──
    println!("── 第一部分：服务器 JSON 配置 ──\n");

    // 与 .kiro/settings/mcp.json 或 VS Code 的 mcp.json 格式相同
    // 这不是错误，是 macOS 特有的行为。在 macOS 上 /tmp 是指向 /private/tmp 的符号链接，MCP filesystem server 会解析为真实路径。"Client does not support MCP Roots" 是服务端提示客户端未发送 roots 能力，回退到 args 中的目录。
    let json = r#"{
        "mcpServers": {
            "playwright": {
                "command": "npx",
                "args": ["--yes", "@playwright/mcp@latest"],
                "disabled": false,
                "autoApprove": ["browser_click", "browser_navigate"]
            },
            "filesystem": {
                "command": "npx",
                "args": ["--yes", "@modelcontextprotocol/server-filesystem", "/private/tmp"],
                "disabled": false,
                "autoApprove": ["read_file", "list_directory"]
            }
        }
    }"#;

    let configs: HashMap<String, McpServerConfig> =
        serde_json::from_str::<serde_json::Value>(json)?["mcpServers"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), serde_json::from_value::<McpServerConfig>(v.clone()).unwrap()))
            .collect();

    println!("  📄 已从 JSON 加载 {} 个服务器配置：", configs.len());
    for (name, cfg) in &configs {
        println!("     • {} → {} {:?}", name, cfg.command, cfg.args);
    }

    // ── 第二部分：创建并启动管理器 ──
    println!("\n── 第二部分：管理器生命周期 ──\n");

    // let manager = McpServerManager::from_configs(configs);
    let manager = McpServerManager::from_json(json)?
        // .with_health_check_interval(Duration::from_secs(30))
        // .with_grace_period(Duration::from_secs(5))
        .with_name("example_manager");
    println!("  🚀 正在启动 MCP 服务器管理器...");
    println!("     （为每个服务器启动子进程）");
    println!("     ⚠️  以下 stderr 来自 MCP 子进程，\"Client does not support MCP Roots\" 为正常信息提示");

    // 注意：在安装了 npx 的真实环境中，这将实际启动服务器。
    // 在 playground 演示中，我们展示 API 使用模式。
    // match manager.start_all().await {
    //     Ok(()) => println!("  ✅ 所有服务器已成功启动"),
    //     Err(e) => println!("  ⚠️  跳过服务器启动（npx 不可用）：{}", e),
    // }
    let results = manager.start_all().await;
    for (id, result) in &results {
        match result {
            Ok(()) => println!("   {id}: 服务器已成功启动"),
            Err(e) => println!("   {id}: 跳过服务器启动（npx 不可用）：{e}"),
        }
    }
    println!("   正在运行的服务器数量: {}\n", manager.running_server_count().await);

    // ── 第三部分：健康监控 ──
    println!("\n── 第三部分：健康监控 ──\n");

    // let statuses = manager.statuses().await;
    // println!("  📊 服务器状态：");
    // for (name, status) in &statuses {
    //     println!("     {} — {:?}", name, status);
    // }
    println!("📊 服务器状态：");
    for (id, status) in manager.all_statuses().await {
        println!("   {id}: {status:?}");
    }
    println!();

    // ── 第四部分：工具聚合 ──
    println!("\n── 第四部分：工具聚合 ──\n");
    println!("  McpServerManager 会聚合所有运行中服务器的工具。");
    println!("  使用 manager.tools(ctx) 获取统一的工具列表。");
    println!("  每个工具都会标记其来源服务器，用于路由。");

    // ── 第五部分：Agent 集成模式 ──
    println!("\n── 第五部分：带 MCP 工具的 Agent ──\n");

    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    // 在生产环境中，你会将 MCP 工具注入到 agent 中：
    // let mcp_tools = manager.tools(&ctx).await?;
    // for tool in mcp_tools { builder = builder.tool(tool); }

    let agent = Arc::new(
        LlmAgentBuilder::new("mcp_agent")
            .instruction(
                "你是一个有帮助的助手，可以通过 MCP 服务器使用浏览器和文件系统工具。\
                 描述你会使用哪些工具来帮助用户。",
            )
            .model(model)
            .build()?,
    );

    let sessions = Arc::new(InMemorySessionService::new());
    let uid = UserId::new("user")?;
    let sid = SessionId::new("s1")?;
    sessions
        .create(CreateRequest {
            app_name: "playground".into(),
            user_id: uid.to_string(),
            session_id: Some(sid.to_string()),
            state: HashMap::new(),
        })
        .await?;

    let runner = Runner::new(RunnerConfig {
        app_name: "playground".into(),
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

    let message = Content::new("user")
        .with_text("我需要读取 /tmp/app.toml 配置文件，然后打开一个网页。你会如何帮助我？");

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

    // ── 第六部分：优雅关闭 ──
    println!("\n\n── 第六部分：优雅关闭 ──\n");
    // manager.stop_all().await;
    manager.shutdown().await?;
    println!("  🛑 所有 MCP 服务器已停止");

    println!("\n=== 关键特性 ===");
    println!("• McpServerManager::from_configs() — 从 mcp.json 格式加载配置");
    println!("• start_all() / stop_all() — 生命周期管理");
    println!("• 崩溃后自动重启，可配置重试策略");
    println!("• statuses() — 所有已管理服务器的实时健康状态");
    println!("• tools(ctx) — 聚合所有服务器的工具为一套统一的工具集");
    println!("• 与 VS Code / Kiro mcp.json 配置使用相同的 JSON 格式");
    Ok(())
}
