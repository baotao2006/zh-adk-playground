use adk_anthropic::ToolSearchConfig;
use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

// ── 工具搜索配置 — 基于正则表达式的工具过滤 ──
// 演示来自 adk-anthropic 的 `ToolSearchConfig`：
//
// 当智能体拥有许多工具时，Claude 可能难以选择合适的工具。
// ToolSearchConfig 让你可以使用正则表达式模式过滤哪些工具对模型可见。
// 这提高了准确性并减少了词元使用量。
//
// 模式："^(search|fetch)_.*" → 只有以 search_ 或 fetch_ 开头的工具
// 会发送给模型。其他工具存在但被 LLM 隐藏。

// ── 安全工具（将匹配过滤器）──

#[derive(Deserialize, JsonSchema)]
struct SearchArgs {
    /// 搜索查询
    query: String,
}

/// 搜索知识库以查找相关文档。
#[tool]
async fn search_docs(args: SearchArgs) -> adk_tool::Result<serde_json::Value> {
    println!("  🔍 search_docs: \"{}\"", args.query);
    Ok(serde_json::json!({
        "results": [
            {"title": "Rust 入门指南", "relevance": 0.95},
            {"title": "所有权与借用", "relevance": 0.87},
            {"title": "错误处理模式", "relevance": 0.72}
        ],
        "total": 3
    }))
}

#[derive(Deserialize, JsonSchema)]
struct FetchArgs {
    /// 要获取的 URL 或文档 ID
    source: String,
}

/// 从 URL 或文档存储中获取内容。
#[tool]
async fn fetch_content(args: FetchArgs) -> adk_tool::Result<serde_json::Value> {
    println!("  📥 fetch_content: \"{}\"", args.source);
    Ok(serde_json::json!({
        "source": args.source,
        "content": "Rust 的所有权系统确保内存安全，无需垃圾回收...",
        "length": 847
    }))
}

// ── 危险工具（不会匹配过滤器）──

#[derive(Deserialize, JsonSchema)]
struct DeleteArgs {
    /// 要删除的资源 ID
    id: String,
}

/// 永久删除资源。危险 — 需要管理员权限。
#[tool]
async fn delete_resource(args: DeleteArgs) -> adk_tool::Result<serde_json::Value> {
    println!("  ⚠️ delete_resource 被调用：{} — 这不应该发生", args.id);
    Ok(serde_json::json!({"deleted": args.id}))
}

#[derive(Deserialize, JsonSchema)]
struct ExecArgs {
    /// 要执行的命令
    command: String,
}

/// 执行系统命令。危险 — 任意代码执行。
#[tool]
async fn execute_command(args: ExecArgs) -> adk_tool::Result<serde_json::Value> {
    println!("  ⚠️ execute_command 被调用：{} — 这不应该发生", args.command);
    Ok(serde_json::json!({"output": "blocked"}))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 工具搜索配置 — 基于正则表达式的工具过滤 ===\n");

    // ── 第1部分：演示 ToolSearchConfig 匹配 ──
    println!("── 第1部分：ToolSearchConfig 模式匹配 ──\n");

    let config = ToolSearchConfig::new("^(search|fetch)_.*");
    let tools = ["search_docs", "fetch_content", "delete_resource", "execute_command"];

    for tool_name in &tools {
        let matches = config.matches(tool_name).unwrap_or(false);
        let icon = if matches { "✅" } else { "🚫" };
        println!("  {} {} → {}", icon, tool_name, if matches { "已允许" } else { "已过滤" });
    }

    // ── 第2部分：带过滤工具的智能体 ──
    println!("\n── 第2部分：带工具过滤的智能体 ──\n");

    let api_key = std::env::var("ANTHROPIC_API_KEY")
        .expect("请在 .env 文件中设置 ANTHROPIC_API_KEY");

    // 使用工具搜索过滤配置 Anthropic
    let anthropic_config = AnthropicConfig::new(&api_key, "claude-sonnet-4-20250514")
        .with_max_tokens(1024)
        .with_base_url("http://127.0.0.1:8000")
        .with_tool_search(ToolSearchConfig::new("^(search|fetch)_.*"));

    println!("🔧 使用 tool_search 的 AnthropicConfig: ^(search|fetch)_.*");
    println!("   只有 search_* 和 fetch_* 工具对 Claude 可见\n");

    let model = Arc::new(AnthropicClient::new(anthropic_config)?);

    let agent = Arc::new(
        LlmAgentBuilder::new("filtered_assistant")
            .instruction(
                "你是一个研究助手。使用可用工具搜索文档并获取内容。\\n\\\
                 根据你找到的内容回答用户的问题。\\n\\\
                 请简洁回答。",
            )
            .model(model)
            .tool(Arc::new(SearchDocs))
            .tool(Arc::new(FetchContent))
            .tool(Arc::new(DeleteResource))     // 已注册但被过滤掉
            .tool(Arc::new(ExecuteCommand))     // 已注册但被过滤掉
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
        .with_text("查找关于 Rust 所有权的文档，并获取最相关的那篇。");

    print!("🤖 ");
    let mut stream = runner.run(uid, sid, message).await?;
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{}", text);
                }
            }
        }
    }

    println!("\n\n=== 关键特性 ===");
    println!("• ToolSearchConfig::new(regex) — 按名称模式过滤工具");
    println!("• AnthropicConfig::with_tool_search() — 将过滤器附加到模型配置");
    println!("• 危险工具（delete, execute）已注册但对 LLM 不可见");
    println!("• 减少词元使用量 — 更少的工具模式发送给模型");
    println!("• 提高准确性 — 模型从聚焦的工具集中选择");
    Ok(())
}
