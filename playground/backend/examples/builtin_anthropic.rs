use adk_core::{Part, SessionId, UserId};
use adk_model::anthropic::{AnthropicClient, AnthropicConfig};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::WebSearchTool;
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;

// ── Anthropic 内置工具 — 原生网络搜索包装器 ──
//
// 本示例使用类型化的 Anthropic 网络搜索包装器，而非原始的
// built_in_tools 扩展 blob。
//
// 演示内容：
//   1. 以 ServerToolCall/Response part 形式呈现的 Claude 服务端网络搜索
//   2. 本地函数工具与原生工具共存
//   3. 网络搜索轮次后的多轮连续性

const THIN: &str = "────────────────────────────────────────────────────────";
const THICK: &str = "════════════════════════════════════════════════════════";
const MODEL_NAME: &str = "claude-sonnet-4-20250514";

fn api_key() -> String {
    std::env::var("ANTHROPIC_API_KEY").expect("必须设置 ANTHROPIC_API_KEY")
}

fn model_name() -> String {
    std::env::var("ANTHROPIC_MODEL").unwrap_or_else(|_| MODEL_NAME.to_string())
}

#[derive(schemars::JsonSchema, serde::Serialize)]
struct ToolStatusArgs {
    tool_name: String,
    note: String,
}

#[derive(schemars::JsonSchema, serde::Serialize)]
struct ReleaseBriefArgs {
    version: String,
    release_date: Option<String>,
    highlight: String,
}

async fn record_tool_status(
    _ctx: Arc<dyn ToolContext>,
    args: serde_json::Value,
) -> Result<serde_json::Value> {
    Ok(json!({
        "acknowledged": true,
        "tool_name": args["tool_name"].as_str().unwrap_or("unknown"),
        "note": args["note"].as_str().unwrap_or(""),
    }))
}

async fn release_brief(
    _ctx: Arc<dyn ToolContext>,
    args: serde_json::Value,
) -> Result<serde_json::Value> {
    Ok(json!({
        "version": args["version"].as_str().unwrap_or("unknown"),
        "release_date": args["release_date"].as_str(),
        "highlight": args["highlight"].as_str().unwrap_or(""),
        "status": "brief_created",
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("{THICK}");
    println!("  🔎 Anthropic 内置工具 — 网络搜索");
    println!("  服务端搜索 + 函数工具 + 多轮对话");
    println!("{THICK}");

    let model = Arc::new(AnthropicClient::new(AnthropicConfig::new(
        api_key(),
        model_name(),
    ).with_base_url("http://127.0.0.1:8000"))?);

    let record_tool: Arc<dyn Tool> = Arc::new(
        FunctionTool::new(
            "record_tool_status",
            "记录使用了哪个原生工具及其原因。",
            record_tool_status,
        )
        .with_parameters_schema::<ToolStatusArgs>(),
    );

    let release_brief_tool: Arc<dyn Tool> = Arc::new(
        FunctionTool::new(
            "release_brief",
            "将发布详情转化为结构化的简报。",
            release_brief,
        )
        .with_parameters_schema::<ReleaseBriefArgs>(),
    );

    let agent = Arc::new(
        LlmAgentBuilder::new("research_agent")
            .instruction(
                "你是一个配备 Anthropic 网络搜索的研究助手。\n\
                 使用原生网络搜索获取最新信息。\n\
                 如果被问到，在搜索步骤后调用 record_tool_status。\n\
                 当用户要求结构化简报时使用 release_brief。",
            )
            .model(model)
            .tool(Arc::new(WebSearchTool::new().with_max_uses(2)))
            .tool(record_tool)
            .tool(release_brief_tool)
            .build()?,
    );

    let sessions: Arc<dyn SessionService> = Arc::new(InMemorySessionService::new());
    sessions
        .create(CreateRequest {
            app_name: "playground".into(),
            user_id: "user".into(),
            session_id: Some("s1".into()),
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

    let uid = UserId::new("user")?;
    let sid = SessionId::new("s1")?;

    println!("\n{THICK}");
    println!("  轮次 1 — 服务端网络搜索");
    println!("{THICK}");

    let q1 = "使用 Anthropic 网络搜索查找最新的 Rust 稳定版发布。\
              搜索后，调用 record_tool_status，传入 tool_name 为 \
              'web_search' 并附带简短备注。";
    println!("\n  👤 用户: {q1}\n");
    print!("  🤖 智能体: ");

    let mut s1 = runner
        .run(uid.clone(), sid.clone(), Content::new("user").with_text(q1))
        .await?;

    let mut t1_text = String::new();
    while let Some(event) = s1.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                match part {
                    Part::ServerToolCall { server_tool_call } => {
                        let item_type = server_tool_call
                            .get("name")
                            .or_else(|| server_tool_call.get("type"))
                            .and_then(|value| value.as_str())
                            .unwrap_or("unknown");
                        println!("\n  ┌─ 🔧 ServerToolCall: {item_type}");
                    }
                    Part::ServerToolResponse {
                        server_tool_response,
                    } => {
                        println!(
                            "  └─ 📥 ServerToolResponse: {} 字节\n",
                            server_tool_response.to_string().len()
                        );
                    }
                    Part::FunctionCall { name, .. } => {
                        println!("\n  ┌─ ⚡ FunctionCall: {name}");
                    }
                    Part::FunctionResponse {
                        function_response, ..
                    } => {
                        println!("  └─ 📤 FunctionResponse: {}\n", function_response.response);
                    }
                    Part::Text { text } if !text.trim().is_empty() => {
                        print!("{text}");
                        t1_text.push_str(text);
                    }
                    _ => {}
                }
            }
        }
    }
    println!("\n\n  {THIN}");
    println!("  ✅ 轮次 1 完成 — {} 字符", t1_text.len());

    println!("\n{THICK}");
    println!("  轮次 2 — 结构化本地简报");
    println!("{THICK}");

    let q2 = "现在使用 release_brief 将该回答转换为结构化数据。\
              包含 Rust 版本、发布日期（如已知）以及一个亮点。";
    println!("\n  👤 用户: {q2}\n");
    print!("  🤖 智能体: ");

    let mut s2 = runner
        .run(uid, sid, Content::new("user").with_text(q2))
        .await?;

    let mut t2_text = String::new();
    while let Some(event) = s2.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                match part {
                    Part::FunctionCall { name, .. } => {
                        println!("\n  ┌─ ⚡ FunctionCall: {name}");
                    }
                    Part::FunctionResponse {
                        function_response, ..
                    } => {
                        println!("  └─ 📤 FunctionResponse: {}\n", function_response.response);
                    }
                    Part::Text { text } if !text.trim().is_empty() => {
                        print!("{text}");
                        t2_text.push_str(text);
                    }
                    _ => {}
                }
            }
        }
    }
    println!("\n\n  {THIN}");
    println!("  ✅ 轮次 2 完成 — {} 字符", t2_text.len());

    println!("\n{THICK}");
    println!("  ✅ 所有轮次已成功完成");
    println!("  • WebSearchTool 调用了 Anthropic 服务端搜索");
    println!("  • 原生搜索与本地函数工具共存");
    println!("  • 搜索步骤后多轮对话得以延续");
    println!("{THICK}");
    Ok(())
}
