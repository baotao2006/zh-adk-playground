use adk_core::{Part, RunConfig, SessionId, StreamingMode, UserId};
use adk_model::openai::{OpenAIResponsesClient, OpenAIResponsesConfig};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::{OpenAIApproximateLocation, OpenAIWebSearchTool};
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;

use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;

// ── OpenAI 内置工具 — 多搜索研究 ──
//
// 本示例使用一流的 OpenAI 原生工具包装器，而非
// 手动将 JSON 塞入 GenerateContentConfig 扩展中。
//
// 演示内容：
//   1. 多次托管网络搜索以交叉引用和验证结果
//   2. 本地函数工具与托管工具共存
//   3. 多轮对话：研究 → 结构化 → 验证流程
//   4. 验证搜索以确认或修正初步发现

const THIN: &str = "────────────────────────────────────────────────────────";
const THICK: &str = "════════════════════════════════════════════════════════";
const MODEL_NAME: &str = "gpt-5.4";

fn api_key() -> String {
    std::env::var("OPENAI_API_KEY").expect("必须设置 OPENAI_API_KEY")
}

fn model_name() -> String {
    std::env::var("OPENAI_MODEL").unwrap_or_else(|_| MODEL_NAME.to_string())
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

#[derive(Deserialize, JsonSchema)]
struct SearchArgs {
    /// 搜索查询，例如 "Rust 编程语言"
    query: String,
}

/// 使用 Serper API 进行 Web 搜索。
#[tool]
async fn serper_search(args: SearchArgs) -> adk_tool::Result<serde_json::Value> {
    let api_key = match std::env::var("SERPER_API_KEY") {
        Ok(k) => k,
        Err(_) => {
            return Ok(json!({
                "status": "error",
                "message": "请设置 SERPER_API_KEY 环境变量"
            }));
        }
    };

    let client = reqwest::Client::new();
    let resp = client
        .post("https://google.serper.dev/search")
        .header("X-API-KEY", api_key)
        .header("Content-Type", "application/json")
        .json(&json!({"q": args.query}))
        .send()
        .await;

    match resp {
        Ok(response) => {
            let results: serde_json::Value = match response.json().await {
                Ok(v) => v,
                Err(e) => {
                    return Ok(json!({
                        "status": "error",
                        "message": format!("解析响应失败: {e}")
                    }));
                }
            };

            let organic = results.get("organic").and_then(|v| v.as_array());
            if organic.is_none() || organic.unwrap().is_empty() {
                return Ok(json!({
                    "status": "info",
                    "message": "在该主题上未找到相关搜索结果。"
                }));
            }

            let organic_slice: Vec<_> = organic.unwrap().iter().take(5).cloned().collect();
            let knowledge_graph = results.get("knowledgeGraph").cloned();
            let related = results.get("relatedSearches")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().take(3).cloned().collect::<Vec<_>>());
            let people_ask = results.get("peopleAlsoAsk")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().take(3).cloned().collect::<Vec<_>>());

            Ok(json!({
                "status": "success",
                "organic": organic_slice,
                "knowledgeGraph": knowledge_graph,
                "relatedSearches": related,
                "peopleAlsoAsk": people_ask,
            }))
        }
        Err(e) => Ok(json!({
            "status": "error",
            "message": format!("API 请求失败: {e}")
        })),
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("{THICK}");
    println!("  🔎 OpenAI 内置工具 — 多搜索研究");
    println!("  多次搜索 + 交叉引用 + 验证");
    println!("{THICK}");

    let model = Arc::new(OpenAIResponsesClient::new(OpenAIResponsesConfig::new(
        api_key(),
        model_name(),
    ).with_base_url("http://127.0.0.1:8000/v1"))?);

    let record_tool: Arc<dyn Tool> = Arc::new(
        FunctionTool::new(
            "record_tool_status",
            "记录使用了哪个托管工具及其原因。",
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

    // let web_search_tool: Arc<dyn Tool> = Arc::new(
    //     OpenAIWebSearchTool::new()
    //         .with_search_context_size("medium")
    //         .with_user_location(
    //             OpenAIApproximateLocation::new()
    //                 .with_city("San Francisco")
    //                 .with_region("California")
    //                 .with_country("US")
    //                 .with_timezone("America/Los_Angeles"),
    //         ),
    // );

    let agent = Arc::new(
        LlmAgentBuilder::new("research_agent")
            .instruction(
                "你是一个严谨的研究助手，配备 Serper 搜索。\n\
                 重要提示：研究某个主题时，请执行多次网络搜索以\
                 交叉引用和验证信息。不要依赖单次搜索。\n\
                 策略：\n\
                 1. 首先直接搜索该主题\n\
                 2. 如果第一个结果不清晰，使用不同术语再次搜索\n\
                 3. 搜索官方来源（例如 blog.rust-lang.org、发布页面）\n\
                 4. 只有在获得可信、已验证的答案后才报告发现\n\n\
                 如果被问到，在每个搜索步骤后调用 record_tool_status。\n\
                 当用户要求结构化简报时使用 release_brief。\n\
                 始终在回答中包含具体的版本号、日期和来源。",
            )
            .model(model)
            // .tool(web_search_tool)
            .tool(Arc::new(SerperSearch))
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
        run_config: Some(RunConfig {
            streaming_mode: StreamingMode::None,
            ..Default::default()
        }),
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
    println!("  轮次 1 — 多搜索研究");
    println!("{THICK}");

    let q1 = "查找最新的 Rust 稳定版发布版本及其发布日期。\
              执行多次网络搜索以验证：首先搜索 'latest Rust release'，\
              然后搜索 'blog.rust-lang.org' 以查找官方公告。\
              每次搜索后，调用 record_tool_status，传入 tool_name 为 'serper_search' \
              以及一条关于该搜索结果的备注。\
              只有在确信版本号后才给出最终答案。";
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
                            .get("type")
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

    let q2 = "现在使用 release_brief 将你之前的回答转换为结构化数据。\
              包含 Rust 版本、发布日期（如你知道的话）以及一个亮点。";
    println!("\n  👤 用户: {q2}\n");
    print!("  🤖 智能体: ");

    let mut s2 = runner
        .run(uid.clone(), sid.clone(), Content::new("user").with_text(q2))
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

    // ── 轮次 3：验证搜索 ──
    println!("\n{THICK}");
    println!("  轮次 3 — 验证搜索");
    println!("{THICK}");

    let q3 = "现在通过搜索 'Rust changelog' 或 \
              'Rust release history' 来验证你的回答，确认你报告的版本和日期。\
              如果发现不一致，请更正版本。\
              然后调用 record_tool_status，传入 tool_name 为 'web_search' 以及一条备注，\
              说明验证是确认了你的回答还是更正了它。";
    println!("\n  👤 用户: {q3}\n");
    print!("  🤖 智能体: ");

    let mut s3 = runner
        .run(uid, sid, Content::new("user").with_text(q3))
        .await?;

    let mut t3_text = String::new();
    while let Some(event) = s3.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                match part {
                    Part::ServerToolCall { server_tool_call } => {
                        let item_type = server_tool_call
                            .get("type")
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
                        t3_text.push_str(text);
                    }
                    _ => {}
                }
            }
        }
    }
    println!("\n\n  {THIN}");
    println!("  ✅ 轮次 3 完成 — {} 字符", t3_text.len());

    println!("\n{THICK}");
    println!("  ✅ 所有轮次已成功完成");
    println!("  • 多次网络搜索用于交叉引用结果");
    println!("  • 托管工具输出与本地函数工具共存");
    println!("  • 验证搜索确认或更正了初步发现");
    println!("  • 多轮对话在 3 个轮次中保持上下文连贯");
    println!("{THICK}");
    Ok(())
}
