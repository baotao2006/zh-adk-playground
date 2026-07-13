use adk_core::{Part, SessionId, UserId};
use adk_model::GeminiModel;
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
// use adk_tool::GoogleSearchTool;
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;

use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;

// ── Gemini 内置工具 — Google 搜索包装器 ──
//
// 本示例使用类型化的 Gemini GoogleSearchTool 包装器，展示
// 实践中最重要的两种行为：
//   1. 来自服务端搜索的 Grounding 元数据
//   2. 原生工具与函数工具混合使用时 thoughtSignature 的保留

const THIN: &str = "────────────────────────────────────────────────────────";
const THICK: &str = "════════════════════════════════════════════════════════";
const MODEL_NAME: &str = "gemini-3-pro-preview";

fn model_name() -> String {
    std::env::var("GEMINI_MODEL").unwrap_or_else(|_| MODEL_NAME.to_string())
}

fn sig_short(sig: &Option<String>) -> String {
    match sig {
        Some(sig) if sig.len() > 40 => format!("{}…[{}B]", &sig[..sig.floor_char_boundary(40)], sig.len()),
        Some(sig) => sig.clone(),
        None => "—".into(),
    }
}

fn server_sig(value: &serde_json::Value) -> Option<String> {
    value
        .get("thoughtSignature")
        .and_then(|v| v.as_str())
        .or_else(|| {
            value
                .get("toolCall")
                .and_then(|tool_call| tool_call.get("_thought_signature"))
                .and_then(|v| v.as_str())
        })
        .map(String::from)
}

fn print_grounding(event: &adk_core::Event) {
    let Some(meta) = &event.llm_response.provider_metadata else {
        return;
    };
    let Some(obj) = meta.as_object() else {
        return;
    };
    if obj.is_empty() {
        return;
    }

    println!("\n  {THIN}");
    println!("  📡 GROUNDING METADATA");
    println!("  {THIN}");

    if let Some(queries) = obj.get("webSearchQueries").and_then(|v| v.as_array()) {
        let queries: Vec<&str> = queries.iter().filter_map(|value| value.as_str()).collect();
        if !queries.is_empty() {
            println!("  🔍 查询: {}", queries.join(" | "));
        }
    }

    if let Some(chunks) = obj.get("groundingChunks").and_then(|v| v.as_array()) {
        println!("  📚 来源:");
        for (index, chunk) in chunks.iter().enumerate() {
            if let Some(web) = chunk.get("web") {
                let title = web.get("title").and_then(|v| v.as_str()).unwrap_or("?");
                let uri = web.get("uri").and_then(|v| v.as_str()).unwrap_or("?");
                println!("     [{index}] {title}");
                println!("         {uri}");
            }
        }
    }

    println!("  {THIN}");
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
    println!("  🔍 Gemini 内置工具 — Google 搜索");
    println!("  Grounding 元数据 + thought 签名 + 多轮对话");
    println!("{THICK}");

    let api_key = std::env::var("GOOGLE_API_KEY").expect("必须设置 GOOGLE_API_KEY");
    // let model = Arc::new(GeminiModel::new(api_key, model_name())?);
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    // let search_tool: Arc<dyn Tool> = Arc::new(GoogleSearchTool::new());
    let record_tool: Arc<dyn Tool> = Arc::new(
        FunctionTool::new(
            "record_tool_status",
            "记录使用了哪个内置工具及其原因。",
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
                "你是一个配备 Serper 搜索的研究助手。\n\
                 使用 Serper 搜索获取最新信息。\n\
                 如果被问到，在搜索步骤后调用 record_tool_status。\n\
                 当用户要求结构化简报时使用 release_brief。",
            )
            .model(model)
            // .tool(search_tool)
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
    println!("  轮次 1 — Serper 搜索 + 函数工具");
    println!("{THICK}");

    let q1 = "使用 Serper 搜索查找最新的 Rust 稳定版发布。\
              搜索后，调用 record_tool_status，传入 tool_name 为 \
              'serper_search' 并附带简短备注。";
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
                        println!("\n  ┌─ 🔧 ServerToolCall: serper_search");
                        println!(
                            "  │  thought_signature: {}",
                            sig_short(&server_sig(server_tool_call))
                        );
                    }
                    Part::ServerToolResponse {
                        server_tool_response,
                    } => {
                        println!(
                            "  └─ 📥 ServerToolResponse: {} 字节\n",
                            server_tool_response.to_string().len()
                        );
                    }
                    Part::FunctionCall {
                        name,
                        thought_signature,
                        ..
                    } => {
                        println!("\n  ┌─ ⚡ FunctionCall: {name}");
                        println!("  │  thought_signature: {}", sig_short(thought_signature));
                    }
                    Part::FunctionResponse {
                        function_response, ..
                    } => {
                        println!("  └─ 📤 FunctionResponse: {}\n", function_response.response);
                    }
                    Part::Thinking { signature, .. } => {
                        println!("  💭 思考中 (签名: {})", sig_short(signature));
                    }
                    Part::Text { text } if !text.trim().is_empty() => {
                        print!("{text}");
                        t1_text.push_str(text);
                    }
                    _ => {}
                }
            }
        }
        print_grounding(&event);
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
                    Part::FunctionCall {
                        name,
                        thought_signature,
                        ..
                    } => {
                        println!("\n  ┌─ ⚡ FunctionCall: {name}");
                        println!("  │  thought_signature: {}", sig_short(thought_signature));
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
        print_grounding(&event);
    }
    println!("\n\n  {THIN}");
    println!("  ✅ 轮次 2 完成 — {} 字符", t2_text.len());

    println!("\n{THICK}");
    println!("  ✅ 所有轮次已成功完成");
    println!("  • SerperSearch 调用了服务端搜索");
    println!("  • Grounding 元数据已呈现到智能体流中");
    println!("  • thoughtSignature 在原生工具和函数工具轮次中得以保留");
    println!("{THICK}");
    Ok(())
}
