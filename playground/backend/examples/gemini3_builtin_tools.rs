//! Gemini 原生工具 — 实时智能示例矩阵。
//!
//! 演示 ADK-Rust 当前公开的每个 Gemini 原生工具包装器。
//! 示例保持智能性：内置工具与函数工具共存，
//! 基础元数据在智能体流中呈现，代码执行作为
//! 原生协议部分捕获，最终场景保留
//! 多轮思考签名修复。
//!
//! 场景：
//!   1. Google Search + 函数工具共存
//!   2. URL 上下文 + 函数工具共存
//!   3. Google Maps + 函数工具共存
//!   4. 代码执行 + 函数工具共存
//!   5. 文件搜索 + 函数工具共存
//!   6. 计算机使用调用在智能体流中呈现
//!   7. 多轮：先原生工具，后函数工具
//!
//! # 用法
//!
//! ```bash
//! export GOOGLE_API_KEY=your-key-here
//! cargo run --manifest-path examples/gemini3_builtin_tools/Cargo.toml
//! ```

use adk_core::{Part, SessionId, UserId};
use adk_model::GeminiModel;
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::{
    GeminiCodeExecutionTool, GeminiComputerEnvironment, GeminiComputerUseTool,
    GeminiFileSearchTool, GoogleMapsContext, GoogleMapsTool, GoogleSearchTool, UrlContextTool,
};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;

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

const APP_NAME: &str = "gemini3-builtin-tools-example";
const MODEL_NAME: &str = "gemini-3-pro-preview";
const MAPS_MODEL_NAME: &str = "gemini-2.5-flash";
const COMPUTER_USE_MODEL_NAME: &str = "gemini-2.5-computer-use-preview-10-2025";

#[derive(Debug)]
enum ScenarioOutcome {
    Passed,
    Skipped(String),
}

#[derive(Debug, Default)]
struct StreamSummary {
    saw_text: bool,
    saw_function_call: bool,
    saw_function_response: bool,
    saw_provider_metadata: bool,
    server_tool_calls: Vec<String>,
    server_tool_responses: Vec<String>,
    text: String,
}

#[derive(schemars::JsonSchema, serde::Serialize)]
struct ToolStatusArgs {
    tool_name: String,
    note: String,
}

type ScenarioFuture = Pin<Box<dyn Future<Output = anyhow::Result<ScenarioOutcome>> + Send>>;
type ScenarioFn = fn() -> ScenarioFuture;

fn sig_display(sig: &Option<String>) -> String {
    match sig {
        Some(s) if s.len() > 40 => {
            let mut end = 40;
            while end > 0 && !s.is_char_boundary(end) {
                end -= 1;
            }
            format!("{}…[{}B]", &s[..end], s.len())
        }
        Some(s) => s.clone(),
        None => "无".into(),
    }
}

fn gemini_server_tool_kind(value: &Value) -> String {
    if value.get("toolCall").is_some() {
        "tool_call".to_string()
    } else if value.get("toolResponse").is_some() {
        "tool_response".to_string()
    } else if value.get("executableCode").is_some() {
        "executable_code".to_string()
    } else if value.get("codeExecutionResult").is_some() {
        "code_execution_result".to_string()
    } else {
        "unknown".to_string()
    }
}

fn server_tool_sig(val: &serde_json::Value) -> Option<String> {
    val.get("thoughtSignature")
        .and_then(|v| v.as_str())
        .or_else(|| {
            val.get("toolCall")
                .and_then(|tool_call| tool_call.get("_thought_signature"))
                .and_then(|v| v.as_str())
        })
        .map(String::from)
}

fn load_dotenv() {
    let mut dir = std::env::current_dir().ok();
    while let Some(d) = dir {
        let path = d.join(".env");
        if path.is_file() {
            let _ = dotenvy::from_path(path);
            return;
        }
        dir = d.parent().map(|p| p.to_path_buf());
    }
}

fn separator(title: &str) {
    println!("\n{}", "=".repeat(60));
    println!("  {title}");
    println!("{}\n", "=".repeat(60));
}

fn api_key() -> String {
    std::env::var("GOOGLE_API_KEY").expect("必须设置 GOOGLE_API_KEY 环境变量")
}

fn scenario_model(env_name: &str, fallback: &str) -> String {
    optional_env(env_name)
        .or_else(|| optional_env("GEMINI_MODEL"))
        .unwrap_or_else(|| fallback.to_string())
}

fn default_model_name() -> String {
    scenario_model("GEMINI_MODEL", MODEL_NAME)
}

fn skip_known_gemini_incompatibility(
    error: &impl std::fmt::Display,
    tool_name: &str,
    model: &str,
) -> Option<String> {
    let message = error.to_string();
    if message.contains("is not enabled for")
        || message.contains("not found for API version")
        || message.contains("404")
        || message.contains("FAILED_PRECONDITION")
    {
        return Some(format!("{tool_name} 对模型 '{model}' 或此 API 密钥不可用"));
    }
    None
}

fn optional_env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.trim().is_empty())
}

fn csv_env(name: &str) -> Vec<String> {
    optional_env(name)
        .into_iter()
        .flat_map(|value| {
            value
                .split(',')
                .map(str::trim)
                .filter(|entry| !entry.is_empty())
                .map(str::to_string)
                .collect::<Vec<_>>()
        })
        .collect()
}

fn saw_kind(summary: &StreamSummary, needle: &str) -> bool {
    summary.server_tool_calls.iter().any(|kind| kind.contains(needle))
        || summary.server_tool_responses.iter().any(|kind| kind.contains(needle))
}

fn skipped(message: impl Into<String>) -> anyhow::Result<ScenarioOutcome> {
    let message = message.into();
    println!("↷ 已跳过：{message}");
    Ok(ScenarioOutcome::Skipped(message))
}

fn passed() -> ScenarioOutcome {
    ScenarioOutcome::Passed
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

fn note_tool() -> Arc<dyn Tool> {
    Arc::new(
        FunctionTool::new(
            "record_tool_status",
            "记录智能体使用了哪个 Gemini 原生工具及其原因。",
            record_tool_status,
        )
        .with_parameters_schema::<ToolStatusArgs>(),
    )
}

fn print_grounding(event: &adk_core::Event) {
    let Some(meta) = &event.llm_response.provider_metadata else { return };
    let obj = match meta.as_object() {
        Some(o) if !o.is_empty() => o,
        _ => return,
    };

    println!("\n  🌐 基础元数据：");

    if let Some(queries) = obj.get("webSearchQueries").and_then(|v| v.as_array()) {
        let qs: Vec<&str> = queries.iter().filter_map(|q| q.as_str()).collect();
        if !qs.is_empty() {
            println!("  🔍 搜索查询：{}", qs.join(", "));
        }
    }

    if let Some(chunks) = obj.get("groundingChunks").and_then(|v| v.as_array()) {
        for (index, chunk) in chunks.iter().enumerate() {
            if let Some(web) = chunk.get("web") {
                let title = web.get("title").and_then(|v| v.as_str()).unwrap_or("?");
                let uri = web.get("uri").and_then(|v| v.as_str()).unwrap_or("?");
                println!("  📚 来源 [{index}]：{title}");
                println!("     {uri}");
            }
        }
    }
}

async fn make_runner(agent: Arc<dyn Agent>, session_id: &str) -> anyhow::Result<Runner> {
    let sessions: Arc<dyn SessionService> = Arc::new(InMemorySessionService::new());
    sessions
        .create(CreateRequest {
            app_name: APP_NAME.into(),
            user_id: "user".into(),
            session_id: Some(session_id.into()),
            state: HashMap::new(),
        })
        .await?;

    Ok(Runner::builder().app_name(APP_NAME).agent(agent).session_service(sessions).build()?)
}

async fn run_agent_turn(
    agent_name: &str,
    model_name: &str,
    session_id: &str,
    instruction: &str,
    tools: Vec<Arc<dyn Tool>>,
    prompt: &str,
) -> anyhow::Result<StreamSummary> {
    // let model = Arc::new(GeminiModel::new(api_key(), model_name)?);
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(api_key())
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let mut builder = LlmAgentBuilder::new(agent_name).instruction(instruction).model(model);
    for tool in tools {
        builder = builder.tool(tool);
    }
    let agent = Arc::new(builder.build()?);
    let runner = make_runner(agent, session_id).await?;

    let mut stream = runner
        .run(
            UserId::new("user")?,
            SessionId::new(session_id)?,
            Content::new("user").with_text(prompt),
        )
        .await?;

    let mut summary = StreamSummary::default();
    while let Some(event) = stream.next().await {
        let event = event?;
        if event.llm_response.provider_metadata.is_some() {
            summary.saw_provider_metadata = true;
            print_grounding(&event);
        }

        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                match part {
                    Part::ServerToolCall { server_tool_call } => {
                        let kind = gemini_server_tool_kind(server_tool_call);
                        println!("  → ServerToolCall：{kind}");
                        println!(
                            "    思考签名：{}",
                            sig_display(&server_tool_sig(server_tool_call))
                        );
                        summary.server_tool_calls.push(kind);
                    }
                    Part::ServerToolResponse { server_tool_response } => {
                        let kind = gemini_server_tool_kind(server_tool_response);
                        println!(
                            "  ← ServerToolResponse：{kind} [{}B]",
                            server_tool_response.to_string().len()
                        );
                        summary.server_tool_responses.push(kind);
                    }
                    Part::FunctionCall { name, args, thought_signature, .. } => {
                        println!("  → FunctionCall：{name}({args})");
                        println!("    思考签名：{}", sig_display(thought_signature));
                        summary.saw_function_call = true;
                    }
                    Part::FunctionResponse { function_response, .. } => {
                        println!("  ← FunctionResponse：{}", function_response.response);
                        summary.saw_function_response = true;
                    }
                    Part::Thinking { signature, .. } => {
                        println!("  💭 思考（签名：{})", sig_display(signature));
                    }
                    Part::Text { text } if !text.trim().is_empty() => {
                        print!("{text}");
                        summary.text.push_str(text);
                        summary.saw_text = true;
                    }
                    _ => {}
                }
            }
        }
    }
    if summary.saw_text {
        println!();
    }

    Ok(summary)
}

async fn test_google_search_plus_function_tool() -> anyhow::Result<ScenarioOutcome> {
    separator("1. Google Search + 函数工具共存");
    let model = scenario_model("GEMINI_GOOGLE_SEARCH_MODEL", MODEL_NAME);

    let summary = match run_agent_turn(
        "gemini-google-search",
        &model,
        "gemini-google-search",
        "你是一个研究智能体。使用 Google Search 获取最新信息，然后调用 record_tool_status。",
        // vec![Arc::new(GoogleSearchTool::new()), note_tool()],
        vec![Arc::new(SerperSearch), note_tool()],
        "使用 Google Search 查找最新的稳定 Rust 版本。之后，调用 record_tool_status，tool_name 设为 'google_search'，附带简短说明。",
    )
    .await
    {
        Ok(summary) => summary,
        Err(error) => {
            if let Some(reason) =
                skip_known_gemini_incompatibility(&error, "google_search", &model)
            {
                return skipped(reason);
            }
            return Err(error);
        }
    };

    assert!(
        saw_kind(&summary, "tool_call") || summary.saw_provider_metadata || summary.saw_text,
        "期望从 Google Search 获得带基础信息的输出"
    );
    Ok(passed())
}

async fn test_url_context_plus_function_tool() -> anyhow::Result<ScenarioOutcome> {
    separator("2. URL 上下文 + 函数工具共存");
    let model = scenario_model("GEMINI_URL_CONTEXT_MODEL", MODEL_NAME);

    let summary = match run_agent_turn(
        "gemini-url-context",
        &model,
        "gemini-url-context",
        "你可以使用 URL 上下文来读取网页。使用后调用 record_tool_status。",
        vec![Arc::new(UrlContextTool::new()), note_tool()],
        "使用 URL 上下文用两句话总结 https://www.rust-lang.org/learn。之后，调用 record_tool_status，tool_name 设为 'url_context'。",
    )
    .await
    {
        Ok(summary) => summary,
        Err(error) => {
            if let Some(reason) =
                skip_known_gemini_incompatibility(&error, "url_context", &model)
            {
                return skipped(reason);
            }
            return Err(error);
        }
    };

    assert!(summary.saw_text, "期望从 URL 上下文获得文本输出");
    Ok(passed())
}

async fn test_google_maps_plus_function_tool() -> anyhow::Result<ScenarioOutcome> {
    separator("3. Google Maps + 函数工具共存");
    let model = scenario_model("GEMINI_GOOGLE_MAPS_MODEL", MAPS_MODEL_NAME);

    let summary = match run_agent_turn(
        "gemini-google-maps",
        &model,
        "gemini-google-maps",
        "你可以使用 Google Maps 基础信息获取本地推荐。使用后调用 record_tool_status。",
        vec![
            Arc::new(
                GoogleMapsTool::new()
                    .with_widget(true)
                    .with_context(GoogleMapsContext::new(40.7580, -73.9855)),
            ),
            note_tool(),
        ],
        "使用 Google Maps 推荐纽约时代广场附近的两家咖啡店。之后，调用 record_tool_status，tool_name 设为 'google_maps'。",
    )
    .await
    {
        Ok(summary) => summary,
        Err(error) => {
            if let Some(reason) =
                skip_known_gemini_incompatibility(&error, "google_maps", &model)
            {
                return skipped(reason);
            }
            return Err(error);
        }
    };

    assert!(
        summary.saw_text || summary.saw_provider_metadata,
        "期望从 Google Maps 获得文本或基础元数据"
    );
    Ok(passed())
}

async fn test_code_execution_plus_function_tool() -> anyhow::Result<ScenarioOutcome> {
    separator("4. 代码执行 + 函数工具共存");
    let model = scenario_model("GEMINI_CODE_EXECUTION_MODEL", MODEL_NAME);

    let summary = match run_agent_turn(
        "gemini-code-execution",
        &model,
        "gemini-code-execution",
        "你是一个计算智能体。使用 Gemini 代码执行进行计算，然后调用 record_tool_status。",
        vec![Arc::new(GeminiCodeExecutionTool::new()), note_tool()],
        "使用 Gemini 代码执行计算前 10 个斐波那契数。之后，调用 record_tool_status，tool_name 设为 'code_execution'，附带第 10 个值。",
    )
    .await
    {
        Ok(summary) => summary,
        Err(error) => {
            if let Some(reason) =
                skip_known_gemini_incompatibility(&error, "code_execution", &model)
            {
                return skipped(reason);
            }
            return Err(error);
        }
    };

    assert!(
        saw_kind(&summary, "executable_code") || saw_kind(&summary, "code_execution_result"),
        "期望看到代码执行协议部分"
    );
    Ok(passed())
}

async fn test_file_search_plus_function_tool() -> anyhow::Result<ScenarioOutcome> {
    separator("5. 文件搜索 + 函数工具共存");
    let model = scenario_model("GEMINI_FILE_SEARCH_MODEL", MODEL_NAME);

    let mut store_names = csv_env("GEMINI_FILE_SEARCH_STORES");
    if store_names.is_empty() {
        if let Some(single) = optional_env("GEMINI_FILE_SEARCH_STORE") {
            store_names.push(single);
        }
    }
    if store_names.is_empty() {
        return skipped(
            "请设置 GEMINI_FILE_SEARCH_STORE 或 GEMINI_FILE_SEARCH_STORES 环境变量以运行文件搜索场景",
        );
    }

    let prompt = optional_env("GEMINI_FILE_SEARCH_PROMPT").unwrap_or_else(|| {
        "使用 Gemini File Search 检查索引内容，并告诉我其中包含的一条具体信息。之后，调用 record_tool_status，tool_name 设为 'file_search'。"
            .to_string()
    });

    let summary = match run_agent_turn(
        "gemini-file-search",
        &model,
        "gemini-file-search",
        "你可以使用 Gemini File Search 检索已索引的文档，然后调用 record_tool_status。",
        vec![Arc::new(GeminiFileSearchTool::new(store_names)), note_tool()],
        &prompt,
    )
    .await
    {
        Ok(summary) => summary,
        Err(error) => {
            if let Some(reason) =
                skip_known_gemini_incompatibility(&error, "file_search", &model)
            {
                return skipped(reason);
            }
            return Err(error);
        }
    };

    assert!(
        summary.saw_text || summary.saw_provider_metadata || summary.saw_function_call,
        "期望从文件搜索场景获得输出"
    );
    Ok(passed())
}

async fn test_computer_use_invocation() -> anyhow::Result<ScenarioOutcome> {
    separator("6. 计算机使用调用");
    let model = scenario_model("GEMINI_COMPUTER_USE_MODEL", COMPUTER_USE_MODEL_NAME);

    #[derive(schemars::JsonSchema, serde::Serialize)]
    struct OpenWebBrowserArgs {
        url: Option<String>,
    }

    async fn open_web_browser(
        _ctx: Arc<dyn ToolContext>,
        args: serde_json::Value,
    ) -> Result<serde_json::Value> {
        let url = args["url"].as_str().unwrap_or("https://www.rust-lang.org").to_string();
        Ok(json!({
            "url": url,
            "current_url": url,
            "title": "Rust 编程语言",
        }))
    }

    let summary = match run_agent_turn(
        "gemini-computer-use",
        &model,
        "gemini-computer-use",
        "你可以使用 Gemini 计算机使用功能。在此演示中，请在第一个浏览器打开操作后停止，不要继续执行额外的 UI 步骤。",
        vec![
            Arc::new(GeminiComputerUseTool::new(GeminiComputerEnvironment::Browser)),
            Arc::new(
                FunctionTool::new(
                    "open_web_browser",
                    "打开浏览器窗口并返回当前 URL。",
                    open_web_browser,
                )
                .with_parameters_schema::<OpenWebBrowserArgs>(),
            ),
        ],
        "使用 Gemini 计算机使用功能在浏览器中打开 https://www.rust-lang.org，并在第一个浏览器打开操作后停止。",
    )
    .await
    {
        Ok(summary) => summary,
        Err(error) => {
            if let Some(reason) =
                skip_known_gemini_incompatibility(&error, "computer_use", &model)
            {
                return skipped(reason);
            }
            return Err(error);
        }
    };

    assert!(summary.saw_function_call, "期望看到预定义的计算机使用函数调用");
    assert!(summary.saw_function_response, "期望看到计算机使用函数响应");
    Ok(passed())
}

async fn test_multi_turn_mixed_tools() -> anyhow::Result<ScenarioOutcome> {
    separator("7. 多轮：先原生工具，后函数工具");

    #[derive(schemars::JsonSchema, serde::Serialize)]
    struct CapitalArgs {
        country: String,
    }

    async fn get_capital(
        _ctx: Arc<dyn ToolContext>,
        args: serde_json::Value,
    ) -> Result<serde_json::Value> {
        let country = args["country"].as_str().unwrap_or("Unknown");
        let capital = match country.to_lowercase().as_str() {
            "kenya" => "Nairobi",
            "japan" => "Tokyo",
            "france" => "Paris",
            _ => "Unknown",
        };
        Ok(json!({ "country": country, "capital": capital }))
    }

    let model_name = scenario_model("GEMINI_MULTI_TURN_MODEL", MODEL_NAME);
    // let model = Arc::new(GeminiModel::new(api_key(), &model_name)?);
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(api_key())
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);
    let capital_tool: Arc<dyn Tool> = Arc::new(
        FunctionTool::new("get_capital", "获取某个国家的首都城市。", get_capital)
            .with_parameters_schema::<CapitalArgs>(),
    );
    let agent = Arc::new(
        LlmAgentBuilder::new("gemini-multi-turn")
            .instruction(
                "使用 Google Search 获取最新信息。使用 get_capital 查询首都城市。",
            )
            .model(model)
            .tool(Arc::new(GoogleSearchTool::new()))
            .tool(capital_tool)
            .build()?,
    );

    let runner = make_runner(agent, "gemini-multi-turn").await?;
    let user_id = UserId::new("user")?;
    let session_id = SessionId::new("gemini-multi-turn")?;

    let mut turn_one = match runner
        .run(
            user_id.clone(),
            session_id.clone(),
            Content::new("user").with_text("搜索网络，查找肯尼亚当前的人口数量。"),
        )
        .await
    {
        Ok(stream) => stream,
        Err(error) => {
            if let Some(reason) =
                skip_known_gemini_incompatibility(&error, "multi_turn_native_tool", &model_name)
            {
                return skipped(reason);
            }
            return Err(error.into());
        }
    };

    let mut saw_native_tool = false;
    while let Some(event) = turn_one.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                match part {
                    Part::ServerToolCall { server_tool_call } => {
                        println!(
                            "  → ServerToolCall：{}",
                            gemini_server_tool_kind(server_tool_call)
                        );
                        println!(
                            "    思考签名：{}",
                            sig_display(&server_tool_sig(server_tool_call))
                        );
                        saw_native_tool = true;
                    }
                    Part::Text { text } if !text.trim().is_empty() => print!("{text}"),
                    Part::Thinking { signature, .. } => {
                        println!("  💭 思考（签名：{})", sig_display(signature));
                    }
                    _ => {}
                }
            }
        }
        print_grounding(&event);
    }
    println!();

    let mut turn_two = match runner
        .run(
            user_id,
            session_id,
            Content::new("user")
                .with_text("肯尼亚的首都是哪里？使用 get_capital 工具。"),
        )
        .await
    {
        Ok(stream) => stream,
        Err(error) => {
            if let Some(reason) =
                skip_known_gemini_incompatibility(&error, "multi_turn_function_tool", &model_name)
            {
                return skipped(reason);
            }
            return Err(error.into());
        }
    };

    let mut saw_function_call = false;
    let mut saw_function_response = false;
    while let Some(event) = turn_two.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                match part {
                    Part::FunctionCall { name, thought_signature, .. } => {
                        println!("  → FunctionCall：{name}");
                        println!("    思考签名：{}", sig_display(thought_signature));
                        saw_function_call = true;
                    }
                    Part::FunctionResponse { function_response, .. } => {
                        println!("  ← FunctionResponse：{}", function_response.response);
                        saw_function_response = true;
                    }
                    Part::Text { text } if !text.trim().is_empty() => print!("{text}"),
                    Part::Thinking { signature, .. } => {
                        println!("  💭 思考（签名：{})", sig_display(signature));
                    }
                    _ => {}
                }
            }
        }
        print_grounding(&event);
    }
    println!();

    assert!(saw_native_tool, "期望在第一轮中运行原生 Gemini 工具");
    assert!(
        saw_function_call && saw_function_response,
        "期望在第二轮中看到函数工具的往返调用"
    );
    Ok(passed())
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    load_dotenv();

    println!("Gemini 原生工具 — 实时智能示例矩阵");
    println!("=================================================");
    println!("默认模型：{}\n", default_model_name());

    let scenarios: Vec<(&str, ScenarioFn)> = vec![
        ("Google Search + 函数工具", || Box::pin(test_google_search_plus_function_tool())),
        ("URL 上下文 + 函数工具", || Box::pin(test_url_context_plus_function_tool())),
        ("Google Maps + 函数工具", || Box::pin(test_google_maps_plus_function_tool())),
        ("代码执行 + 函数工具", || Box::pin(test_code_execution_plus_function_tool())),
        ("文件搜索 + 函数工具", || Box::pin(test_file_search_plus_function_tool())),
        ("计算机使用调用", || Box::pin(test_computer_use_invocation())),
        ("多轮：先原生工具后函数工具", || Box::pin(test_multi_turn_mixed_tools())),
    ];

    let mut passed_count = 0usize;
    let mut skipped_count = 0usize;
    let mut failed_count = 0usize;

    for (name, run) in scenarios {
        match run().await {
            Ok(ScenarioOutcome::Passed) => passed_count += 1,
            Ok(ScenarioOutcome::Skipped(reason)) => {
                println!("↷ {name}：{reason}");
                skipped_count += 1;
            }
            Err(error) => {
                eprintln!("\n✗ {name} 失败：{error:#}");
                failed_count += 1;
            }
        }
    }

    separator("总结");
    println!("  通过：  {passed_count}");
    println!("  跳过：{skipped_count}");
    println!("  失败：  {failed_count}");
    if failed_count > 0 {
        std::process::exit(1);
    }
    Ok(())
}
