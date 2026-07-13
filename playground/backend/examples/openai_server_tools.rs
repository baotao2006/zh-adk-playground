//! OpenAI 原生工具 — 实时 Agent 示例矩阵。
//!
//! 演示 ADK-Rust 当前暴露的每一个 OpenAI 原生工具包装器。
//! 每个场景都使用 agent，而非裸客户端调用，因此示例展示了
//! 提供者原生工具如何与普通函数工具共存，或者当需要客户端操作时，
//! 原生协议项如何在 agent 流中呈现。
//!
//! 场景：
//!   1. 网页搜索 + 函数工具共存
//!   2. 文件搜索 + 函数工具共存
//!   3. 代码解释器 + 函数工具共存
//!   4. 图像生成调用在 agent 流中呈现
//!   5. 计算机使用调用在 agent 流中呈现
//!   6. MCP 服务器调用在 agent 流中呈现
//!   7. 本地 Shell 调用在 agent 流中呈现
//!   8. 托管 Shell 调用在 agent 流中呈现
//!   9. Apply-patch 调用在 agent 流中呈现
//!   10. 多轮：先托管工具，再函数工具
//!
//! # 使用
//!
//! ```bash
//! export OPENAI_API_KEY=sk-your-key-here
//! cargo run --manifest-path examples/openai_server_tools/Cargo.toml
//! ```

use adk_core::{Part, SessionId, UserId};
use adk_model::openai::{OpenAIResponsesClient, OpenAIResponsesConfig};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::{
    OpenAIApplyPatchTool, OpenAIApproximateLocation, OpenAICodeInterpreterTool,
    OpenAIComputerEnvironment, OpenAIComputerUseTool, OpenAIFileSearchTool,
    OpenAIImageGenerationTool, OpenAILocalShellTool, OpenAIMcpTool, OpenAIShellTool,
    OpenAIWebSearchTool,
};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

const APP_NAME: &str = "openai-server-tools-example";
const MODEL_NAME: &str = "gpt-5.4";
const COMPUTER_USE_MODEL: &str = "computer-use-preview";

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
    std::env::var("OPENAI_API_KEY").expect("OPENAI_API_KEY 必须设置")
}

fn scenario_model(env_name: &str, fallback: &str) -> String {
    optional_env(env_name)
        .or_else(|| optional_env("OPENAI_MODEL"))
        .unwrap_or_else(|| fallback.to_string())
}

fn default_model_name() -> String {
    scenario_model("OPENAI_MODEL", MODEL_NAME)
}

fn local_shell_model() -> Option<String> {
    optional_env("OPENAI_LOCAL_SHELL_MODEL")
}

fn skip_known_openai_incompatibility(
    error: &impl std::fmt::Display,
    tool_name: &str,
    model: &str,
) -> Option<String> {
    let message = error.to_string();
    if message.contains("not supported with") {
        return Some(format!(
            "{tool_name} 不支持模型 '{model}'；请为该场景选择兼容的模型覆盖"
        ));
    }
    if message.contains("does not have access to model")
        || message.contains("model_not_found")
        || message.contains("unsupported_value")
    {
        return Some(format!(
            "账户权限不包含模型 '{model}' 用于 {tool_name}"
        ));
    }
    if tool_name == "computer_use_preview" && message.contains("invalid_request_error") {
        return Some(
            "OpenAI 当前的正式版（GA）计算机工具不再接受固定的预览请求形状；"
                .to_string()
        );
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

fn server_item_type(value: &Value) -> String {
    value.get("type").and_then(Value::as_str).unwrap_or("unknown").to_string()
}

fn saw_type(summary: &StreamSummary, needle: &str) -> bool {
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
            "记录 agent 使用了哪个原生工具及其原因。",
            record_tool_status,
        )
        .with_parameters_schema::<ToolStatusArgs>(),
    )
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

    Ok(Runner::builder()
        .app_name(APP_NAME)
        .agent(agent)
        .session_service(sessions)
        .build()?)
}

async fn run_agent_turn(
    agent_name: &str,
    model_name: &str,
    session_id: &str,
    instruction: &str,
    tools: Vec<Arc<dyn Tool>>,
    prompt: &str,
) -> anyhow::Result<StreamSummary> {
    let model = Arc::new(OpenAIResponsesClient::new(OpenAIResponsesConfig::new(
        api_key(),
        model_name.to_string(),
    ).with_base_url("http://127.0.0.1:8000/v1"))?);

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
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                match part {
                    Part::ServerToolCall { server_tool_call } => {
                        let kind = server_item_type(server_tool_call);
                        println!("  → ServerToolCall：{kind}");
                        summary.server_tool_calls.push(kind);
                    }
                    Part::ServerToolResponse { server_tool_response } => {
                        let kind = server_item_type(server_tool_response);
                        println!(
                            "  ← ServerToolResponse：{kind} [{}B]",
                            server_tool_response.to_string().len()
                        );
                        summary.server_tool_responses.push(kind);
                    }
                    Part::FunctionCall { name, args, .. } => {
                        println!("  → FunctionCall：{name}({args})");
                        summary.saw_function_call = true;
                    }
                    Part::FunctionResponse { function_response, .. } => {
                        println!("  ← FunctionResponse：{}", function_response.response);
                        summary.saw_function_response = true;
                    }
                    Part::Text { text } if !text.trim().is_empty() => {
                        print!("{text}");
                        summary.text.push_str(text);
                        summary.saw_text = true;
                    }
                    Part::Thinking { .. } => {
                        println!("  💭 推理中");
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

async fn test_web_search_plus_function_tool() -> anyhow::Result<ScenarioOutcome> {
    separator("1. 网页搜索 + 函数工具共存");
    let model = scenario_model("OPENAI_WEB_SEARCH_MODEL", MODEL_NAME);

    let summary = match run_agent_turn(
        "openai-web-search",
        &model,
        "openai-web-search",
        "你是一名研究 agent。当提示明确要求时使用托管工具。完成托管工具步骤后，调用 record_tool_status 并传入工具名称和简短说明。",
        vec![
            Arc::new(
                OpenAIWebSearchTool::new()
                    .with_search_context_size("medium")
                    .with_user_location(
                        OpenAIApproximateLocation::new()
                            .with_city("San Francisco")
                            .with_country("US")
                            .with_region("California")
                            .with_timezone("America/Los_Angeles"),
                    ),
            ),
            note_tool(),
        ],
        "使用 OpenAI 网页搜索查找最新的 Rust 稳定版本。搜索完成后，调用 record_tool_status，tool_name 设为 'web_search'，附带简短说明。",
    )
    .await
    {
        Ok(summary) => summary,
        Err(error) => {
            if let Some(reason) = skip_known_openai_incompatibility(&error, "web_search", &model) {
                return skipped(reason);
            }
            return Err(error);
        }
    };

    assert!(saw_type(&summary, "web_search"), "期望出现 web_search 调用");
    Ok(passed())
}

async fn test_file_search_plus_function_tool() -> anyhow::Result<ScenarioOutcome> {
    separator("2. 文件搜索 + 函数工具共存");
    let model = scenario_model("OPENAI_FILE_SEARCH_MODEL", MODEL_NAME);

    let mut vector_store_ids = csv_env("OPENAI_VECTOR_STORE_IDS");
    if vector_store_ids.is_empty() {
        if let Some(single) = optional_env("OPENAI_VECTOR_STORE_ID") {
            vector_store_ids.push(single);
        }
    }
    if vector_store_ids.is_empty() {
        return skipped(
            "设置 OPENAI_VECTOR_STORE_ID 或 OPENAI_VECTOR_STORE_IDS 以运行文件搜索场景",
        );
    }

    let prompt = optional_env("OPENAI_FILE_SEARCH_PROMPT").unwrap_or_else(|| {
        "使用文件搜索查看已索引的文档，并告诉我其中包含的一条具体信息。之后调用 record_tool_status，tool_name 设为 'file_search' 并附上该信息。"
            .to_string()
    });

    let summary = match run_agent_turn(
        "openai-file-search",
        &model,
        "openai-file-search",
        "你是一名检索 agent。当被问及已索引的文档时使用文件搜索，然后调用 record_tool_status。",
        vec![
            Arc::new(OpenAIFileSearchTool::new(vector_store_ids).with_max_num_results(4)),
            note_tool(),
        ],
        &prompt,
    )
    .await
    {
        Ok(summary) => summary,
        Err(error) => {
            if let Some(reason) = skip_known_openai_incompatibility(&error, "file_search", &model)
            {
                return skipped(reason);
            }
            return Err(error);
        }
    };

    assert!(saw_type(&summary, "file_search"), "期望出现 file_search 调用");
    Ok(passed())
}

async fn test_code_interpreter_plus_function_tool() -> anyhow::Result<ScenarioOutcome> {
    separator("3. 代码解释器 + 函数工具共存");
    let model = scenario_model("OPENAI_CODE_INTERPRETER_MODEL", MODEL_NAME);

    let summary = match run_agent_turn(
        "openai-code-interpreter",
        &model,
        "openai-code-interpreter",
        "你是一名计算 agent。当被要求计算或转换数据时使用代码解释器，然后调用 record_tool_status。",
        vec![Arc::new(OpenAICodeInterpreterTool::new()), note_tool()],
        "使用代码解释器计算第 10 个和第 20 个斐波那契数。完成后，调用 record_tool_status，tool_name 设为 'code_interpreter'，附上两个数值。",
    )
    .await
    {
        Ok(summary) => summary,
        Err(error) => {
            if let Some(reason) =
                skip_known_openai_incompatibility(&error, "code_interpreter", &model)
            {
                return skipped(reason);
            }
            return Err(error);
        }
    };

    assert!(saw_type(&summary, "code_interpreter"), "期望出现 code_interpreter 调用");
    Ok(passed())
}

async fn test_image_generation_invocation() -> anyhow::Result<ScenarioOutcome> {
    separator("4. 图像生成调用");
    let model = scenario_model("OPENAI_IMAGE_GENERATION_MODEL", MODEL_NAME);

    let summary = match run_agent_turn(
        "openai-image-generation",
        &model,
        "openai-image-generation",
        "你是一名创意 agent。当用户要求生成图像时使用图像生成工具。",
        vec![Arc::new(
            OpenAIImageGenerationTool::new()
                .with_option("size", json!("1024x1024"))
                .with_option("background", json!("transparent")),
        )],
        "使用图像生成工具创建一个带有字母 ADK 的橙色方形极简徽标。简要说明你生成了什么。",
    )
    .await
    {
        Ok(summary) => summary,
        Err(error) => {
            if let Some(reason) =
                skip_known_openai_incompatibility(&error, "image_generation", &model)
            {
                return skipped(reason);
            }
            return Err(error);
        }
    };

    assert!(saw_type(&summary, "image_generation"), "期望出现 image_generation 调用");
    Ok(passed())
}

async fn test_computer_use_invocation() -> anyhow::Result<ScenarioOutcome> {
    separator("5. 计算机使用调用");
    let model = scenario_model("OPENAI_COMPUTER_USE_MODEL", COMPUTER_USE_MODEL);

    let summary = match run_agent_turn(
        "openai-computer-use",
        &model,
        "openai-computer-use",
        "你是一名浏览器自动化 agent。当被要求与 UI 交互时使用计算机使用工具。在第一个计算机动作后停止。",
        vec![Arc::new(OpenAIComputerUseTool::new(
            OpenAIComputerEnvironment::Browser,
            1440,
            900,
        ))],
        "使用计算机使用工具访问 https://www.rust-lang.org，并在你打算执行的第一个 UI 动作后停止。",
    )
    .await
    {
        Ok(summary) => summary,
        Err(error) => {
            if let Some(reason) =
                skip_known_openai_incompatibility(&error, "computer_use_preview", &model)
            {
                return skipped(reason);
            }
            return Err(error);
        }
    };

    assert!(saw_type(&summary, "computer"), "期望出现 computer 调用");
    Ok(passed())
}

async fn test_mcp_invocation() -> anyhow::Result<ScenarioOutcome> {
    separator("6. MCP 调用");
    let model = scenario_model("OPENAI_MCP_MODEL", MODEL_NAME);

    let mcp_tool: Arc<dyn Tool> = if let Some(server_url) = optional_env("OPENAI_MCP_SERVER_URL") {
        Arc::new(
            OpenAIMcpTool::new_with_url("example-mcp", server_url)
                .with_require_approval(json!("never")),
        )
    } else if let Some(connector_id) = optional_env("OPENAI_MCP_CONNECTOR_ID") {
        Arc::new(
            OpenAIMcpTool::new_with_connector("example-mcp", connector_id)
                .with_require_approval(json!("never")),
        )
    } else {
        return skipped(
            "设置 OPENAI_MCP_SERVER_URL 或 OPENAI_MCP_CONNECTOR_ID 以运行 MCP 场景",
        );
    };

    let prompt = optional_env("OPENAI_MCP_PROMPT").unwrap_or_else(|| {
        "使用 MCP 服务器检查其能力或执行一个小操作。之后调用 record_tool_status，tool_name 设为 'mcp'，附带简短说明。"
            .to_string()
    });

    let summary = match run_agent_turn(
        "openai-mcp",
        &model,
        "openai-mcp",
        "你可以使用 MCP 服务器和本地的 record_tool_status 函数。先使用 MCP 服务器，然后记录发生了什么。",
        vec![mcp_tool, note_tool()],
        &prompt,
    )
    .await
    {
        Ok(summary) => summary,
        Err(error) => {
            if let Some(reason) = skip_known_openai_incompatibility(&error, "mcp", &model) {
                return skipped(reason);
            }
            return Err(error);
        }
    };

    assert!(saw_type(&summary, "mcp"), "期望出现 mcp 调用");
    Ok(passed())
}

async fn test_local_shell_invocation() -> anyhow::Result<ScenarioOutcome> {
    separator("7. 本地 Shell 调用");
    let Some(model) = local_shell_model() else {
        return skipped(
            "local_shell 是遗留的 OpenAI 工具；设置 OPENAI_LOCAL_SHELL_MODEL 以显式尝试该场景",
        );
    };

    let summary = match run_agent_turn(
        "openai-local-shell",
        &model,
        "openai-local-shell",
        "你可以使用本地 shell 工具。在产生第一个本地 shell 调用后停止。",
        vec![Arc::new(OpenAILocalShellTool::new())],
        "使用本地 shell 工具打印当前工作目录，并在发出 shell 调用后停止。",
    )
    .await
    {
        Ok(summary) => summary,
        Err(error) => {
            if let Some(reason) = skip_known_openai_incompatibility(&error, "local_shell", &model)
            {
                return skipped(reason);
            }
            return Err(error);
        }
    };

    assert!(saw_type(&summary, "local_shell"), "期望出现 local_shell 调用");
    Ok(passed())
}

async fn test_managed_shell_invocation() -> anyhow::Result<ScenarioOutcome> {
    separator("8. 托管 Shell 调用");
    let model = scenario_model("OPENAI_SHELL_MODEL", MODEL_NAME);

    let summary = match run_agent_turn(
        "openai-shell",
        &model,
        "openai-shell",
        "你可以使用托管 shell 工具。如果工具成功执行，总结结果。",
        vec![Arc::new(OpenAIShellTool::new())],
        "使用托管 shell 工具运行 `pwd` 和 `ls`。",
    )
    .await
    {
        Ok(summary) => summary,
        Err(error) => {
            if let Some(reason) = skip_known_openai_incompatibility(&error, "shell", &model) {
                return skipped(reason);
            }
            return Err(error);
        }
    };

    assert!(
        saw_type(&summary, "shell_call") || saw_type(&summary, "shell"),
        "期望出现 shell 调用或 shell 输出"
    );
    Ok(passed())
}

async fn test_apply_patch_invocation() -> anyhow::Result<ScenarioOutcome> {
    separator("9. Apply-patch 调用");
    let model = scenario_model("OPENAI_APPLY_PATCH_MODEL", MODEL_NAME);

    let summary = match run_agent_turn(
        "openai-apply-patch",
        &model,
        "openai-apply-patch",
        "你可以使用 apply_patch 原生工具。在提出补丁后停止。",
        vec![Arc::new(OpenAIApplyPatchTool::new())],
        "使用 apply_patch 提议创建一个名为 OPENAI_TOOL_DEMO.md 的文件，内容为一行：原生工具演示。",
    )
    .await
    {
        Ok(summary) => summary,
        Err(error) => {
            if let Some(reason) = skip_known_openai_incompatibility(&error, "apply_patch", &model)
            {
                return skipped(reason);
            }
            return Err(error);
        }
    };

    assert!(saw_type(&summary, "apply_patch"), "期望出现 apply_patch 调用");
    Ok(passed())
}

async fn test_multi_turn_hosted_tool_then_function_tool() -> anyhow::Result<ScenarioOutcome> {
    separator("10. 多轮：先托管工具，再函数工具");

    #[derive(schemars::JsonSchema, serde::Serialize)]
    struct WeatherArgs {
        city: String,
    }

    async fn get_weather(
        _ctx: Arc<dyn ToolContext>,
        args: serde_json::Value,
    ) -> Result<serde_json::Value> {
        Ok(json!({
            "city": args["city"].as_str().unwrap_or("Unknown"),
            "temperature_c": 22,
            "condition": "Partly cloudy"
        }))
    }

    let model_name = scenario_model("OPENAI_MULTI_TURN_MODEL", MODEL_NAME);
    let model = Arc::new(OpenAIResponsesClient::new(OpenAIResponsesConfig::new(
        api_key(),
        model_name.clone(),
    ).with_base_url("http://127.0.0.1:8000/v1"))?);
    let weather_tool: Arc<dyn Tool> = Arc::new(
        FunctionTool::new("get_weather", "获取某个城市的当前天气。", get_weather)
            .with_parameters_schema::<WeatherArgs>(),
    );

    let agent = Arc::new(
        LlmAgentBuilder::new("openai-multi-turn")
            .instruction(
                "对于当前事件使用 OpenAI 网页搜索。对于天气问题使用 get_weather。",
            )
            .model(model)
            .tool(Arc::new(OpenAIWebSearchTool::new()))
            .tool(weather_tool)
            .build()?,
    );

    let runner = make_runner(agent, "openai-multi-turn").await?;
    let user_id = UserId::new("user")?;
    let session_id = SessionId::new("openai-multi-turn")?;

    let mut turn_one = match runner
        .run(
            user_id.clone(),
            session_id.clone(),
            Content::new("user")
                .with_text("使用网页搜索查找最新的 Rust 稳定版本。"),
        )
        .await
    {
        Ok(stream) => stream,
        Err(error) => {
            if let Some(reason) =
                skip_known_openai_incompatibility(&error, "multi_turn_web_search", &model_name)
            {
                return skipped(reason);
            }
            return Err(error.into());
        }
    };

    let mut saw_web_search = false;
    while let Some(event) = turn_one.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                match part {
                    Part::ServerToolCall { server_tool_call } => {
                        if server_item_type(server_tool_call).contains("web_search") {
                            saw_web_search = true;
                        }
                    }
                    Part::Text { text } if !text.trim().is_empty() => print!("{text}"),
                    _ => {}
                }
            }
        }
    }
    println!();

    let mut turn_two = match runner
        .run(
            user_id,
            session_id,
            Content::new("user")
                .with_text("东京现在的天气怎么样？使用 get_weather 工具。"),
        )
        .await
    {
        Ok(stream) => stream,
        Err(error) => {
            if let Some(reason) =
                skip_known_openai_incompatibility(&error, "multi_turn_get_weather", &model_name)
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
                    Part::FunctionCall { name, .. } => {
                        println!("  → FunctionCall：{name}");
                        saw_function_call = true;
                    }
                    Part::FunctionResponse { function_response, .. } => {
                        println!("  ← FunctionResponse：{}", function_response.response);
                        saw_function_response = true;
                    }
                    Part::Text { text } if !text.trim().is_empty() => print!("{text}"),
                    _ => {}
                }
            }
        }
    }
    println!();

    assert!(saw_web_search, "期望第一轮出现网页搜索");
    assert!(saw_function_call, "期望第二轮出现 get_weather 调用");
    assert!(saw_function_response, "期望第二轮出现 get_weather 响应");
    Ok(passed())
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    load_dotenv();

    println!("OpenAI 原生工具 — 实时 Agent 示例矩阵");
    println!("=================================================");
    println!("默认模型：{}\n", default_model_name());

    let scenarios: Vec<(&str, ScenarioFn)> = vec![
        ("网页搜索 + 函数工具", || Box::pin(test_web_search_plus_function_tool())),
        ("文件搜索 + 函数工具", || Box::pin(test_file_search_plus_function_tool())),
        ("代码解释器 + 函数工具", || {
            Box::pin(test_code_interpreter_plus_function_tool())
        }),
        ("图像生成调用", || Box::pin(test_image_generation_invocation())),
        ("计算机使用调用", || Box::pin(test_computer_use_invocation())),
        ("MCP 调用", || Box::pin(test_mcp_invocation())),
        ("本地 Shell 调用", || Box::pin(test_local_shell_invocation())),
        ("托管 Shell 调用", || Box::pin(test_managed_shell_invocation())),
        ("Apply-patch 调用", || Box::pin(test_apply_patch_invocation())),
        ("多轮：先托管工具，再函数工具", || {
            Box::pin(test_multi_turn_hosted_tool_then_function_tool())
        }),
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

    separator("摘要");
    println!("  通过：  {passed_count}");
    println!("  跳过：  {skipped_count}");
    println!("  失败：  {failed_count}");
    if failed_count > 0 {
        std::process::exit(1);
    }
    Ok(())
}
