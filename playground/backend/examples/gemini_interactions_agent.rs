//! Gemini 交互 API — 运行时 Agent 示例。
//!
//! 镜像 ADK-Python 的 `interactions_api` 示例，将交互 API（Beta）作为 Gemini 模型上的
//! **传输层开关** 来驱动。相同的 `LlmAgent`、`Runner`、工具循环和会话保持不变——
//! 唯一的区别是 `GeminiModel::use_interactions_api(true)`。
//!
//! 场景：
//!   1. 基础生成 —— 使用交互传输层的普通 `LlmAgent`，打印响应文本和服务端分配的 `interaction_id`。
//!   2. 通过 bypass 使用 Google 搜索 —— `GoogleSearchTool` 通过 `with_bypass_multi_tools_limit`
//!      转换为函数调用工具，从而可以与自定义函数工具混用（交互 API 原本禁止混用）。
//!   3. 多轮有状态对话 —— 同一会话中的两轮对话，演示服务端上下文保持和 `interaction_id` 链。
//!   4. 自定义函数工具与 bypass 后的搜索工具并存 —— 工具混用解决方案的实际演示。
//!
//! 所有场景都需要具有交互 API（Beta）访问权限的 Gemini API 密钥。
//! 当没有密钥时，示例会打印提示信息并干净退出。
//!
//! # 使用方式
//!
//! ```bash
//! export GOOGLE_API_KEY=your-key-here
//! cargo run --manifest-path examples/gemini_interactions_agent/Cargo.toml
//! # 或从工作区根目录：
//! cargo run -p gemini-interactions-agent
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use adk_agent::LlmAgentBuilder;
use adk_core::{Agent, Content, Part, Result, SessionId, Tool, ToolContext, UserId};
// use adk_model::GeminiModel;
use adk_runner::Runner;
use adk_session::{CreateRequest, InMemorySessionService, SessionService};
use adk_tool::{BypassMultiToolsLimit, FunctionTool, GoogleSearchTool};
use futures::StreamExt;
use serde_json::{Value, json};
use tracing_subscriber::EnvFilter;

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

const APP_NAME: &str = "gemini-interactions-agent";
const USER_ID: &str = "user";
/// 位于交互 API 允许列表中的模型（参见规范的目标表）。
const MODEL_NAME: &str = "deepseek-chat";

// ---------------------------------------------------------------------------
// 环境辅助函数
// ---------------------------------------------------------------------------

/// 从环境变量中读取 Gemini API 密钥，优先使用 `GOOGLE_API_KEY`，
/// 回退到 `GEMINI_API_KEY`。
fn api_key() -> Option<String> {
    std::env::var("GOOGLE_API_KEY")
        .ok()
        .or_else(|| std::env::var("GEMINI_API_KEY").ok())
        .filter(|key| !key.trim().is_empty())
}

fn separator(title: &str) {
    println!("\n{}", "=".repeat(64));
    println!("  {title}");
    println!("{}\n", "=".repeat(64));
}

// ---------------------------------------------------------------------------
// 自定义函数工具 —— 一个简单的确定性"单位转换器"。
// ---------------------------------------------------------------------------

#[derive(schemars::JsonSchema, serde::Serialize)]
struct ConvertArgs {
    /// 要转换为华氏度的摄氏温度值。
    celsius: f64,
}

/// 将摄氏温度转换为华氏度。演示普通函数调用工具与 bypass 后的内置工具并存。
async fn celsius_to_fahrenheit(_ctx: Arc<dyn ToolContext>, args: Value) -> Result<Value> {
    let celsius = args.get("celsius").and_then(Value::as_f64).unwrap_or(0.0);
    let fahrenheit = celsius * 9.0 / 5.0 + 32.0;
    Ok(json!({ "celsius": celsius, "fahrenheit": fahrenheit }))
}

fn temperature_tool() -> Arc<dyn Tool> {
    Arc::new(
        FunctionTool::new(
            "celsius_to_fahrenheit",
            "将摄氏温度转换为华氏度。",
            celsius_to_fahrenheit,
        )
        .with_parameters_schema::<ConvertArgs>(),
    )
}

// ---------------------------------------------------------------------------
// Runner / Agent 基础设施
// ---------------------------------------------------------------------------

/// 构建启用了交互传输层的 DeepSeek 客户端。
fn interactions_model(api_key: &str) -> anyhow::Result<Arc<adk_model::deepseek::DeepSeekClient>> {
    Ok(Arc::new(
        // GeminiModel::new(api_key, MODEL_NAME)?
        //     // 传输层开关 —— agent/runner/工具循环保持不变。
        //     .use_interactions_api(true)?,
        adk_model::deepseek::DeepSeekClient::new(
            adk_model::deepseek::DeepSeekConfig::chat(api_key)
                .with_base_url("http://127.0.0.1:8000/v1")
                .with_max_tokens(4096),
        )?
    ))
}

/// 为 `agent` 创建基于内存会话的 `Runner`，并预先创建指定名称的会话，
/// 以便多轮调用可以重用该会话。
async fn make_runner(agent: Arc<dyn Agent>, session_id: &str) -> anyhow::Result<Runner> {
    let sessions: Arc<dyn SessionService> = Arc::new(InMemorySessionService::new());
    sessions
        .create(CreateRequest {
            app_name: APP_NAME.into(),
            user_id: USER_ID.into(),
            session_id: Some(session_id.into()),
            state: HashMap::new(),
        })
        .await?;

    Ok(Runner::builder().app_name(APP_NAME).agent(agent).session_service(sessions).build()?)
}

/// 单次对话轮次的结果。
#[derive(Debug, Default)]
struct TurnOutcome {
    text: String,
    interaction_id: Option<String>,
    function_calls: Vec<String>,
    function_responses: Vec<String>,
}

/// 通过 runner 驱动一轮对话，打印流式输出的各个部分，并收集摘要
/// （文本、首个 `interaction_id` 以及任何工具往返信息）。
async fn run_turn(runner: &Runner, session_id: &str, prompt: &str) -> anyhow::Result<TurnOutcome> {
    println!("👤 {prompt}");

    let mut stream = runner
        .run(
            UserId::new(USER_ID)?,
            SessionId::new(session_id)?,
            Content::new("user").with_text(prompt),
        )
        .await?;

    let mut outcome = TurnOutcome::default();

    while let Some(event) = stream.next().await {
        let event = event?;

        // 在 Event 上暴露的一等公民 interaction_id（与 ADK-Python 的 `event.interaction_id` 对齐）。
        if outcome.interaction_id.is_none()
            && let Some(id) = event.interaction_id()
        {
            outcome.interaction_id = Some(id.to_string());
        }

        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                match part {
                    Part::Text { text } if !text.trim().is_empty() => {
                        print!("{text}");
                        outcome.text.push_str(text);
                    }
                    Part::FunctionCall { name, args, .. } => {
                        println!("  → function_call: {name}({args})");
                        outcome.function_calls.push(name.clone());
                    }
                    Part::FunctionResponse { function_response, .. } => {
                        println!("  ← function_response: {}", function_response.response);
                        outcome.function_responses.push(function_response.name.clone());
                    }
                    Part::Thinking { .. } => {
                        println!("  💭 (思考中)");
                    }
                    _ => {}
                }
            }
        }
    }

    if !outcome.text.trim().is_empty() {
        println!();
    }
    if let Some(id) = &outcome.interaction_id {
        println!("🆔 interaction_id: {id}");
    }

    Ok(outcome)
}

// ---------------------------------------------------------------------------
// 场景
// ---------------------------------------------------------------------------

/// 场景 1：通过交互传输层进行基础生成。
async fn scenario_basic_generation(api_key: &str) -> anyhow::Result<()> {
    separator("1. 基础生成（交互传输层）");

    let model = interactions_model(api_key)?;
    let agent = Arc::new(
        LlmAgentBuilder::new("interactions-basic")
            .model(model)
            .instruction("你是一个乐于助人的助手。简洁地回答。")
            .build()?,
    );

    let runner = make_runner(agent, "basic").await?;
    let outcome = run_turn(&runner, "basic", "用一句简短的话打个招呼。").await?;

    if outcome.text.trim().is_empty() {
        anyhow::bail!("期望交互传输层产生文本输出");
    }
    Ok(())
}

/// 场景 2：通过 `with_bypass_multi_tools_limit` 使用 Google 搜索。
///
/// 内置的 `GoogleSearchTool` 被转换为函数调用工具，通过委托给一个内部单轮
/// `LlmAgent` 来执行服务端的有根据搜索。这使得它可以与交互 API 下的自定义
/// 函数工具共存。
async fn scenario_google_search_bypass(api_key: &str) -> anyhow::Result<()> {
    separator("2. 通过 bypass_multi_tools_limit 使用 Google 搜索");

    // 内部有根据搜索 agent：一个普通的 LlmAgent，带有内置的 GoogleSearchTool。
    // let search_model = Arc::new(GeminiModel::new(api_key, MODEL_NAME)?);
    let search_model = Arc::new(adk_model::deepseek::DeepSeekClient::new(
        adk_model::deepseek::DeepSeekConfig::v4_flash(api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);
    let search_agent: Arc<dyn Agent> = Arc::new(
        LlmAgentBuilder::new("google_search_agent")
            .model(search_model)
            .instruction("你执行有根据的 Google 搜索并返回简洁的答案。")
            // .tool(Arc::new(GoogleSearchTool::new()))
            .tool(Arc::new(SerperSearch))
            .build()?,
    );

    // 将内置工具转换为统一的函数调用工具。
    let search_tool = GoogleSearchTool::new().with_bypass_multi_tools_limit(search_agent);
    println!("bypassed google_search.is_builtin() == {}", search_tool.is_builtin());

    let model = interactions_model(api_key)?;
    let agent = Arc::new(
        LlmAgentBuilder::new("interactions-search")
            .model(model)
            .instruction(
                "你是一个研究助手。使用 google_search 工具查找最新信息，然后简洁地回答。",
            )
            .tool(search_tool)
            .build()?,
    );

    let runner = make_runner(agent, "search").await?;
    run_turn(
        &runner,
        "search",
        "Rust 最新的稳定版本是什么？使用 google_search 查找。",
    )
    .await?;

    Ok(())
}

/// 场景 3：多轮有状态对话。
///
/// 在同一持久化会话中进行两轮对话。会话持久化第一轮的 `Event`（携带
/// `interaction_id`），因此 agent 在第二轮中填充 `previous_response_id`，
/// 传输层通过 `previous_interaction_id` 进行有状态链式传递。
async fn scenario_multi_turn_stateful(api_key: &str) -> anyhow::Result<()> {
    separator("3. 多轮有状态对话");

    let model = interactions_model(api_key)?;
    let agent = Arc::new(
        LlmAgentBuilder::new("interactions-stateful")
            .model(model)
            .instruction("你是一个乐于助人的助手。简洁地回答。")
            .build()?,
    );

    let runner = make_runner(agent, "stateful").await?;

    // 第一轮：建立事实。
    let turn1 = run_turn(&runner, "stateful", "我最喜欢的颜色是蓝色。请记住它。").await?;
    // 第二轮（同一会话）：回忆事实。
    let turn2 = run_turn(&runner, "stateful", "我最喜欢的颜色是什么？").await?;

    match (&turn1.interaction_id, &turn2.interaction_id) {
        (Some(id1), Some(id2)) if id1 != id2 => {
            println!("\n🔗 链式交互: {id1} → {id2}");
        }
        (Some(_), Some(_)) => {
            println!("\n⚠ 两轮共享了相同的 interaction_id（期望不同的 id）");
        }
        _ => {
            println!("\n⚠ 一轮或两轮未提供 interaction_id");
        }
    }

    if turn2.text.to_lowercase().contains("蓝色") {
        println!("✓ 上下文保持：第二轮回忆起了“蓝色”");
    } else {
        println!("⚠ 第二轮未明确回忆出喜欢的颜色");
    }

    Ok(())
}

/// 场景 4：自定义函数工具与 bypass 后的搜索工具并存。
///
/// 演示工具混用解决方案：一个经过 bypass 转换的内置工具（`google_search`）
/// 和一个普通函数工具（`celsius_to_fahrenheit`）在同一个 agent 中。
/// 两者都是统一的函数工具，满足交互 API 的不混用限制。
async fn scenario_mixed_tools(api_key: &str) -> anyhow::Result<()> {
    separator("4. 自定义函数工具 + bypass 后的 Google 搜索");

    // let search_model = Arc::new(GeminiModel::new(api_key, MODEL_NAME)?);
    let search_model = Arc::new(adk_model::deepseek::DeepSeekClient::new(
        adk_model::deepseek::DeepSeekConfig::v4_flash(api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);
    let search_agent: Arc<dyn Agent> = Arc::new(
        LlmAgentBuilder::new("google_search_agent")
            .model(search_model)
            .instruction("你执行有根据的 Google 搜索并返回简洁的答案。")
            // .tool(Arc::new(GoogleSearchTool::new()))
            .tool(Arc::new(SerperSearch))
            .build()?,
    );
    let search_tool = GoogleSearchTool::new().with_bypass_multi_tools_limit(search_agent);

    let model = interactions_model(api_key)?;
    let agent = Arc::new(
        LlmAgentBuilder::new("interactions-mixed-tools")
            .model(model)
            .instruction(
                "你是一个拥有两个工具的助手：google_search 用于网络查找，\
                 celsius_to_fahrenheit 用于温度转换。根据请求使用合适的工具。",
            )
            .tool(search_tool)
            .tool(temperature_tool())
            .build()?,
    );

    let runner = make_runner(agent, "mixed").await?;
    let outcome = run_turn(
        &runner,
        "mixed",
        "使用 celsius_to_fahrenheit 工具将 25 摄氏度转换为华氏度。",
    )
    .await?;

    if outcome.function_calls.is_empty() {
        println!("⚠ 未观察到函数调用——模型直接回答了");
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// 入口点
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    // tracing_subscriber::fmt()
    //     .with_env_filter(
    //         EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
    //     )
    //     .init();

    println!("Gemini 交互 API — 运行时 Agent 示例");
    println!("================================================");
    println!("模型: {MODEL_NAME}（交互传输层）\n");

    let Some(api_key) = api_key() else {
        println!(
            "未找到 API 密钥。请设置 GOOGLE_API_KEY（或 GEMINI_API_KEY）来运行此示例。\n\
             密钥必须具有目标模型的交互 API（Beta）访问权限。\n\
             参见 .env.example 了解预期的变量。"
        );
        return Ok(());
    };

    scenario_basic_generation(&api_key).await?;
    scenario_google_search_bypass(&api_key).await?;
    scenario_multi_turn_stateful(&api_key).await?;
    scenario_mixed_tools(&api_key).await?;

    separator("完成");
    println!("所有场景执行完毕。");
    Ok(())
}
