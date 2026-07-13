//! OpenAI Responses API 示例 — 演示通过完整 ADK 栈使用 `OpenAIResponsesClient`：
//! Runner → LlmAgent → InMemorySessionService。
//!
//! 场景：
//! 1. 基础对话（gpt-4.1-nano，非流式）
//! 2. 基础对话（gpt-4.1-nano，流式）
//! 3. 推理模型（o4-mini，流式，附带推理摘要）
//! 4. 工具调用（gpt-4.1-nano，流式，函数工具）
//! 5. 多轮对话（gpt-4.1-nano，流式）
//! 6. 系统指令（gpt-4.1-nano，流式）
//! 7. Temperature / top_p 配置（gpt-4.1-nano，流式）
//!
//! # 运行
//!
//! ```bash
//! export OPENAI_API_KEY=sk-...
//! cargo run --manifest-path examples/openai_responses/Cargo.toml
//! ```

use adk_model::openai::{OpenAIResponsesClient, OpenAIResponsesConfig, ReasoningEffort, ReasoningSummary};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::FunctionTool;
use std::collections::HashMap;
use std::sync::Arc;

const APP: &str = "responses-example";

/// 辅助工具：使用给定的 agent 和会话服务构建 Runner。
fn make_runner(
    agent: Arc<dyn Agent>,
    sessions: Arc<dyn SessionService>,
) -> anyhow::Result<Runner> {
    Ok(Runner::builder()
        .app_name(APP)
        .agent(agent)
        .session_service(sessions)
        .build()?)
}

/// 辅助工具：创建会话并返回 (user_id, session_id)。
async fn create_session(
    sessions: &Arc<dyn SessionService>,
    session_id: &str,
) -> anyhow::Result<(adk_rust::UserId, adk_rust::SessionId)> {
    sessions
        .create(CreateRequest {
            app_name: APP.into(),
            user_id: "user".into(),
            session_id: Some(session_id.into()),
            state: HashMap::new(),
        })
        .await?;
    Ok((adk_rust::UserId::new("user")?, adk_rust::SessionId::new(session_id)?))
}

/// 辅助工具：通过 runner 运行单条消息并打印输出。
async fn run_and_print(
    runner: &Runner,
    user_id: &adk_rust::UserId,
    session_id: &adk_rust::SessionId,
    message: &str,
) -> anyhow::Result<()> {
    let content = Content::new("user").with_text(message);
    let mut stream = runner.run(user_id.clone(), session_id.clone(), content).await?;
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                match part {
                    Part::Text { text } => print!("{text}"),
                    Part::Thinking { thinking, .. } => print!("[思考：{thinking}]"),
                    Part::FunctionCall { name, args, .. } => {
                        print!("[工具调用：{name}({args})]")
                    }
                    Part::FunctionResponse { function_response, .. } => {
                        print!("[工具结果：{}]", function_response.response)
                    }
                    _ => {}
                }
            }
        }
    }
    println!();
    Ok(())
}

fn api_key() -> String {
    std::env::var("OPENAI_API_KEY").expect("OPENAI_API_KEY 必须设置")
}

/// 场景 1：基础非流式对话。
async fn scenario_1_basic_non_streaming() -> anyhow::Result<()> {
    println!("=== 场景 1：基础非流式对话（gpt-4.1-nano）===");
    let config = OpenAIResponsesConfig::new(api_key(), "gpt-4.1-nano")
        .with_base_url("http://127.0.0.1:8000/v1");
    let model = Arc::new(OpenAIResponsesClient::new(config)?);
    let agent = Arc::new(
        LlmAgentBuilder::new("basic")
            .instruction("用一句话简洁回答。")
            .model(model)
            .build()?,
    );
    let sessions: Arc<dyn SessionService> = Arc::new(InMemorySessionService::new());
    let (uid, sid) = create_session(&sessions, "s1").await?;
    let runner = make_runner(agent, sessions)?;
    run_and_print(&runner, &uid, &sid, "法国的首都是哪里？").await?;
    println!();
    Ok(())
}

/// 场景 2：基础流式对话。
async fn scenario_2_basic_streaming() -> anyhow::Result<()> {
    println!("=== 场景 2：基础流式对话（gpt-4.1-nano）===");
    let config = OpenAIResponsesConfig::new(api_key(), "gpt-4.1-nano")
        .with_base_url("http://127.0.0.1:8000/v1");
    let model = Arc::new(OpenAIResponsesClient::new(config)?);
    let agent = Arc::new(
        LlmAgentBuilder::new("streaming")
            .instruction("用一句话简洁回答。")
            .model(model)
            .build()?,
    );
    let sessions: Arc<dyn SessionService> = Arc::new(InMemorySessionService::new());
    let (uid, sid) = create_session(&sessions, "s2").await?;
    let runner = make_runner(agent, sessions)?;
    run_and_print(&runner, &uid, &sid, "光速是多少？").await?;
    println!();
    Ok(())
}

/// 场景 3：带摘要的推理模型。
async fn scenario_3_reasoning() -> anyhow::Result<()> {
    println!("=== 场景 3：推理模型（o4-mini，流式）===");
    let config = OpenAIResponsesConfig::new(api_key(), "o4-mini")
        .with_base_url("http://127.0.0.1:8000/v1")
        .with_reasoning_effort(ReasoningEffort::Low)
        .with_reasoning_summary(ReasoningSummary::Detailed);
    let model = Arc::new(OpenAIResponsesClient::new(config)?);
    let agent = Arc::new(
        LlmAgentBuilder::new("reasoner")
            .instruction("逐步解决该问题。")
            .model(model)
            .build()?,
    );
    let sessions: Arc<dyn SessionService> = Arc::new(InMemorySessionService::new());
    let (uid, sid) = create_session(&sessions, "s3").await?;
    let runner = make_runner(agent, sessions)?;
    run_and_print(&runner, &uid, &sid, "127 乘以 83 等于多少？").await?;
    println!();
    Ok(())
}

/// 场景 4：工具调用。
async fn scenario_4_tool_calling() -> anyhow::Result<()> {
    println!("=== 场景 4：工具调用（gpt-4.1-nano，流式）===");

    async fn get_weather(_ctx: Arc<dyn ToolContext>, args: serde_json::Value) -> Result<serde_json::Value> {
        let city = args["city"].as_str().unwrap_or("unknown");
        Ok(serde_json::json!({
            "city": city,
            "temperature_f": 72,
            "conditions": "Sunny"
        }))
    }

    let weather_tool = FunctionTool::new(
        "get_weather",
        "获取某个城市的当前天气。需要传入 'city' 字符串参数。",
        get_weather,
    );

    let config = OpenAIResponsesConfig::new(api_key(), "gpt-4.1-nano")
        .with_base_url("http://127.0.0.1:8000/v1");
    let model = Arc::new(OpenAIResponsesClient::new(config)?);
    let agent = Arc::new(
        LlmAgentBuilder::new("tool_user")
            .instruction("使用 get_weather 工具回答天气问题。报告结果。")
            .model(model)
            .tool(Arc::new(weather_tool))
            .build()?,
    );
    let sessions: Arc<dyn SessionService> = Arc::new(InMemorySessionService::new());
    let (uid, sid) = create_session(&sessions, "s4").await?;
    let runner = make_runner(agent, sessions)?;
    run_and_print(&runner, &uid, &sid, "东京的天气怎么样？").await?;
    println!();
    Ok(())
}

/// 场景 5：多轮对话。
async fn scenario_5_multi_turn() -> anyhow::Result<()> {
    println!("=== 场景 5：多轮对话（gpt-4.1-nano）===");
    let config = OpenAIResponsesConfig::new(api_key(), "gpt-4.1-nano")
        .with_base_url("http://127.0.0.1:8000/v1");
    let model = Arc::new(OpenAIResponsesClient::new(config)?);
    let agent = Arc::new(
        LlmAgentBuilder::new("conversational")
            .instruction("你是一名乐于助人的助手。请简洁回答。")
            .model(model)
            .build()?,
    );
    let sessions: Arc<dyn SessionService> = Arc::new(InMemorySessionService::new());
    let (uid, sid) = create_session(&sessions, "s5").await?;
    let runner = make_runner(agent, sessions)?;

    print!("  第 1 轮：");
    run_and_print(&runner, &uid, &sid, "我叫 Alice。").await?;
    print!("  第 2 轮：");
    run_and_print(&runner, &uid, &sid, "我的名字是什么？").await?;
    println!();
    Ok(())
}

/// 场景 6：系统指令。
async fn scenario_6_system_instruction() -> anyhow::Result<()> {
    println!("=== 场景 6：系统指令（gpt-4.1-nano）===");
    let config = OpenAIResponsesConfig::new(api_key(), "gpt-4.1-nano")
        .with_base_url("http://127.0.0.1:8000/v1");
    let model = Arc::new(OpenAIResponsesClient::new(config)?);
    let agent = Arc::new(
        LlmAgentBuilder::new("pirate")
            .instruction("你是一名海盗。用海盗用语回复。限制在一句话以内。")
            .model(model)
            .build()?,
    );
    let sessions: Arc<dyn SessionService> = Arc::new(InMemorySessionService::new());
    let (uid, sid) = create_session(&sessions, "s6").await?;
    let runner = make_runner(agent, sessions)?;
    run_and_print(&runner, &uid, &sid, "给我讲讲大海。").await?;
    println!();
    Ok(())
}

/// 场景 7：Temperature / 生成配置。
async fn scenario_7_generation_config() -> anyhow::Result<()> {
    println!("=== 场景 7：Temperature 配置（gpt-4.1-nano）===");
    let config = OpenAIResponsesConfig::new(api_key(), "gpt-4.1-nano")
        .with_base_url("http://127.0.0.1:8000/v1");
    let model = Arc::new(OpenAIResponsesClient::new(config)?);
    let agent = Arc::new(
        LlmAgentBuilder::new("creative")
            .instruction("发挥创造力和想象力。仅用一句话。")
            .model(model)
            .generate_content_config(
                adk_rust::GenerateContentConfig {
                    temperature: Some(1.5),
                    top_p: Some(0.95),
                    max_output_tokens: Some(100),
                    ..Default::default()
                }
            )
            .build()?,
    );
    let sessions: Arc<dyn SessionService> = Arc::new(InMemorySessionService::new());
    let (uid, sid) = create_session(&sessions, "s7").await?;
    let runner = make_runner(agent, sessions)?;
    run_and_print(&runner, &uid, &sid, "描述火星上的日落。").await?;
    println!();
    Ok(())
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    scenario_1_basic_non_streaming().await?;
    scenario_2_basic_streaming().await?;
    scenario_3_reasoning().await?;
    scenario_4_tool_calling().await?;
    scenario_5_multi_turn().await?;
    scenario_6_system_instruction().await?;
    scenario_7_generation_config().await?;

    println!("✅ 所有场景执行完成。");
    Ok(())
}
