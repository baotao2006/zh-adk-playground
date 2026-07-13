//! 托管 Agent：自定义工具流程
//!
//! 展示如何定义自定义工具、处理 `AgentCustomToolUse` 事件、
//! 在本地执行工具以及将结果发送回 Agent。
//!
//! # 使用方式
//!
//! ```bash
//! export ANTHROPIC_API_KEY=sk-ant-...
//! cargo run -p managed-agents-custom-tools
//! ```

use adk_anthropic::managed_agents::{
    CreateAgentParams, CreateEnvironmentParams, CreateSessionParams, ManagedAgentsClient,
    SessionEvent, ToolConfig, UserEvent,
};
use futures::StreamExt;

/// 模拟天气查询。在生产环境中，这会调用真实的 API。
fn get_weather(input: &serde_json::Value) -> String {
    let city = input
        .get("city")
        .and_then(|v| v.as_str())
        .unwrap_or("Unknown");
    let unit = input
        .get("unit")
        .and_then(|v| v.as_str())
        .unwrap_or("celsius");

    let (temp, symbol) = match unit {
        "fahrenheit" => ("72°F", "🌤️"),
        _ => ("22°C", "🌤️"),
    };

    format!("{symbol} {city} 的天气：{temp}，局部多云，湿度 65%")
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    dotenvy::dotenv().ok();

    eprintln!("=== 托管 Agent：自定义工具流程 ===\n");

    let client = ManagedAgentsClient::from_env()?.with_base_url("http://127.0.0.1:8000");
    eprintln!("✓ 客户端已创建");

    // 使用 JSON schema 定义自定义工具
    let weather_tool = ToolConfig::custom(
        "get_weather",
        "获取某个城市的当前天气。返回温度、天气状况和湿度。",
        serde_json::json!({
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "城市名称（例如 'San Francisco'）"
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "温度单位"
                }
            },
            "required": ["city"]
        }),
    );

    // 创建包含标准工具集和自定义工具的 Agent
    let agent = client
        .create_agent(CreateAgentParams {
            name: "天气 Agent".to_string(),
            model: serde_json::json!("claude-sonnet-4-6"),
            system: Some(
                "你是一名乐于助人的天气助手。当被问及时，使用 get_weather 工具\
                 查找天气信息。".to_string(),
            ),
            description: Some("带有自定义天气工具的 Agent".to_string()),
            tools: vec![ToolConfig::agent_toolset(), weather_tool],
            mcp_servers: vec![],
            skills: vec![],
            multiagent: None,
            metadata: None,
        })
        .await?;
    eprintln!("✓ Agent 已创建: {}", agent.id);

    let env = client
        .create_environment(CreateEnvironmentParams::cloud("tools-env"))
        .await?;
    eprintln!("✓ 环境已创建: {}", env.id);

    let session = client
        .create_session(CreateSessionParams::new(&agent.id, &env.id))
        .await?;
    eprintln!("✓ 会话已创建: {}", session.id);

    // 发送事件前打开流
    let mut stream = client.stream_events(&session.id).await?;
    eprintln!("✓ 流已打开\n");

    // 发送一条应触发自定义工具的消息
    client
        .send_event(
            &session.id,
            UserEvent::message("旧金山和东京的天气怎么样？"),
        )
        .await?;
    eprintln!("→ 已发送: \"旧金山和东京的天气怎么样？\"\n");

    // 处理事件，处理自定义工具调用
    eprintln!("← 正在处理事件:");
    loop {
        let Some(event) = stream.next().await else {
            eprintln!("  流意外结束");
            break;
        };

        match event? {
            SessionEvent::AgentCustomToolUse { id, name, input } => {
                let tool_name = name.as_deref().unwrap_or("unknown");
                let tool_use_id = id.as_deref().unwrap_or("");
                let tool_input = input.as_ref().cloned().unwrap_or_default();

                eprintln!("  🔧 自定义工具调用: {tool_name}({tool_input})");

                // 在本地执行工具
                let result = match tool_name {
                    "get_weather" => get_weather(&tool_input),
                    other => format!("未知工具: {other}"),
                };

                eprintln!("  📤 发送结果: {result}");

                // 将结果发送回 Agent
                client
                    .send_event(
                        &session.id,
                        UserEvent::custom_tool_result(tool_use_id, &result),
                    )
                    .await?;
            }
            SessionEvent::AgentMessage { content, .. } => {
                if let Some(blocks) = content.as_array() {
                    for block in blocks {
                        if let Some(text) = block.get("text").and_then(|t| t.as_str()) {
                            println!("\n{text}");
                        }
                    }
                }
            }
            SessionEvent::StatusIdle { stop_reason } => {
                eprintln!("\n✓ 会话空闲（停止原因: {stop_reason:?}）");
                break;
            }
            SessionEvent::Error { error, message } => {
                eprintln!("\n✗ 错误: {error:?} {message:?}");
                break;
            }
            SessionEvent::AgentToolUse { name, .. } => {
                eprintln!("  ⚙️  内置工具: {name:?}");
            }
            _ => {}
        }
    }

    // 清理
    eprintln!("\n正在清理...");
    client.archive_session(&session.id).await?;
    client.archive_agent(&agent.id).await?;
    client.archive_environment(&env.id).await?;
    eprintln!("✓ 所有资源已清理");

    eprintln!("\n=== 完成 ===");
    Ok(())
}
