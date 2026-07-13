//! 托管代理：Hello World
//!
//! 最简单的 Anthropic 托管代理会话。
//! 创建代理、环境、会话，发送消息，流式接收响应，
//! 并清理所有资源。
//!
//! # 使用方式
//!
//! ```bash
//! export ANTHROPIC_API_KEY=sk-ant-...
//! cargo run -p managed-agents-hello
//! ```

use adk_anthropic::managed_agents::{
    CreateAgentParams, CreateEnvironmentParams, CreateSessionParams, ManagedAgentsClient,
    SessionEvent, ToolConfig, UserEvent,
};
use futures::StreamExt;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    dotenvy::dotenv().ok();

    eprintln!("=== 托管代理：Hello World ===\n");

    // 1. 从 ANTHROPIC_API_KEY 环境变量创建客户端
    let client = ManagedAgentsClient::from_env()?.with_base_url("http://127.0.0.1:8000");
    eprintln!("✓ 客户端已创建");

    // 2. 创建代理
    let agent = client
        .create_agent(CreateAgentParams {
            name: "你好代理".to_string(),
            model: serde_json::json!("claude-sonnet-4-6"),
            system: Some("你是一名友好的助手。请保持回答简洁。".to_string()),
            description: Some("一个极简的 hello-world 代理".to_string()),
            tools: vec![ToolConfig::agent_toolset()],
            mcp_servers: vec![],
            skills: vec![],
            multiagent: None,
            metadata: None,
        })
        .await?;
    eprintln!("✓ 代理已创建：{}", agent.id);

    // 3. 创建云环境
    let env = client
        .create_environment(CreateEnvironmentParams::cloud("hello-env"))
        .await?;
    eprintln!("✓ 环境已创建：{}", env.id);

    // 4. 创建会话
    let session = client
        .create_session(CreateSessionParams::new(&agent.id, &env.id))
        .await?;
    eprintln!("✓ 会话已创建：{}（状态：{:?}）", session.id, session.status);

    // 5. 在发送事件之前打开 SSE 流（API 要求如此）
    let mut stream = client.stream_events(&session.id).await?;
    eprintln!("✓ 流已打开\n");

    // 6. 发送消息
    client
        .send_event(&session.id, UserEvent::message("你好！2 + 2 等于多少？"))
        .await?;
    eprintln!("→ 已发送：\"你好！2 + 2 等于多少？\"\n");

    // 7. 流式接收并打印代理响应
    eprintln!("← 代理响应：");
    while let Some(event) = stream.next().await {
        match event? {
            SessionEvent::AgentMessage { content, .. } => {
                // content 是内容块的 JSON 数组
                if let Some(blocks) = content.as_array() {
                    for block in blocks {
                        if let Some(text) = block.get("text").and_then(|t| t.as_str()) {
                            println!("{text}");
                        }
                    }
                }
            }
            SessionEvent::StatusIdle { stop_reason } => {
                eprintln!("\n✓ 会话空闲（停止原因：{stop_reason:?}）");
                break;
            }
            SessionEvent::Error { error, message } => {
                eprintln!("\n✗ 错误：{error:?} {message:?}");
                break;
            }
            _ => {}
        }
    }

    // 8. 清理
    eprintln!("\n正在清理...");
    client.archive_session(&session.id).await?;
    eprintln!("  ✓ 会话已归档");
    let _ = client.archive_agent(&agent.id).await;
    eprintln!("  ✓ 代理已归档");
    let _ = client.archive_environment(&env.id).await;
    eprintln!("  ✓ 环境已归档");

    eprintln!("\n=== 完成 ===");
    Ok(())
}
