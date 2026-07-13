//! 托管代理：多代理协调器
//!
//! 演示创建多个专业化代理、配置协调器，
//! 并在多代理会话中观察线程活动。
//!
//! # 使用方式
//!
//! ```bash
//! export ANTHROPIC_API_KEY=sk-ant-...
//! cargo run -p managed-agents-multiagent
//! ```

use adk_anthropic::managed_agents::{
    CreateAgentParams, CreateEnvironmentParams, CreateSessionParams, ManagedAgentsClient,
    Multiagent, SessionEvent, ToolConfig, UserEvent,
};
use futures::StreamExt;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    dotenvy::dotenv().ok();

    eprintln!("=== 托管代理：多代理协调器 ===\n");

    let client = ManagedAgentsClient::from_env()?.with_base_url("http://127.0.0.1:8000");
    eprintln!("✓ 客户端已创建");

    // 1. 创建专业化工作代理
    let researcher = client
        .create_agent(CreateAgentParams {
            name: "研究员".to_string(),
            model: serde_json::json!("claude-sonnet-4-6"),
            system: Some(
                "你是一名研究专员。当给定一个主题时，提供\
                 结构清晰的事实信息，包含关键要点。\
                 注重准确性并引用具体细节。\
                 研究内容要简洁但全面。"
                    .to_string(),
            ),
            description: Some(
                "研究主题并提供结构化的事实信息".to_string(),
            ),
            tools: vec![ToolConfig::agent_toolset()],
            mcp_servers: vec![],
            skills: vec![],
            multiagent: None,
            metadata: None,
        })
        .await?;
    eprintln!("✓ 研究员代理已创建：{}", researcher.id);

    let writer = client
        .create_agent(CreateAgentParams {
            name: "撰稿人".to_string(),
            model: serde_json::json!("claude-sonnet-4-6"),
            system: Some(
                "你是一名创意撰稿人。获取研究材料并将其转化为\
                 引人入胜、文笔优美的散文。使用清晰的标题结构、\
                 流畅的过渡和富有吸引力的叙述语气。\
                 输出应精炼且可随时发布。"
                    .to_string(),
            ),
            description: Some(
                "将研究转化为精炼、吸引人的书面内容".to_string(),
            ),
            tools: vec![ToolConfig::agent_toolset()],
            mcp_servers: vec![],
            skills: vec![],
            multiagent: None,
            metadata: None,
        })
        .await?;
    eprintln!("✓ 撰稿人代理已创建：{}", writer.id);

    // 2. 创建引用工作代理的协调器
    let coordinator = client
        .create_agent(CreateAgentParams {
            name: "内容协调器".to_string(),
            model: serde_json::json!("claude-sonnet-4-6"),
            system: Some(
                "你是一个内容生产协调员。你管理一个专家团队：\n\
                 - 研究员：收集关于主题的事实信息\n\
                 - 撰稿人：将研究转化为精炼的内容\n\n\
                 对于内容请求，首先将研究任务委派给研究员，\
                 然后将研究成果传递给撰稿人以完成最终输出。\
                 最后提供协调工作的简要总结。"
                    .to_string(),
            ),
            description: Some("协调研究员和撰稿人代理".to_string()),
            tools: vec![ToolConfig::agent_toolset()],
            mcp_servers: vec![],
            skills: vec![],
            multiagent: Some(Multiagent::coordinator(vec![
                Multiagent::agent_ref(&researcher.id),
                Multiagent::agent_ref(&writer.id),
            ])),
            metadata: None,
        })
        .await?;
    eprintln!("✓ 协调器代理已创建：{}", coordinator.id);

    // 3. 创建环境和会话
    let env = client
        .create_environment(CreateEnvironmentParams::cloud("multiagent-env"))
        .await?;
    eprintln!("✓ 环境已创建：{}", env.id);

    let session = client
        .create_session(CreateSessionParams::new(&coordinator.id, &env.id))
        .await?;
    eprintln!("✓ 会话已创建：{}", session.id);

    // 4. 打开流并发送任务
    let mut stream = client.stream_events(&session.id).await?;
    eprintln!("✓ 流已打开\n");

    client
        .send_event(
            &session.id,
            UserEvent::message(
                "写一篇关于 Rust 编程语言历史与意义\
                 的简短文章（3-4 段）。让研究员先收集关键事实，\
                 然后让撰稿人撰写最终稿件。",
            ),
        )
        .await?;
    eprintln!("→ 已发送协调任务\n");

    // 5. 流式接收事件并观察协调过程
    eprintln!("← 处理事件：");
    while let Some(event) = stream.next().await {
        match event? {
            SessionEvent::AgentMessage { content, .. } => {
                if let Some(blocks) = content.as_array() {
                    for block in blocks {
                        if let Some(text) = block.get("text").and_then(|t| t.as_str()) {
                            println!("{text}");
                        }
                    }
                }
            }
            SessionEvent::AgentToolUse { name, input, .. } => {
                let tool_name = name.as_deref().unwrap_or("unknown");
                // 代理委派以工具使用的形式出现
                eprintln!("  ⚙️  工具：{tool_name}");
                if let Some(inp) = &input {
                    if let Some(agent_name) = inp.get("agent_name").and_then(|v| v.as_str()) {
                        eprintln!("    → 委派给：{agent_name}");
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
            SessionEvent::StatusRunning {} => {
                eprintln!("  ▶ 会话运行中...");
            }
            _ => {}
        }
    }

    // 6. 列出线程以观察多代理活动
    eprintln!("\n── 会话线程 ──\n");
    let threads = client.list_threads(&session.id).await?;
    for thread in &threads {
        let agent_info = thread
            .agent
            .as_ref()
            .and_then(|a| a.get("name"))
            .and_then(|n| n.as_str())
            .unwrap_or("unknown");
        let status = thread.status.as_deref().unwrap_or("unknown");
        let parent = thread
            .parent_thread_id
            .as_deref()
            .unwrap_or("（根线程）");
        eprintln!(
            "  🧵 {} — 代理：{}, 状态：{}, 父线程：{}",
            thread.id, agent_info, status, parent
        );
    }

    // 7. 清理
    eprintln!("\n正在清理...");
    client.archive_session(&session.id).await?;
    eprintln!("  ✓ 会话已归档");
    client.archive_agent(&coordinator.id).await?;
    eprintln!("  ✓ 协调器已删除");
    client.archive_agent(&researcher.id).await?;
    eprintln!("  ✓ 研究员已删除");
    client.archive_agent(&writer.id).await?;
    eprintln!("  ✓ 撰稿人已删除");
    client.archive_environment(&env.id).await?;
    eprintln!("  ✓ 环境已归档");

    eprintln!("\n=== 完成 ===");
    Ok(())
}
