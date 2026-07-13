//! 托管代理：跨会话的持久记忆
//!
//! 演示创建记忆存储、向其填充初始记忆、运行一个会话写入记忆，
//! 然后再运行第二个会话从中读取记忆。
//!
//! # 使用方式
//!
//! ```bash
//! export ANTHROPIC_API_KEY=sk-ant-...
//! cargo run -p managed-agents-memory
//! ```

use adk_anthropic::managed_agents::{
    CreateAgentParams, CreateEnvironmentParams, CreateMemoryParams, CreateMemoryStoreParams,
    CreateSessionParams, ManagedAgentsClient, MemoryStoreResource, SessionEvent, ToolConfig,
    UserEvent,
};
use futures::StreamExt;

/// 运行一个会话，发送消息，并流式接收直到空闲。
/// 返回拼接后的代理文本输出。
async fn run_session_turn(
    client: &ManagedAgentsClient,
    session_id: &str,
    message: &str,
) -> Result<String, Box<dyn std::error::Error>> {
    let mut stream = client.stream_events(session_id).await?;
    client
        .send_event(session_id, UserEvent::message(message))
        .await?;

    let mut output = String::new();
    while let Some(event) = stream.next().await {
        match event? {
            SessionEvent::AgentMessage { content, .. } => {
                if let Some(blocks) = content.as_array() {
                    for block in blocks {
                        if let Some(text) = block.get("text").and_then(|t| t.as_str()) {
                            output.push_str(text);
                        }
                    }
                }
            }
            SessionEvent::AgentToolUse { name, .. } => {
                eprintln!("    ⚙️  工具：{name:?}");
            }
            SessionEvent::StatusIdle { .. } => break,
            SessionEvent::Error { error, message } => {
                return Err(format!("Session error: {error:?} {message:?}").into());
            }
            _ => {}
        }
    }
    Ok(output)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    dotenvy::dotenv().ok();

    eprintln!("=== 托管代理：持久记忆 ===\n");

    let client = ManagedAgentsClient::from_env()?.with_base_url("http://127.0.0.1:8000");
    eprintln!("✓ 客户端已创建");

    // 1. 创建记忆存储
    let store = client
        .create_memory_store(CreateMemoryStoreParams {
            name: "用户偏好".to_string(),
            description: Some(
                "跨会话存储用户偏好和学到的信息。\
                 在每个会话开始时读取它以个性化响应。\
                 当用户分享新偏好时写入。"
                    .to_string(),
            ),
        })
        .await?;
    eprintln!("✓ 记忆存储已创建：{}", store.id);

    // 2. 向存储中填充初始记忆
    let mem1 = client
        .create_memory(
            &store.id,
            CreateMemoryParams {
                path: "/preferences/language.md".to_string(),
                content: "# 语言偏好\n\n- 首选语言：中文\n- 语气：随和友好\n- 除非被问到，避免使用术语".to_string(),
            },
        )
        .await?;
    eprintln!("✓ 记忆已填充：{}（语言偏好）", mem1.id);

    let mem2 = client
        .create_memory(
            &store.id,
            CreateMemoryParams {
                path: "/preferences/topics.md".to_string(),
                content: "# 兴趣主题\n\n- Rust 编程\n- 系统设计\n- 咖啡冲泡方法".to_string(),
            },
        )
        .await?;
    eprintln!("✓ 记忆已填充：{}（兴趣主题）", mem2.id);

    // 3. 创建代理和环境
    let agent = client
        .create_agent(CreateAgentParams {
            name: "记忆代理".to_string(),
            model: serde_json::json!("claude-sonnet-4-6"),
            system: Some(
                "你是一个具有持久记忆的个性化助手。\
                 每次对话开始时，检查 /mnt/memory/ 中的用户偏好。\
                 当用户分享新偏好时，将其保存到记忆中。\
                 始终表明你记得关于用户的哪些信息。"
                    .to_string(),
            ),
            description: Some("跨会话具有持久记忆的代理".to_string()),
            tools: vec![ToolConfig::agent_toolset()],
            mcp_servers: vec![],
            skills: vec![],
            multiagent: None,
            metadata: None,
        })
        .await?;
    eprintln!("✓ 代理已创建：{}", agent.id);

    let env = client
        .create_environment(CreateEnvironmentParams::cloud("memory-env"))
        .await?;
    eprintln!("✓ 环境已创建：{}", env.id);

    // 4. 会话 1：告诉代理一些需要记住的新信息
    eprintln!("\n── 会话 1：教导代理 ──\n");

    // 通过原始 JSON 构建包含记忆存储资源的会话参数
    // （SessionResource 仅支持文件，因此我们构建完整的参数）
    let memory_resource = MemoryStoreResource::read_write(&store.id)
        .with_instructions("在每个会话开始时检查此存储以获取用户偏好。");

    let mut session1_params = CreateSessionParams::new(&agent.id, &env.id);
    // 将记忆存储作为原始 JSON 资源添加到 resources 数组中
    let memory_resource_json = serde_json::to_value(&memory_resource)?;
    // 我们需要序列化完整参数并将记忆存储资源注入其中
    let mut params_json = serde_json::to_value(&session1_params)?;
    params_json["resources"] = serde_json::json!([memory_resource_json]);
    // 反序列化回 CreateSessionParams
    session1_params = serde_json::from_value(params_json)?;

    let session1 = client.create_session(session1_params).await?;
    eprintln!("✓ 会话 1 已创建：{}", session1.id);

    let output1 = run_session_turn(
        &client,
        &session1.id,
        "嘿！我希望你记住我最喜欢的编程语言是 Rust，\
         并且我所有工具都偏好暗色模式。另外，我正在做一个名为 \
         'Starlight' 的项目，它是一个分布式数据库。",
    )
    .await?;

    eprintln!("← 代理（会话 1）：");
    println!("{output1}");

    client.archive_session(&session1.id).await?;
    eprintln!("\n✓ 会话 1 已归档");

    // 5. 会话 2：验证代理是否记得
    eprintln!("\n── 会话 2：测试回忆 ──\n");

    let mut session2_params = CreateSessionParams::new(&agent.id, &env.id);
    let mut params_json = serde_json::to_value(&session2_params)?;
    params_json["resources"] = serde_json::json!([memory_resource_json]);
    session2_params = serde_json::from_value(params_json)?;

    let session2 = client.create_session(session2_params).await?;
    eprintln!("✓ 会话 2 已创建：{}", session2.id);

    let output2 = run_session_turn(
        &client,
        &session2.id,
        "你记得关于我和我的偏好的哪些信息？",
    )
    .await?;

    eprintln!("← 代理（会话 2）：");
    println!("{output2}");

    client.archive_session(&session2.id).await?;
    eprintln!("\n✓ 会话 2 已归档");

    // 6. 列出记忆以验证持久性
    eprintln!("\n── 记忆存储内容 ──\n");
    let memories = client.list_memories(&store.id).await?;
    for mem in &memories {
        eprintln!(
            "  📝 {} — {} 字节",
            mem.path.as_deref().unwrap_or("（无路径）"),
            mem.content.as_deref().map(|c| c.len()).unwrap_or(0)
        );
    }

    // 7. 清理
    eprintln!("\n正在清理...");
    for mem in &memories {
        client.delete_memory(&store.id, &mem.id).await?;
    }
    eprintln!("  ✓ 记忆已删除");
    client.delete_memory_store(&store.id).await?;
    eprintln!("  ✓ 记忆存储已删除");
    client.archive_agent(&agent.id).await?;
    eprintln!("  ✓ 代理已归档");
    client.archive_environment(&env.id).await?;
    eprintln!("  ✓ 环境已归档");

    eprintln!("\n=== 完成 ===");
    Ok(())
}
