//! 托管代理：文件上传与处理
//!
//! 演示通过 Files API 上传文件、将其挂载到会话中，
//! 并让代理分析文件内容。
//!
//! # 使用方式
//!
//! ```bash
//! export ANTHROPIC_API_KEY=sk-ant-...
//! cargo run -p managed-agents-files
//! ```

use adk_anthropic::managed_agents::{
    CreateAgentParams, CreateEnvironmentParams, CreateSessionParams, ManagedAgentsClient,
    SessionEvent, SessionResource, ToolConfig, UserEvent,
};
use futures::StreamExt;

/// 生成演示用的示例 CSV 数据。
fn sample_csv() -> Vec<u8> {
    let csv = "\
month,product,units_sold,revenue,region
Jan,Widget A,150,4500.00,North
Jan,Widget B,89,2670.00,South
Feb,Widget A,175,5250.00,North
Feb,Widget B,102,3060.00,South
Mar,Widget A,200,6000.00,North
Mar,Widget B,95,2850.00,South
Mar,Widget C,50,2500.00,East
Apr,Widget A,180,5400.00,North
Apr,Widget B,110,3300.00,South
Apr,Widget C,75,3750.00,East
May,Widget A,220,6600.00,North
May,Widget B,130,3900.00,South
May,Widget C,90,4500.00,East
Jun,Widget A,195,5850.00,North
Jun,Widget B,115,3450.00,South
Jun,Widget C,110,5500.00,East
";
    csv.as_bytes().to_vec()
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    dotenvy::dotenv().ok();

    eprintln!("=== 托管代理：文件上传与处理 ===\n");

    // 创建客户端
    let client = ManagedAgentsClient::from_env()?.with_base_url("http://127.0.0.1:8000");
    eprintln!("✓ 客户端已创建");

    // 1. 上传 CSV 文件（使用 managed-agents beta 请求头）
    let csv_data = sample_csv();
    let file_resp: serde_json::Value = client
        .upload_file("sales_data.csv", csv_data)
        .await?;
    let file_id = file_resp["id"].as_str().unwrap().to_string();
    let file_size = file_resp["size_bytes"].as_u64().unwrap_or(0);
    eprintln!("✓ 文件已上传：{}（{} 字节）", file_id, file_size);

    // 2. 创建代理
    let agent = client
        .create_agent(CreateAgentParams {
                        name: "数据分析师".to_string(),
            model: serde_json::json!("claude-sonnet-4-6"),
            system: Some(
                "你是一名数据分析师。当收到文件时，请彻底分析它们，\
                 并从数据中提供带有具体数字的见解。"
                    .to_string(),
            ),
            description: Some("分析上传的数据文件".to_string()),
            tools: vec![ToolConfig::agent_toolset()],
            mcp_servers: vec![],
            skills: vec![],
            multiagent: None,
            metadata: None,
        })
        .await?;
    eprintln!("✓ 代理已创建：{}", agent.id);

    // 3. 创建环境
    let env = client
        .create_environment(CreateEnvironmentParams::cloud("files-env"))
        .await?;
    eprintln!("✓ 环境已创建：{}", env.id);

    // 4. 创建会话并挂载文件
    let mut session_params = CreateSessionParams::new(&agent.id, &env.id);
    session_params.resources = vec![
        SessionResource::file(&file_id),
    ];

    let session = client.create_session(session_params).await?;
    eprintln!("✓ 会话已创建（已挂载文件）：{}", session.id);

    // 5. 打开流并发送分析请求
    let mut stream = client.stream_events(&session.id).await?;
    eprintln!("✓ 流已打开\n");

    client
        .send_event(
            &session.id,
            UserEvent::message(
                "我已上传了一个名为 sales_data.csv 的文件。找到它并进行分析。\
                 请提供：1）各产品的总收入，2）月度环比增长趋势，\
                 3）哪个区域表现最佳。请给出具体数字。",
            ),
        )
        .await?;
    eprintln!("→ 已发送分析请求\n");

    // 6. 流式接收响应
    eprintln!("← 代理分析结果：");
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
            SessionEvent::AgentToolUse { name, .. } => {
                eprintln!("  ⚙️  工具：{name:?}");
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

    // 7. 清理
    eprintln!("\n正在清理...");
    client.archive_session(&session.id).await?;
    eprintln!("  ✓ 会话已归档");
    client.archive_agent(&agent.id).await?;
    eprintln!("  ✓ 代理已归档");
    client.archive_environment(&env.id).await?;
    eprintln!("  ✓ 环境已归档");

    eprintln!("\n=== 完成 ===");
    Ok(())
}
