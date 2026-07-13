use adk_rust::prelude::*;
use adk_rust::server::A2aServer;
use std::sync::Arc;

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    dotenvy::dotenv().ok();
    // tracing_subscriber::fmt()
    //     .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
    //     .init();

    let api_key = std::env::var("GOOGLE_API_KEY")
        .expect("GOOGLE_API_KEY 必须在 .env 或环境中设置");

    // 备选：let model = GeminiModel::new(api_key, "gemini-2.5-flash")?;
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent: Arc<dyn Agent> = Arc::new(
        LlmAgentBuilder::new("a2a-quickstart-agent")
            .description("一个基于 ADK-Rust 构建的、支持 A2A 协议的最小化 AI 助手")
            .instruction("你是一个通过 A2A 协议暴露的助手。清晰简洁地回答问题。")
            // .model(Arc::new(model))
            .model(model)
            .build()?,
    );

    let server = A2aServer::builder()
        .agent(agent)
        .bind_addr("0.0.0.0:8003")
        .build()?;

    println!("🚀 ADK-Rust A2A 代理运行于 http://localhost:8003");
    println!();
    println!("  端点：");
    println!("    GET  http://localhost:8003/.well-known/agent.json  — 代理卡片");
    println!("    POST http://localhost:8003/a2a                     — JSON-RPC (message/send)");
    println!();
    println!("  使用 curl 测试：");
    println!("    curl http://localhost:8003/.well-known/agent.json | jq .");
    println!();
    println!("    curl -X POST http://localhost:8003/a2a \\");
    println!("      -H 'Content-Type: application/json' \\");
    println!("      -d '{{\"jsonrpc\":\"2.0\",\"method\":\"message/send\",\"params\":{{\"message\":{{\"role\":\"user\",\"parts\":[{{\"kind\":\"text\",\"text\":\"你好，你能做什么？\"}}],\"messageId\":\"test-1\"}}}},\"id\":\"req-1\"}}'");

    server.serve().await?;
    Ok(())
}
