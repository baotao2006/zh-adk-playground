//! CLI 启动器 —— 将代理部署为 REPL 或 HTTP 服务器
//!
//! 使用真实的 LLM 代理、会话、工件和流式传输配置启动器，
//! 然后通过 Runner 运行代理来演示其正常工作（启动器内部使用 Runner）。

use adk_artifact::InMemoryArtifactService;
use adk_cli::Launcher;
use adk_core::StreamingMode;
use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use std::collections::HashMap;
use std::sync::Arc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== CLI 启动器 —— 代理部署 ===\n");

    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);


    // ── 1. 构建代理 ──
    let agent = Arc::new(
        LlmAgentBuilder::new("deploy-agent")
            .instruction(
                "你是一名 DevOps 助手，负责解答部署相关的问题。\n\
                 你了解 Docker、Kubernetes、CI/CD 以及云平台。\n\
                 请保持简洁实用。",
            )
            .model(model)
            .build()?,
    );

    // ── 2. 配置服务 ──
    let sessions: Arc<dyn SessionService> = Arc::new(InMemorySessionService::new());
    let artifacts = Arc::new(InMemoryArtifactService::new());

    // ── 3. 展示启动器配置 ──
    // 生产环境中，Launcher::run() 会根据 CLI 参数启动 REPL 或 HTTP 服务器。
    // 这里我们展示配置，然后直接运行代理来演示其正常工作。
    let _launcher = Launcher::new(agent.clone())
        .app_name("devops-assistant")
        .with_session_service(sessions.clone())
        .with_artifact_service(artifacts)
        .with_streaming_mode(StreamingMode::SSE);

    println!("✓ 启动器已配置：");
    println!("  app_name:  devops-assistant");
    println!("  sessions:  InMemorySessionService");
    println!("  artifacts: InMemoryArtifactService");
    println!("  streaming: SSE\n");

    println!("部署模式：");
    println!("  (无参数)          → 交互式 REPL");
    println!("  serve             → :3000 上的 HTTP 服务器");
    println!("  serve --port 8080 → 自定义端口\n");

    println!("服务端点：");
    println!("  POST /run        → JSON 请求/响应");
    println!("  POST /run/stream → SSE 流式传输");
    println!("  GET  /health     → 健康检查\n");

    // ── 4. 运行代理以验证其正常工作 ──
    println!("--- 演示：运行已配置的代理 ---\n");

    sessions
        .create(CreateRequest {
            app_name: "devops-assistant".into(),
            user_id: "user".into(),
            session_id: Some("s1".into()),
            state: HashMap::new(),
        })
        .await?;

    let runner = Runner::new(RunnerConfig {
        app_name: "devops-assistant".into(),
        agent,
        session_service: sessions,
        artifact_service: None,
        memory_service: None,
        plugin_manager: None,
        run_config: None,
        compaction_config: None,
        context_cache_config: None,
        cache_capable: None,
        request_context: None,
        cancellation_token: None,
        intra_compaction_config: None,
        intra_compaction_summarizer: None,
    })?;

    let query = "用 Docker 容器化 Rust Web 服务最简单的方式是什么？给我一个最小的 Dockerfile。";
    println!("**用户：** {}\n", query);
    print!("**代理：** ");

    let message = Content::new("user").with_text(query);
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, message)
        .await?;
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{}", text);
                }
            }
        }
    }
    println!();

    Ok(())
}
