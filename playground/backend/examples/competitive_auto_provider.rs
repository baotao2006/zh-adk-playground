use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_session::{EncryptedSession, EncryptionKey};
use std::collections::HashMap;
use std::sync::Arc;

// ── 自动提供者检测 + 加密会话 ──
// 两个竞争性特性集成在一个智能体演示中：
//
// 1. `provider_from_env()` — 零配置模型选择。检测哪个 API 密钥
//    已设置（ANTHROPIC → OPENAI → GOOGLE）并返回对应的客户端。无需再
//    硬编码提供者构造器。
//
// 2. `EncryptedSession` — 包装任意 SessionService 的 AES-256-GCM 加密。
//    状态数据静态加密。对智能体透明 — 它正常读写，
//    而中间件负责加解密。

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 自动提供者 + 加密会话 ===\n");

    // ── 第1部分：从环境自动检测提供者 ──
    println!("── 第1部分：provider_from_env() ──\n");

    // let model = match adk_rust::provider_from_env() {
    //     Ok(m) => {
    //         println!("✅ 从环境自动检测到提供者");
    //         m
    //     }
    //     Err(e) => {
    //         println!("❌ {}", e);
    //         println!("\n请设置以下之一：ANTHROPIC_API_KEY、OPENAI_API_KEY 或 GOOGLE_API_KEY");
    //         return Ok(());
    //     }
    // };
    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    // ── 第2部分：加密会话存储 ──
    println!("\n── 第2部分：加密会话存储 ──\n");

    let key = EncryptionKey::generate();
    println!("🔐 已生成 AES-256-GCM 加密密钥（{} 字节）", key.as_bytes().len());

    let inner = InMemorySessionService::new();
    let sessions: Arc<dyn SessionService> = Arc::new(EncryptedSession::new(inner, key, vec![]));

    // 预填充会话的"敏感"状态
    let mut initial_state = HashMap::new();
    initial_state.insert("user_name".to_string(), serde_json::json!("Alice"));
    initial_state.insert("clearance".to_string(), serde_json::json!("top-secret"));
    initial_state.insert("preferences".to_string(), serde_json::json!({
        "language": "en",
        "timezone": "UTC-5"
    }));

    let uid = UserId::new("user")?;
    let sid = SessionId::new("encrypted-s1")?;

    sessions
        .create(CreateRequest {
            app_name: "playground".into(),
            user_id: uid.to_string(),
            session_id: Some(sid.to_string()),
            state: initial_state,
        })
        .await?;
    println!("📦 已创建带用户状态的加密会话");
    println!("   状态已使用 AES-256-GCM 静态加密 — 对智能体透明\n");

    // ── 第3部分：运行带自动检测提供者 + 加密会话的智能体 ──
    println!("── 第3部分：智能体 + 自动提供者 + 加密状态 ──\n");

    let agent = Arc::new(
        LlmAgentBuilder::new("secure_assistant")
            .instruction(
                "你是一个安全助手。用户的姓名和权限等级存储在加密会话中。\n\
                 用姓名问候用户并确认其权限等级。\n\
                 请简洁回答 — 最多 2-3 句话。",
            )
            .model(model)
            .build()?,
    );

    let runner = Runner::new(RunnerConfig {
        app_name: "playground".into(),
        agent,
        session_service: sessions.clone(),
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

    let message = Content::new("user").with_text("你好，我是谁？我的访问级别是什么？");
    let mut stream = runner.run(uid.clone(), sid.clone(), message).await?;

    print!("🤖 ");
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

    // 验证会话状态在加密往返后保持完整
    println!("\n\n── 验证 ──\n");
    let session = sessions
        .get(adk_rust::session::GetRequest {
            app_name: "playground".into(),
            user_id: uid.to_string(),
            session_id: sid.to_string(),
            num_recent_events: None,
            after: None,
        })
        .await?;

    let state = session.state().all();
    println!("🔓 已解密的会话状态：");
    println!("   user_name:  {}", state.get("user_name").unwrap_or(&serde_json::json!("?")));
    println!("   clearance:  {}", state.get("clearance").unwrap_or(&serde_json::json!("?")));
    println!("   preferences: {}", state.get("preferences").unwrap_or(&serde_json::json!("?")));

    println!("\n=== 关键特性 ===");
    println!("• provider_from_env() — 一个函数，任意提供者，零配置");
    println!("• EncryptedSession — AES-256-GCM，对智能体透明");
    println!("• EncryptionKey::generate() — 加密安全的随机 32 字节密钥");
    println!("• 支持通过 old_keys 回退列表进行密钥轮换");
    Ok(())
}
