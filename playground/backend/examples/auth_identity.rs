use adk_core::{
    AdkIdentity, AppName, ExecutionIdentity, IdentityError, InvocationId, SessionId, UserId,
};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_session::{AppendEventRequest, Event, GetRequest, InMemorySessionService};
use std::collections::HashMap;
use std::sync::Arc;

// ── 类型化身份标识 — 防注入的多租户安全 ──
// ADK-Rust 在构造时验证所有身份标识值。
// 原始字符串永远无法到达会话层或 Agent 层。
//
// 安全保障：
//   - 空值被拒绝 → 不会意外匹配通配符
//   - 空字节被拒绝 → 防止 C 字符串截断攻击
//   - 长度限制为 512 字节 → 防止缓冲区溢出向量
//   - 多租户隔离 → 事件作用域限定于精确身份标识
//
// 此示例：
//   1. 演示注入攻击防御
//   2. 展示多租户会话隔离
//   3. 运行一个限定于已验证身份标识的 Agent

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 🔐 类型化身份标识 — 防注入的多租户安全 ===\n");

    // ── 1. 经过验证的标识符构造 ──
    println!("── 1. 经过验证的标识符构造 ──\n");

    let app = AppName::try_from("secure-app")?;
    let user = UserId::try_from("tenant:alice@example.com")?;
    let session = SessionId::try_from("session-abc-123")?;
    let invocation = InvocationId::generate();

    println!("  AppName:      {}", app.as_ref());
    println!("  UserId:       {}", user.as_ref());
    println!("  SessionId:    {}", session.as_ref());
    println!("  InvocationId: {invocation}");

    let identity = AdkIdentity::new(app.clone(), user.clone(), session.clone());
    println!("  AdkIdentity:  {identity}");

    let exec = ExecutionIdentity {
        adk: identity.clone(),
        invocation_id: invocation,
        branch: "main".to_string(),
        agent_name: "planner".to_string(),
    };
    println!(
        "  ExecutionIdentity: agent={}, branch={}",
        exec.agent_name, exec.branch
    );

    // Serde 往返序列化
    let json = serde_json::to_string(&identity)?;
    let deser: AdkIdentity = serde_json::from_str(&json)?;
    assert_eq!(identity, deser);
    println!("  ✓ Serde 往返序列化：透明的 JSON 序列化\n");

    // ── 2. 注入攻击防御 ──
    println!("── 2. 注入攻击防御 ──\n");

    let attacks: Vec<(&str, &str, std::result::Result<(), IdentityError>)> = vec![
        ("空字符串", "\"\"", AppName::try_from("").map(|_| ())),
        (
            "空字节",
            "\"bad\\0name\"",
            AppName::try_from("bad\0name").map(|_| ()),
        ),
        (
            "溢出（513 字节）",
            "\"x\" × 513",
            AppName::try_from("x".repeat(513).as_str()).map(|_| ()),
        ),
    ];

    for (name, input, result) in &attacks {
        match result {
            Ok(_) => println!("  ❌ {} ({}) — 意外被接受", name, input),
            Err(e) => println!("  ✓ {} 已被阻止: {}", name, e),
        }
    }
    assert!(AppName::try_from("a".repeat(512).as_str()).is_ok());
    println!("  ✓ 最大长度（512 字节）已被接受\n");

    // ── 3. 多租户会话隔离 ──
    println!("── 3. 多租户会话隔离 ──\n");

    let service = InMemorySessionService::new();
    let shared_sid = "shared-session-42";

    // 两个用户，同一个会话 ID
    service
        .create(CreateRequest {
            app_name: "secure-app".into(),
            user_id: "alice".into(),
            session_id: Some(shared_sid.into()),
            state: HashMap::new(),
        })
        .await?;
    service
        .create(CreateRequest {
            app_name: "secure-app".into(),
            user_id: "bob".into(),
            session_id: Some(shared_sid.into()),
            state: HashMap::new(),
        })
        .await?;

    // 仅通过类型化身份标识向 Alice 追加事件
    let alice_id = AdkIdentity::new(
        AppName::try_from("secure-app")?,
        UserId::try_from("alice")?,
        SessionId::try_from(shared_sid)?,
    );
    service
        .append_event_for_identity(AppendEventRequest {
            identity: alice_id,
            event: Event::new("inv-alice"),
        })
        .await?;

    let alice_events = service
        .get(GetRequest {
            app_name: "secure-app".into(),
            user_id: "alice".into(),
            session_id: shared_sid.into(),
            num_recent_events: None,
            after: None,
        })
        .await?
        .events()
        .len();

    let bob_events = service
        .get(GetRequest {
            app_name: "secure-app".into(),
            user_id: "bob".into(),
            session_id: shared_sid.into(),
            num_recent_events: None,
            after: None,
        })
        .await?
        .events()
        .len();

    println!("  两个用户共享同一个会话 ID '{shared_sid}':");
    println!("  Alice 的事件数: {alice_events} ← 收到了事件");
    println!("  Bob 的事件数:   {bob_events} ← 隔离，零交叉污染");
    assert_eq!(alice_events, 1);
    assert_eq!(bob_events, 0);
    println!("  ✓ 多租户隔离已确认\n");

    // ── 4. 限定于已验证身份标识的 Agent ──
    println!("── 4. 限定于已验证身份标识的 Agent ──\n");

    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("identity_agent")
            .instruction(
                "你是一个注重安全的助手。用户的身份标识已在边界处得到验证——\
                 原始字符串不会到达你这里。简要解释为什么类型化身份标识能够\
                 在多租户 AI 系统中防止注入攻击。",
            )
            .model(model)
            .build()?,
    );

    // 为 Runner 使用经过验证的身份标识类型
    let validated_user = UserId::try_from("alice")?;
    let validated_session = SessionId::try_from("identity-demo")?;

    let sessions: Arc<dyn SessionService> = Arc::new(InMemorySessionService::new());
    sessions
        .create(CreateRequest {
            app_name: "playground".into(),
            user_id: validated_user.as_ref().to_string(),
            session_id: Some(validated_session.as_ref().to_string()),
            state: HashMap::new(),
        })
        .await?;

    let runner = Runner::new(RunnerConfig {
        app_name: "playground".into(),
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

    let message = Content::new("user").with_text(
        "类型化身份标识（经过验证的 AppName、UserId、SessionId）如何\
         在多租户 AI Agent 系统中防止注入攻击？请简洁回答。",
    );
    let mut stream = runner
        .run(validated_user, validated_session, message)
        .await?;
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{text}");
                }
            }
        }
    }
    println!("\n");

    println!("=== 所有类型化身份标识安全检查通过！===");
    Ok(())
}
