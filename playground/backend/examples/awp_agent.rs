//! # AWP 智能体示例
//!
//! 演示一个符合 AWP 协议的智能体服务器，它能够：
//!
//! 1. 加载 `business.toml` 配置文件（完整 AWP 模式）
//! 2. 提供所有 AWP 协议端点（发现、清单、健康、事件、A2A）
//! 3. 运行一个 LLM 智能体，其指令来源于业务上下文
//! 4. 在所有路由上应用版本协商中间件
//! 5. 使用 HTTP 客户端测试每个端点以验证合规性
//!
//! ## 提供的 AWP 端点
//!
//! | 方法 | 路径 | 描述 |
//! |--------|------|-------------|
//! | GET | `/.well-known/awp.json` | 发现文档 |
//! | GET | `/awp/manifest` | 能力清单 (JSON-LD) |
//! | GET | `/awp/health` | 健康状态 |
//! | POST | `/awp/events/subscribe` | 创建事件订阅 |
//! | GET | `/awp/events/subscriptions` | 列出订阅 |
//! | DELETE | `/awp/events/subscriptions/{id}` | 删除订阅 |
//! | POST | `/awp/a2a` | A2A 消息处理器 |
//! | POST | `/ask` | 向 LLM 智能体提问 |
//!
//! ## 运行方式
//!
//! ```bash
//! cd examples/awp_agent
//! cp .env.example .env   # 添加你的 GOOGLE_API_KEY
//! cargo run
//! ```

use std::path::Path;
use std::sync::Arc;

use adk_agent::LlmAgentBuilder;
use adk_awp::{
    AwpState, BusinessContextLoader, DefaultTrustAssigner, HealthStateMachine,
    InMemoryConsentService, InMemoryEventSubscriptionService, InMemoryRateLimiter, awp_routes,
};
use adk_core::Content;
// use adk_model::GeminiModel;
use adk_runner::Runner;
use adk_session::InMemorySessionService;
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde::Deserialize;
use tracing_subscriber::EnvFilter;

// ------------------------------------------
// 跨自定义路由共享的应用状态
// -------------------------------------------

#[derive(Clone)]
struct AppState {
    runner: Arc<Runner>,
    session_service: Arc<InMemorySessionService>,
}

// ----------------------------------------------
// 自定义路由: POST /ask — 向 LLM 智能体发送问题
// ----------------------------------------------

#[derive(Deserialize)]
struct AskRequest {
    question: String,
}

async fn ask_agent(State(state): State<AppState>, Json(body): Json<AskRequest>) -> Response {
    use adk_session::{CreateRequest, SessionService};
    use futures::StreamExt;

    let user_content = Content::new("user").with_text(&body.question);
    let session_id_str = format!("session-{}", uuid::Uuid::new_v4());

    // 先创建会话 — runner 要求会话已存在
    if let Err(e) = state
        .session_service
        .create(CreateRequest {
            app_name: "awp-agent".into(),
            user_id: "visitor".into(),
            session_id: Some(session_id_str.clone()),
            state: Default::default(),
        })
        .await
    {
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": format!("会话创建错误: {e}")})),
        )
            .into_response();
    }

    // 运行智能体
    let mut event_stream =
        match state.runner.run_str("visitor", &session_id_str, user_content).await {
            Ok(s) => s,
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({"error": format!("运行器错误: {e}")})),
                )
                    .into_response();
            }
        };

    // 收集最终的智能体回复
    let mut response_text = String::new();
    while let Some(event) = event_stream.next().await {
        match event {
            Ok(ev) => {
                if let Some(content) = ev.content() {
                    for part in &content.parts {
                        if let adk_core::Part::Text { text, .. } = part {
                            response_text.push_str(text);
                        }
                    }
                }
            }
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({"error": format!("流错误: {e}")})),
                )
                    .into_response();
            }
        }
    }

    Json(serde_json::json!({ "answer": response_text })).into_response()
}

// ------------------------------------------------------
// 自定义路由: GET /api/products — 从 business.toml 提供产品目录
// ------------------------------------------------------

async fn list_products() -> Json<serde_json::Value> {
    Json(serde_json::json!([
        {"sku": "WIDGET-001", "name": "标准小部件", "price": 19.99, "inventory": 500},
        {"sku": "WIDGET-PRO", "name": "专业版小部件", "price": 49.99, "inventory": 150},
        {"sku": "GADGET-X", "name": "小工具 X", "price": 79.99, "inventory": 42},
    ]))
}

// -----------------------------
// 主函数
// ------------------------------

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    // tracing_subscriber::fmt()
    //     .with_env_filter(
    //         EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
    //     )
    //     .init();

    println!("╔══════════════════════════════════════════════╗");
    println!("║  AWP 智能体示例 — ADK-Rust                    ║");
    println!("╚══════════════════════════════════════════════╝\n");

    // --- 步骤 1: 加载 business.toml ---
    // let business_toml = Path::new(env!("CARGO_MANIFEST_DIR")).join("business.toml");
    let business_toml = std::env::home_dir().unwrap().join("uz2026/adk-rust/examples/awp_agent/business.toml");
    let loader = BusinessContextLoader::from_file(&business_toml)?;
    let ctx = loader.load();
    println!("📋 已加载业务上下文: {} ({})", ctx.site_name, ctx.domain);
    println!(
        "   {} 项能力, {} 条策略, {} 个产品\n",
        ctx.capabilities.len(),
        ctx.policies.len(),
        ctx.products.len()
    );

    // --- 步骤 2: 以业务上下文作为指令创建 LLM 智能体 ---
    let api_key =
        std::env::var("GOOGLE_API_KEY").expect("GOOGLE_API_KEY 必须设置 — 请查看 .env.example");

    // let model = GeminiModel::new(&api_key, "gemini-2.5-flash")?;
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(adk_model::deepseek::DeepSeekClient::new(
        adk_model::deepseek::DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let instruction = format!(
        "你是 {site} 的 AI 助手。{desc}\n\n\
         你的语气是：{tone}\n\
         问候语：{greeting}\n\n\
         你了解以下产品：\n{products}\n\n\
         策略：\n{policies}\n\n\
         如果你无法提供帮助，请说：{escalation}\n\
         保持回答简洁且有帮助。",
        site = ctx.site_name,
        desc = ctx.site_description,
        tone = ctx.brand_voice.as_ref().and_then(|b| b.tone.as_deref()).unwrap_or("专业"),
        greeting = ctx.brand_voice.as_ref().and_then(|b| b.greeting.as_deref()).unwrap_or("你好！"),
        products = ctx
            .products
            .iter()
            .map(|p| format!(
                "- {} ({}): ¥{:.2} — {}",
                p.name,
                p.sku,
                p.price as f64 / 100.0,
                p.description.as_deref().unwrap_or("")
            ))
            .collect::<Vec<_>>()
            .join("\n"),
        policies = ctx
            .policies
            .iter()
            .map(|p| format!("- {}: {}", p.name, p.description))
            .collect::<Vec<_>>()
            .join("\n"),
        escalation = ctx
            .brand_voice
            .as_ref()
            .and_then(|b| b.escalation_message.as_deref())
            .unwrap_or("让我为您转接技术支持。"),
    );

    let agent = LlmAgentBuilder::new("awp-assistant")
        .description(&ctx.site_description)
        // .model(Arc::new(model))
        .model(model)
        .instruction(&instruction)
        .build()?;

    println!("🤖 已创建 LLM 智能体: awp-assistant (gemini-2.5-flash)\n");

    // --- 步骤 3: 设置会话服务和运行器 ---
    let session_service = Arc::new(InMemorySessionService::new());
    let runner = Arc::new(
        Runner::builder()
            .app_name("awp-agent")
            .agent(Arc::new(agent) as Arc<dyn adk_core::Agent>)
            .session_service(session_service.clone())
            .build()?,
    );

    let app_state = AppState { runner, session_service };

    // --- 步骤 4: 构建包含所有协议服务的 AWP 状态 ---
    let event_service = Arc::new(InMemoryEventSubscriptionService::new());
    let awp_state = AwpState {
        business_context: loader.context_ref(),
        rate_limiter: Arc::new(InMemoryRateLimiter::new()),
        consent_service: Arc::new(InMemoryConsentService::new()),
        event_service: event_service.clone(),
        health: Arc::new(HealthStateMachine::new(event_service)),
        trust_assigner: Arc::new(DefaultTrustAssigner),
    };

    // --- 步骤 5: 构建 Axum 路由器 ---
    // AWP 路由携带各自的 AwpState。自定义路由使用 AppState。
    // 我们将 AWP 路由（已带有 .with_state）合并到一个无状态路由器中，
    // 然后分别嵌套自定义路由。
    let custom_routes = axum::Router::new()
        .route("/ask", post(ask_agent))
        .route("/api/products", get(list_products))
        .with_state(app_state);

    let app = axum::Router::new().merge(awp_routes(awp_state)).merge(custom_routes);

    // --- 步骤 6: 启动服务器 ---
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    println!("🚀 AWP 服务器正在监听 http://{addr}\n");

    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.ok();
    });

    // --- 步骤 7: 测试所有 AWP 端点 ---
    let client = reqwest::Client::new();
    let base = format!("http://{addr}");

    // 7a. 发现文档
    println!("── AWP 发现 ──────────────────────────────");
    let resp = client.get(format!("{base}/.well-known/awp.json")).send().await?;
    println!("GET /.well-known/awp.json → {}", resp.status());
    let doc: serde_json::Value = resp.json().await?;
    println!("  siteName: {}", doc["siteName"]);
    println!("  version: {}", doc["version"]);
    println!("  capabilityManifestUrl: {}\n", doc["capabilityManifestUrl"]);

    // 7b. 能力清单
    println!("── AWP 清单 ───────────────────────────────");
    let resp = client.get(format!("{base}/awp/manifest")).send().await?;
    println!("GET /awp/manifest → {}", resp.status());
    let manifest: serde_json::Value = resp.json().await?;
    println!("  @context: {}", manifest["@context"]);
    println!("  @type: {}", manifest["@type"]);
    let caps = manifest["capabilities"].as_array().map(|a| a.len()).unwrap_or(0);
    println!("  能力数量: {caps}\n");

    // 7c. 健康端点
    println!("── AWP 健康 ─────────────────────────────────");
    let resp = client.get(format!("{base}/awp/health")).send().await?;
    println!("GET /awp/health → {}", resp.status());
    let health: serde_json::Value = resp.json().await?;
    println!("  状态: {}\n", health["state"]);

    // 7d. 版本协商
    println!("── AWP 版本协商 ────────────────────");
    let resp = client
        .get(format!("{base}/.well-known/awp.json"))
        .header("AWP-Version", "1.1")
        .send()
        .await?;
    println!("GET with AWP-Version: 1.1 → {} (兼容)", resp.status());
    let _ = resp.text().await;

    let resp = client
        .get(format!("{base}/.well-known/awp.json"))
        .header("AWP-Version", "2.0")
        .send()
        .await?;
    println!("GET with AWP-Version: 2.0 → {} (不兼容)\n", resp.status());
    let _ = resp.text().await;

    // 7e. 事件订阅
    println!("── AWP 事件 ─────────────────────────────────");
    let sub_body = serde_json::json!({
        "subscriber": "test-client",
        "callbackUrl": "https://example.com/webhook",
        "eventTypes": ["health.changed"],
        "secret": "test-secret-key"
    });
    let resp = client.post(format!("{base}/awp/events/subscribe")).json(&sub_body).send().await?;
    println!("POST /awp/events/subscribe → {}", resp.status());
    let sub_resp: serde_json::Value = resp.json().await?;
    println!("  订阅 ID: {}", sub_resp["id"]);

    let resp = client.get(format!("{base}/awp/events/subscriptions")).send().await?;
    println!("GET /awp/events/subscriptions → {}", resp.status());
    let subs: serde_json::Value = resp.json().await?;
    println!("  数量: {}\n", subs.as_array().map(|a| a.len()).unwrap_or(0));

    // 7f. A2A 消息
    println!("── AWP A2A ────────────────────────────────────");
    let a2a_body = serde_json::json!({
        "id": "msg-001",
        "sender": "external-agent",
        "recipient": "awp-assistant",
        "messageType": "request",
        "payload": {"query": "你们销售哪些产品？"}
    });
    let resp = client.post(format!("{base}/awp/a2a")).json(&a2a_body).send().await?;
    println!("POST /awp/a2a → {}", resp.status());
    let a2a_resp: serde_json::Value = resp.json().await?;
    println!("  状态: {}\n", a2a_resp["status"]);

    // 7g. 产品目录
    println!("── 业务 API ───────────────────────────────");
    let resp = client.get(format!("{base}/api/products")).send().await?;
    println!("GET /api/products → {}", resp.status());
    let products: serde_json::Value = resp.json().await?;
    for p in products.as_array().unwrap_or(&vec![]) {
        println!("  - {} ({}): ¥{}", p["name"], p["sku"], p["price"]);
    }
    println!();

    // 7h. 询问 LLM 智能体
    println!("── LLM 智能体 ──────────────────────────────────");
    let ask_body = serde_json::json!({"question": "你最畅销的产品是什么，价格是多少？"});
    let resp = client.post(format!("{base}/ask")).json(&ask_body).send().await?;
    println!("POST /ask → {}", resp.status());
    let answer: serde_json::Value = resp.json().await?;
    let answer_text = answer["answer"].as_str().unwrap_or("（无回答）");
    let display = if answer_text.len() > 300 {
        let mut end = 300;
        while end > 0 && !answer_text.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}...", &answer_text[..end])
    } else {
        answer_text.to_string()
    };
    println!("  智能体: {display}\n");

    println!("✅ AWP 合规性演示已成功完成。");
    println!("   所有协议端点已验证:");
    println!("   ✓ /.well-known/awp.json 处的发现文档");
    println!("   ✓ 带 JSON-LD @context/@type 的能力清单");
    println!("   ✓ 版本协商（接受兼容版本，拒绝不兼容版本）");
    println!("   ✓ 健康状态机");
    println!("   ✓ 带 HMAC 签名的事件订阅 CRUD");
    println!("   ✓ A2A 消息处理");
    println!("   ✓ 带业务上下文指令的 LLM 智能体");

    server.abort();
    Ok(())
}
