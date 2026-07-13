//! # ServerBuilder 示例
//!
//! 演示 ADK-Rust 的 `ServerBuilder` API，用于在内置的 REST、A2A 和 UI
//! 路由旁注册自定义 Axum 控制器。
//!
//! ## 展示内容
//! - 使用最小代理和内存会话服务创建 `ServerConfig`
//! - 为特定领域的端点定义自定义控制器路由器
//! - 使用 `ServerBuilder::new(config).add_api_routes(...)` 组合它们
//! - 自定义路由位于 `/api` 下，与内置的健康检查、会话和运行时路由并存
//! - 验证自定义和内置端点能否协同工作
//!
//! ## 前置条件
//! - 不需要 LLM provider 或 API 密钥 — 这是一个纯 HTTP API 演示
//!
//! ## 运行
//! ```bash
//! cargo run --manifest-path examples/server_builder/Cargo.toml
//! ```

use std::sync::Arc;

use adk_core::{Agent, EventStream, InvocationContext, Result as AdkResult, SingleAgentLoader};
use adk_server::{ServerBuilder, ServerConfig};
use adk_session::InMemorySessionService;
use async_trait::async_trait;
use axum::routing::get;
use axum::{Json, Router};
use serde::Serialize;
use tracing_subscriber::EnvFilter;

// ---------------------------------------------------------------------------
// 最小化的无操作代理 — ServerBuilder 需要一个需要代理加载器的 ServerConfig。
// 我们在此演示中不调用代理；只测试自定义 HTTP 路由和内置的 /api/health 端点。
// ---------------------------------------------------------------------------

struct NoOpAgent;

#[async_trait]
impl Agent for NoOpAgent {
    fn name(&self) -> &str {
        "no-op"
    }

    fn description(&self) -> &str {
        "ServerBuilder 演示的占位代理"
    }

    fn sub_agents(&self) -> &[Arc<dyn Agent>] {
        &[]
    }

    async fn run(
        &self,
        _ctx: Arc<dyn InvocationContext>,
    ) -> AdkResult<EventStream> {
        Ok(Box::pin(futures::stream::empty()))
    }
}

// ---------------------------------------------------------------------------
// 自定义控制器的领域类型
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
struct Project {
    id: String,
    name: String,
    status: String,
}

#[derive(Debug, Clone, Serialize)]
struct Automation {
    id: String,
    name: String,
    trigger: String,
}

// ---------------------------------------------------------------------------
// 自定义控制器: /api/projects
//
// 通过 `add_api_routes()` 添加的路由嵌套在 `/api` 下，并接收与内置
// 会话和运行时路由相同的认证中间件。
// ---------------------------------------------------------------------------

fn project_routes() -> Router {
    Router::new()
        .route("/projects", get(list_projects).post(create_project))
}

async fn list_projects() -> Json<Vec<Project>> {
    Json(vec![
        Project {
            id: "proj-1".into(),
            name: "网站改版".into(),
            status: "活跃".into(),
        },
        Project {
            id: "proj-2".into(),
            name: "API 迁移".into(),
            status: "规划中".into(),
        },
    ])
}

async fn create_project() -> (axum::http::StatusCode, Json<Project>) {
    // 在实际应用中，您需要解析请求体。这里我们返回硬编码的项目
    // 以保持演示专注于 ServerBuilder 的装配。
    (
        axum::http::StatusCode::CREATED,
        Json(Project {
            id: "proj-3".into(),
            name: "新项目".into(),
            status: "已创建".into(),
        }),
    )
}

// ---------------------------------------------------------------------------
// 自定义控制器: /api/automations
//
// 第二组路由，演示 `add_api_routes()` 可以被多次调用 —
// 每次调用都将额外的路由合并到 API 路由器中。
// ---------------------------------------------------------------------------

fn automation_routes() -> Router {
    Router::new()
        .route("/automations", get(list_automations))
        .route("/automations/{id}", get(get_automation))
}

async fn list_automations() -> Json<Vec<Automation>> {
    Json(vec![
        Automation {
            id: "auto-1".into(),
            name: "每日构建".into(),
            trigger: "cron: 0 2 * * *".into(),
        },
        Automation {
            id: "auto-2".into(),
            name: "PR 审查机器人".into(),
            trigger: "webhook: pull_request.opened".into(),
        },
    ])
}

async fn get_automation(
    axum::extract::Path(id): axum::extract::Path<String>,
) -> Result<Json<Automation>, axum::http::StatusCode> {
    // 模拟查找 — 如果 ID 匹配则返回自动化，否则返回 404。
    match id.as_str() {
        "auto-1" => Ok(Json(Automation {
            id: "auto-1".into(),
            name: "每日构建".into(),
            trigger: "cron: 0 2 * * *".into(),
        })),
        "auto-2" => Ok(Json(Automation {
            id: "auto-2".into(),
            name: "PR 审查机器人".into(),
            trigger: "webhook: pull_request.opened".into(),
        })),
        _ => Err(axum::http::StatusCode::NOT_FOUND),
    }
}

// ---------------------------------------------------------------------------
// 主函数 — 使用 ServerBuilder 将所有组件连接起来
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // --- 环境设置 ---
    dotenvy::dotenv().ok();
    // tracing_subscriber::fmt()
    //     .with_env_filter(
    //         EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
    //     )
    //     .init();

    println!("╔══════════════════════════════════════════╗");
    println!("║  ServerBuilder — ADK-Rust v0.8.0         ║");
    println!("╚══════════════════════════════════════════╝\n");

    // --- 步骤 1: 创建一个最小的 ServerConfig ---
    // ServerConfig 需要一个代理加载器和一个会话服务。我们使用
    // 无操作代理和内存会话，因为此演示专注于自定义 HTTP 路由，
    // 而不是代理执行。
    let agent = Arc::new(NoOpAgent);
    let agent_loader = Arc::new(SingleAgentLoader::new(agent));
    let session_service = Arc::new(InMemorySessionService::new());
    let config = ServerConfig::new(agent_loader, session_service);

    println!("📦 已创建包含无操作代理和内存会话的 ServerConfig\n");

    // --- 步骤 2: 使用自定义路由构建服务器 ---
    //
    // ServerBuilder 组合最终的 Axum 路由器：
    //   - 内置路由: /api/health, /api/sessions, /api/run, /ui 等
    //   - 自定义 API 路由: 合并到 /api 下，使用相同的认证中间件
    //   - 自定义根路由: 合并到顶层（无认证中间件）
    //   - 可选的 A2A 协议: /.well-known/agent.json, /a2a, /a2a/stream
    //   - 可选的关闭端点: POST /api/shutdown 用于优雅关闭
    //
    // 所有路由共享中间件栈: CORS、tracing、超时、安全头
    // (X-Content-Type-Options, X-Frame-Options, X-XSS-Protection)。
    let (app, shutdown_handle) = ServerBuilder::new(config)
        .add_api_routes(project_routes())     // GET/POST /api/projects
        .add_api_routes(automation_routes())   // GET /api/automations, GET /api/automations/{id}
        .enable_shutdown_endpoint()           // POST /api/shutdown 用于优雅关闭
        .build_with_shutdown();

    println!("🔧 已构建包含自定义路由 + 关闭端点的服务器\n");

    // --- 步骤 3: 在随机端口上启动 HTTP 服务器 ---
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    println!("🚀 服务器正在监听 http://{addr}\n");

    // 在后台启动服务器，以便我们可以发送 HTTP 请求。
    // with_graceful_shutdown 将 ShutdownHandle 连接起来，使得 POST /api/shutdown
    // （或 Ctrl+C / SIGTERM）触发干净的关闭。
    let server_handle = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(shutdown_handle.signal())
            .await
            .ok();
    });

    let client = reqwest::Client::new();
    let base_url = format!("http://{addr}");

    // --- 步骤 4: 调用内置的 /api/health 端点 ---
    println!("── 内置: 健康检查 ───────────────────────────");
    let resp = client.get(format!("{base_url}/api/health")).send().await?;
    println!(
        "GET /api/health → {} {}",
        resp.status().as_u16(),
        resp.status().canonical_reason().unwrap_or("")
    );
    let body: serde_json::Value = resp.json().await?;
    println!("  响应: {}\n", serde_json::to_string_pretty(&body)?);

    // --- 步骤 5: 调用自定义的 /api/projects 端点 ---
    println!("── 自定义: 项目 ──────────────────────────────");

    let resp = client.get(format!("{base_url}/api/projects")).send().await?;
    println!(
        "GET /api/projects → {} {}",
        resp.status().as_u16(),
        resp.status().canonical_reason().unwrap_or("")
    );
    let projects: Vec<serde_json::Value> = resp.json().await?;
    println!("  找到 {} 个项目:", projects.len());
    for p in &projects {
        println!(
            "    - {} ({}): {}",
            p["name"].as_str().unwrap_or("?"),
            p["id"].as_str().unwrap_or("?"),
            p["status"].as_str().unwrap_or("?")
        );
    }
    println!();

    let resp = client.post(format!("{base_url}/api/projects")).send().await?;
    println!(
        "POST /api/projects → {} {}",
        resp.status().as_u16(),
        resp.status().canonical_reason().unwrap_or("")
    );
    let created: serde_json::Value = resp.json().await?;
    println!(
        "  已创建: {} ({})\n",
        created["name"].as_str().unwrap_or("?"),
        created["id"].as_str().unwrap_or("?")
    );

    // --- 步骤 6: 调用自定义的 /api/automations 端点 ---
    println!("── 自定义: 自动化 ────────────────────────────");

    let resp = client.get(format!("{base_url}/api/automations")).send().await?;
    println!(
        "GET /api/automations → {} {}",
        resp.status().as_u16(),
        resp.status().canonical_reason().unwrap_or("")
    );
    let automations: Vec<serde_json::Value> = resp.json().await?;
    println!("  找到 {} 个自动化:", automations.len());
    for a in &automations {
        println!(
            "    - {} ({}): {}",
            a["name"].as_str().unwrap_or("?"),
            a["id"].as_str().unwrap_or("?"),
            a["trigger"].as_str().unwrap_or("?")
        );
    }
    println!();

    let resp = client
        .get(format!("{base_url}/api/automations/auto-1"))
        .send()
        .await?;
    println!(
        "GET /api/automations/auto-1 → {} {}",
        resp.status().as_u16(),
        resp.status().canonical_reason().unwrap_or("")
    );
    let auto: serde_json::Value = resp.json().await?;
    println!("  自动化: {}\n", serde_json::to_string_pretty(&auto)?);

    // 尝试不存在的自动化 — 期望 404
    let resp = client
        .get(format!("{base_url}/api/automations/auto-999"))
        .send()
        .await?;
    println!(
        "GET /api/automations/auto-999 → {} {} (期望 404)\n",
        resp.status().as_u16(),
        resp.status().canonical_reason().unwrap_or("")
    );

    // --- 步骤 7: 通过 POST /api/shutdown 优雅关闭 ---
    //
    // 关闭端点触发优雅关闭：服务器停止接受新连接，
    // 完成正在处理的请求，然后退出。
    // Electron shell 通过这种方式干净地关闭 Rust sidecar。
    println!("── 优雅关闭 ──────────────────────────────────");

    let resp = client.post(format!("{base_url}/api/shutdown")).send().await?;
    println!(
        "POST /api/shutdown → {} {}",
        resp.status().as_u16(),
        resp.status().canonical_reason().unwrap_or("")
    );
    let body: serde_json::Value = resp.json().await?;
    println!("  响应: {}\n", serde_json::to_string_pretty(&body)?);

    // 等待服务器完成关闭
    let _ = tokio::time::timeout(std::time::Duration::from_secs(5), server_handle).await;

    println!("✅ ServerBuilder 示例成功完成。");
    Ok(())
}
