//! # 代理注册表示例
//!
//! 演示 ADK-Rust v0.8.0 的代理注册表 REST API。
//!
//! ## 本示例展示的内容
//! - 启动进程中托管的 HTTP 服务器，提供代理注册表 REST API
//! - 通过 `POST /api/agents` 注册代理卡片
//! - 通过 `GET /api/agents` 列出所有代理
//! - 通过 `GET /api/agents/{name}` 按名称获取特定代理
//! - 通过查询参数按标签过滤代理
//! - 删除代理并通过 404 验证删除结果
//!
//! ## 前提条件
//! - 无需 LLM 提供者或 API 密钥——这是一个纯 HTTP API 演示
//!
//! ## 运行
//! ```bash
//! cargo run --manifest-path examples/agent_registry/Cargo.toml
//! ```

use std::sync::Arc;

use adk_server::registry::{AgentCard, InMemoryAgentRegistryStore, registry_router};
use tracing_subscriber::EnvFilter;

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
    println!("║  代理注册表 — ADK-Rust v0.8.0            ║");
    println!("╚══════════════════════════════════════════╝\n");

    // --- 步骤 1：创建内存注册表存储 ---
    // InMemoryAgentRegistryStore 使用 Arc<RwLock<HashMap>> 提供线程安全的并发访问。
    // 生产环境中应实现持久化后端。
    let store = Arc::new(InMemoryAgentRegistryStore::new());
    println!("📦 已创建内存代理注册表存储\n");

    // --- 步骤 2：使用注册表路由构建 Axum 路由器 ---
    // registry_router() 返回一个包含代理卡片 CRUD 端点的 Router。
    // 我们将其嵌套在 /api 下以得到 /api/agents 和 /api/agents/{name}。
    let app = axum::Router::new().nest("/api", registry_router(store));

    // --- 步骤 3：在随机端口上启动 HTTP 服务器 ---
    // 绑定到 127.0.0.1:0 让操作系统分配一个可用端口。
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    println!("🚀 代理注册表服务器正在监听 http://{addr}\n");

    // 在后台启动服务器，以便我们可以向其发起 HTTP 请求。
    let server_handle = tokio::spawn(async move {
        axum::serve(listener, app).await.ok();
    });

    // 构建用于调用注册表 API 的 reqwest 客户端。
    // 所有路由都需要 Authorization 标头（任意非空值）。
    let client = reqwest::Client::new();
    let base_url = format!("http://{addr}/api");
    let auth_header = "Bearer example-token";

    // --- 步骤 4：通过 POST /api/agents 注册两个代理卡片 ---
    println!("── 注册代理 ───────────────────────────────────");

    let search_agent = AgentCard {
        name: "search-agent".to_string(),
        version: "1.0.0".to_string(),
        description: Some("一个在网络上搜索信息的代理".to_string()),
        tags: vec!["search".to_string(), "web".to_string()],
        endpoint_url: Some("https://example.com/agents/search".to_string()),
        capabilities: vec!["text".to_string(), "tool-calling".to_string()],
        input_modes: vec!["text".to_string()],
        output_modes: vec!["text".to_string()],
        created_at: "2025-01-15T10:00:00Z".to_string(),
        updated_at: None,
    };

    let qa_agent = AgentCard {
        name: "qa-agent".to_string(),
        version: "2.0.0".to_string(),
        description: Some("一个用于技术支持的问答代理".to_string()),
        tags: vec!["qa".to_string(), "search".to_string(), "support".to_string()],
        endpoint_url: Some("https://example.com/agents/qa".to_string()),
        capabilities: vec!["text".to_string()],
        input_modes: vec!["text".to_string()],
        output_modes: vec!["text".to_string()],
        created_at: "2025-01-15T11:00:00Z".to_string(),
        updated_at: None,
    };

    // 注册搜索代理
    let resp = client
        .post(format!("{base_url}/agents"))
        .header("Authorization", auth_header)
        .json(&search_agent)
        .send()
        .await?;
    println!(
        "POST /api/agents（search-agent）→ {} {}",
        resp.status().as_u16(),
        resp.status().canonical_reason().unwrap_or("")
    );
    let body: serde_json::Value = resp.json().await?;
    println!("  响应：{}\n", serde_json::to_string_pretty(&body)?);

    // 注册问答代理
    let resp = client
        .post(format!("{base_url}/agents"))
        .header("Authorization", auth_header)
        .json(&qa_agent)
        .send()
        .await?;
    println!(
        "POST /api/agents（qa-agent）→ {} {}",
        resp.status().as_u16(),
        resp.status().canonical_reason().unwrap_or("")
    );
    let body: serde_json::Value = resp.json().await?;
    println!("  响应：{}\n", serde_json::to_string_pretty(&body)?);

    // --- 步骤 5：通过 GET /api/agents 列出所有代理 ---
    println!("── 列出所有代理 ────────────────────────────────");

    let resp = client
        .get(format!("{base_url}/agents"))
        .header("Authorization", auth_header)
        .send()
        .await?;
    println!(
        "GET /api/agents → {} {}",
        resp.status().as_u16(),
        resp.status().canonical_reason().unwrap_or("")
    );
    let agents: Vec<serde_json::Value> = resp.json().await?;
    println!("  找到 {} 个代理：", agents.len());
    for agent in &agents {
        println!(
            "    - {} v{}：{}",
            agent["name"].as_str().unwrap_or("?"),
            agent["version"].as_str().unwrap_or("?"),
            agent["description"].as_str().unwrap_or("（无描述）")
        );
    }
    println!();

    // --- 步骤 6：通过 GET /api/agents/{name} 按名称获取特定代理 ---
    println!("── 按名称获取代理 ───────────────────────────────");

    let resp = client
        .get(format!("{base_url}/agents/search-agent"))
        .header("Authorization", auth_header)
        .send()
        .await?;
    println!(
        "GET /api/agents/search-agent → {} {}",
        resp.status().as_u16(),
        resp.status().canonical_reason().unwrap_or("")
    );
    let card: serde_json::Value = resp.json().await?;
    println!("  代理卡片：\n{}\n", serde_json::to_string_pretty(&card)?);

    // --- 步骤 7：通过查询参数按标签过滤代理 ---
    // 注册表支持使用 `tag` 查询参数按标签过滤。
    // 仅返回标签列表包含指定值的代理。
    println!("── 按标签过滤代理 ───────────────────────────────");

    let resp = client
        .get(format!("{base_url}/agents?tag=search"))
        .header("Authorization", auth_header)
        .send()
        .await?;
    println!(
        "GET /api/agents?tag=search → {} {}",
        resp.status().as_u16(),
        resp.status().canonical_reason().unwrap_or("")
    );
    let filtered: Vec<serde_json::Value> = resp.json().await?;
    println!(
        "  找到 {} 个包含标签 'search' 的代理：",
        filtered.len()
    );
    for agent in &filtered {
        println!(
            "    - {}（标签：{:?}）",
            agent["name"].as_str().unwrap_or("?"),
            agent["tags"]
        );
    }
    println!();

    // 按仅一个代理拥有的标签过滤
    let resp = client
        .get(format!("{base_url}/agents?tag=support"))
        .header("Authorization", auth_header)
        .send()
        .await?;
    println!(
        "GET /api/agents?tag=support → {} {}",
        resp.status().as_u16(),
        resp.status().canonical_reason().unwrap_or("")
    );
    let filtered: Vec<serde_json::Value> = resp.json().await?;
    println!(
        "  找到 {} 个包含标签 'support' 的代理：",
        filtered.len()
    );
    for agent in &filtered {
        println!(
            "    - {}",
            agent["name"].as_str().unwrap_or("?")
        );
    }
    println!();

    // --- 步骤 8：删除代理并验证删除结果 ---
    // DELETE /api/agents/{name} 成功时返回 204 No Content。
    // 随后的 GET 应返回 404 Not Found。
    println!("── 删除代理并验证 ───────────────────────────────");

    let resp = client
        .delete(format!("{base_url}/agents/search-agent"))
        .header("Authorization", auth_header)
        .send()
        .await?;
    println!(
        "DELETE /api/agents/search-agent → {} {}",
        resp.status().as_u16(),
        resp.status().canonical_reason().unwrap_or("")
    );

    // 验证代理已删除——预期返回 404
    let resp = client
        .get(format!("{base_url}/agents/search-agent"))
        .header("Authorization", auth_header)
        .send()
        .await?;
    println!(
        "GET /api/agents/search-agent → {} {}（预期 404）",
        resp.status().as_u16(),
        resp.status().canonical_reason().unwrap_or("")
    );
    let error_body: serde_json::Value = resp.json().await?;
    println!("  错误：{}\n", error_body["error"].as_str().unwrap_or("?"));

    // 验证剩余的代理列表只有一个条目
    let resp = client
        .get(format!("{base_url}/agents"))
        .header("Authorization", auth_header)
        .send()
        .await?;
    let remaining: Vec<serde_json::Value> = resp.json().await?;
    println!(
        "  删除后剩余的代理数：{}（预期 1）",
        remaining.len()
    );
    for agent in &remaining {
        println!(
            "    - {} v{}",
            agent["name"].as_str().unwrap_or("?"),
            agent["version"].as_str().unwrap_or("?")
        );
    }
    println!();

    // --- 关闭 ---
    // 中止后台服务器任务以进行清理。
    server_handle.abort();

    println!("✅ 代理注册表示例执行成功完成。");
    Ok(())
}
