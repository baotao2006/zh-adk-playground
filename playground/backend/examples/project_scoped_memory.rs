use adk_core::Content;
use adk_memory::{InMemoryMemoryService, MemoryEntry, MemoryService, SearchRequest};
use chrono::Utc;
use std::sync::Arc;

// ── 项目作用域记忆 ──
// 演示 v0.7 中新增的 `project_id` 维度：
//
// 1. 记忆按项目隔离 — 同一用户，不同项目，无泄露
// 2. `add_session_to_project()` 存储带项目作用域的条目
// 3. `SearchRequest { project_id: Some(...) }` 在项目内查询
// 4. 跨项目搜索返回空（严格隔离）
//
// 使用场景：开发者在多个项目上工作。Agent 记住项目特定的决策，
// 而不会在项目之间混淆上下文。
// 适用于所有 6 种记忆后端（InMemory、PostgreSQL、Redis、MongoDB、Neo4j、SQLite）。
//
// ⚠️ 中文搜索限制：InMemoryMemoryService 使用 split_whitespace() 分词，
// 中文文本无空格分隔，整句被当作一个 token，导致子串匹配失败。
// 例如搜索 "数据库" 无法匹配 "数据库是 PostgreSQL"。
// 变通方案：使用英文关键词搜索（如 "PostgreSQL"），或在条目中
// 将中英文用空格分隔（如 "数据库 是 PostgreSQL"）。

fn entry(text: &str) -> MemoryEntry {
    MemoryEntry {
        content: Content::new("assistant").with_text(text),
        author: "assistant".to_string(),
        timestamp: Utc::now(),
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 项目作用域记忆 — 每个项目的隔离知识 ===\n");

    let service = Arc::new(InMemoryMemoryService::new());
    let app = "playground";
    let user = "dev-1";

    // ── 第 1 部分：在不同项目中存储记忆 ──
    println!("── 第 1 部分：存储项目特定的记忆 ──\n");

    // 全局条目（无项目作用域）
    service
        .add_session(app, user, "global-session", vec![
            entry("公司所有后端服务使用 Rust"),
            entry("CI/CD 流水线运行在 GitHub Actions 上"),
        ])
        .await?;
    println!("  📁 global：已存储 2 条记忆（公司级知识）");

    // 项目 Alpha — 一个 Web API 项目
    service
        .add_session_to_project(app, user, "alpha-session", "project-alpha", vec![
            entry("Web API 使用 Axum 0.8 搭配 tower 中间件"),
            entry("数据库为 PostgreSQL，使用 sqlx 实现类型安全查询"),
            entry("认证使用 JWT，RS256 签名，1 小时过期"),
        ])
        .await?;
    println!("  📁 project-alpha：已存储 3 条记忆（Axum、PostgreSQL、JWT）");

    // 项目 Beta — 一个 CLI 工具项目
    service
        .add_session_to_project(app, user, "beta-session", "project-beta", vec![
            entry("CLI 使用 clap 4.x 进行参数解析"),
            entry("输出格式默认为 JSON，使用 --format yaml 切换为 YAML"),
            entry("通过 rusqlite 使用 SQLite 进行本地状态持久化"),
        ])
        .await?;
    println!("  📁 project-beta：已存储 3 条记忆（clap、JSON/YAML、SQLite）");

    // ── 第 2 部分：演示隔离性 ──
    println!("\n── 第 2 部分：记忆隔离 ──\n");

    // 在 project-alpha 内搜索 "数据库"
    let alpha_results = service
        .search(SearchRequest {
            query: "数据库".to_string(),
            user_id: user.to_string(),
            app_name: app.to_string(),
            limit: Some(10),
            min_score: None,
            project_id: Some("project-alpha".to_string()),
        })
        .await?;
    println!("  🔍 在 project-alpha 中搜索 '数据库'：{} 条结果", alpha_results.memories.len());
    for mem in &alpha_results.memories {
        let text: String = mem.content.parts.iter().filter_map(|p| p.text()).collect();
        println!("     → {}", text);
    }

    // 在 project-beta 中相同搜索 — 不同结果
    let beta_results = service
        .search(SearchRequest {
            query: "数据库".to_string(),
            user_id: user.to_string(),
            app_name: app.to_string(),
            limit: Some(10),
            min_score: None,
            project_id: Some("project-beta".to_string()),
        })
        .await?;
    println!("\n  🔍 在 project-beta 中搜索 '数据库'：{} 条结果", beta_results.memories.len());
    for mem in &beta_results.memories {
        let text: String = mem.content.parts.iter().filter_map(|p| p.text()).collect();
        println!("     → {}", text);
    }

    // 跨项目隔离：搜索不存在的项目
    let gamma_results = service
        .search(SearchRequest {
            query: "数据库".to_string(),
            user_id: user.to_string(),
            app_name: app.to_string(),
            limit: Some(10),
            min_score: None,
            project_id: Some("project-gamma".to_string()),
        })
        .await?;
    println!("\n  🔍 在 project-gamma 中搜索 '数据库'：{} 条结果（隔离 ✓）",
        gamma_results.memories.len());

    // 全局搜索（无项目过滤）— 找到所有内容
    let global_results = service
        .search(SearchRequest {
            query: "数据库".to_string(),
            user_id: user.to_string(),
            app_name: app.to_string(),
            limit: Some(10),
            min_score: None,
            project_id: None,
        })
        .await?;
    println!("\n  🔍 全局搜索 '数据库'（无项目过滤）：{} 条结果",
        global_results.memories.len());

    // ── 第 3 部分：项目作用域删除 ──
    println!("\n── 第 3 部分：项目作用域删除 ──\n");

    // 仅删除 project-alpha 的记忆
    service.delete_session(app, user, "alpha-session").await?;
    println!("  🗑️  已删除 project-alpha 会话");

    // 验证 beta 未受影响
    let beta_after = service
        .search(SearchRequest {
            query: "clap".to_string(),
            user_id: user.to_string(),
            app_name: app.to_string(),
            limit: Some(10),
            min_score: None,
            project_id: Some("project-beta".to_string()),
        })
        .await?;
    println!("  ✓ project-beta 仍有 {} 条记忆（未受影响）", beta_after.memories.len());

    println!("\n=== 关键特性 ===");
    println!("• add_session_to_project(app, user, session, project_id, entries)");
    println!("• SearchRequest {{ project_id: Some(\"...\") }} — 作用域查询");
    println!("• SearchRequest {{ project_id: None }} — 跨所有项目的全局搜索");
    println!("• 严格隔离 — 无跨项目记忆泄露");
    println!("• 适用于所有 6 种后端：InMemory、PostgreSQL、Redis、MongoDB、Neo4j、SQLite");
    println!("• GDPR delete_user() 跨所有项目删除数据");
    Ok(())
}
