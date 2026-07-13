//! 多语言技能匹配示例
//!
//! 演示跨中文、俄语和英语的 Unicode 感知技能选择。
//! 代理根据用户查询语言动态选择最相关的技能，
//! 并将技能的指令注入提示词上下文。
//!
//! # 运行
//!
//! ```bash
//! export GOOGLE_API_KEY=your-key
//! cargo run --manifest-path examples/skills_multilingual/Cargo.toml
//! ```

use adk_rust::prelude::*;
use adk_skill::{
    SelectionPolicy, SkillIndex, apply_skill_injection, load_skill_index, select_skills,
};
use std::sync::Arc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("═══════════════════════════════════════════════════════════════");
    println!("  多语言技能匹配 — Unicode 感知的代理选择");
    println!("═══════════════════════════════════════════════════════════════");
    println!();

    // 从此示例的相对路径 .skills/ 目录加载技能索引
    // let skills_root = std::env::current_dir()?.join("examples/skills_multilingual");
    let skills_root = std::env::home_dir().unwrap().join("uz2026/adk-rust/examples/skills_multilingual");
    let index = load_skill_index(&skills_root)?;

    println!("📚 从 {} 加载了 {} 个技能", index.len(), skills_root.display());
    println!();
    for skill in index.skills() {
        println!("   • {} — {}", skill.name, skill.description);
    }
    println!();

    let policy = SelectionPolicy { top_k: 3, min_score: 0.1, ..SelectionPolicy::default() };

    // ─── 场景 1：中文查询 → 数据库技能 ─────────────────────
    demonstrate_query(&index, &policy, "查询数据库中最近一周的订单性能", "中文数据库查询");

    // ─── 场景 2：中文查询 → 桌面控制技能 ──────────────
    demonstrate_query(&index, &policy, "截图看看屏幕上有什么应用在运行", "中文桌面查询");

    // ─── 场景 3：俄语查询 → 文档搜索技能 ──────────────
    demonstrate_query(
        &index,
        &policy,
        "найти документы о политике безопасности",
        "俄语文档搜索查询",
    );

    // ─── 场景 4：英语查询 → 代码审查技能 ──────────────────
    demonstrate_query(
        &index,
        &policy,
        "审查最新的拉取请求是否存在安全问题",
        "英语代码审查查询",
    );

    // ─── 场景 5：混合查询 → 最佳匹配胜出 ──────────────────────
    demonstrate_query(
        &index,
        &policy,
        "帮我 review 这个 SQL query 的性能",
        "中英混合查询",
    );

    // ─── 场景 6：日语查询 → 任务管理 ───────────────────
    demonstrate_query(
        &index,
        &policy,
        "タスクの優先度を変更して期限を明日に設定",
        "日语任务管理查询",
    );

    // ─── 场景 7：韩语查询 → 日历管理 ─────────────────
    demonstrate_query(
        &index,
        &policy,
        "내일 일정 확인하고 충돌 있는지 알려줘",
        "韩语日历查询",
    );

    // ─── 场景 8：带有注入技能上下文的代理 ──────────────────
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  场景 8：完整的技能注入代理");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!();

    let api_key = std::env::var("GOOGLE_API_KEY")
        .or_else(|_| std::env::var("OPENAI_API_KEY"))
        .unwrap_or_default();

    if api_key.is_empty() {
        println!("  ⚠️  未设置 API 密钥 — 跳过实时代理演示。");
        println!("     设置 GOOGLE_API_KEY 或 OPENAI_API_KEY 以运行此场景。");
    } else {
        run_agent_with_skill(&index, &api_key).await?;
    }

    println!();
    println!("✅ 示例成功完成。");
    Ok(())
}

fn demonstrate_query(index: &SkillIndex, policy: &SelectionPolicy, query: &str, label: &str) {
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  {label}");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!();
    println!("  查询: \"{query}\"");
    println!();

    let matches = select_skills(index, query, policy);

    if matches.is_empty() {
        println!("  ❌ 未找到匹配的技能。");
    } else {
        for (i, m) in matches.iter().enumerate() {
            println!(
                "  {}. {} (评分: {:.2}) — 工具: {:?}",
                i + 1,
                m.skill.name,
                m.score,
                m.skill.allowed_tools,
            );
        }
        println!();
        println!("  ✅ 已选择: {}", matches[0].skill.name);

        // 演示注入
        let mut content = Content::new("user").with_text(query);
        let injected = apply_skill_injection(&mut content, index, policy, 2000);
        if let Some(m) = injected {
            println!("  📝 已将技能 '{}' 注入提示词上下文", m.skill.name);
        }
    }
    println!();
}

async fn run_agent_with_skill(index: &SkillIndex, api_key: &str) -> anyhow::Result<()> {
    // let model = GeminiModel::new(api_key, "gemini-2.5-flash")?;
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    // 构建带有技能注入的代理
    let agent = LlmAgentBuilder::new("multilingual-assistant")
        .instruction(
            "你是一个多语言助手。根据用户的查询，你被赋予了一项专门技能。\
             请严格按照技能的指令执行。\
             用与用户查询相同的语言回复。",
        )
        // .model(Arc::new(model))
        .model(model)
        .build()?;

    // 模拟一个带有技能注入的中文数据库查询
    let query = "分析 orders 表最近7天的查询性能，找出慢查询";
    let policy = SelectionPolicy { top_k: 1, min_score: 0.1, ..SelectionPolicy::default() };

    let mut content = Content::new("user").with_text(query);
    let injected = apply_skill_injection(&mut content, index, &policy, 2000);

    if let Some(m) = &injected {
        println!("  📝 已选择技能: {} (评分: {:.2})", m.skill.name, m.score);
        println!("  🔧 可用工具: {:?}", m.skill.allowed_tools);
        println!();
    }

    println!("  💬 查询: \"{query}\"");
    println!();

    // 运行代理
    use adk_rust::session::{CreateRequest, SessionService};
    use futures::StreamExt;

    let sessions: Arc<dyn SessionService> = Arc::new(InMemorySessionService::new());
    let session = sessions
        .create(CreateRequest {
            app_name: "skills-demo".to_string(),
            user_id: "user-1".to_string(),
            session_id: None,
            state: Default::default(),
        })
        .await?;

    let runner = Runner::builder()
        .app_name("skills-demo")
        .agent(Arc::new(agent))
        .session_service(sessions)
        .build()?;

    let mut stream = runner.run_str("user-1", session.id(), content).await?;

    print!("  🤖 响应: ");
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Part::Text { text } = part {
                    print!("{text}");
                }
            }
        }
    }
    println!();

    Ok(())
}
