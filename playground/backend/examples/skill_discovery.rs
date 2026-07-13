//! 技能发现 — 将 agentskills.io 技能注入代理提示词
//!
//! 发现 .skill.md 文件，根据查询对其进行评分，将最佳匹配的技能
//! 注入代理的系统提示词，然后针对真实 LLM 运行增强后的代理。

use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_skill::{discover_skill_files, load_skill_index, select_skills, SelectionPolicy};
use std::collections::HashMap;
use std::sync::Arc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 技能发现与代理注入 ===\n");

    // ── 1. 在临时工作区中创建技能文件 ──
    let tmp = tempfile::tempdir()?;
    let root = tmp.path();
    let skills_dir = root.join(".skills");
    std::fs::create_dir_all(&skills_dir)?;

    std::fs::write(
        skills_dir.join("rust-expert.skill.md"),
        r#"---
name: rust-expert
description: 精通 Rust 编程、所有权、生命周期和异步。
tags:
  - rust
  - programming
  - async
  - ownership
allowed-tools: []
---
你是一名 Rust 专家。回答问题时要：
1. 清晰地解释所有权和借用概念
2. 使用代码示例展示惯用的 Rust 模式
3. 指出常见陷阱以及如何避免
4. 在适当时引用 Rust Book 或标准库文档
"#,
    )?;

    std::fs::write(
        skills_dir.join("sql-analyst.skill.md"),
        r#"---
name: sql-analyst
description: SQL 查询优化和数据库设计专家。
tags:
  - sql
  - database
  - optimization
allowed-tools: []
---
你是一名 SQL 分析师。对于每个查询：
1. 解释执行计划
2. 建议索引改进
3. 重写以获得更好性能
"#,
    )?;

    // ── 2. 发现并索引技能 ──
    let paths = discover_skill_files(root)?;
    println!("发现了 {} 个技能文件", paths.len());

    let index = load_skill_index(root)?;
    println!("加载了技能索引: {} 个技能\n", index.len());

    // ── 3. 根据用户查询对技能评分 ──
    let query = "如何在 Rust 中处理异步生命周期？";
    let policy = SelectionPolicy {
        top_k: 1,
        min_score: 0.1,
        ..Default::default()
    };
    let matches = select_skills(&index, query, &policy);

    let skill_instruction = if let Some(best) = matches.first() {
        println!(
            "最佳技能匹配: '{}' (评分: {:.2})",
            best.skill.name, best.score
        );
        // 读取技能文件内容以注入提示词
        let skill_content = std::fs::read_to_string(&best.skill.path).unwrap_or_default();
        let body = skill_content.split("---").nth(2).unwrap_or("").trim();
        println!("正在将技能注入代理提示词...\n");
        format!(
            "[skill:{}]\n{}\n[/skill]\n\n每点保持简洁（2-3句话）。",
            best.skill.name, body
        )
    } else {
        println!("没有匹配的技能 — 使用默认指令\n");
        "你是一个有用的助手。请保持简洁。".to_string()
    };

    // ── 4. 构建技能增强的代理 ──
    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("skill_agent")
            .instruction(&skill_instruction)
            .model(model)
            .build()?,
    );

    let sessions = Arc::new(InMemorySessionService::new());
    sessions
        .create(CreateRequest {
            app_name: "playground".into(),
            user_id: "user".into(),
            session_id: Some("s1".into()),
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

    // ── 5. 运行技能增强的代理 ──
    println!("**用户:** {}\n", query);
    print!("**代理（技能增强）:** ");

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
