use adk_rust::graph::{AgentNode, ExecutionConfig};
use adk_rust::graph::{NodeOutput, StateGraph, END, START};
use adk_rust::prelude::*;
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;

// ── Action + Agent：内容管道 ──
//
// 一个现实的内容创作管道，将动作节点与代理混合：
//   1. SET 动作 — 加载主题配置和约束条件
//   2. LLM 代理（研究员）— 研究主题
//   3. TRANSFORM 动作 — 将研究结果格式化为简报
//   4. LLM 代理（写手）— 根据简报撰写文章
//   5. TRANSFORM 动作 — 添加元数据（字数、阅读时间）
//   6. SWITCH — 基于质量路由（字数阈值）
//   7. LLM 代理（编辑）— 如果需要则润色，否则跳过直接发布
//
// 动作节点处理数据管道；代理处理创意工作。

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // 备选：let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    println!("=== Action + Agent：内容管道 ===");
    println!("    SET → 研究 → TRANSFORM → 撰写 → TRANSFORM → SWITCH → 编辑/发布\n");

    // 研究代理
    let researcher = Arc::new(
        LlmAgentBuilder::new("researcher")
            .model(model.clone())
            .instruction(
                "你是一名研究助手。针对给定主题，提供 3-4 个关键事实\
                 或谈话要点。要具体且基于事实。使用项目符号列表。",
            )
            .build()?,
    );

    // 写手代理
    let writer = Arc::new(
        LlmAgentBuilder::new("writer")
            .model(model.clone())
            .instruction(
                "你是一名博客写手。根据研究笔记撰写一篇简短的博客文章\
                 （4-6 句话）。要引人入胜且信息丰富。包含一个吸引人的开头。",
            )
            .build()?,
    );

    // 编辑代理
    let editor = Arc::new(
        LlmAgentBuilder::new("editor")
            .model(model)
            .instruction(
                "你是一名编辑。润色草稿：精简文笔、优化流畅度、\
                 添加一个有力的结尾句。保持原有长度。只返回改进后的版本。",
            )
            .build()?,
    );

    // 带映射器的代理节点
    let researcher_node = AgentNode::new(researcher)
        .with_input_mapper(|state| {
            let topic = state.get("topic").and_then(|v| v.as_str()).unwrap_or("technology");
            let audience = state.get("audience").and_then(|v| v.as_str()).unwrap_or("developers");
            Content::new("user").with_text(&format!(
                "为 {} 受众研究此主题：{}", audience, topic
            ))
        })
        .with_output_mapper(|events| {
            let mut updates = HashMap::new();
            let mut research = String::new();
            for event in events {
                if let Some(content) = event.content() {
                    for part in &content.parts {
                        if let Some(text) = part.text() { research.push_str(text); }
                    }
                }
            }
            println!("  🔍 研究：{} 个字符", research.len());
            updates.insert("research".to_string(), json!(research));
            updates
        });

    let writer_node = AgentNode::new(writer)
        .with_input_mapper(|state| {
            let brief = state.get("brief").and_then(|v| v.as_str()).unwrap_or("");
            Content::new("user").with_text(&format!("根据此简报撰写博客文章：\n{}", brief))
        })
        .with_output_mapper(|events| {
            let mut updates = HashMap::new();
            let mut draft = String::new();
            for event in events {
                if let Some(content) = event.content() {
                    for part in &content.parts {
                        if let Some(text) = part.text() { draft.push_str(text); }
                    }
                }
            }
            println!("  ✍️  草稿：{} 个字符", draft.len());
            updates.insert("draft".to_string(), json!(draft));
            updates
        });

    let editor_node = AgentNode::new(editor)
        .with_input_mapper(|state| {
            let draft = state.get("draft").and_then(|v| v.as_str()).unwrap_or("");
            Content::new("user").with_text(&format!("编辑并润色此草稿：\n{}", draft))
        })
        .with_output_mapper(|events| {
            let mut updates = HashMap::new();
            let mut final_text = String::new();
            for event in events {
                if let Some(content) = event.content() {
                    for part in &content.parts {
                        if let Some(text) = part.text() { final_text.push_str(text); }
                    }
                }
            }
            println!("  📝 已编辑：{} 个字符", final_text.len());
            updates.insert("final_article".to_string(), json!(final_text));
            updates
        });

    let graph = StateGraph::with_channels(&[
        "topic", "audience", "max_words",
        "research", "brief", "draft",
        "word_count", "reading_time", "needs_edit",
        "final_article",
    ])
    // 步骤 1: SET — 将配置加载到状态中
    .add_node_fn("load_config", |ctx| async move {
        let topic = ctx.get("topic").and_then(|v| v.as_str()).unwrap_or("Rust").to_string();
        let audience = ctx.get("audience").and_then(|v| v.as_str()).unwrap_or("developers").to_string();
        println!("  📦 SET：主题={}，受众={}", topic, audience);
        Ok(NodeOutput::new()
            .with_update("topic", json!(topic))
            .with_update("audience", json!(audience))
            .with_update("max_words", json!(200)))
    })
    // 步骤 2: LLM 研究主题
    .add_node(researcher_node)
    // 步骤 3: TRANSFORM — 将研究结果格式化为结构化简报
    .add_node_fn("format_brief", |ctx| async move {
        let topic = ctx.get("topic").and_then(|v| v.as_str()).unwrap_or("");
        let audience = ctx.get("audience").and_then(|v| v.as_str()).unwrap_or("");
        let research = ctx.get("research").and_then(|v| v.as_str()).unwrap_or("");
        let brief = format!(
            "主题：{}\n受众：{}\n语气：信息丰富、引人入胜\n\n关键要点：\n{}",
            topic, audience, research
        );
        println!("  🔄 TRANSFORM：研究结果 → 结构化简报");
        Ok(NodeOutput::new().with_update("brief", json!(brief)))
    })
    // 步骤 4: LLM 撰写文章
    .add_node(writer_node)
    // 步骤 5: TRANSFORM — 计算元数据
    .add_node_fn("add_metadata", |ctx| async move {
        let draft = ctx.get("draft").and_then(|v| v.as_str()).unwrap_or("");
        let word_count = draft.split_whitespace().count();
        let reading_time = (word_count as f64 / 200.0).ceil() as u64; // ~200 词/分钟
        let needs_edit = word_count < 50; // 太短 = 需要编辑
        println!("  🔄 TRANSFORM：{} 词，~{} 分钟阅读，needs_edit={}", word_count, reading_time, needs_edit);
        Ok(NodeOutput::new()
            .with_update("word_count", json!(word_count))
            .with_update("reading_time", json!(reading_time))
            .with_update("needs_edit", json!(needs_edit)))
    })
    // 步骤 6: SWITCH — 基于质量检查路由
    .add_node(editor_node)
    .add_node_fn("publish", |ctx| async move {
        let draft = ctx.get("draft").and_then(|v| v.as_str()).unwrap_or("");
        println!("  🚀 发布：文章已就绪（跳过编辑）");
        Ok(NodeOutput::new().with_update("final_article", json!(draft)))
    })
    // 连接边
    .add_edge(START, "load_config")
    .add_edge("load_config", "researcher")
    .add_edge("researcher", "format_brief")
    .add_edge("format_brief", "writer")
    .add_edge("writer", "add_metadata")
    // SWITCH：如果需要编辑 → editor，否则 → 直接发布
    .add_conditional_edges(
        "add_metadata",
        |state| {
            let needs_edit = state.get("needs_edit").and_then(|v| v.as_bool()).unwrap_or(true);
            if needs_edit { "editor".to_string() } else { "publish".to_string() }
        },
        [("editor", "editor"), ("publish", "publish")],
    )
    .add_edge("editor", END)
    .add_edge("publish", END)
    .compile()?;

    let mut input = HashMap::new();
    input.insert("topic".to_string(), json!("为什么 Rust 非常适合构建 AI 智能体"));
    input.insert("audience".to_string(), json!("software engineers"));

    let result = graph.invoke(input, ExecutionConfig::new("content-1")).await?;

    println!("\n=== 已发布的文章 ===");
    println!("字数：{} | 阅读时间：~{} 分钟",
        result.get("word_count").and_then(|v| v.as_u64()).unwrap_or(0),
        result.get("reading_time").and_then(|v| v.as_u64()).unwrap_or(0));
    println!("{}", result.get("final_article")
        .or(result.get("draft"))
        .and_then(|v| v.as_str())
        .unwrap_or("无文章"));

    println!("\n=== 管道完成 ===");
    println!("• SET 加载配置（确定性，免费）");
    println!("• TRANSFORM 在代理间格式化数据（确定性，免费）");
    println!("• SWITCH 基于质量阈值路由（确定性，免费）");
    println!("• 3 个 LLM 代理处理了研究、撰写和编辑");
    Ok(())
}
