use adk_rust::graph::{AgentNode, ExecutionConfig};
use adk_rust::graph::{NodeOutput, StateGraph, END, START};
use adk_rust::prelude::*;
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;

// ── 图流水线：顺序图中的 LLM Agent ──
// 三个 LLM Agent 在图中串联：分析师 → 写手 → 编辑。
// 确定性节点负责 Agent 之间的数据预处理。
// 展示 StateGraph 如何编排多 Agent 流水线，
// 通过类型化状态通道在节点之间传递数据。

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);


    println!("=== 图流水线：多 Agent 数据流 ===\n");

    // ── LLM Agent ──
    let analyst = Arc::new(
        LlmAgentBuilder::new("analyst")
            .model(model.clone())
            .instruction(
                "你是一名数据分析师。给定原始文本，识别关键主题、\
                 情绪倾向以及 2-3 个要点。保持简洁——要点列表形式，80 字以内。",
            )
            .build()?,
    );

    let writer = Arc::new(
        LlmAgentBuilder::new("writer")
            .model(model.clone())
            .instruction(
                "你是一名文案撰写人。根据分析简报，撰写一段简短吸引人的\
                 摘要段落（40-60 字），适合用于通讯稿。\
                 语言要干脆利落且专业。",
            )
            .build()?,
    );

    let editor = Arc::new(
        LlmAgentBuilder::new("editor")
            .model(model)
            .instruction(
                "你是一名编辑。给定草稿，改进清晰度并添加一行标题。\
                 输出格式：\n标题：...\n正文：...\n总计 80 字以内。",
            )
            .build()?,
    );

    // ── 图：prep → analyst → format → writer → editor → END ──
    let analyst_node = AgentNode::new(analyst)
        .with_input_mapper(|state| {
            let text = state.get("raw_text").and_then(|v| v.as_str()).unwrap_or("");
            Content::new("user").with_text(format!("分析这段文本：\n\n{}", text))
        })
        .with_output_mapper(|events| {
            let mut updates = HashMap::new();
            let mut analysis = String::new();
            for event in events {
                if let Some(c) = event.content() {
                    for p in &c.parts { if let Some(t) = p.text() { analysis.push_str(t); } }
                }
            }
            println!("🔍 分析师: {} 个字符", analysis.len());
            updates.insert("analysis".to_string(), json!(analysis));
            updates
        });

    let writer_node = AgentNode::new(writer)
        .with_input_mapper(|state| {
            let analysis = state.get("analysis").and_then(|v| v.as_str()).unwrap_or("");
            Content::new("user").with_text(format!(
                "根据以下分析撰写一份通讯稿摘要：\n\n{}", analysis
            ))
        })
        .with_output_mapper(|events| {
            let mut updates = HashMap::new();
            let mut draft = String::new();
            for event in events {
                if let Some(c) = event.content() {
                    for p in &c.parts { if let Some(t) = p.text() { draft.push_str(t); } }
                }
            }
            println!("✍️  写手: {} 个字符", draft.len());
            updates.insert("draft".to_string(), json!(draft));
            updates
        });

    let editor_node = AgentNode::new(editor)
        .with_input_mapper(|state| {
            let draft = state.get("draft").and_then(|v| v.as_str()).unwrap_or("");
            Content::new("user").with_text(format!("编辑并添加标题：\n\n{}", draft))
        })
        .with_output_mapper(|events| {
            let mut updates = HashMap::new();
            let mut final_text = String::new();
            for event in events {
                if let Some(c) = event.content() {
                    for p in &c.parts { if let Some(t) = p.text() { final_text.push_str(t); } }
                }
            }
            updates.insert("final_output".to_string(), json!(final_text));
            updates
        });

    let graph = StateGraph::with_channels(&[
        "raw_text", "word_count", "analysis", "draft", "final_output",
    ])
    // 确定性预处理：统计单词数
    .add_node_fn("prep", |ctx| async move {
        let text = ctx.get("raw_text").and_then(|v| v.as_str()).unwrap_or("");
        let count = text.split_whitespace().count();
        println!("📦 Prep: 已摄入 {} 个单词", count);
        Ok(NodeOutput::new().with_update("word_count", json!(count)))
    })
    // LLM Agent
    .add_node(analyst_node)
    .add_node(writer_node)
    .add_node(editor_node)
    // 流程：START → prep → analyst → writer → editor → END
    .add_edge(START, "prep")
    .add_edge("prep", "analyst")
    .add_edge("analyst", "writer")
    .add_edge("writer", "editor")
    .add_edge("editor", END)
    .compile()?;

    let mut input = HashMap::new();
    input.insert("raw_text".to_string(), json!(
        "Rust 1.80 引入了惰性类型别名，稳定了关联类型中的 `impl Trait`，\
         并将模式类型带到了 nightly。社区对编译器性能改进感到兴奋，\
         构建时间平均缩短 15%。异步生态系统随着 Tokio 2.0 的到来继续成熟。"
    ));

    let result = graph.invoke(input, ExecutionConfig::new("pipeline-1")).await?;

    println!("\n=== 最终输出 ===\n");
    println!("{}", result.get("final_output").and_then(|v| v.as_str()).unwrap_or(""));
    println!("\n📊 流水线: {} 个单词 → analyst → writer → editor",
        result.get("word_count").and_then(|v| v.as_u64()).unwrap_or(0));
    Ok(())
}
