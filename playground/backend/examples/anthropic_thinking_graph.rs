use adk_rust::graph::{AgentNode, ExecutionConfig};
use adk_rust::graph::{NodeOutput, StateGraph, END, START};
use adk_rust::prelude::*;
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;

// ── Anthropic 扩展思考 — 图流水线 ──
// 将 Claude 的扩展思考与 StateGraph 流水线相结合。
// "thinker" Agent 使用 `.with_thinking(10240)` 进行深度分析，
// 然后 "summarizer" Agent 将分析提炼为可执行的要点。
// 展示输出中的 Part::Thinking 块与图流程的关系。

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key =
        std::env::var("ANTHROPIC_API_KEY").expect("请在 .env 文件中设置 ANTHROPIC_API_KEY");

    // Thinker：启用扩展思考以进行深度推理
    // let thinker_model = Arc::new(AnthropicClient::new(
    //     AnthropicConfig::new(&api_key, "claude-sonnet-4-20250514")
    //         .with_thinking(10240)
    //         .with_base_url("http://127.0.0.1:8000")
    //         .with_max_tokens(8192),
    // )?);
    let thinker_model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    // Summarizer：标准模式，简洁输出
    // let summarizer_model = Arc::new(AnthropicClient::new(
    //     AnthropicConfig::new(&api_key, "claude-sonnet-4-20250514")
    //         .with_max_tokens(1024),
    // )?);
    let summarizer_model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    println!("=== Anthropic 扩展思考 — 图流水线 ===");
    println!("Thinker（10K 思考预算）→ Summarizer（简洁输出）\n");

    let thinker = Arc::new(
        LlmAgentBuilder::new("thinker")
            .description("具有扩展思考能力的深度分析 Agent")
            .model(thinker_model)
            .instruction(
                "你是一位系统设计专家。在回复之前深入思考问题。\
                 分析权衡、边界情况和故障模式。提供全面的技术分析。",
            )
            .build()?,
    );

    let summarizer = Arc::new(
        LlmAgentBuilder::new("summarizer")
            .description("简洁摘要器")
            .model(summarizer_model)
            .instruction(
                "你是一位技术编辑。将所提供的详细分析提炼为 3-5 个要点。\
                 每个要点一句话。专注于可执行的建议。",
            )
            .build()?,
    );

    // 图：START → thinker → summarizer → END
    let thinker_node = AgentNode::new(thinker)
        .with_input_mapper(|state| {
            let question = state.get("question").and_then(|v| v.as_str()).unwrap_or("");
            Content::new("user").with_text(question)
        })
        .with_output_mapper(|events| {
            let mut updates = HashMap::new();
            let mut analysis = String::new();
            let mut thinking_tokens = 0u32;
            for event in events {
                if let Some(content) = event.content() {
                    for part in &content.parts {
                        match part {
                            adk_core::Part::Thinking { thinking, .. } => {
                                thinking_tokens += 1;
                                let preview = &thinking[..thinking.floor_char_boundary(150)];
                                println!("  💭 思考中: {}...", preview);
                            }
                            adk_core::Part::Text { text } => {
                                analysis.push_str(text);
                            }
                            _ => {}
                        }
                    }
                }
            }
            println!("\n  🧠 Thinker 产生了 {} 个思考块，{} 字符的分析",
                thinking_tokens, analysis.len());
            updates.insert("analysis".to_string(), json!(analysis));
            updates
        });

    let summarizer_node = AgentNode::new(summarizer)
        .with_input_mapper(|state| {
            let analysis = state.get("analysis").and_then(|v| v.as_str()).unwrap_or("");
            Content::new("user").with_text(format!(
                "请将此技术分析总结为 3-5 个可执行要点：\n\n{}",
                analysis
            ))
        })
        .with_output_mapper(|events| {
            let mut updates = HashMap::new();
            let mut summary = String::new();
            for event in events {
                if let Some(content) = event.content() {
                    for part in &content.parts {
                        if let Some(text) = part.text() {
                            summary.push_str(text);
                        }
                    }
                }
            }
            updates.insert("summary".to_string(), json!(summary));
            updates
        });

    let graph = StateGraph::with_channels(&["question", "analysis", "summary"])
        .add_node(thinker_node)
        .add_node(summarizer_node)
        .add_edge(START, "thinker")
        .add_edge("thinker", "summarizer")
        .add_edge("summarizer", END)
        .compile()?;

    let mut input = HashMap::new();
    input.insert(
        "question".to_string(),
        json!("一家正在构建实时协作编辑器的初创公司，应该使用 CRDT 还是\
                Operational Transform？考虑延迟、复杂度、离线支持\
                和团队规模（3 名工程师）。"),
    );

    println!("❓ 问题：协作编辑器中 CRDT 与 OT 的选择\n");
    println!("── 阶段 1：深度分析（扩展思考）──\n");

    let result = graph.invoke(input, ExecutionConfig::new("think-1")).await?;

    println!("\n── 阶段 2：可执行摘要 ──\n");
    if let Some(summary) = result.get("summary").and_then(|v| v.as_str()) {
        println!("{}", summary);
    }

    println!("\n=== 图中的扩展思考 ===");
    println!("• with_thinking(10240) 为 Claude 提供 10K token 的推理预算");
    println!("• Part::Thinking 块显示内部推理（不会发送给用户）");
    println!("• 图流水线：深度思考者 → 简洁摘要器");
    println!("• 适用于需要深度和清晰度的复杂分析");
    Ok(())
}
