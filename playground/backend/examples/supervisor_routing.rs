use adk_rust::graph::{AgentNode, ExecutionConfig};
use adk_rust::graph::{NodeOutput, StateGraph, END, START};
use adk_rust::prelude::*;
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;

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

    println!("=== 监督路由: 任务委派 ===\n");

    // 监督员分类并路由任务
    let supervisor = Arc::new(
        LlmAgentBuilder::new("supervisor")
            .model(model.clone())
            .instruction(
                "你是一个任务监督员。将任务路由到合适的专家：\n\
                 - 'researcher' 用于研究/分析任务\n\
                 - 'writer' 用于写作/内容任务\n\
                 - 'coder' 用于编程/技术任务\n\
                 - 'done' 如果任务已完成\n\n\
                 仅回复专家名称。",
            )
            .build()?,
    );

    // 专家代理
    let researcher = Arc::new(
        LlmAgentBuilder::new("researcher")
            .model(model.clone())
            .instruction(
                "你是一名研究专家。提供详细的发现。保持在 3 句话以内。",
            )
            .build()?,
    );
    let writer = Arc::new(
        LlmAgentBuilder::new("writer")
            .model(model.clone())
            .instruction("你是一名写作专家。创建清晰、引人入胜的内容。保持在 3 句话以内。")
            .build()?
    );
    let coder = Arc::new(
        LlmAgentBuilder::new("coder")
            .model(model)
            .instruction(
                "你是一名编码专家。提供技术解决方案。保持在 3 句话以内。",
            )
            .build()?,
    );

    // 构建带有输入/输出映射器的节点
    let supervisor_node = AgentNode::new(supervisor)
        .with_input_mapper(|state| {
            let task = state.get("task").and_then(|v| v.as_str()).unwrap_or("");
            let history = state.get("work_done").and_then(|v| v.as_str()).unwrap_or("");
            let prompt = if history.is_empty() {
                format!("任务: {}", task)
            } else {
                format!("任务: {}\n已完成的工作: {}\n是否完成？回复: researcher, writer, coder, 或 done。", task, history)
            };
            Content::new("user").with_text(&prompt)
        })
        .with_output_mapper(|events| {
            // let mut updates = HashMap::new();
            // for event in events {
            //     if let Some(content) = event.content() {
            //         let text: String = content.parts.iter()
            //             .filter_map(|p| p.text()).collect::<Vec<_>>().join("")
            //             .to_lowercase().trim().to_string();
            //         let next = if text.contains("researcher") { "researcher" }
            //             else if text.contains("writer") { "writer" }
            //             else if text.contains("coder") { "coder" }
            //             else { "done" };
            //         println!("📋 监督员 → {}", next);
            //         updates.insert("next_agent".to_string(), json!(next));
            //     }
            // }
            let mut updates = HashMap::new();
            // 合并所有流式 chunk 的文本，统一做一次路由判断
            let full_text: String = events.iter()
                .filter_map(|e| e.content())
                .flat_map(|c| c.parts.iter().filter_map(|p| p.text()))
                .collect::<Vec<_>>()
                .join("")
                .to_lowercase()
                .trim()
                .to_string();
            if !full_text.is_empty() {
                let next = if full_text.starts_with("researcher") { "researcher" }
                    else if full_text.starts_with("writer") { "writer" }
                    else if full_text.starts_with("coder") { "coder" }
                    else if full_text.starts_with("done") { "done" }
                    else if full_text.contains("researcher") { "researcher" }
                    else if full_text.contains("writer") { "writer" }
                    else if full_text.contains("coder") { "coder" }
                    else { "done" };
                println!("📋 监督员 → {}", next);
                updates.insert("next_agent".to_string(), json!(next));
            }

            updates
        });

    let make_specialist_node = |agent: Arc<dyn Agent + Send + Sync>, emoji: &'static str| {
        AgentNode::new(agent.clone())
            .with_input_mapper(|state| {
                let task = state.get("task").and_then(|v| v.as_str()).unwrap_or("");
                Content::new("user").with_text(task)
            })
            .with_output_mapper(move |events| {
                let mut updates = HashMap::new();
                // for event in events {
                //     if let Some(content) = event.content() {
                //         let text: String = content
                //             .parts
                //             .iter()
                //             .filter_map(|p| p.text())
                //             .collect::<Vec<_>>()
                //             .join("");
                //         println!("{} 结果: {}", emoji, &text[..text.floor_char_boundary(100)]);
                //         updates.insert("work_done".to_string(), json!(text));
                //     }
                // }
                // 合并所有流式 chunk 的文本，统一输出
                let full_text: String = events.iter()
                    .filter_map(|e| e.content())
                    .flat_map(|c| c.parts.iter().filter_map(|p| p.text()))
                    .collect::<Vec<_>>()
                    .join("");
                if !full_text.is_empty() {
                    println!("{} 结果：{}", emoji, &full_text[..full_text.floor_char_boundary(100)]);
                    updates.insert("work_done".to_string(), json!(full_text));
                }
                updates
            })
    };

    let researcher_node = make_specialist_node(researcher, "🔍");
    let writer_node = make_specialist_node(writer, "✍️");
    let coder_node = make_specialist_node(coder, "💻");

    let graph = StateGraph::with_channels(&["task", "next_agent", "work_done", "iteration"])
        .add_node(supervisor_node)
        .add_node(researcher_node)
        .add_node(writer_node)
        .add_node(coder_node)
        .add_node_fn("counter", |ctx| async move {
            let i = ctx.get("iteration").and_then(|v| v.as_i64()).unwrap_or(0);
            Ok(NodeOutput::new().with_update("iteration", json!(i + 1)))
        })
        .add_edge(START, "counter")
        .add_edge("counter", "supervisor")
        .add_conditional_edges(
            "supervisor",
            |state| {
                let next = state
                    .get("next_agent")
                    .and_then(|v| v.as_str())
                    .unwrap_or("done");
                let iteration = state.get("iteration").and_then(|v| v.as_i64()).unwrap_or(0);
                if iteration >= 3 {
                    return END.to_string();
                }
                next.to_string()
            },
            [
                ("researcher", "researcher"),
                ("writer", "writer"),
                ("coder", "coder"),
                ("done", END),
                (END, END),
            ],
        )
        .add_edge("researcher", "counter")
        .add_edge("writer", "counter")
        .add_edge("coder", "counter")
        .compile()?
        .with_recursion_limit(10);

    let mut input = HashMap::new();
    input.insert(
        "task".to_string(),
        json!("研究 WebAssembly 的优势并撰写一份简要总结"),
    );

    let result = graph.invoke(input, ExecutionConfig::new("task-1")).await?;
    println!(
        "\n✅ 最终结果: {}",
        result
            .get("work_done")
            .and_then(|v| v.as_str())
            .unwrap_or("")
    );
    Ok(())
}
