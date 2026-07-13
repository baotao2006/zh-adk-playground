use adk_rust::graph::{AgentNode, ExecutionConfig};
use adk_rust::graph::{NodeOutput, StateGraph, END, START};
use adk_rust::prelude::*;
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;

// ── 图：LLM 条件路由 ──
// LLM 分类器 Agent 读取支持消息并决定优先级。
// 条件边根据分类结果路由到专业的 LLM Agent。
// 每个专业 Agent 为其优先级级别生成定制响应。
// 展示：AgentNode + conditional_edges + 图中的多 Agent 路由。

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

    println!("=== 图：LLM 条件路由 ===\n");

    // ── 分类器 Agent：决定优先级 ──
    let classifier = Arc::new(
        LlmAgentBuilder::new("classifier")
            .model(model.clone())
            .instruction(
                "你是一个支持工单分类器。阅读消息后，\
                 仅回复一个词：'high'、'medium' 或 'low'。\n\
                 - high：宕机、安全、数据丢失、紧急\n\
                 - medium：bug、帮助请求、账户问题\n\
                 - low：功能请求、一般问题、反馈",
            )
            .build()?,
    );

    // ── 各优先级的专业 Agent ──
    let urgent_agent = Arc::new(
        LlmAgentBuilder::new("urgent_responder")
            .model(model.clone())
            .instruction(
                "你是一名紧急事件响应专员。确认严重程度，\
                 提供立即的下一步行动，并设定预期。\
                 语气直接且让人安心。最多 2-3 句话。",
            )
            .build()?,
    );

    let support_agent = Arc::new(
        LlmAgentBuilder::new("support_agent")
            .model(model.clone())
            .instruction(
                "你是一名乐于助人的支持专员。创建一个工单，\
                 必要时提出澄清性问题，并给出时间线。最多 2-3 句话。",
            )
            .build()?,
    );

    let info_agent = Arc::new(
        LlmAgentBuilder::new("info_agent")
            .model(model)
            .instruction(
                "你是一名友好的信息台专员。回答问题或\
                 热情地确认反馈。最多 1-2 句话。",
            )
            .build()?,
    );

    // ── 构建图节点 ──
    let classifier_node = AgentNode::new(classifier)
        .with_input_mapper(|state| {
            let msg = state.get("message").and_then(|v| v.as_str()).unwrap_or("");
            Content::new("user").with_text(format!("分类以下支持消息：\n\n{}", msg))
        })
        .with_output_mapper(|events| {
            let mut updates = HashMap::new();
            let mut text = String::new();
            for event in events {
                if let Some(c) = event.content() {
                    for p in &c.parts { if let Some(t) = p.text() { text.push_str(t); } }
                }
            }
            let lower = text.to_lowercase().trim().to_string();
            let priority = if lower.contains("high") { "high" }
                else if lower.contains("medium") { "medium" }
                else { "low" };
            println!("🏷️  分类器 → {}", priority);
            updates.insert("priority".to_string(), json!(priority));
            updates
        });

    let make_responder = |agent: Arc<dyn Agent + Send + Sync>, emoji: &'static str| {
        AgentNode::new(agent)
            .with_input_mapper(|state| {
                let msg = state.get("message").and_then(|v| v.as_str()).unwrap_or("");
                Content::new("user").with_text(format!("回复以下支持消息：\n\n{}", msg))
            })
            .with_output_mapper(move |events| {
                let mut updates = HashMap::new();
                let mut response = String::new();
                for event in events {
                    if let Some(c) = event.content() {
                        for p in &c.parts { if let Some(t) = p.text() { response.push_str(t); } }
                    }
                }
                println!("{} 回复: {}", emoji, &response[..response.floor_char_boundary(120)]);
                updates.insert("response".to_string(), json!(response));
                updates
            })
    };

    let urgent_node = make_responder(urgent_agent, "🚨");
    let support_node = make_responder(support_agent, "📋");
    let info_node = make_responder(info_agent, "ℹ️");

    let graph = StateGraph::with_channels(&["message", "priority", "response"])
        .add_node(classifier_node)
        .add_node(urgent_node)
        .add_node(support_node)
        .add_node(info_node)
        .add_edge(START, "classifier")
        .add_conditional_edges(
            "classifier",
            |state| {
                state.get("priority")
                    .and_then(|v| v.as_str())
                    .unwrap_or("low")
                    .to_string()
            },
            [
                ("high", "urgent_responder"),
                ("medium", "support_agent"),
                ("low", "info_agent"),
            ],
        )
        .add_edge("urgent_responder", END)
        .add_edge("support_agent", END)
        .add_edge("info_agent", END)
        .compile()?;

    // ── 运行三条不同的消息 ──
    let messages = [
        ("🔴", "紧急：我们的生产数据库宕机了，每分钟都在丢失客户数据！"),
        ("🟡", "我需要帮助重置密码——我已经被锁定在账户外 2 天了"),
        ("🟢", "你们有计划给仪表板添加暗色模式吗？很想要这个功能"),
    ];

    for (icon, msg) in messages {
        println!("{} 输入: \"{}\"\n", icon, &msg[..msg.floor_char_boundary(70)]);
        let mut input = HashMap::new();
        input.insert("message".to_string(), json!(msg));
        let result = graph.invoke(input, ExecutionConfig::new("route")).await?;
        let priority = result.get("priority").and_then(|v| v.as_str()).unwrap_or("?");
        let response = result.get("response").and_then(|v| v.as_str()).unwrap_or("");
        println!("   优先级: {} | 回复: {}\n", priority, response);
    }

    println!("=== 路由总结 ===");
    println!("• LLM 分类器读取消息 → 输出优先级标签");
    println!("• 条件边路由到正确的专业 Agent");
    println!("• 每个专业 Agent 拥有领域特定的指令");
    println!("• 无需硬编码关键词匹配——LLM 理解上下文");
    Ok(())
}
