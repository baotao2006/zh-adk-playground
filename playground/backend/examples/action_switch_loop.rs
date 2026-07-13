use adk_rust::graph::{AgentNode, ExecutionConfig};
use adk_rust::graph::{NodeOutput, StateGraph, END, START};
use adk_rust::prelude::*;
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;

// ── Action + Agent：智能工单路由器 ──
//
// 将动作节点与 LLM 代理结合，实现智能路由：
//   1. LLM 代理 — 对工单进行分类（billing、technical、general）
//   2. SWITCH 动作 — 根据分类路由到正确的处理者
//   3. 专家代理 — 各自处理其领域
//   4. LOOP 模式 — 主管可在需要时重新路由
//
// SWITCH 是确定性的（快速、廉价），而代理负责推理。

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

    println!("=== Action + Agent：智能工单路由器 ===\n");

    // 分类代理 — 确定工单类别
    let classifier = Arc::new(
        LlmAgentBuilder::new("classifier")
            .model(model.clone())
            .instruction(
                "将支持工单分类为恰好一个类别。\
                 只回复一个词：\n\
                 - billing（付款、发票、订阅、收费问题）\n\
                 - technical（bug、错误、API、集成问题）\n\
                 - general（问题、反馈、功能请求）",
            )
            .build()?,
    );

    // 专家代理
    let billing_agent = Arc::new(
        LlmAgentBuilder::new("billing_specialist")
            .model(model.clone())
            .instruction(
                "你是一名账单专员。用有帮助的解决方案回复客户的账单问题。\
                 语气要富有同理心且具体。最多 2-3 句话。",
            )
            .build()?,
    );

    let tech_agent = Arc::new(
        LlmAgentBuilder::new("tech_specialist")
            .model(model.clone())
            .instruction(
                "你是一名技术支持工程师。诊断问题并提供\
                 清晰的修复或变通方案。包含具体步骤。最多 2-3 句话。",
            )
            .build()?,
    );

    let general_agent = Arc::new(
        LlmAgentBuilder::new("general_specialist")
            .model(model)
            .instruction(
                "你是一名友好的支持代理。回答客户的问题\
                 或亲切地回应他们的反馈。最多 2-3 句话。",
            )
            .build()?,
    );

    // 分类器节点 — LLM 决定类别
    let classifier_node = AgentNode::new(classifier)
        .with_input_mapper(|state| {
            let ticket = state.get("ticket").and_then(|v| v.as_str()).unwrap_or("");
            Content::new("user").with_text(&format!("对此工单进行分类：{}", ticket))
        })
        .with_output_mapper(|events| {
            let mut updates = HashMap::new();
            // 先收集所有事件的完整文本，再做一次分类
            let mut full_text = String::new();
            for event in events {
                if let Some(content) = event.content() {
                    for part in &content.parts {
                        if let Some(t) = part.text() {
                            full_text.push_str(t);
                        }
                    }
                }
            }
            let text = full_text.to_lowercase();
            let text = text.trim();
            println!("  🔍 分类器原始输出：\"{}\"", text);
            // 双语匹配：LLM 可能用中文或英文回复类别
            let category = if text.contains("billing") || text.contains("账单") || text.contains("付款") || text.contains("收费") || text.contains("订阅") || text.contains("invoice") || text.contains("subscription") { "billing" }
                else if text.contains("technical") || text.contains("技术") || text.contains("bug") || text.contains("错误") || text.contains("api") || text.contains("error") || text.contains("500") { "technical" }
                else { "general" };
            println!("  🏷️  分类器 → {}", category);
            updates.insert("category".to_string(), json!(category));
            updates
        });

    // 用于构建专家节点的辅助函数
    let make_specialist = |agent: Arc<dyn Agent + Send + Sync>, emoji: &'static str| {
        AgentNode::new(agent)
            .with_input_mapper(|state| {
                let ticket = state.get("ticket").and_then(|v| v.as_str()).unwrap_or("");
                Content::new("user").with_text(ticket)
            })
            .with_output_mapper(move |events| {
                let mut updates = HashMap::new();
                let mut text = String::new();
                for event in events {
                    if let Some(content) = event.content() {
                        for part in &content.parts {
                            if let Some(t) = part.text() {
                                text.push_str(t);
                            }
                        }
                    }
                }
                if !text.is_empty() {
                    println!("  {} 响应：{}", emoji, &text[..text.floor_char_boundary(120)]);
                    updates.insert("response".to_string(), json!(text));
                }
                updates
            })
    };

    let graph = StateGraph::with_channels(&["ticket", "category", "response"])
        // 步骤 1: LLM 对工单进行分类
        .add_node(classifier_node)
        // 步骤 2: SWITCH — 确定性路由（无 LLM 开销！）
        // 这是动作节点模式：快速、廉价的条件路由
        .add_node(make_specialist(billing_agent, "💳"))
        .add_node(make_specialist(tech_agent, "🔧"))
        .add_node(make_specialist(general_agent, "💬"))
        .add_edge(START, "classifier")
        .add_conditional_edges(
            "classifier",
            |state| {
                // 确定性切换 — 类似于动作 Switch 节点
                state.get("category")
                    .and_then(|v| v.as_str())
                    .unwrap_or("general")
                    .to_string()
            },
            [
                ("billing", "billing_specialist"),
                ("technical", "tech_specialist"),
                ("general", "general_specialist"),
            ],
        )
        .add_edge("billing_specialist", END)
        .add_edge("tech_specialist", END)
        .add_edge("general_specialist", END)
        .compile()?;

    // 使用不同的工单类型进行测试
    let tickets = [
        "我上个月被两次收取Pro订阅费用。订单号#12345。",
        "当包含分页参数时，/api/v2/users 接口会返回 500 错误。",
        "你们计划在仪表盘上添加深色模式吗？非常喜爱这个产品！",
    ];

    for ticket in tickets {
        println!("📩 工单：\"{}\"\n", &ticket[..ticket.floor_char_boundary(70)]);
        let mut input = HashMap::new();
        input.insert("ticket".to_string(), json!(ticket));
        let result = graph.invoke(input, ExecutionConfig::new("ticket")).await?;
        println!("  ✅ 类别：{} | 已解决\n",
            result.get("category").and_then(|v| v.as_str()).unwrap_or("?"));
    }

    println!("=== 所有工单已路由并解决 ===");
    println!("• LLM 分类器选择类别（智能）");
    println!("• 条件边确定性路由（快速、免费）");
    println!("• 专家代理处理领域特定的响应");
    Ok(())
}
