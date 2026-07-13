use adk_rust::graph::{AgentNode, ExecutionConfig};
use adk_rust::graph::{NodeOutput, StateGraph, END, START};
use adk_rust::prelude::*;
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;

// ── Action + Agent：数据丰富管道 ──
//
// 将确定性动作节点与 LLM 代理混合：
//   1. SET 动作 — 将原始客户数据加载到状态中
//   2. TRANSFORM 动作 — 规范化并清理数据
//   3. LLM 代理 — 分析数据并撰写个性化消息
//
// 展示动作节点如何处理繁琐的数据准备工作，让代理
// 可以专注于 LLM 擅长的领域：推理和创造力。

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
    println!("=== Action + Agent: 数据丰富管道 ===\n");

    // 负责撰写个性化推广信息的 LLM 代理
    let writer = Arc::new(
        LlmAgentBuilder::new("outreach_writer")
            .model(model)
            .instruction(
                "你是一位客户成功专员。根据状态中的客户数据，\
                 撰写一段简短的个性化推广消息（2-3 句话）。\
                 提及客户的姓名、公司、套餐等级和使用量。\
                 语气要亲切但专业。",
            )
            .build()?,
    );

    let writer_node = AgentNode::new(writer)
        .with_input_mapper(|state| {
            let name = state.get("name").and_then(|v| v.as_str()).unwrap_or("Customer");
            let company = state.get("company").and_then(|v| v.as_str()).unwrap_or("their company");
            let tier = state.get("tier").and_then(|v| v.as_str()).unwrap_or("standard");
            let usage = state.get("usage_level").and_then(|v| v.as_str()).unwrap_or("moderate");

            Content::new("user").with_text(&format!(
                "为以下客户撰写推广信息：{}（公司：{}，套餐：{}，使用量：{}）",
                name, company, tier, usage
            ))
        })
        .with_output_mapper(|events| {
            let mut updates = HashMap::new();
            let mut message = String::new();
            for event in events {
                if let Some(content) = event.content() {
                    for part in &content.parts {
                        if let Some(text) = part.text() {
                            message.push_str(text);
                        }
                    }
                }
            }
            println!("  ✉️  代理已撰写：{}", &message[..message.floor_char_boundary(120)]);
            updates.insert("outreach_message".to_string(), json!(message));
            updates
        });

    let graph = StateGraph::with_channels(&[
        "raw_data", "name", "company", "tier", "usage_level", "outreach_message",
    ])
    // 步骤 1: SET — 从原始数据中提取并存储字段
    .add_node_fn("set_fields", |ctx| async move {
        let raw = ctx.get("raw_data").cloned().unwrap_or(json!({}));
        let name = raw["name"].as_str().unwrap_or("Unknown").to_string();
        let company = raw["company"].as_str().unwrap_or("Unknown").to_string();
        let plan = raw["plan"].as_str().unwrap_or("free").to_string();
        let api_calls = raw["api_calls_30d"].as_u64().unwrap_or(0);

        println!("  📦 SET：已提取 {}（公司：{}，套餐：{}）", name, company, plan);

        Ok(NodeOutput::new()
            .with_update("name", json!(name))
            .with_update("company", json!(company))
            .with_update("tier", json!(plan)))
    })
    // 步骤 2: TRANSFORM — 根据原始数值分类使用量级别
    .add_node_fn("classify_usage", |ctx| async move {
        let raw = ctx.get("raw_data").cloned().unwrap_or(json!({}));
        let api_calls = raw["api_calls_30d"].as_u64().unwrap_or(0);
        let tier = ctx.get("tier").and_then(|v| v.as_str()).unwrap_or("free");

        let usage_level = match (tier, api_calls) {
            (_, c) if c > 10000 => "power_user",
            (_, c) if c > 1000 => "active",
            ("enterprise", _) => "onboarding",
            _ => "light",
        };

        println!("  🔄 TRANSFORM：{} 次 API 调用 → usage_level={}", api_calls, usage_level);

        Ok(NodeOutput::new().with_update("usage_level", json!(usage_level)))
    })
    // 步骤 3: LLM 代理 — 撰写个性化推广信息
    .add_node(writer_node)
    // 管道流程：SET → TRANSFORM → AGENT → END
    .add_edge(START, "set_fields")
    .add_edge("set_fields", "classify_usage")
    .add_edge("classify_usage", "outreach_writer")
    .add_edge("outreach_writer", END)
    .compile()?;

    // 使用示例客户数据运行
    let mut input = HashMap::new();
    input.insert("raw_data".to_string(), json!({
        "name": "Sarah Chen",
        "company": "DataFlow Inc",
        "plan": "enterprise",
        "api_calls_30d": 15420,
        "signup_date": "2024-06-15"
    }));

    let result = graph.invoke(input, ExecutionConfig::new("enrich-1")).await?;

    println!("\n=== 管道结果 ===");
    println!("客户：{}（公司：{}）",
        result.get("name").and_then(|v| v.as_str()).unwrap_or("?"),
        result.get("company").and_then(|v| v.as_str()).unwrap_or("?"));
    println!("套餐：{} | 使用量：{}",
        result.get("tier").and_then(|v| v.as_str()).unwrap_or("?"),
        result.get("usage_level").and_then(|v| v.as_str()).unwrap_or("?"));
    println!("消息：{}",
        result.get("outreach_message").and_then(|v| v.as_str()).unwrap_or("无消息"));
    Ok(())
}
