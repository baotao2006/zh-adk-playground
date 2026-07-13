use adk_rust::graph::{AgentNode, ExecutionConfig};
use adk_rust::graph::{NodeOutput, StateGraph, END, START};
use adk_rust::prelude::*;
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Deserialize, JsonSchema)]
struct LocationQuery {
    /// 要查询天气的城市或地点
    location: String,
}

/// 获取某个地点的当前天气。
#[tool]
async fn get_weather(args: LocationQuery) -> adk_tool::Result<serde_json::Value> {
    println!("  🌤️ 正在获取天气信息：{}", args.location);
    Ok(json!({ "location": args.location, "temperature": "72°F", "condition": "Sunny" }))
}

#[derive(Deserialize, JsonSchema)]
struct MathExpr {
    /// 要计算的数学表达式
    expression: String,
}

/// 执行数学计算。
#[tool]
async fn calculator(args: MathExpr) -> adk_tool::Result<serde_json::Value> {
    println!("  🧮 正在计算：{}", args.expression);
    let result = match args.expression.as_str() {
        "15 + 25" => "40",
        "100 / 4" => "25",
        _ => "无法计算",
    };
    Ok(json!({ "result": result, "expression": args.expression }))
}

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

    println!("=== ReAct 模式：带工具的迭代推理 ===\n");

    let reasoner = Arc::new(
        LlmAgentBuilder::new("reasoner")
            .description("带工具的推理 agent")
            .model(model)
            .instruction(
                "你是一名带工具的乐于助人助手。需要时使用它们。\
                 当你拥有足够的信息时，提供最终答案。",
            )
            .tool(Arc::new(GetWeather))
            .tool(Arc::new(Calculator))
            .build()?,
    );

    // ReAct 图：推理 → 检查是否使用了工具 → 循环或结束
    let reasoner_node = AgentNode::new(reasoner)
        .with_input_mapper(|state| {
            let question = state.get("question").and_then(|v| v.as_str()).unwrap_or("");
            Content::new("user").with_text(question)
        })
        .with_output_mapper(|events| {
            let mut updates = HashMap::new();
            let mut has_tool_calls = false;
            let mut response = String::new();
            for event in events {
                if let Some(content) = event.content() {
                    for part in &content.parts {
                        match part {
                            Part::FunctionCall { name, .. } => {
                                println!("🔧 调用了工具：{}", name);
                                has_tool_calls = true;
                            }
                            Part::Text { text } => {
                                response.push_str(text);
                            }
                            _ => {}
                        }
                    }
                }
            }
            updates.insert("has_tool_calls".to_string(), json!(has_tool_calls));
            updates.insert("response".to_string(), json!(response));
            updates
        });

    let graph = StateGraph::with_channels(&["question", "has_tool_calls", "response", "iteration"])
        .add_node(reasoner_node)
        .add_node_fn("counter", |ctx| async move {
            let i = ctx.get("iteration").and_then(|v| v.as_i64()).unwrap_or(0);
            println!("📊 迭代次数：{}", i + 1);
            Ok(NodeOutput::new().with_update("iteration", json!(i + 1)))
        })
        .add_edge(START, "counter")
        .add_edge("counter", "reasoner")
        .add_conditional_edges(
            "reasoner",
            |state| {
                let has_tools = state
                    .get("has_tool_calls")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let iteration = state.get("iteration").and_then(|v| v.as_i64()).unwrap_or(0);
                if iteration >= 3 {
                    return END.to_string();
                }
                if has_tools {
                    "counter".to_string()
                } else {
                    END.to_string()
                }
            },
            [("counter", "counter"), (END, END)],
        )
        .compile()?
        .with_recursion_limit(5);

    let mut input = HashMap::new();
    input.insert(
        "question".to_string(),
        json!("巴黎的天气怎么样，15 + 25 等于多少？"),
    );

    let result = graph.invoke(input, ExecutionConfig::new("react-1")).await?;

    println!(
        "\n🎯 最终答案：{}",
        result
            .get("response")
            .and_then(|v| v.as_str())
            .unwrap_or("")
    );
    println!(
        "迭代次数：{}",
        result
            .get("iteration")
            .and_then(|v| v.as_i64())
            .unwrap_or(0)
    );
    Ok(())
}
