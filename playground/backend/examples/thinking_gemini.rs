use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

// ── Gemini 思考与思维签名 ──
// Gemini 2.5+ 模型原生支持思考——无需特殊配置。
// 模型的内部推理过程以 `Part::Thinking` 块的形式呈现，
// 并带有可选的 `signature` 字段。
//
// 关键概念：
//   - `Part::Thinking { thinking, signature }` — 模型的推理轨迹
//   - `Part::FunctionCall { thought_signature }` — 将工具调用链接到
//     产生它们的推理过程。ADK 会在多轮对话中保留此信息。
//   - `thinking_token_count` 在用量元数据中——追踪推理成本
//   - 无需配置——Gemini 2.5 Flash 在困难问题上自动进行思考
//
// 本示例演示：
//   1. 多步骤数学问题上的思考轨迹
//   2. 工具调用上的思维签名（工具思考）
//   3. 保留思考上下文的多轮对话

#[derive(JsonSchema, Serialize, Deserialize)]
struct CalculateArgs {
    /// 要计算的数学表达式
    expression: String,
}

#[derive(JsonSchema, Serialize, Deserialize)]
struct ConvertArgs {
    /// 要转换的数值
    value: f64,
    /// 源单位（例如 "km/h"、"celsius"、"kg"）
    from_unit: String,
    /// 目标单位（例如 "mph"、"fahrenheit"、"lbs"）
    to_unit: String,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key = std::env::var("GOOGLE_API_KEY")?;

    let calc_tool = FunctionTool::new(
        "calculate",
        "计算数学表达式并返回数值结果",
        |_ctx, args| async move {
            let expr = args
                .get("expression")
                .and_then(|v| v.as_str())
                .unwrap_or("0");
            let result: f64 = match expr {
                "120 / 2.25" | "120/2.25" => 53.33,
                "53.33 * 0.621371" | "53.33*0.621371" => 33.14,
                "53.33 * 1.60934" | "53.33*1.60934" => 85.84,
                "330 - 60" => 270.0,
                "270 / 150" => 1.8,
                "60 / 33.14" => 1.81,
                _ => expr.parse().unwrap_or(0.0),
            };
            Ok(serde_json::json!({ "expression": expr, "result": result }))
        },
    )
    .with_parameters_schema::<CalculateArgs>();

    let convert_tool = FunctionTool::new(
        "unit_convert",
        "在不同单位之间转换数值（距离、速度、温度、重量）",
        |_ctx, args| async move {
            let value = args.get("value").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let from = args
                .get("from_unit")
                .and_then(|v| v.as_str())
                .unwrap_or("?");
            let to = args.get("to_unit").and_then(|v| v.as_str()).unwrap_or("?");
            let result = match (from, to) {
                ("km/h", "mph") => value * 0.621371,
                ("mph", "km/h") => value * 1.60934,
                ("km", "miles") => value * 0.621371,
                ("miles", "km") => value * 1.60934,
                ("celsius", "fahrenheit") => value * 9.0 / 5.0 + 32.0,
                ("fahrenheit", "celsius") => (value - 32.0) * 5.0 / 9.0,
                ("kg", "lbs") => value * 2.20462,
                ("lbs", "kg") => value * 0.453592,
                _ => value,
            };
            Ok(serde_json::json!({
                "value": value, "from": from, "to": to,
                "result": format!("{result:.2}")
            }))
        },
    )
    .with_parameters_schema::<ConvertArgs>();

    // Gemini 3.1 Flash Lite — 思考是内置功能，无需特殊配置
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("math_thinker")
            .instruction(
                "你是一位精确的数学助手。仔细思考问题。\
                 使用 calculate 工具进行算术运算，使用 unit_convert 进行单位转换。\
                 展示你的推理过程并验证结果。",
            )
            .model(model)
            .tool(Arc::new(calc_tool))
            .tool(Arc::new(convert_tool))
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
        session_service: sessions.clone(),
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

    println!("## 💎 Gemini 思考 — 思维签名与工具推理\n");

    // ── 第一轮：多步骤问题触发思考 + 工具调用 ──
    println!("### 第一轮：多步骤计算\n");
    let prompt1 = "一列火车在 2 小时 15 分钟内行驶了 120 公里。\
             它的平均速度是多少（分别以 km/h 和 mph 表示）？";
    println!(
        "<!--USER_PROMPT_START-->\n{}\n<!--USER_PROMPT_END-->",
        prompt1
    );
    let message = Content::new("user").with_text(prompt1);
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, message)
        .await?;

    let mut thinking_count = 0;
    let mut tool_calls = 0;
    let mut thought_sigs = 0;

    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                match part {
                    Part::Thinking { thinking, .. } => {
                        thinking_count += 1;
                        println!("<!--THINKING_START-->\n{}\n<!--THINKING_END-->", thinking);
                    }
                    Part::FunctionCall {
                        name,
                        args,
                        thought_signature,
                        ..
                    } => {
                        tool_calls += 1;
                        println!("\n🔧 `{}({})`\n", name, args);
                        if let Some(sig) = thought_signature {
                            thought_sigs += 1;
                            println!(
                                "🔗 thought\\_signature: `{}...` ({} 字符)\n",
                                &sig[..sig.floor_char_boundary(40)],
                                sig.len()
                            );
                        }
                    }
                    Part::FunctionResponse {
                        function_response, ..
                    } => {
                        println!("📋 `{}`\n", function_response.response);
                    }
                    _ => {
                        if let Some(text) = part.text() {
                            print!("{}", text);
                        }
                    }
                }
            }
        }
        if event.llm_response.turn_complete {
            if let Some(usage) = &event.llm_response.usage_metadata {
                if let Some(thinking_tokens) = usage.thinking_token_count {
                    println!("\n\n📊 使用的思考 Token：**{}**\n", thinking_tokens);
                }
            }
        }
    }

    println!("\n---\n");
    println!(
        "**第一轮总结：** {} 个思考块，{} 次工具调用，{} 个思维签名\n",
        thinking_count, tool_calls, thought_sigs
    );

    // ── 第二轮：后续问题依赖保留的历史记录 + 思维签名 ──
    println!("### 第二轮：后续问题（历史记录包含思维签名）\n");
    let prompt2 = "现在将那个速度转换为配速（分钟/英里），以便与跑步者进行比较。";
    println!(
        "<!--USER_PROMPT_START-->\n{}\n<!--USER_PROMPT_END-->",
        prompt2
    );
    let message = Content::new("user").with_text(prompt2);
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, message)
        .await?;

    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                match part {
                    Part::Thinking { thinking, .. } => {
                        println!("<!--THINKING_START-->\n{}\n<!--THINKING_END-->", thinking);
                    }
                    Part::FunctionCall { name, args, .. } => {
                        println!("\n🔧 `{}({})`\n", name, args);
                    }
                    Part::FunctionResponse {
                        function_response, ..
                    } => {
                        println!("📋 `{}`\n", function_response.response);
                    }
                    _ => {
                        if let Some(text) = part.text() {
                            print!("{}", text);
                        }
                    }
                }
            }
        }
    }
    println!();
    Ok(())
}
