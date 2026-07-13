use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

// ── xAI Grok 思考 — OpenAI 兼容推理 ──
// Grok-3-mini 是 xAI 的推理模型。它在回答之前逐步思考，
// 通过 OpenAI 兼容的 `reasoning_content` 字段将链式思考
// 以 `Part::Thinking` 块的形式返回。
//
// 关键概念：
//   - `grok-3-mini` — 推理模型（vs `grok-3-mini-fast` 跳过思考）
//   - `Part::Thinking` — 包含模型的推理轨迹
//   - 通过 `OpenAICompatible` 工作——与任何提供商使用相同的 ADK 接口
//   - 推理 token 单独计费并在用量指标中显示
//
// 本示例使用 Grok 的思考能力解决一个 Fermi 估算问题，
// 需要仔细推理并使用工具进行验证。

#[derive(JsonSchema, Serialize, Deserialize)]
struct EstimateArgs {
    /// 被估算对象的描述
    item: String,
    /// 估算的数值
    value: f64,
    /// 度量单位
    unit: String,
}

#[derive(JsonSchema, Serialize, Deserialize)]
struct CrossCheckArgs {
    /// 要互相交叉校验的估算值
    estimates: Vec<String>,
    /// 估算值是否一致
    consistent: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key = std::env::var("XAI_API_KEY").expect("请在 .env 文件中设置 XAI_API_KEY");

    // grok-3-mini: xAI 的推理模型，支持可见思考
    let model = Arc::new(OpenAICompatible::new(OpenAICompatibleConfig::xai(
        api_key,
        "grok-3-mini",
    ).with_base_url("http://127.0.0.1:8000/v1"))?);

    let estimate_tool = FunctionTool::new(
        "record_estimate",
        "记录 Fermi 估算步骤，包含数值和单位",
        |_ctx, args| async move {
            let item = args.get("item").and_then(|v| v.as_str()).unwrap_or("?");
            let value = args.get("value").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let unit = args.get("unit").and_then(|v| v.as_str()).unwrap_or("?");
            Ok(serde_json::json!({
                "recorded": true,
                "item": item,
                "value": value,
                "unit": unit,
            }))
        },
    )
    .with_parameters_schema::<EstimateArgs>();

    let crosscheck_tool = FunctionTool::new(
        "cross_check",
        "交叉校验多个估算值的一致性",
        |_ctx, args| async move {
            let consistent = args
                .get("consistent")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let estimates: Vec<String> = args
                .get("estimates")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            Ok(serde_json::json!({
                "estimates_checked": estimates.len(),
                "consistent": consistent,
                "status": if consistent { "pass" } else { "revise" },
            }))
        },
    )
    .with_parameters_schema::<CrossCheckArgs>();

    let agent = Arc::new(
        LlmAgentBuilder::new("fermi_estimator")
            .instruction(
                "你是一位 Fermi 估算专家。将问题分解为更小的可估算量。\
                 使用 record_estimate 记录每个子估算，然后使用\
                 cross_check 验证一致性。清晰地展示你的推理过程。",
            )
            .model(model)
            .tool(Arc::new(estimate_tool))
            .tool(Arc::new(crosscheck_tool))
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

    println!("## 🧠 xAI Grok-3-mini — OpenAI 兼容推理\n");
    println!("Grok 在回复之前进行内部推理（reasoning_content → Part::Thinking）。\n");

    let prompt = "芝加哥有多少钢琴调音师？\
             这是一个经典的 Fermi 估算问题。将其逐步分解，\
             使用工具记录每个子估算，然后交叉校验你的估算值\
             的一致性，最后给出最终答案。";
    println!(
        "<!--USER_PROMPT_START-->\n{}\n<!--USER_PROMPT_END-->",
        prompt
    );
    let message = Content::new("user").with_text(prompt);
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, message)
        .await?;

    let mut thinking_blocks = 0;
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                match part {
                    Part::Thinking { thinking, .. } => {
                        thinking_blocks += 1;
                        println!("<!--THINKING_START-->\n{}\n<!--THINKING_END-->", thinking);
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
    if thinking_blocks > 0 {
        println!("\n\n📊 Grok 产生了 {} 个思考块", thinking_blocks);
    }
    println!();
    Ok(())
}
