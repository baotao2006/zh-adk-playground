use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::model::openai::{
    OpenAIResponsesClient, OpenAIResponsesConfig, ReasoningEffort, ReasoningSummary,
};
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

// ── OpenAI Responses API — 带摘要的推理 ──
// Responses API (`/v1/responses`) 是 OpenAI 的最新端点，
// 取代 Chat Completions 用于新开发。
//
// `OpenAIResponsesClient` 提供：
//   - 真正的流式输出（文本 + 推理增量）
//   - 通过 `ReasoningSummary` 提供原生推理摘要
//   - 使用函数工具进行工具调用
//   - 通过 `previous_response_id` 实现服务端对话状态管理
//
// 本示例在每个推理难度级别发送相同的逻辑谜题，
// 以便比较答案质量、推理深度和延迟。

#[derive(JsonSchema, Serialize, Deserialize)]
struct VerifyArgs {
    /// 要验证的逻辑陈述
    statement: String,
    /// 该陈述是真还是假
    verdict: bool,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key = std::env::var("OPENAI_API_KEY").expect("请在 .env 文件中设置 OPENAI_API_KEY");

    let verify_tool = FunctionTool::new(
        "verify_logic",
        "验证逻辑推论并记录其真假",
        |_ctx, args| async move {
            let statement = args
                .get("statement")
                .and_then(|v| v.as_str())
                .unwrap_or("?");
            let verdict = args
                .get("verdict")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            Ok(serde_json::json!({
                "recorded": true,
                "statement": statement,
                "verdict": verdict,
            }))
        },
    )
    .with_parameters_schema::<VerifyArgs>();
    let tool = Arc::new(verify_tool);

    // 一个需要深入推理的困难逻辑谜题
    let puzzle = "三个朋友——Alice、Bob 和 Carol——各自拥有不同的宠物\
        （猫、狗、鱼）和不同的 favorite 颜色（红、蓝、绿）。\n\
        线索：\n\
        1. Alice 没有猫。\n\
        2. 养狗的人喜欢蓝色。\n\
        3. Carol 喜欢绿色。\n\
        4. Bob 没有鱼。\n\
        确定谁拥有哪种宠物和哪种颜色。\
        使用 verify_logic 工具记录每个推论，然后给出最终答案。";

    println!("🧠 OpenAI Responses API — 推理难度对比\n");
    println!("使用 OpenAIResponsesClient (POST /v1/responses)");
    println!("模型：o4-mini，ReasoningSummary::Detailed\n");
    println!(
        "<!--USER_PROMPT_START-->\n{}\n<!--USER_PROMPT_END-->",
        puzzle
    );
    println!("{}\n", "─".repeat(60));

    // 注意：需要将main.rs中的timeouts设置为2400秒
    for effort in [
        ReasoningEffort::Low, // 耗时 306.5 秒、622.3 秒
        ReasoningEffort::Medium, // 耗时 282.2 秒、耗时 458.8 秒
        ReasoningEffort::High, // 耗时 504.4 秒
    ] {
        let label = match effort {
            ReasoningEffort::Low => "低（快速，最少思考）",
            ReasoningEffort::Medium => "中（平衡）",
            ReasoningEffort::High => "高（深度多步推理）",
            _ => "未知",
        };
        println!("── Effort: {} ──\n", label);

        let config = OpenAIResponsesConfig::new(&api_key, "o4-mini")
            .with_base_url("http://127.0.0.1:8000/v1")  
            .with_reasoning_effort(effort)
            .with_reasoning_summary(ReasoningSummary::Detailed);
        let model = Arc::new(OpenAIResponsesClient::new(config)?);

        let agent = Arc::new(
            LlmAgentBuilder::new("logic_solver")
                .instruction(
                    "你是一个逻辑谜题求解器。逐步分析线索。\
                     使用 verify_logic 记录你做出的每个推论。\
                     完成所有推论后，清晰地陈述最终答案。",
                )
                .model(model)
                .tool(tool.clone())
                .build()?,
        );

        let sessions = Arc::new(InMemorySessionService::new());
        let sid = format!("effort-{:?}", effort).to_lowercase();
        sessions
            .create(CreateRequest {
                app_name: "playground".into(),
                user_id: "user".into(),
                session_id: Some(sid.clone()),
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

        let start = std::time::Instant::now();
        let message = Content::new("user").with_text(puzzle);
        let mut stream = runner
            .run(UserId::new("user")?, SessionId::new(&sid)?, message)
            .await?;

        while let Some(event) = stream.next().await {
            let event = event?;
            if let Some(content) = &event.llm_response.content {
                for part in &content.parts {
                    match part {
                        Part::Thinking { thinking, .. } => {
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
        println!(
            "\n\n⏱  耗时 {:.1} 秒\n",
            start.elapsed().as_secs_f64()
        );
        println!("{}\n", "─".repeat(60));
    }

    Ok(())
}
