use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use std::collections::HashMap;
use std::sync::Arc;

// ── DeepSeek 链式思考推理 ──
// DeepSeek 的推理模型 (`deepseek-reasoner`) 在给出最终答案之前
// 会产生可见的链式思考推理过程。与 OpenAI 的内部推理不同，
// DeepSeek 的思考过程以 `Part::Thinking` 块的形式流式输出——
// 你可以实时观察模型的推理过程。
//
// 关键概念：
//   - `DeepSeekConfig::reasoner()` — 启用思考模式
//   - `Part::Thinking` — 包含链式思考文本
//   - 思考 token 单独计费，但能提高准确率
//   - 非常适合数学、逻辑、编程和多步骤问题
//
// 本示例展示了一个多步骤应用题，
// 需要仔细推理以避免常见陷阱。

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key =
        std::env::var("DEEPSEEK_API_KEY").expect("请在 .env 文件中设置 DEEPSEEK_API_KEY");

    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::reasoner(api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("reasoning_engine")
            .instruction(
                "你是一个精确的推理引擎。展示你逻辑的每一步。\
                 识别潜在陷阱，并在陈述答案之前进行验证。",
            )
            .model(model)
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

    println!("## 🧮 DeepSeek 链式思考 — 观察模型推理过程\n");

    // 一个带有常见错误答案的棘手问题（很多人会回答 10 美分）
    let prompt = "请逐步解决以下问题：\n\n\
             商店出售笔记本和钢笔。笔记本比钢笔贵 3 美元。\
             如果买 4 本笔记本和 3 支钢笔，总共花费 39 美元。\
             每件物品各多少钱？\n\n\
             然后验证：一列火车于上午 9:00 从 A 城出发，以 60 mph 驶向 B 城。\
             另一列火车于上午 10:00 从 B 城出发，以 90 mph 驶向 A 城。\
             两城相距 330 英里。两列火车何时相遇？";
    println!(
        "<!--USER_PROMPT_START-->\n{}\n<!--USER_PROMPT_END-->",
        prompt
    );
    let message = Content::new("user").with_text(prompt);
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, message)
        .await?;

    let mut thinking_tokens = 0;
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                match part {
                    Part::Thinking { thinking, .. } => {
                        thinking_tokens += 1;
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
    if thinking_tokens > 0 {
        println!("\n\n📊 收到 {} 个思考块", thinking_tokens);
    }
    println!();
    Ok(())
}
