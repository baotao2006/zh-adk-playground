use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

// ── Anthropic 扩展思考 ──
// Claude 的扩展思考模式让模型在回复之前在内部 `<thinking>` 块中进行推理。
// 思考预算控制 Claude 可以用于内部推理的 token 数量。
//
// 关键概念：
//   - `.with_thinking(budget)` — 内部推理的 token 预算
//   - `Part::Thinking` — 思考内容出现在响应流中
//   - 更高的预算允许对复杂问题进行更深入的分析
//   - 思考强制 temperature=1.0（Anthropic API 要求）
//
// 本示例给 Claude 提供一个复杂的系统设计问题，
// 需要权衡多个方案——非常适合扩展思考。

#[derive(JsonSchema, Serialize, Deserialize)]
struct TradeoffArgs {
    /// 正在评估的设计选项
    option: String,
    /// 此选项的优点
    pros: Vec<String>,
    /// 此选项的缺点
    cons: Vec<String>,
    /// 评分（1-10 分）
    score: u8,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key =
        std::env::var("ANTHROPIC_API_KEY").expect("请在 .env 文件中设置 ANTHROPIC_API_KEY");

    let tradeoff_tool = FunctionTool::new(
        "evaluate_tradeoff",
        "记录设计权衡评估，包含优点、缺点和评分",
        |_ctx, args| async move {
            let option = args.get("option").and_then(|v| v.as_str()).unwrap_or("?");
            let score = args.get("score").and_then(|v| v.as_u64()).unwrap_or(5);
            let pros: Vec<String> = args
                .get("pros")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            let cons: Vec<String> = args
                .get("cons")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default();
            Ok(serde_json::json!({
                "option": option,
                "pros": pros,
                "cons": cons,
                "score": score,
                "recorded": true,
            }))
        },
    )
    .with_parameters_schema::<TradeoffArgs>();

    // 扩展思考，使用 10K token 预算进行深度分析
    // 重要：AnthropicClient 的 with_base_url() 不生效（adk-model bug），
    // 必须通过 ANTHROPIC_BASE_URL 环境变量设置代理地址！
    // 同时禁用 prompt caching（默认 true），避免本地代理不支持 beta header。
    let model = Arc::new(AnthropicClient::new(
        AnthropicConfig::new(&api_key, "claude-sonnet-4-5-20250929")
            .with_thinking(10240)
            .with_prompt_caching(false)
            .with_base_url("http://127.0.0.1:8000")  
            .with_max_tokens(16384),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("systems_architect")
            .instruction(
                "你是一名资深系统架构师。在回复之前，请深入思考设计权衡。\
                 使用 evaluate_tradeoff 工具正式记录你考虑的每个选项，\
                 并给出 1-10 分的评分。评估完所有选项后，\
                 给出最终建议并附上清晰的理由。",
            )
            .model(model)
            .tool(Arc::new(tradeoff_tool))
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

    println!("## 🔍 Anthropic 扩展思考 — 系统设计分析\n");
    println!("Claude 将在回复之前进行内部思考（10K token 预算）。\n");

    let prompt = "我们需要为一个日活 5000 万的社交媒体平台选择数据存储策略。\
             关键需求如下：\n\
             - 用户信息流读取延迟低于 10ms\n\
             - 金融交易（打赏、订阅）要求强一致性\n\
             - 点赞/评论可接受最终一致性\n\
             - 峰值需处理 50 万次写入/秒\n\
             - 预算：每月 5 万美元基础设施费用\n\n\
             请使用 tradeoff 工具评估至少 3 种不同方案（例如单数据库、多语言持久化、\
             CQRS+事件溯源），然后推荐最佳选项。";
    println!(
        "<!--USER_PROMPT_START-->\n{}\n<!--USER_PROMPT_END-->",
        prompt
    );
    let message = Content::new("user").with_text(prompt);
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, message)
        .await?;

    let mut saw_thinking = false;
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                match part {
                    Part::Thinking { thinking, .. } => {
                        saw_thinking = true;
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
    println!();
    Ok(())
}
