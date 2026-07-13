use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_rust::tool::AgentTool;
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

#[derive(Deserialize, JsonSchema)]
struct CalcArgs {
    /// 算术运算：add（加）、subtract（减）、multiply（乘）、divide（除）
    operation: String,
    /// 第一个数字
    a: f64,
    /// 第二个数字
    b: f64,
}

/// 对两个数字执行算术运算。
#[tool]
async fn calculator(args: CalcArgs) -> adk_tool::Result<serde_json::Value> {
    let result = match args.operation.as_str() {
        "add" => args.a + args.b,
        "subtract" => args.a - args.b,
        "multiply" => args.a * args.b,
        "divide" if args.b != 0.0 => args.a / args.b,
        "divide" => return Ok(serde_json::json!({"error": "division by zero"})),
        _ => return Ok(serde_json::json!({"error": "unknown operation"})),
    };
    Ok(serde_json::json!({"result": result}))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    // 专家：带计算器工具的数学代理
    let math_agent = LlmAgentBuilder::new("math_expert")
        .description("使用计算器工具解决数学问题")
        .instruction("你是一名数学专家。使用计算器进行算术运算。展示你的解题过程。")
        .model(model.clone())
        .tool(Arc::new(Calculator))
        .build()?;

    // 专家：常识问答代理（仅 LLM 知识）
    let trivia_agent = LlmAgentBuilder::new("trivia_expert")
        .description("回答常识和一般知识问题")
        .instruction("你是一名常识问答专家。准确且简洁地回答。")
        .model(model.clone())
        .build()?;

    // 将专家包装为带超时的工具，以防止失控执行
    let math_tool = AgentTool::new(Arc::new(math_agent)).timeout(Duration::from_secs(30));
    let trivia_tool = AgentTool::new(Arc::new(trivia_agent)).timeout(Duration::from_secs(30));

    // 协调器带有限制迭代次数，以防止无限的工具调用循环
    let coordinator = Arc::new(
        LlmAgentBuilder::new("coordinator")
            .instruction(
                "将问题路由到正确的专家：\n\
                 - 数学/计算 → math_expert\n\
                 - 常识/事实 → trivia_expert\n\
                 每个专家只调用一次，然后为用户汇总他们的回答。\n\
                 不要多次调用同一专家。",
            )
            .model(model)
            .tool(Arc::new(math_tool))
            .tool(Arc::new(trivia_tool))
            .max_iterations(10)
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
        agent: coordinator,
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

    let message = Content::new("user")
        .with_text("250 的 15% 是多少，以及百分比符号是谁发明的？");
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, message)
        .await?;

    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{}", text);
                }
            }
        }
    }
    println!();
    Ok(())
}
