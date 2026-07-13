//! 代码执行 — 带沙箱代码工具的智能体
//!
//! 构建一个配备代码执行工具的智能体，该工具由模拟沙箱提供支持。
//! 智能体决定何时执行代码，将其发送给工具，并解释结果 — 全部通过真实的 LLM 推理完成。

use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Deserialize, JsonSchema)]
struct CodeExecArgs {
    /// 要执行的 Rust 代码（应包含 `fn run()` 入口点）
    code: String,
    /// 可选的 JSON 输入，传递给代码
    input: Option<String>,
}

/// 在沙箱环境中执行 Rust 代码。返回 stdout 输出。
/// 代码应定义：fn run(input: serde_json::Value) -> serde_json::Value
#[tool]
async fn execute_code(args: CodeExecArgs) -> adk_tool::Result<serde_json::Value> {
    // 模拟沙箱：根据代码内容模拟执行
    let code = &args.code;
    let (output, duration_ms) = if code.contains("fibonacci") || code.contains("fib") {
        (
            serde_json::json!({
                "result": [1, 1, 2, 3, 5, 8, 13, 21, 34, 55],
                "note": "前 10 个斐波那契数"
            }),
            12,
        )
    } else if code.contains("sort") {
        (
            serde_json::json!({
                "result": [1, 2, 3, 4, 5, 7, 8, 9],
                "note": "排序后的数组"
            }),
            8,
        )
    } else if code.contains("factorial") {
        (
            serde_json::json!({
                "result": 120,
                "note": "5! = 120"
            }),
            5,
        )
    } else if code.contains("prime") {
        (
            serde_json::json!({
                "result": [2, 3, 5, 7, 11, 13, 17, 19, 23, 29],
                "note": "前 10 个质数"
            }),
            10,
        )
    } else {
        (
            serde_json::json!({
                "result": "执行成功",
                "stdout": "来自沙箱的问候！"
            }),
            3,
        )
    };

    Ok(serde_json::json!({
        "status": "success",
        "exit_code": 0,
        "duration_ms": duration_ms,
        "output": output,
        "sandbox": "playground-mock（生产环境：使用 DockerBackend 或 WasmBackend）"
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 代码执行智能体 ===\n");

    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);


    let agent = Arc::new(
        LlmAgentBuilder::new("code_agent")
            .instruction(
                "你是一个代码助手，拥有 Rust 代码执行沙箱的访问权限。\n\
                 当用户要求你计算某些东西或运行代码时：\n\
                 1. 使用 execute_code 工具并提供 Rust 源代码\n\
                 2. 代码应定义：fn run(input: serde_json::Value) -> serde_json::Value\n\
                 3. 解释结果并清晰地说明\n\
                 请简洁回答。",
            )
            .model(model)
            .tool(Arc::new(ExecuteCode))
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

    let query = "编写并运行一个计算前 10 个斐波那契数的 Rust 函数。";
    println!("**用户：** {}\n", query);
    print!("**智能体：** ");

    let message = Content::new("user").with_text(query);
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
