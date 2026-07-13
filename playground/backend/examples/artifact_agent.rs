//! 制品驱动 Agent — 对话中的版本化文件存储
//!
//! Agent 生成内容并将其保存为版本化制品，
//! 然后根据请求检索和比较版本。

use adk_artifact::{
    ArtifactService, InMemoryArtifactService, ListRequest, LoadRequest, SaveRequest,
};
use adk_core::{Part, SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

static ARTIFACT_SVC: OnceLock<Arc<InMemoryArtifactService>> = OnceLock::new();

#[derive(Deserialize, JsonSchema)]
struct SaveArgs {
    /// 要保存的文件名（例如 "report.md"、"summary.txt"）
    file_name: String,
    /// 要保存的内容
    content: String,
}

/// 将内容保存为版本化制品。返回版本号。
#[tool]
async fn save_artifact(args: SaveArgs) -> adk_tool::Result<serde_json::Value> {
    let svc = ARTIFACT_SVC.get().unwrap();
    let resp = match svc
        .save(SaveRequest {
            app_name: "playground".into(),
            user_id: "user".into(),
            session_id: "s1".into(),
            file_name: args.file_name.clone(),
            part: Part::Text { text: args.content },
            version: None,
        })
        .await
    {
        Ok(r) => r,
        Err(e) => return Ok(serde_json::json!({ "error": e.to_string() })),
    };

    Ok(serde_json::json!({
        "saved": args.file_name,
        "version": resp.version,
    }))
}

#[derive(Deserialize, JsonSchema)]
struct LoadArgs {
    /// 要加载的文件名
    file_name: String,
    /// 可选的版本号（省略则加载最新版本）
    version: Option<i64>,
}

/// 按名称加载制品。返回内容和版本号。
#[tool]
async fn load_artifact(args: LoadArgs) -> adk_tool::Result<serde_json::Value> {
    let svc = ARTIFACT_SVC.get().unwrap();
    match svc
        .load(LoadRequest {
            app_name: "playground".into(),
            user_id: "user".into(),
            session_id: "s1".into(),
            file_name: args.file_name.clone(),
            version: args.version,
        })
        .await
    {
        Ok(resp) => {
            let text = match &resp.part {
                Part::Text { text } => text.clone(),
                _ => "(二进制数据)".into(),
            };
            Ok(serde_json::json!({
                "file": args.file_name,
                "content": text,
            }))
        }
        Err(e) => Ok(serde_json::json!({ "error": e.to_string() })),
    }
}

/// 列出当前会话中所有已保存的制品。
#[tool]
async fn list_artifacts() -> adk_tool::Result<serde_json::Value> {
    let svc = ARTIFACT_SVC.get().unwrap();
    match svc
        .list(ListRequest {
            app_name: "playground".into(),
            user_id: "user".into(),
            session_id: "s1".into(),
        })
        .await
    {
        Ok(resp) => Ok(serde_json::json!({ "files": resp.file_names })),
        Err(e) => Ok(serde_json::json!({ "error": e.to_string() })),
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 制品驱动 Agent ===\n");

    let artifact_svc = Arc::new(InMemoryArtifactService::new());
    let _ = ARTIFACT_SVC.set(artifact_svc.clone());

    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("artifact_agent")
            .instruction(
                "你是一个具备制品存储功能的写作助手。\n\
                 你可以将内容保存为版本化文件、加载以前的版本以及列出文件。\n\
                 当被要求撰写内容时，将其保存为制品。\n\
                 当被要求修改时，加载之前的版本、改进它并保存一个新版本。\n\
                 始终确认你保存的内容和版本号。"
            )
            .model(model)
            .tool(Arc::new(SaveArtifact))
            .tool(Arc::new(LoadArtifact))
            .tool(Arc::new(ListArtifacts))
            .build()?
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
        artifact_service: Some(artifact_svc),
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

    let query = "写一首关于 Rust 编程的短俳句，并保存为 poem.txt";
    println!("**用户:** {}\n", query);
    print!("**Agent:** ");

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
