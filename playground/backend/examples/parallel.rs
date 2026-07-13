use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use std::collections::HashMap;
use std::sync::Arc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key = std::env::var("GOOGLE_API_KEY")?;
    let model = Arc::new(adk_model::deepseek::DeepSeekClient::new(
        adk_model::deepseek::DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let technical = Arc::new(
        LlmAgentBuilder::new("technical_analyst")
            .instruction("从技术角度分析。具体说明实现细节。")
            // .model(Arc::new(GeminiModel::new(
            //     &api_key,
            //     "gemini-3.1-flash-lite-preview",
            // )?))
            .model(model.clone())
            .build()?,
    ) as Arc<dyn Agent>;

    let business = Arc::new(
        LlmAgentBuilder::new("business_analyst")
            .instruction("从商业/市场角度分析。关注 ROI 和策略。")
            // .model(Arc::new(GeminiModel::new(
            //     &api_key,
            //     "gemini-3.1-flash-lite-preview",
            // )?))
            .model(model.clone())
            .build()?,
    ) as Arc<dyn Agent>;

    let user_exp = Arc::new(
        LlmAgentBuilder::new("ux_analyst")
            .instruction("从用户体验角度分析。关注可用性。")
            // .model(Arc::new(GeminiModel::new(
            //     &api_key,
            //     "gemini-3.1-flash-lite-preview",
            // )?))
            .model(model)
            .build()?,
    ) as Arc<dyn Agent>;

    // 三个同时运行，结果合并
    let parallel = Arc::new(ParallelAgent::new(
        "multi_perspective_analysis",
        vec![technical, business, user_exp],
    ));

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
        agent: parallel,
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

    println!("3 位分析师正在并行运行...\n");
    let message =
        Content::new("user").with_text("初创公司是否应该为其 Web 应用采用 WebAssembly？");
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
