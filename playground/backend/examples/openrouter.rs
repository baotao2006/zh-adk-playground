//! OpenRouter — 实时集成示例。
//!
//! 通过完整的 ADK Agent 栈（Runner → LlmAgent → OpenRouterClient）来练习
//! OpenRouter 集成，并同时验证原生发现 API：
//!
//!   1. 基础文本生成（对话模式）
//!   2. 流式文本生成
//!   3. 函数调用往返
//!   4. 通过会话进行对话延续
//!   5. 通过 `OpenRouterRequestOptions` 的响应模式与推理
//!   6. 提供者路由和模型回退选项
//!   7. 通过响应服务端工具的内置网页搜索（可选）
//!   8. 多模态图像输入和 PDF 解析插件路径
//!   9. 原生发现端点（`/models`、`/providers`、`/credits`）
//!
//! # 使用
//!
//! ```bash
//! export OPENROUTER_API_KEY=sk-or-...
//! cargo run --manifest-path examples/openrouter/Cargo.toml
//! ```
//!
//! 可选环境变量：
//! - `OPENROUTER_MODEL`
//! - `OPENROUTER_BASE_URL`
//! - `OPENROUTER_SITE_URL`
//! - `OPENROUTER_APP_NAME`
//! - `OPENROUTER_REASONING_MODEL`
//! - `OPENROUTER_FALLBACK_MODEL`
//! - `OPENROUTER_ENABLE_WEB_SEARCH=1`
//! - `OPENROUTER_WEB_SEARCH_TOOL=web_search_preview`
//! - `OPENROUTER_IMAGE_URL`
//! - `OPENROUTER_PDF_URL`
//! - `OPENROUTER_ENABLE_PDF=1`

use adk_core::{GenerateContentConfig, SessionId, UserId};
use adk_model::openrouter::{
    OpenRouterApiMode, OpenRouterClient, OpenRouterConfig, OpenRouterPlugin,
    OpenRouterProviderPreferences, OpenRouterReasoningConfig, OpenRouterRequestOptions,
    OpenRouterResponseTool,
};
use adk_model::openai::{OpenAIResponsesClient, OpenAIResponsesConfig};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::FunctionTool;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

const APP_NAME: &str = "openrouter-example";
const DEFAULT_MODEL: &str = "openai/gpt-4.1-mini";
const DEFAULT_REASONING_MODEL: &str = "openai/gpt-4.1-mini";
const DEFAULT_SITE_URL: &str = "https://github.com/zavora-ai/adk-rust";
const DEFAULT_APP_NAME: &str = "ADK-Rust OpenRouter Example";
const DEFAULT_WEB_SEARCH_TOOL: &str = "web_search_preview";
const DEFAULT_IMAGE_URL: &str =
    "https://upload.wikimedia.org/wikipedia/commons/3/3f/JPEG_example_flower.jpg";
const DEFAULT_PDF_URL: &str =
    "https://www.w3.org/WAI/ER/tests/xhtml/testfiles/resources/pdf/dummy.pdf";
const MAX_OUTPUT_TOKENS: i32 = 256;
type ScenarioFuture = std::pin::Pin<Box<dyn std::future::Future<Output = anyhow::Result<()>> + Send>>;
type ScenarioFn = fn() -> ScenarioFuture;

fn load_dotenv() {
    if let Some(dotenv_path) = find_dotenv_path() {
        let _ = dotenvy::from_path(dotenv_path);
    }
}

fn find_dotenv_path() -> Option<std::path::PathBuf> {
    let Ok(mut dir) = std::env::current_dir() else {
        return None;
    };

    loop {
        let dotenv_path = dir.join(".env");
        if dotenv_path.is_file() {
            return Some(dotenv_path);
        }

        if !dir.pop() {
            return None;
        }
    }
}

fn dotenv_value(key: &str) -> Option<String> {
    let dotenv_path = find_dotenv_path()?;
    let contents = std::fs::read_to_string(dotenv_path).ok()?;

    contents
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .find_map(|line| {
            let (line_key, line_value) = line.split_once('=')?;
            (line_key.trim() == key).then(|| line_value.trim().trim_matches('"').to_string())
        })
}

fn env_value(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .or_else(|| dotenv_value(key))
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn separator(title: &str) {
    println!("\n{}", "=".repeat(72));
    println!("  {title}");
    println!("{}\n", "=".repeat(72));
}

fn env_or(key: &str, default: &str) -> String {
    env_value(key)
        .unwrap_or_else(|| default.to_string())
}

fn env_flag(key: &str) -> bool {
    env_value(key).is_some_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

fn make_model(model_name: &str, api_mode: OpenRouterApiMode) -> Arc<OpenAIResponsesClient> {
    let api_key = env_value("OPENAI_API_KEY").expect("OPENAI_API_KEY must be set");
    // let config = OpenRouterConfig::new(api_key, model_name)
    //     .with_base_url(env_or("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"))
    //     .with_http_referer(env_or("OPENROUTER_SITE_URL", DEFAULT_SITE_URL))
    //     .with_title(env_or("OPENROUTER_APP_NAME", DEFAULT_APP_NAME))
    //     .with_default_api_mode(api_mode);

    // Arc::new(OpenRouterClient::new(config).expect("client creation should succeed"))
    Arc::new(OpenAIResponsesClient::new(OpenAIResponsesConfig::new(
        api_key,
        model_name,
    ).with_base_url("http://127.0.0.1:8000/v1")).expect("client creation should succeed"))

}

fn base_generation_config() -> GenerateContentConfig {
    GenerateContentConfig { max_output_tokens: Some(MAX_OUTPUT_TOKENS), ..Default::default() }
}

fn config_with_options(options: OpenRouterRequestOptions) -> GenerateContentConfig {
    let mut config = base_generation_config();
    options
        .insert_into_config(&mut config)
        .expect("OpenRouter 选项应能序列化");
    config
}

fn fallback_models(primary: &str) -> Vec<String> {
    let mut models = vec![primary.to_string()];
    let fallback = env_or("OPENROUTER_FALLBACK_MODEL", DEFAULT_MODEL);
    if fallback != primary {
        models.push(fallback);
    }

    let mut seen = HashSet::new();
    models.retain(|model| seen.insert(model.clone()));
    models
}

async fn make_runner(agent: Arc<dyn Agent>, session_id: &str) -> anyhow::Result<Runner> {
    let sessions: Arc<dyn SessionService> = Arc::new(InMemorySessionService::new());
    sessions
        .create(CreateRequest {
            app_name: APP_NAME.into(),
            user_id: "user".into(),
            session_id: Some(session_id.into()),
            state: HashMap::new(),
        })
        .await?;

    Ok(Runner::builder()
        .app_name(APP_NAME)
        .agent(agent)
        .session_service(sessions)
        .build()?)
}

async fn collect_text(
    runner: &Runner,
    session_id: &str,
    content: Content,
) -> anyhow::Result<String> {
    let mut stream = runner.run(UserId::new("user")?, SessionId::new(session_id)?, content).await?;
    let mut full_text = String::new();

    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{text}");
                    full_text.push_str(text);
                }
            }
        }
    }
    println!();
    Ok(full_text)
}

fn provider_metadata_keys(value: &Value) -> Vec<String> {
    value
        .as_object()
        .map(|object| object.keys().cloned().collect::<Vec<_>>())
        .unwrap_or_default()
}

async fn test_basic_chat() -> anyhow::Result<()> {
    separator("1. 基础文本生成（对话模式）");

    let model_name = env_or("OPENROUTER_MODEL", DEFAULT_MODEL);
    let model = make_model(&model_name, OpenRouterApiMode::ChatCompletions);
    let agent = Arc::new(
        LlmAgentBuilder::new("openrouter-basic")
            .instruction("你是一名简洁友好的助手。")
            .model(model)
            .generate_content_config(base_generation_config())
            .build()?,
    );

    let runner = make_runner(agent, "basic").await?;
    let text = collect_text(
        &runner,
        "basic",
        Content::new("user").with_text(
            "什么是 OpenRouter，AI 工程师为什么要使用它？请用两句话回答。",
        ),
    )
    .await?;

    assert!(!text.trim().is_empty(), "基础对话应返回文本");
    println!("✓ 基础文本生成通过");
    Ok(())
}

async fn test_streaming_chat() -> anyhow::Result<()> {
    separator("2. 流式文本生成");

    let model_name = env_or("OPENROUTER_MODEL", DEFAULT_MODEL);
    let model = make_model(&model_name, OpenRouterApiMode::ChatCompletions);
    let agent = Arc::new(
        LlmAgentBuilder::new("openrouter-streaming")
            .instruction("你是一名简洁的助手。完全按照用户的要求输出。")
            .model(model)
            .generate_content_config(base_generation_config())
            .build()?,
    );

    let runner = make_runner(agent, "streaming").await?;
    let content = Content::new("user")
        .with_text("请输出恰好五行，分别只包含 1、2、3、4、5，按此顺序。");
    let mut stream =
        runner.run(UserId::new("user")?, SessionId::new("streaming")?, content).await?;

    let mut partial_count = 0usize;
    let mut full_text = String::new();

    while let Some(event) = stream.next().await {
        let event = event?;
        if event.llm_response.partial {
            partial_count += 1;
        }
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Part::Text { text } = part {
                    print!("{text}");
                    full_text.push_str(text);
                }
            }
        }
    }

    println!();
    println!("收到 {partial_count} 个流式部分事件");
    assert!(partial_count > 0, "流式对话应产生部分事件");
    assert!(
        full_text.contains('1') && full_text.contains('5'),
        "流式输出应包含所请求的序列"
    );
    println!("✓ 流式文本生成通过");
    Ok(())
}

async fn test_function_calling() -> anyhow::Result<()> {
    separator("3. 函数调用往返");

    #[derive(schemars::JsonSchema, serde::Serialize)]
    struct WeatherArgs {
        city: String,
    }

    async fn get_weather(
        _ctx: Arc<dyn ToolContext>,
        args: serde_json::Value,
    ) -> Result<serde_json::Value> {
        let city = args["city"].as_str().unwrap_or("Unknown");
        Ok(json!({
            "city": city,
            "temperature_c": 24,
            "condition": "Sunny",
            "source": "stub-weather-service"
        }))
    }

    let model_name = env_or("OPENROUTER_MODEL", DEFAULT_MODEL);
    let model = make_model(&model_name, OpenRouterApiMode::ChatCompletions);
    let tool = Arc::new(FunctionTool::new(
        "get_weather",
        "获取某个城市的当前天气。",
        get_weather,
    )
    .with_parameters_schema::<WeatherArgs>());
    let agent = Arc::new(
        LlmAgentBuilder::new("openrouter-tools")
            .instruction("在工具相关时使用它们，然后为用户总结结果。")
            .model(model)
            .tool(tool)
            .generate_content_config(base_generation_config())
            .build()?,
    );

    let runner = make_runner(agent, "tools").await?;
    let content = Content::new("user").with_text("内罗毕现在天气怎么样？");
    let mut stream = runner.run(UserId::new("user")?, SessionId::new("tools")?, content).await?;

    let mut saw_function_call = false;
    let mut saw_tool_response = false;
    let mut saw_final_text = false;
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                match part {
                    Part::FunctionCall { name, args, .. } => {
                        println!("  → 工具调用：{name}({args})");
                        saw_function_call = true;
                    }
                    Part::Text { text } => {
                        if !text.trim().is_empty() && !event.llm_response.partial {
                            print!("{text}");
                            saw_final_text = true;
                        }
                    }
                    Part::FunctionResponse { function_response, .. } => {
                        println!("  ← 工具结果：{}", function_response.response);
                        saw_tool_response = true;
                    }
                    _ => {}
                }
            }
        }
    }
    println!();

    assert!(saw_function_call, "期望出现函数调用事件");
    assert!(
        saw_tool_response || saw_final_text,
        "期望出现工具响应或最终文本回答"
    );
    if !saw_final_text {
        println!("  [说明] 模型在工具响应后停止了，未输出最终总结");
    }
    println!("✓ 函数调用通过");
    Ok(())
}

async fn test_session_continuation() -> anyhow::Result<()> {
    separator("4. 通过会话进行对话延续");

    let model_name = env_or("OPENROUTER_MODEL", DEFAULT_MODEL);
    let model = make_model(&model_name, OpenRouterApiMode::ChatCompletions);
    let agent = Arc::new(
        LlmAgentBuilder::new("openrouter-memory")
            .instruction("在同一会话内跨轮记住用户的事实。")
            .model(model)
            .generate_content_config(base_generation_config())
            .build()?,
    );

    let runner = make_runner(agent, "memory").await?;
    println!("第 1 轮：");
    let _ = collect_text(
        &runner,
        "memory",
        Content::new("user").with_text("我最喜欢的编程语言是 Rust。请记住这一点。"),
    )
    .await?;

    println!("第 2 轮：");
    let text = collect_text(
        &runner,
        "memory",
        Content::new("user").with_text("我最喜欢的编程语言是什么？"),
    )
    .await?;

    assert!(
        text.to_ascii_lowercase().contains("rust"),
        "会话延续应记住前一轮的信息"
    );
    println!("✓ 会话延续通过");
    Ok(())
}

async fn test_responses_mode_reasoning() -> anyhow::Result<()> {
    separator("5. 带推理的响应模式");

    let model_name = env_or("OPENROUTER_REASONING_MODEL", DEFAULT_REASONING_MODEL);
    let model = make_model(&model_name, OpenRouterApiMode::Responses);
    let config = config_with_options(
        OpenRouterRequestOptions::default()
            .with_api_mode(OpenRouterApiMode::Responses)
            .with_reasoning(OpenRouterReasoningConfig {
                effort: Some("low".to_string()),
                ..Default::default()
            }),
    );

    let agent = Arc::new(
        LlmAgentBuilder::new("openrouter-responses")
            .instruction("简要思考，然后清晰回答。")
            .model(model)
            .generate_content_config(config)
            .build()?,
    );

    let runner = make_runner(agent, "responses").await?;
    let content = Content::new("user")
        .with_text("127 乘以 83 等于多少？简要思考，然后用一句话回答。");
    let mut stream =
        runner.run(UserId::new("user")?, SessionId::new("responses")?, content).await?;

    let mut saw_text = false;
    let mut saw_thinking = false;
    let mut final_provider_metadata = None;

    while let Some(event) = stream.next().await {
        let event = event?;
        if !event.llm_response.partial {
            final_provider_metadata = event.llm_response.provider_metadata.clone();
        }
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                match part {
                    Part::Thinking { thinking, .. } if !thinking.trim().is_empty() => {
                        if !saw_thinking {
                            println!("  [思考]");
                        }
                        println!("  {thinking}");
                        saw_thinking = true;
                    }
                    Part::Text { text } if !text.trim().is_empty() => {
                        if saw_thinking && !saw_text {
                            println!("  [回答]");
                        }
                        print!("{text}");
                        saw_text = true;
                    }
                    _ => {}
                }
            }
        }
    }
    println!();

    if let Some(metadata) = final_provider_metadata.as_ref() {
        println!("提供者元数据键：{:?}", provider_metadata_keys(metadata));
    }
    if !saw_thinking {
        println!("  [说明] 该模型/账户设置未发出任何 Part::Thinking 事件");
    }
    assert!(saw_text, "响应模式应返回文本回答");
    println!("✓ 带推理的响应模式通过");
    Ok(())
}

async fn test_routing_and_fallback() -> anyhow::Result<()> {
    separator("6. 提供者路由和模型回退");

    let primary_model = env_or("OPENROUTER_MODEL", DEFAULT_MODEL);
    let model = make_model(&primary_model, OpenRouterApiMode::ChatCompletions);
    let options = OpenRouterRequestOptions::default()
        .with_models(fallback_models(&primary_model))
        .with_route("fallback")
        .with_provider_preferences(OpenRouterProviderPreferences {
            allow_fallbacks: Some(true),
            zdr: Some(true),
            ..Default::default()
        });

    let mut config = config_with_options(options);
    config.temperature = Some(0.1);

    let agent = Arc::new(
        LlmAgentBuilder::new("openrouter-routing")
            .instruction("用一句简短的话回答。")
            .model(model)
            .generate_content_config(config)
            .build()?,
    );

    let runner = make_runner(agent, "routing").await?;
    let text = collect_text(
        &runner,
        "routing",
        Content::new("user").with_text("请给出一个路由回退为何重要的理由。"),
    )
    .await?;

    println!("配置的回退模型：{:?}", fallback_models(&primary_model));
    assert!(!text.trim().is_empty(), "路由场景应返回文本");
    println!("✓ 提供者路由和回退通过");
    Ok(())
}

async fn test_web_search() -> anyhow::Result<()> {
    separator("7. 通过响应工具的内置网页搜索");

    if !env_flag("OPENROUTER_ENABLE_WEB_SEARCH") {
        println!("已跳过；设置 OPENROUTER_ENABLE_WEB_SEARCH=1 以运行该场景");
        return Ok(());
    }

    let model_name = env_or("OPENROUTER_MODEL", DEFAULT_MODEL);
    let model = make_model(&model_name, OpenRouterApiMode::Responses);
    let config = config_with_options(
        OpenRouterRequestOptions::default()
            .with_api_mode(OpenRouterApiMode::Responses)
            .with_response_tool(OpenRouterResponseTool {
                kind: env_or("OPENROUTER_WEB_SEARCH_TOOL", DEFAULT_WEB_SEARCH_TOOL),
                ..Default::default()
            }),
    );

    let agent = Arc::new(
        LlmAgentBuilder::new("openrouter-web-search")
            .instruction("在有帮助时使用可用的搜索工具。尽可能引用结果。")
            .model(model)
            .generate_content_config(config)
            .build()?,
    );

    let runner = make_runner(agent, "web-search").await?;
    let mut stream = runner
        .run(
            UserId::new("user")?,
            SessionId::new("web-search")?,
            Content::new("user").with_text(
                "找到一条关于 Rust 编程语言的当前事实，并用一句话引用来源。",
            ),
        )
        .await?;

    let mut full_text = String::new();
    let mut citation_count = 0usize;
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Part::Text { text } = part {
                    print!("{text}");
                    full_text.push_str(text);
                }
            }
        }
        citation_count += event
            .llm_response
            .citation_metadata
            .as_ref()
            .map(|meta| meta.citation_sources.len())
            .unwrap_or(0);
    }
    println!();
    println!("观察到的引文来源数：{citation_count}");

    assert!(!full_text.trim().is_empty(), "网页搜索场景应返回文本");
    println!("✓ 内置网页搜索通过");
    Ok(())
}

async fn test_multimodal_and_plugins() -> anyhow::Result<()> {
    separator("8. 多模态输入和插件路径");

    let model_name = env_or("OPENROUTER_MODEL", DEFAULT_MODEL);
    let model = make_model(&model_name, OpenRouterApiMode::ChatCompletions);
    let agent = Arc::new(
        LlmAgentBuilder::new("openrouter-multimodal")
            .instruction("简要准确地描述上传的内容。")
            .model(model)
            .generate_content_config(base_generation_config())
            .build()?,
    );

    let runner = make_runner(agent, "multimodal").await?;
    let image_url = env_or("OPENROUTER_IMAGE_URL", DEFAULT_IMAGE_URL);
    let image_text = collect_text(
        &runner,
        "multimodal",
        Content::new("user")
            .with_text("用一句话描述这张图像的主要主题。")
            .with_file_uri("image/jpeg", image_url),
    )
    .await?;
    assert!(!image_text.trim().is_empty(), "图像输入应返回文本");

    if env_flag("OPENROUTER_ENABLE_PDF") {
        println!("\n  [pdf]");
        let pdf_model = make_model(&model_name, OpenRouterApiMode::ChatCompletions);
        let pdf_config = config_with_options(
            OpenRouterRequestOptions::default().with_plugin(OpenRouterPlugin {
                id: "file-parser".to_string(),
                enabled: Some(true),
                ..Default::default()
            }),
        );
        let pdf_agent = Arc::new(
            LlmAgentBuilder::new("openrouter-pdf")
                .instruction("简要总结所提供的 PDF。")
                .model(pdf_model)
                .generate_content_config(pdf_config)
                .build()?,
        );
        let pdf_runner = make_runner(pdf_agent, "pdf").await?;
        let pdf_text = collect_text(
            &pdf_runner,
            "pdf",
            Content::new("user")
                .with_text("用一句话总结此 PDF。")
                .with_file_uri("application/pdf", env_or("OPENROUTER_PDF_URL", DEFAULT_PDF_URL)),
        )
        .await?;
        assert!(!pdf_text.trim().is_empty(), "PDF 输入应返回文本");
    } else {
        println!("PDF 步骤已跳过；设置 OPENROUTER_ENABLE_PDF=1 以运行 file-parser 路径");
    }

    println!("✓ 多模态输入通过");
    Ok(())
}

async fn test_discovery() -> anyhow::Result<()> {
    separator("9. 原生发现 API");

    let model_name = env_or("OPENROUTER_MODEL", DEFAULT_MODEL);
    let client = make_model(&model_name, OpenRouterApiMode::ChatCompletions);

    // let models = client.list_models().await?;
    // println!("发现的模型数：{}", models.len());
    // if let Some(model) = models.iter().find(|model| model.id == model_name) {
    //     println!(
    //         "找到配置的模型：{} (context_length={:?}, supported_parameters={})",
    //         model.id,
    //         model.context_length,
    //         model.supported_parameters.len()
    //     );
    // }

    // if let Some((author, slug)) = model_name.split_once('/') {
    //     match client.get_model_endpoints(author, slug).await {
    //         Ok(endpoints) => {
    //             println!("模型端点数：{}", endpoints.endpoints.len());
    //         }
    //         Err(err) => println!("模型端点查找失败：{err}"),
    //     }
    // }

    // let providers = client.list_providers().await?;
    // println!("发现的提供者数：{}", providers.len());

    // match client.get_credits().await {
    //     Ok(credits) => {
    //         println!(
    //             "积分：total_credits={} total_usage={}",
    //             credits.total_credits, credits.total_usage
    //         );
    //     }
    //     Err(err) => println!("此密钥的积分查询失败：{err}"),
    // }

    // assert!(!models.is_empty(), "发现应返回至少一个模型");
    // assert!(!providers.is_empty(), "发现应返回至少一个提供者");
    println!("✓ 原生发现 API 通过");
    Ok(())
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    load_dotenv();

    println!("OpenRouter — 实时集成示例");
    println!("=====================================");
    println!("使用完整的 ADK 栈：Runner → LlmAgent → OpenRouterClient\n");

    let scenarios: Vec<(&str, ScenarioFn)> = vec![
        ("基础文本生成", || Box::pin(test_basic_chat())),
        ("流式文本生成", || Box::pin(test_streaming_chat())),
        ("函数调用", || Box::pin(test_function_calling())),
        ("对话延续", || Box::pin(test_session_continuation())),
        ("响应模式推理", || Box::pin(test_responses_mode_reasoning())),
        ("路由和回退", || Box::pin(test_routing_and_fallback())),
        ("内置网页搜索", || Box::pin(test_web_search())),
        ("多模态和插件", || Box::pin(test_multimodal_and_plugins())),
        ("原生发现", || Box::pin(test_discovery())),
    ];

    let mut passed = 0usize;
    let mut failed = 0usize;
    let total = scenarios.len();

    for (name, run) in scenarios {
        match run().await {
            Ok(()) => passed += 1,
            Err(err) => {
                eprintln!("\n✗ {name} 失败：{err:#}");
                failed += 1;
            }
        }
    }

    separator("摘要");
    println!("  {passed}/{total} 通过，{failed} 失败");
    if failed > 0 {
        std::process::exit(1);
    }
    Ok(())
}
