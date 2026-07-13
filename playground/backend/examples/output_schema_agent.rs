//! 输出模式 Agent 示例
//!
//! 演示在 LlmAgent 上使用 Gemini 进行 **输出模式强制**。
//! Agent 配置了 `output_type::<T>()`，使其生成与 Rust 类型匹配的结构化
//! JSON，并使用 `extract_typed::<T>()` 将响应反序列化为强类型结构体。
//!
//! 场景：
//!   1. MovieReview — 请求结构化的电影评论
//!   2. Recipe — 请求结构化的食谱
//!
//! 运行时需要 `GOOGLE_API_KEY`。如果没有设置，示例会打印说明并优雅退出。
//!
//! # 使用
//!
//! ```bash
//! export GOOGLE_API_KEY=your-key-here
//! cargo run --manifest-path examples/output_schema_agent/Cargo.toml
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use adk_agent::{LlmAgentBuilder, extract_typed};
use adk_core::{Agent, Content, Event, RunConfig, SessionId, StreamingMode, UserId};
// use adk_model::GeminiModel;
use adk_runner::Runner;
use adk_session::{CreateRequest, InMemorySessionService, SessionService};
use futures::StreamExt;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use tracing_subscriber::EnvFilter;

// ─── 输出模式类型 ─────────────────────────────────────────────────────

/// 结构化的电影评论，包含评分、摘要、优点和缺点。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
struct MovieReview {
    /// 被评论的电影标题。
    title: String,
    /// 10 分制评分（1-10）。
    rating: u8,
    /// 电影简要摘要（1-3 句话）。
    summary: String,
    /// 电影的积极方面列表。
    pros: Vec<String>,
    /// 负面方面或批评列表。
    cons: Vec<String>,
}

/// 结构化的食谱，包含配料、步骤和时间信息。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
struct Recipe {
    /// 菜肴名称。
    name: String,
    /// 配料列表，含数量。
    ingredients: Vec<String>,
    /// 分步烹饪说明。
    steps: Vec<String>,
    /// 预计准备时间（分钟）。
    prep_time_minutes: u32,
    /// 预计烹饪时间（分钟）。
    cook_time_minutes: u32,
    /// 此食谱的份数。
    servings: u32,
}

// ─── 常量 ───────────────────────────────────────────────────────────────

const APP_NAME: &str = "output-schema-agent";
const USER_ID: &str = "demo-user";
const MODEL_NAME: &str = "gemini-2.5-flash";

// ─── Schema 辅助工具 ──────────────────────────────────────────────────────────

/// 从 JSON Schema 值中移除 Gemini API 拒绝的字段。
/// API 不接受 `$schema`、根级别的 `title`，以及 `schemars` 生成的某些元数据字段。
fn clean_schema_for_gemini(schema: &mut serde_json::Value) {
    if let Some(obj) = schema.as_object_mut() {
        obj.remove("$schema");
        obj.remove("title");
        // 递归清理嵌套 schema
        if let Some(props) = obj.get_mut("properties") {
            if let Some(props_obj) = props.as_object_mut() {
                for value in props_obj.values_mut() {
                    clean_schema_for_gemini(value);
                }
            }
        }
        if let Some(items) = obj.get_mut("items") {
            clean_schema_for_gemini(items);
        }
    }
}

/// 从实现了 `JsonSchema` 的类型生成兼容 Gemini 的 JSON schema。
fn gemini_schema<T: JsonSchema>() -> serde_json::Value {
    let schema = schemars::schema_for!(T);
    let mut value = serde_json::to_value(schema).expect("schema 序列化不会失败");
    clean_schema_for_gemini(&mut value);
    value
}

// ─── 辅助工具 ─────────────────────────────────────────────────────────────────

fn api_key() -> Option<String> {
    std::env::var("GOOGLE_API_KEY")
        .ok()
        .or_else(|| std::env::var("GEMINI_API_KEY").ok())
        .filter(|key| !key.trim().is_empty())
}

fn print_banner() {
    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║        输出模式 Agent — 结构化 LLM 响应                      ║");
    println!("║                                                              ║");
    println!("║  演示：output_type::<T>()，extract_typed::<T>()              ║");
    println!("║  模型：Gemini 2.5 Flash                                      ║");
    println!("╚══════════════════════════════════════════════════════════════╝");
    println!();
}

fn print_section(title: &str) {
    println!("\n┌─────────────────────────────────────────────────────────────┐");
    println!("│ {title:<60}│");
    println!("└─────────────────────────────────────────────────────────────┘");
}

/// 为给定的 agent 构建 Runner 并创建会话。
/// 使用 `StreamingMode::None`，因此每个 LLM 响应以单个完整事件到达
/// （`extract_typed` 正确工作需要此模式）。
async fn make_runner(agent: Arc<dyn Agent>, session_id: &str) -> anyhow::Result<Runner> {
    let sessions: Arc<dyn SessionService> = Arc::new(InMemorySessionService::new());
    sessions
        .create(CreateRequest {
            app_name: APP_NAME.into(),
            user_id: USER_ID.into(),
            session_id: Some(session_id.into()),
            state: HashMap::new(),
        })
        .await?;

    let run_config = RunConfig::builder()
        .streaming_mode(StreamingMode::None)
        .build();

    Ok(Runner::builder()
        .app_name(APP_NAME)
        .agent(agent)
        .session_service(sessions)
        .run_config(run_config)
        .build()?)
}

/// 运行单轮对话并收集所有事件。
async fn run_and_collect(
    runner: &Runner,
    session_id: &str,
    prompt: &str,
) -> anyhow::Result<Vec<Event>> {
    println!("  👤 提示：\"{prompt}\"");
    println!("  ⏳ 正在等待结构化响应...\n");

    let mut stream = runner
        .run(
            UserId::new(USER_ID)?,
            SessionId::new(session_id)?,
            Content::new("user").with_text(prompt),
        )
        .await?;

    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event?);
    }

    Ok(events)
}

// ─── 场景 1：电影评论 ────────────────────────────────────────────────

async fn scenario_movie_review(api_key: &str) -> anyhow::Result<()> {
    print_section("场景 1：结构化电影评论");

    println!("  📋 Schema：MovieReview {{ title, rating, summary, pros, cons }}");
    println!();

    // let model = Arc::new(GeminiModel::new(api_key, MODEL_NAME)?);
    let model = Arc::new(adk_model::deepseek::DeepSeekClient::new(
        adk_model::deepseek::DeepSeekConfig::v4_flash(api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("movie-reviewer")
            .model(model)
            .instruction(
                "你是一名专业影评人。当被要求评论电影时，请提供结构化的评论，\
                 包含标题、评分（1-10）、简要摘要、优点列表和缺点列表。\
                 做到简洁但有洞察力。",
            )
            .output_schema(gemini_schema::<MovieReview>())
            .build()?,
    );

    let runner = make_runner(agent, "movie-review").await?;
    let events =
        run_and_collect(&runner, "movie-review", "请为电影《盗梦空间》写一篇评论").await?;

    // 提取类型化响应
    match extract_typed::<MovieReview>(&events) {
        Ok(review) => {
            println!("  ✅ 成功提取 MovieReview：");
            println!("  ───────────────────────────────────────");
            println!("  🎬 标题：   {}", review.title);
            println!("  ⭐ 评分：  {}/10", review.rating);
            println!("  📝 摘要： {}", review.summary);
            println!("  👍 优点：");
            for pro in &review.pros {
                println!("     • {pro}");
            }
            println!("  👎 缺点：");
            for con in &review.cons {
                println!("     • {con}");
            }
            println!();
        }
        Err(e) => {
            println!("  ❌ 提取类型化响应失败：{e}");
            println!("  （模型可能未返回符合 schema 的有效 JSON）");
            println!();
        }
    }

    Ok(())
}

// ─── 场景 2：食谱 ──────────────────────────────────────────────────────

async fn scenario_recipe(api_key: &str) -> anyhow::Result<()> {
    print_section("场景 2：结构化食谱");

    println!("  📋 Schema：Recipe {{ name, ingredients, steps, prep_time_minutes, ... }}");
    println!();

    // let model = Arc::new(GeminiModel::new(api_key, MODEL_NAME)?);
    let model = Arc::new(adk_model::deepseek::DeepSeekClient::new(
        adk_model::deepseek::DeepSeekConfig::v4_flash(api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("recipe-generator")
            .model(model)
            .instruction(
                "你是一名专业厨师。当被要求提供食谱时，请提供结构化输出，\
                 包含菜肴名称、带数量的配料列表、分步说明、准备时间、\
                 烹饪时间和份数。确保测量精确。",
            )
            .output_schema(gemini_schema::<Recipe>())
            .build()?,
    );

    let runner = make_runner(agent, "recipe").await?;
    let events = run_and_collect(
        &runner,
        "recipe",
        "给我一份巧克力曲奇饼干的食谱",
    )
    .await?;

    // 提取类型化响应
    match extract_typed::<Recipe>(&events) {
        Ok(recipe) => {
            println!("  ✅ 成功提取 Recipe：");
            println!("  ───────────────────────────────────────");
            println!("  🍽️  名称：      {}", recipe.name);
            println!("  ⏱️  准备时间： {} 分钟", recipe.prep_time_minutes);
            println!("  🔥 烹饪时间： {} 分钟", recipe.cook_time_minutes);
            println!("  🍽️  份数：      {}", recipe.servings);
            println!();
            println!("  📦 配料：");
            for ingredient in &recipe.ingredients {
                println!("     • {ingredient}");
            }
            println!();
            println!("  📖 步骤：");
            for (i, step) in recipe.steps.iter().enumerate() {
                println!("     {}. {step}", i + 1);
            }
            println!();
        }
        Err(e) => {
            println!("  ❌ 提取类型化响应失败：{e}");
            println!("  （模型可能未返回符合 schema 的有效 JSON）");
            println!();
        }
    }

    Ok(())
}

// ─── 入口点 ─────────────────────────────────────────────────────────────

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    // tracing_subscriber::fmt()
    //     .with_env_filter(
    //         EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn")),
    //     )
    //     .init();

    print_banner();

    let Some(key) = api_key() else {
        println!("⚠️  未找到 API 密钥。");
        println!();
        println!("此示例需要 Google API 密钥以调用 Gemini。");
        println!("请设置以下环境变量之一：");
        println!();
        println!("  export GOOGLE_API_KEY=your-key-here");
        println!("  export GEMINI_API_KEY=your-key-here");
        println!();
        println!("然后重新运行：");
        println!("  cargo run --manifest-path examples/output_schema_agent/Cargo.toml");
        return Ok(());
    };

    println!("🔑 检测到 API 密钥。使用模型：{MODEL_NAME}");

    scenario_movie_review(&key).await?;
    scenario_recipe(&key).await?;

    print_section("完成");
    println!("  所有场景已成功执行。");
    println!("  输出模式确保 LLM 生成有效、可解析的 JSON。");
    println!();

    Ok(())
}
