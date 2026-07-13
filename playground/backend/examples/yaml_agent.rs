//! # YAML Agent 定义示例
//!
//! 演示 ADK-Rust v0.8.0 的 YAML Agent 定义加载功能。
//!
//! ## 展示内容
//! - 使用 `AgentConfigLoader::load_file()` 从单个 YAML 文件加载智能体
//! - 使用 `AgentConfigLoader::load_directory()` 加载包含交叉引用的智能体目录
//! - 对格式错误的 YAML 定义进行验证错误处理
//! - 为加载器创建自定义 `ModelFactory` 和 `ToolRegistry`
//!
//! ## 前置条件
//! - 设置 `GOOGLE_API_KEY` 环境变量（用于 Gemini 模型创建）
//!
//! ## 运行
//! ```bash
//! cargo run --manifest-path examples/yaml_agent/Cargo.toml
//! ```

use std::path::Path;
use std::sync::Arc;

use adk_core::{Llm, Tool, ToolRegistry};
// use adk_model::GeminiModel;
use adk_server::yaml_agent::{AgentConfigLoader, ModelFactory};
use async_trait::async_trait;
use tracing_subscriber::EnvFilter;

// ----------------------------------------------
// 助手：需要一个带有描述性错误的环境变量
// ----------------------------------------------

fn require_env(name: &str) -> anyhow::Result<String> {
    std::env::var(name).map_err(|_| {
        anyhow::anyhow!(
            "缺少必需的环境变量：{name}\n\
             请在 .env 文件中设置或在 shell 中导出。\n\
             查看 .env.example 了解所有必需的变量。"
        )
    })
}

// -----------------------------------------------------
// ModelFactory：根据 provider + model_id 创建 LLM 实例
// ------------------------------------------------------

/// 一个简单的模型工厂，使用环境中的 API 密钥创建 Gemini 模型。
/// 在生产应用中，你会在此处支持多个提供商。
struct EnvModelFactory {
    api_key: String,
}

#[async_trait]
impl ModelFactory for EnvModelFactory {
    async fn create_model(
        &self,
        provider: &str,
        model_id: &str,
    ) -> adk_core::Result<Arc<dyn Llm>> {
        match provider {
            "gemini" => {
                // let model = GeminiModel::new(&self.api_key, model_id).map_err(|e| {
                //     adk_core::AdkError::config(format!(
                //         "创建 Gemini 模型 '{model_id}' 失败：{e}"
                //     ))
                // })?;
                let model = adk_model::deepseek::DeepSeekClient::new(
                    adk_model::deepseek::DeepSeekConfig::v4_flash(&self.api_key)
                        .with_base_url("http://127.0.0.1:8000/v1")
                        .with_max_tokens(4096),
                )?;
                Ok(Arc::new(model))
            }
            other => Err(adk_core::AdkError::config(format!(
                "不支持的模型提供商 '{other}'。此示例仅支持 'gemini'。"
            ))),
        }
    }
}

// -----------------------------------------------
// ToolRegistry：此示例的空注册表（无自定义工具）
// -----------------------------------------------

/// 一个空的工具注册表——此示例不注册任何自定义工具。
/// `agents/` 中的 YAML Agent 定义没有引用工具，因此
/// 空注册表就足够了。
struct EmptyToolRegistry;

impl ToolRegistry for EmptyToolRegistry {
    fn resolve(&self, _tool_name: &str) -> Option<Arc<dyn Tool>> {
        None
    }

    fn available_tools(&self) -> Vec<String> {
        vec![]
    }
}

// --------------------------------
// Main
// --------------------------------

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // --- Environment Setup ---
    dotenvy::dotenv().ok();
    // tracing_subscriber::fmt()
    //     .with_env_filter(
    //         EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
    //     )
    //     .init();

    println!("╔══════════════════════════════════════════╗");
    println!("║  YAML Agent 定义 — ADK-Rust v0.8.0        ║");
    println!("╚══════════════════════════════════════════╝\n");

    // 从环境中读取 API 密钥。ModelFactory 使用它
    // 在加载 YAML 定义时创建 Gemini 模型实例。
    let api_key = require_env("GOOGLE_API_KEY")?;

    // 创建加载器所需的模型工厂和工具注册表。
    let model_factory: Arc<dyn ModelFactory> = Arc::new(EnvModelFactory { api_key });
    let tool_registry: Arc<dyn ToolRegistry> = Arc::new(EmptyToolRegistry);

    // 构造加载器——它按名称缓存智能体，以便子智能体
    // 的交叉引用可以在多个文件中解析。
    let loader = AgentConfigLoader::new(tool_registry, model_factory);

    // ------------------------------------
    // 第 1 节：加载单个 YAML 文件
    // -------------------------------------
    println!("── 第 1 节：加载单个 YAML 文件 ─────────────────────\n");

    // let researcher_path = Path::new("examples/yaml_agent/agents/researcher.yaml");
    let researcher_path = std::env::home_dir().unwrap().join("uz2026/adk-rust/examples/yaml_agent/agents/researcher.yaml");
    let researcher_path = researcher_path.to_str().unwrap(); 
    let researcher_path = Path::new(researcher_path);
    let researcher = loader.load_file(researcher_path).await?;

    println!("  已加载智能体：{}", researcher.name());
    println!("  描述：{}", researcher.description());
    println!("  子智能体数：{}", researcher.sub_agents().len());
    println!();

    // --------------------------------------
    // 第 2 节：加载包含父/子智能体交叉引用的目录
    // ---------------------------------------
    println!("── 第 2 节：加载包含交叉引用的目录 ────────\n");

    // load_directory() 读取所有 .yaml/.yml 文件，解析子智能体
    // 引用（assistant.yaml 引用 researcher），并按依赖顺序返回
    // 所有智能体。
    // let agents_dir = Path::new("examples/yaml_agent/agents");
    let agents_dir = std::env::home_dir().unwrap().join("uz2026/adk-rust/examples/yaml_agent/agents");
    let agents_dir = agents_dir.to_str().unwrap(); 
    let agents_dir = Path::new(agents_dir);
    let agents = loader.load_directory(agents_dir).await?;

    println!("  从目录加载了 {} 个智能体：\n", agents.len());
    for agent in &agents {
        let sub_names: Vec<&str> = agent.sub_agents().iter().map(|a| a.name()).collect();
        println!("    • {} — {}", agent.name(), agent.description());
        if !sub_names.is_empty() {
            println!("      子智能体：{}", sub_names.join(", "));
        }
    }
    println!();

    // --------------------------------
    // 第 3 节：验证错误处理
    // --------------------------------
    println!("── 第 3 节：验证错误处理 ───────────────────\n");

    // 演示加载格式错误的 YAML 字符串时的情况。
    // 我们写入一个包含无效定义的临时文件（缺少
    // 必需的 'model' 字段）并尝试加载它。
    let temp_dir = tempfile::tempdir()?;
    let bad_yaml = "name: broken_agent\ndescription: missing model field\n";
    let bad_path = temp_dir.path().join("bad_agent.yaml");
    tokio::fs::write(&bad_path, bad_yaml).await?;

    match loader.load_file(&bad_path).await {
        Ok(_) => println!("  （意外成功）"),
        Err(e) => {
            println!("  预期的验证错误：");
            println!("  {e}\n");
        }
    }

    // 同时演示无效的温度值
    let bad_temp_yaml = r#"
name: bad_temp_agent
model:
  provider: gemini
  model_id: gemini-2.0-flash
  temperature: 5.0
"#;
    let bad_temp_path = temp_dir.path().join("bad_temp.yaml");
    tokio::fs::write(&bad_temp_path, bad_temp_yaml).await?;

    match loader.load_file(&bad_temp_path).await {
        Ok(_) => println!("  （意外成功）"),
        Err(e) => {
            println!("  预期的温度验证错误：");
            println!("  {e}\n");
        }
    }

    println!("✅ YAML Agent 定义示例成功完成。");
    Ok(())
}
