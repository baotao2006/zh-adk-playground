//! 多模态函数响应 —— 从工具中返回图像。
//!
//! 演示多模态函数响应能力：工具返回二进制数据（PNG 图像）以及 JSON 负载。
//! Gemini 模型通过 `functionResponse` 线缆对象同时接收结构化数据和图像，
//! 然后根据视觉内容进行推理并生成回复。
//!
//! 工具通过在 JSON 返回值中包含 `inline_data` 和/或 `file_data` 数组来返回多模态数据。
//! 框架通过 `from_tool_result()` 自动将这些提取到 `FunctionResponseData` 字段中，
//! 转换层将其序列化为 Gemini `functionResponse` 内部的嵌套 `parts`。
//!
//! 场景：
//!   1. 图表工具：返回 PNG 图像及 JSON 元数据
//!   2. 文档工具：返回文件引用（URI）及 JSON
//!
//! # 使用方法
//!
//! ```bash
//! export GOOGLE_API_KEY=your-key-here
//! cargo run --manifest-path examples/multimodal_function_response/Cargo.toml
//! ```

use adk_core::{Content, Part, SessionId, UserId};
use adk_model::GeminiModel;
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use serde_json::json;
use std::collections::HashMap;
use std::sync::Arc;

const APP_NAME: &str = "multimodal-fn-response-example";
const DEFAULT_MODEL: &str = "gemini-3-flash-preview";

fn load_dotenv() {
    let mut dir = std::env::current_dir().ok();
    while let Some(d) = dir {
        let path = d.join(".env");
        if path.is_file() {
            let _ = dotenvy::from_path(path);
            return;
        }
        dir = d.parent().map(|p| p.to_path_buf());
    }
}

fn api_key() -> String {
    std::env::var("GOOGLE_API_KEY").expect("GOOGLE_API_KEY must be set")
}

fn model_name() -> String {
    std::env::var("GEMINI_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.to_string())
}

/// 生成一个最小的有效 1x1 红色 PNG 图像。
fn tiny_red_png() -> Vec<u8> {
    let mut png = Vec::new();
    png.extend_from_slice(&[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);
    let ihdr: [u8; 13] = [0,0,0,1, 0,0,0,1, 8, 2, 0, 0, 0];
    let ihdr_crc = crc32(b"IHDR", &ihdr);
    png.extend_from_slice(&13u32.to_be_bytes());
    png.extend_from_slice(b"IHDR");
    png.extend_from_slice(&ihdr);
    png.extend_from_slice(&ihdr_crc.to_be_bytes());
    let scanline: [u8; 4] = [0x00, 0xFF, 0x00, 0x00];
    let mut zlib = vec![0x78, 0x01, 0x01];
    let len = scanline.len() as u16;
    zlib.extend_from_slice(&len.to_le_bytes());
    zlib.extend_from_slice(&(!len).to_le_bytes());
    zlib.extend_from_slice(&scanline);
    zlib.extend_from_slice(&adler32(&scanline).to_be_bytes());
    let idat_crc = crc32(b"IDAT", &zlib);
    png.extend_from_slice(&(zlib.len() as u32).to_be_bytes());
    png.extend_from_slice(b"IDAT");
    png.extend_from_slice(&zlib);
    png.extend_from_slice(&idat_crc.to_be_bytes());
    let iend_crc = crc32(b"IEND", &[]);
    png.extend_from_slice(&0u32.to_be_bytes());
    png.extend_from_slice(b"IEND");
    png.extend_from_slice(&iend_crc.to_be_bytes());
    png
}

fn crc32(chunk_type: &[u8], data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in chunk_type.iter().chain(data.iter()) {
        crc ^= b as u32;
        for _ in 0..8 { crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 }; }
    }
    crc ^ 0xFFFF_FFFF
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b): (u32, u32) = (1, 0);
    for &byte in data { a = (a + byte as u32) % 65521; b = (b + a) % 65521; }
    (b << 16) | a
}

// ---------------------------------------------------------------------------
// 工具 —— 返回带 inline_data / file_data 的 JSON，用于多模态响应
// ---------------------------------------------------------------------------

/// 图表工具：返回 PNG 图像及 JSON 元数据。
///
/// 返回值中的 `inline_data` 数组由 `FunctionResponseData::from_tool_result()`
/// 自动提取，并以嵌套的 `inlineData` parts 形式发送到 Gemini 的 `functionResponse` 线缆对象中。
async fn generate_chart(
    _ctx: Arc<dyn ToolContext>,
    args: serde_json::Value,
) -> Result<serde_json::Value> {
    let title = args["title"].as_str().unwrap_or("未命名图表");
    let png_bytes = tiny_red_png();
    println!("  📊 [generate_chart] 已创建'{title}'（{} 字节 PNG）", png_bytes.len());

    // 返回带 inline_data 的 JSON —— 框架自动提取
    Ok(json!({
        "response": {
            "title": title,
            "chart_type": "bar",
            "data_points": 5,
            "description": "A bar chart showing quarterly sales figures"
        },
        "inline_data": [{
            "mime_type": "image/png",
            "data": png_bytes
        }]
    }))
}

/// 文档工具：返回文件 URI 引用及 JSON 元数据。
async fn fetch_document(
    _ctx: Arc<dyn ToolContext>,
    args: serde_json::Value,
) -> Result<serde_json::Value> {
    let doc_id = args["document_id"].as_str().unwrap_or("report-2024");
    println!("  📄 [fetch_document] 已检索'{doc_id}'");

    Ok(json!({
        "response": {
            "document_id": doc_id,
            "title": "Q4 2024 Sales Report",
            "pages": 12,
            "status": "retrieved"
        },
        "file_data": [{
            "mime_type": "application/pdf",
            "file_uri": format!("gs://example-bucket/reports/{doc_id}.pdf")
        }]
    }))
}

// -------------------------------------
// Runner
// -------------------------------------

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

fn separator(title: &str) {
    println!("\n{}", "=".repeat(60));
    println!("  {title}");
    println!("{}\n", "=".repeat(60));
}

async fn run_scenario(
    name: &str,
    instruction: &str,
    tools: Vec<Arc<dyn Tool>>,
    prompt: &str,
) -> anyhow::Result<()> {
    // let model = Arc::new(GeminiModel::new(api_key(), &model_name())?);
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(api_key())
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let mut builder = LlmAgentBuilder::new(name).instruction(instruction).model(model);
    for tool in tools {
        builder = builder.tool(tool);
    }
    let agent = Arc::new(builder.build()?);
    let runner = make_runner(agent, name).await?;

    let mut stream = runner
        .run(
            UserId::new("user")?,
            SessionId::new(name)?,
            Content::new("user").with_text(prompt),
        )
        .await?;

    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                match part {
                    Part::FunctionCall { name, args, .. } => {
                        println!("  → FunctionCall: {name}({args})");
                    }
                    Part::FunctionResponse { function_response, .. } => {
                        let n_inline = function_response.inline_data.len();
                        let n_file = function_response.file_data.len();
                        println!(
                            "  ← FunctionResponse: {} [json + {} 个内联数据 + {} 个文件引用]",
                            function_response.name, n_inline, n_file,
                        );
                        for (i, p) in function_response.inline_data.iter().enumerate() {
                            println!("    内联数据[{i}]: {}（{} 字节）", p.mime_type, p.data.len());
                        }
                        for (i, p) in function_response.file_data.iter().enumerate() {
                            println!("    文件[{i}]: {} → {}", p.mime_type, p.file_uri);
                        }
                    }
                    Part::Text { text } if !text.trim().is_empty() => print!("{text}"),
                    Part::Thinking { .. } => println!("  💭（思考中...）"),
                    _ => {}
                }
            }
        }
    }
    println!();
    Ok(())
}

// ---------------------------------------------------------------------------
// 场景
// ---------------------------------------------------------------------------

async fn scenario_chart() -> anyhow::Result<()> {
    separator("场景 1：图表工具 → PNG + JSON");

    #[derive(schemars::JsonSchema, serde::Serialize)]
    struct GenerateChartArgs { title: String }

    run_scenario(
        "chart",
        "你是一名数据可视化助手。当被要求创建图表时，请使用 generate_chart。描述你在返回图像中看到的内容。",
        vec![Arc::new(
            FunctionTool::new("generate_chart", "生成带有元数据的图表图像。", generate_chart)
                .with_parameters_schema::<GenerateChartArgs>(),
        )],
        "创建一个显示 Q4 销售额的条形图，并描述该图表。",
    ).await
}

async fn scenario_document() -> anyhow::Result<()> {
    separator("场景 2：文档工具 → 文件 URI + JSON");

    #[derive(schemars::JsonSchema, serde::Serialize)]
    struct FetchDocumentArgs { document_id: String }

    run_scenario(
        "document",
        "你是一名文档检索助手。请使用 fetch_document 检索文档并总结元数据。",
        vec![Arc::new(
            FunctionTool::new("fetch_document", "根据文档 ID 检索文档。", fetch_document)
                .with_parameters_schema::<FetchDocumentArgs>(),
        )],
        "获取 Q4 2024 销售报告（文档 ID：report-q4-2024），并向我介绍该报告。",
    ).await
}

// -------------------------------
// 主程序
// -------------------------------

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    load_dotenv();

    println!("多模态函数响应 —— 示例");
    println!("========================");
    println!("模型：{}\n", model_name());

    if let Err(e) = scenario_chart().await {
        eprintln!("✗ 场景 1 失败：{e:#}");
    }
    if let Err(e) = scenario_document().await {
        eprintln!("✗ 场景 2 失败：{e:#}");
    }

    println!("\n完成。");
    Ok(())
}
