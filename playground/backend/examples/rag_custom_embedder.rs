//! 自定义嵌入器 — 带有 TF-IDF RAG 管道的 Agent
//!
//! 实现自定义 EmbeddingProvider（TF-IDF），构建 RAG 管道，
//! 摄取编程语言文档，并运行一个搜索知识库来回答问题的 agent。

use adk_core::{SessionId, UserId};
use adk_rag::{
    Document, EmbeddingProvider, FixedSizeChunker, InMemoryVectorStore, RagConfig, RagPipeline,
};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// 受 TF-IDF 启发的嵌入器：通过哈希将单词映射到维度。
/// 生产环境：使用 GeminiEmbeddingProvider 或 OpenAIEmbeddingProvider。
struct TfIdfEmbedder {
    dims: usize,
}

impl TfIdfEmbedder {
    fn word_to_dim(&self, word: &str) -> usize {
        word.bytes().fold(0usize, |acc, b| {
            acc.wrapping_mul(31).wrapping_add(b as usize)
        }) % self.dims
    }
}

#[async_trait::async_trait]
impl EmbeddingProvider for TfIdfEmbedder {
    async fn embed(&self, text: &str) -> adk_rag::Result<Vec<f32>> {
        let mut vector = vec![0.0f32; self.dims];
        let words: Vec<&str> = text
            .split_whitespace()
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
            .filter(|w| w.len() > 2)
            .collect();
        let total = words.len() as f32;
        if total == 0.0 {
            return Ok(vector);
        }

        let mut freq: HashMap<usize, f32> = HashMap::new();
        for word in &words {
            *freq
                .entry(self.word_to_dim(&word.to_lowercase()))
                .or_default() += 1.0;
        }
        for (dim, count) in freq {
            vector[dim] = count / total;
        }
        let norm: f32 = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            vector.iter_mut().for_each(|x| *x /= norm);
        }
        Ok(vector)
    }
    fn dimensions(&self) -> usize {
        self.dims
    }
}

static PIPELINE: OnceLock<Arc<RagPipeline>> = OnceLock::new();

#[derive(Deserialize, JsonSchema)]
struct SearchArgs {
    /// 用于查找相关文档的搜索查询
    query: String,
}

/// 搜索编程语言知识库。
#[tool]
async fn search_docs(args: SearchArgs) -> adk_tool::Result<serde_json::Value> {
    let pipeline = PIPELINE.get().unwrap();
    let results = match pipeline.query("languages", &args.query).await {
        Ok(r) => r,
        Err(e) => return Ok(serde_json::json!({ "error": e.to_string() })),
    };

    let hits: Vec<_> = results
        .iter()
        .take(3)
        .map(|r| {
            serde_json::json!({
                "document_id": r.chunk.document_id,
                "text": r.chunk.text,
                "score": format!("{:.3}", r.score),
            })
        })
        .collect();

    Ok(serde_json::json!({ "results": hits }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 自定义嵌入器 — TF-IDF RAG Agent ===\n");

    // ── 1. 使用自定义嵌入器构建管道 ──
    let embedder = Arc::new(TfIdfEmbedder { dims: 128 });

    // 快速相似度演示
    let v1 = embedder.embed("Rust 编程语言安全性").await?;
    let v2 = embedder
        .embed("Rust 编程语言性能")
        .await?;
    let v3 = embedder.embed("意大利面食的烹饪食谱").await?;
    let sim_12: f32 = v1.iter().zip(&v2).map(|(a, b)| a * b).sum();
    let sim_13: f32 = v1.iter().zip(&v3).map(|(a, b)| a * b).sum();
    println!("余弦相似度演示：");
    println!("  rust+safety vs rust+perf = {:.3}", sim_12);
    println!("  rust+safety vs cooking   = {:.3}", sim_13);
    println!("  ✓ 相关文本得分更高\n");

    let pipeline = Arc::new(
        RagPipeline::builder()
            .config(
                RagConfig::builder()
                    .chunk_size(256)
                    .chunk_overlap(50)
                    .top_k(3)
                    .build()?,
            )
            .embedding_provider(embedder)
            .vector_store(Arc::new(InMemoryVectorStore::new()))
            .chunker(Arc::new(FixedSizeChunker::new(256, 50)))
            .build()?,
    );

    pipeline.create_collection("languages").await?;
    pipeline.ingest_batch("languages", &[
        Document {
            id: "rust".into(),
            text: "Rust 是一种专注于安全性、速度和并发的系统编程语言。\
                   它通过所有权系统实现了无需垃圾回收的内存安全。\
                   Rust 的借用检查器在编译时防止数据竞争。".into(),
            metadata: HashMap::from([("paradigm".into(), "systems".into())]),
            source_uri: None,
        },
        Document {
            id: "python".into(),
            text: "Python 是一种高级解释型语言，广泛应用于数据科学、Web 开发\
                   和脚本编程。它通过有意义的空白增强了可读性。Python 拥有\
                   丰富的库生态系统，如 NumPy、Pandas 和 TensorFlow。".into(),
            metadata: HashMap::from([("paradigm".into(), "scripting".into())]),
            source_uri: None,
        },
        Document {
            id: "go".into(),
            text: "Go（Golang）是由 Google 设计的静态类型语言，注重简洁和效率。\
                   它提供 goroutine 实现轻量级并发、内置垃圾回收器和快速编译。\
                   Go 擅长构建网络服务和 CLI 工具。".into(),
            metadata: HashMap::from([("paradigm".into(), "systems".into())]),
            source_uri: None,
        },
    ]).await?;
    println!("✓ 已使用 TF-IDF 嵌入摄取了 3 个语言文档\n");

    let _ = PIPELINE.set(pipeline.clone());

    // ── 2. 使用 RAG 工具构建 agent ──
    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);
    let agent = Arc::new(
        LlmAgentBuilder::new("embedder_agent")
            .instruction(
                "你是一位拥有知识库的编程语言专家。\n\
                 在回答之前使用 search_docs 工具查找信息。\n\
                 客观比较语言并引用知识库。\n\
                 简洁回答。",
            )
            .model(model)
            .tool(Arc::new(SearchDocs))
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

    // ── 3. 询问 agent ──
    let query = "哪种语言最适合构建安全的并发系统——Rust 还是 Go？搜索文档并进行比较。";
    println!("**用户：**{}\n", query);
    print!("**Agent：**");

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

    pipeline.delete_collection("languages").await?;

    println!("\n生产环境嵌入器：");
    println!("  adk-rag = {{ features = [\"gemini\"] }}  → GeminiEmbeddingProvider");
    println!("  adk-rag = {{ features = [\"openai\"] }}  → OpenAIEmbeddingProvider");

    Ok(())
}
