//! 多集合 RAG — 带有领域隔离知识库的 Agent
//!
//! 为工程和 HR 文档创建独立的集合，摄取它们，
//! 然后构建一个查询正确集合来回答问题的 agent。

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

use ollama_rs::generation::embeddings::request::{EmbeddingsInput, GenerateEmbeddingsRequest};
use ollama_rs::Ollama;

// /// 用于演示的简单哈希嵌入器（生产环境：使用 GeminiEmbeddingProvider）
// /// HashEmbedder 用 bytes().fold(0u64, ...) 生成伪随机向量，完全没有语义理解能力。当 agent 调用 search_knowledge_base("engineering", "部署策略") 时，返回的是哈希相似度最高的文档，而非语义相关的文档——所以它返回了 "arch"（微服务架构）而不是 "deploy"（蓝绿策略/金丝雀发布）。
// struct HashEmbedder;

// #[async_trait::async_trait]
// impl EmbeddingProvider for HashEmbedder {
//     async fn embed(&self, text: &str) -> adk_rag::Result<Vec<f32>> {
//         let hash = text
//             .bytes()
//             .fold(0u64, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u64));
//         let mut v = vec![0.0f32; 64];
//         for (i, x) in v.iter_mut().enumerate() {
//             *x = ((hash.wrapping_add(i as u64)) as f32).sin();
//         }
//         let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
//         if norm > 0.0 {
//             v.iter_mut().for_each(|x| *x /= norm);
//         }
//         Ok(v)
//     }
//     fn dimensions(&self) -> usize {
//         64
//     }
// }

/// 调用本地 Ollama qwen3-embedding:0.6b 生成真实语义嵌入
struct OllamaEmbedder {
    client: Ollama,
    model: String,
}

impl OllamaEmbedder {
    fn new(model: impl Into<String>) -> Self {
        Self {
            client: Ollama::default(), // http://127.0.0.1:11434
            model: model.into(),
        }
    }
}

#[async_trait::async_trait]
impl EmbeddingProvider for OllamaEmbedder {
    async fn embed(&self, text: &str) -> adk_rag::Result<Vec<f32>> {
        let request = GenerateEmbeddingsRequest::new(
            self.model.clone(),
            EmbeddingsInput::Single(text.to_string()),
        );
        let response = self
            .client
            .generate_embeddings(request)
            .await
            .map_err(|e| adk_core::AdkError::model(format!("Ollama embedding 失败: {e}")))?;
        Ok(response.embeddings.into_iter().next().unwrap_or_default())
    }
    fn dimensions(&self) -> usize {
        1024 // qwen3-embedding:0.6b 默认维度
    }
}

// 将管道存储在静态变量中，供工具访问
static PIPELINE: OnceLock<Arc<RagPipeline>> = OnceLock::new();

#[derive(Deserialize, JsonSchema)]
struct SearchArgs {
    /// 要搜索的集合："engineering" 或 "hr-policies"
    collection: String,
    /// 搜索查询
    query: String,
}

/// 搜索知识库集合。返回匹配的文档块。
#[tool]
async fn search_knowledge_base(args: SearchArgs) -> adk_tool::Result<serde_json::Value> {
    let pipeline = PIPELINE.get().unwrap();
    let results = match pipeline.query(&args.collection, &args.query).await {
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
                "score": r.score,
            })
        })
        .collect();

    Ok(serde_json::json!({
        "collection": args.collection,
        "query": args.query,
        "results": hits,
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 多集合 RAG Agent ===\n");

    // ── 1. 构建包含两个集合的 RAG 管道 ──
    let pipeline = Arc::new(
        RagPipeline::builder()
            .config(
                RagConfig::builder()
                    .chunk_size(512)
                    .chunk_overlap(100)
                    .top_k(3)
                    .build()?,
            )
            // .embedding_provider(Arc::new(HashEmbedder))
            .embedding_provider(Arc::new(OllamaEmbedder::new("qwen3-embedding:0.6b")))
            .vector_store(Arc::new(InMemoryVectorStore::new()))
            .chunker(Arc::new(FixedSizeChunker::new(512, 100)))
            .build()?,
    );

    pipeline.create_collection("engineering").await?;
    pipeline.create_collection("hr-policies").await?;

    // 摄取工程文档
    pipeline.ingest_batch("engineering", &[
        Document {
            id: "arch".into(),
            text: "我们的微服务使用 gRPC 进行服务间通信。每个服务\
                   拥有自己的数据库（PostgreSQL 或 Redis），并暴露定义明确的 protobuf API。\
                   服务以 Docker 容器方式部署在 Kubernetes 上。".into(),
            metadata: HashMap::from([("team".into(), "platform".into())]),
            source_uri: None,
        },
        Document {
            id: "deploy".into(),
            text: "部署采用蓝绿策略，错误率超过 1% 时自动回滚。\
                   金丝雀发布初始针对 5% 流量。所有部署需要\
                   通过 CI/CD 流水线且测试覆盖率 >80%。".into(),
            metadata: HashMap::from([("team".into(), "devops".into())]),
            source_uri: None,
        },
    ]).await?;

    // 摄取 HR 政策文档
    pipeline.ingest_batch("hr-policies", &[
        Document {
            id: "pto".into(),
            text: "员工每年享有 20 天带薪休假（PTO）。未使用的 PTO 最多可结转 5 天。\
                   请假需提前 2 周通知。病假单独计算且无限制，\
                   连续 3 天后需提供医生证明。".into(),
            metadata: HashMap::from([("category".into(), "benefits".into())]),
            source_uri: None,
        },
        Document {
            id: "remote".into(),
            text: "远程工作政策：员工每周最多可远程工作 3 天。\
                   完全远程需获得 VP 批准。每年提供 $500 的家庭办公津贴。\
                   核心工作时间为当地时间上午 10 点至下午 3 点。".into(),
            metadata: HashMap::from([("category".into(), "workplace".into())]),
            source_uri: None,
        },
    ]).await?;
    println!("✓ 已将文档摄取到 'engineering' 和 'hr-policies' 集合\n");

    // 存储管道供工具访问
    let _ = PIPELINE.set(pipeline.clone());

    // ── 2. 构建由 RAG 驱动的 agent ──
    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("rag_agent")
            .instruction(
                "你是公司知识助手，可访问两个知识库：\n\
                 - 'engineering'：架构、部署和技术文档\n\
                 - 'hr-policies'：PTO、远程工作、福利和工作场所政策\n\n\
                 在回答之前使用 search_knowledge_base 工具查找相关信息。\n\
                 始终引用你的回答来自哪个集合和文档。\n\
                 简洁且乐于助人。"
            )
            .model(model)
            .tool(Arc::new(SearchKnowledgeBase))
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
    let query = "我们的部署策略是什么，员工每年有多少天 PTO？";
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

    // 清理
    pipeline.delete_collection("engineering").await?;
    pipeline.delete_collection("hr-policies").await?;

    Ok(())
}
