use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use std::collections::HashMap;
use std::sync::Arc;

// ── Anthropic Prompt Caching — 多轮对话 Agent ──
// 演示在 AnthropicConfig 上使用 `.with_prompt_caching(true)`。
// 该 Agent 拥有一个大型系统提示（架构参考文档）。
// 第一轮创建缓存（加价 25%），第二轮命中缓存（折扣 90%）。
// 查看 token 使用量元数据以了解 cache_read 与 cache_creation 计数。

const REFERENCE_DOC: &str = r#"
# 软件架构模式参考

## 1. 微服务架构
微服务将应用程序分解为小型、独立可部署的服务。
每个服务拥有自己的数据，通过 API 通信，可以独立扩展。
关键原则：单一职责、松散耦合、独立部署、去中心化数据管理、基础设施自动化、故障设计。
优势：独立扩展、技术多样性、故障隔离、团队自治。
挑战：分布式系统复杂性、数据一致性、网络延迟。
常见模式：API 网关、服务发现、断路器、Saga 模式、事件溯源、CQRS、Sidecar、Ambassador、绞杀者模式。

## 2. 事件驱动架构
系统通过事件（状态变更的不可变记录）进行通信。
生产者发送事件而不需要了解消费者。实现松散耦合。
组件：事件生产者、事件通道、事件消费者、事件存储。
技术：Apache Kafka、RabbitMQ、AWS EventBridge、NATS、Redis Streams。

## 3. 领域驱动设计（DDD）
将软件设计与业务领域对齐。核心概念：限界上下文、聚合、实体、值对象、领域事件、仓储、服务。
战略模式：上下文映射、共享内核、防腐层。
战术模式：聚合根、领域服务、工厂、规约。

## 4. Clean Architecture（整洁架构）
依赖规则：依赖指向内层。从内到外的层次：实体、用例、接口适配器、框架与驱动程序。
优势：可测试性、不依赖框架/UI/数据库、灵活性。
相关：六边形架构（端口与适配器）、洋葱架构。

## 5. 响应式系统
响应式、弹性、可伸缩、消息驱动（响应式宣言）。
模式：Actor 模型、响应式流、背压、断路器。
技术：Akka、Project Reactor、RxJava、Vert.x、Quarkus。

## 6. 无服务器架构
函数即服务（FaaS）——由事件触发的无状态容器。
模式：函数组合、扇出/扇入、异步消息传递。
注意事项：冷启动、执行限制、供应商锁定、大规模下的成本。

## 7. CQRS 与事件溯源
分离读写模型。将状态存储为事件序列。
优势：优化的模型、审计跟踪、时序查询、事件重放。

## 8. 服务网格
服务间通信的基础设施层。
组件：数据平面（Sidecar 代理）、控制平面（配置）。
技术：Istio、Linkerd、Consul Connect、AWS App Mesh。
"#;


#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key =
        std::env::var("ANTHROPIC_API_KEY").expect("请在 .env 文件中设置 ANTHROPIC_API_KEY");

    // 启用 prompt caching — Anthropic 会自动缓存系统指令
    let model = Arc::new(AnthropicClient::new(
        AnthropicConfig::new(&api_key, "claude-sonnet-4-20250514")
            .with_prompt_caching(true)
            .with_base_url("http://127.0.0.1:8000")
            .with_max_tokens(1024),
    )?);

    let system_instruction = format!(
        "你是一位软件架构专家。请仅使用下面的参考资料回答问题。\
         在回答中注明章节编号。\n\n{REFERENCE_DOC}"
    );

    let agent = Arc::new(
        LlmAgentBuilder::new("architecture_expert")
            .instruction(&system_instruction)
            .model(model)
            .build()?,
    );

    let sessions = Arc::new(InMemorySessionService::new());
    let uid = UserId::new("user")?;
    let sid = SessionId::new("s1")?;
    sessions
        .create(CreateRequest {
            app_name: "playground".into(),
            user_id: uid.to_string(),
            session_id: Some(sid.to_string()),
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

    println!("=== Anthropic Prompt Caching — 多轮对话 Agent ===");
    println!("系统提示: 约 2K 字符的架构参考资料");
    println!("with_prompt_caching(true) → 系统指令启用 cache_control\n");

    // ── 第一轮：创建缓存 ──
    println!("── 第一轮：创建缓存（首次使用时加价 25%）──\n");
    let msg1 = Content::new("user")
        .with_text("Clean Architecture 中的依赖规则是什么？请注明章节编号。");
    let mut stream = runner.run(uid.clone(), sid.clone(), msg1).await?;
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{}", text);
                }
            }
        }
        if let Some(usage) = &event.llm_response.usage_metadata {
            if usage.total_token_count > 0 {
                println!("\n\n📊 第一轮 tokens — 输入: {}, 输出: {}", usage.prompt_token_count, usage.candidates_token_count);
                if let Some(cache_create) = usage.cache_creation_input_token_count {
                    println!("   cache_creation: {} ← 系统提示已缓存（加价 25%）", cache_create);
                }
                if let Some(cache_read) = usage.cache_read_input_token_count {
                    println!("   cache_read: {}", cache_read);
                }
            }
        }
    }

    // ── 第二轮：缓存命中 ──
    println!("\n── 第二轮：缓存命中（缓存 token 折扣 90%）──\n");
    let msg2 = Content::new("user")
        .with_text("比较微服务架构和事件驱动架构。请注明章节编号。");
    let mut stream = runner.run(uid.clone(), sid.clone(), msg2).await?;
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{}", text);
                }
            }
        }
        if let Some(usage) = &event.llm_response.usage_metadata {
            if usage.total_token_count > 0 {
                println!("\n\n📊 第二轮 tokens — 输入: {}, 输出: {}", usage.prompt_token_count, usage.candidates_token_count);
                if let Some(cache_read) = usage.cache_read_input_token_count {
                    println!("   cache_read: {} ← 便宜 90%！系统提示从缓存提供服务", cache_read);
                }
                if let Some(cache_create) = usage.cache_creation_input_token_count {
                    println!("   cache_creation: {}", cache_create);
                }
            }
        }
    }

    println!("\n\n=== 关键要点 ===");
    println!("• with_prompt_caching(true) 会为系统指令添加 cache_control");
    println!("• 首次请求: cache_creation tokens（加价 25%）");
    println!("• 后续请求: cache_read tokens（折扣 90%）");
    println!("• 适用于系统提示较大或包含参考文档的 Agent");
    Ok(())
}
