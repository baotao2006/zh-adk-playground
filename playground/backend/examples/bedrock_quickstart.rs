use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

// ── Amazon Bedrock ──
// 通过 AWS Bedrock 的 Converse API 访问 Claude、Llama、Mistral 及其他模型。
// 使用标准 AWS 凭证链中的 IAM/STS 认证 ——
// 无需 API 密钥，只需 AWS_REGION 和有效的凭证。

#[derive(JsonSchema, Serialize, Deserialize)]
struct ArchReviewArgs {
    /// 要审查的系统描述
    system: String,
    /// 预期的每秒请求数
    rps: u32,
}

#[derive(JsonSchema, Serialize, Deserialize)]
struct ThreatArgs {
    /// 要进行威胁分析的架构组件
    components: Vec<String>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    let region = std::env::var("AWS_REGION")
        .or_else(|_| std::env::var("AWS_DEFAULT_REGION"))
        .unwrap_or_else(|_| "us-east-1".into());
    let model_id = std::env::var("BEDROCK_MODEL_ID")
        .unwrap_or_else(|_| "us.anthropic.claude-sonnet-4-6".into());

    // Bedrock 使用标准 AWS 凭证链中的 IAM 凭证 —— 无需 API 密钥
    // let config = BedrockConfig::new(&region, &model_id);
    // let model = Arc::new(BedrockClient::new(config).await?);

    // 使用本地代理的 Anthropic 接口（代理不支持 AWS Bedrock Converse API 格式）
    // 注意：需设置 ANTHROPIC_BASE_URL 环境变量指向本地代理
    // let model = Arc::new(AnthropicClient::new(
    //     AnthropicConfig::new(&std::env::var("DEEPSEEK_API_KEY").unwrap_or_default(), &model_id)
    //         .with_prompt_caching(false)
    //         .with_max_tokens(4096),
    // )?);
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::reasoner(&std::env::var("DEEPSEEK_API_KEY").unwrap_or_default())
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let review_tool = FunctionTool::new(
        "review_architecture",
        "审查云架构并返回组件建议及成本估算",
        |_ctx, args| async move {
            let system = args.get("system").and_then(|v| v.as_str()).unwrap_or("未知");
            let rps = args.get("rps").and_then(|v| v.as_u64()).unwrap_or(100) as u32;
            let tier = if rps > 10000 { "enterprise" } else if rps > 1000 { "growth" } else { "starter" };

            let mut components = vec![
                serde_json::json!({"service": "API Gateway", "purpose": "请求路由与限流"}),
                serde_json::json!({"service": "Lambda / ECS", "purpose": "计算层"}),
                serde_json::json!({"service": "DynamoDB", "purpose": "低延迟数据存储"}),
            ];
            if rps > 1000 {
                components.push(serde_json::json!({"service": "CloudFront", "purpose": "CDN 边缘缓存"}));
                components.push(serde_json::json!({"service": "SQS", "purpose": "异步消息队列"}));
                components.push(serde_json::json!({"service": "ElastiCache", "purpose": "内存缓存层"}));
            }

            Ok(serde_json::json!({
                "system": system,
                "tier": tier,
                "expected_rps": rps,
                "components": components,
                "estimated_monthly_cost": match tier {
                    "enterprise" => "$5,000-$20,000",
                    "growth" => "$500-$5,000",
                    _ => "$50-$500",
                }
            }))
        },
    )
    .with_parameters_schema::<ArchReviewArgs>();

    let threat_tool = FunctionTool::new(
        "analyze_threats",
        "对给定的架构组件执行威胁建模分析",
        |_ctx, args| async move {
            let components: Vec<String> = args.get("components")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().filter_map(|v| v.as_str().map(String::from)).collect())
                .unwrap_or_default();

            let threats: Vec<_> = components.iter().map(|c| {
                let (threat, mitigation) = match c.to_lowercase() {
                    s if s.contains("api") => ("未授权访问 / DDoS", "WAF + 速率限制 + API 密钥"),
                    s if s.contains("lambda") || s.contains("ecs") => ("代码注入", "IAM 最小权限 + VPC 隔离"),
                    s if s.contains("dynamo") || s.contains("rds") => ("数据泄露", "静态加密 + VPC 端点"),
                    s if s.contains("sqs") => ("消息篡改", "SSE-SQS 加密 + 死信队列"),
                    _ => ("配置错误", "安全审查 + AWS Config 规则"),
                };
                serde_json::json!({ "component": c, "threat": threat, "mitigation": mitigation })
            }).collect();

            Ok(serde_json::json!({
                "components_analyzed": components.len(),
                "threats": threats,
            }))
        },
    )
    .with_parameters_schema::<ThreatArgs>();

    let agent = Arc::new(
        LlmAgentBuilder::new("cloud_architect")
            .instruction(
                "你是由 Amazon Bedrock 驱动的云解决方案架构师。\n\
                 使用 review_architecture 创建基础设施建议，\n\
                 然后使用 analyze_threats 评估所提议组件的安全风险。\n\
                 先呈现清晰的架构概览，随后进行安全分析。",
            )
            .model(model)
            .tool(Arc::new(review_tool))
            .tool(Arc::new(threat_tool))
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

    println!("🏗️  Amazon Bedrock — {} ({})\n", model_id, region);

    let message = Content::new("user").with_text(
        "设计一个处理 5000 请求/秒的高可用电商 API，\
         然后对提议的架构进行安全威胁分析。",
    );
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
