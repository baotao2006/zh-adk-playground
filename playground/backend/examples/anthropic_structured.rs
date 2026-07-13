use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

// ── Anthropic 结构化输出 — 类型化 JSON 提取 ──
// Agent 使用工具从非结构化文本中提取结构化数据。
// 工具模式强制 Claude 返回与我们的 Rust 结构体匹配的类型化 JSON。
// 这种模式非常适合数据提取、表单填充和 API 集成。

#[derive(Deserialize, JsonSchema, Debug)]
struct ExtractedContact {
    /// 人员全名
    name: String,
    /// 邮箱地址（如果提及）
    email: Option<String>,
    /// 公司或组织
    company: Option<String>,
    /// 职位或角色
    role: Option<String>,
    /// 提及的关键话题或兴趣
    topics: Vec<String>,
    /// 消息情感（positive, neutral, negative）
    sentiment: String,
}

/// 从文本中提取结构化联系信息。
#[tool]
async fn extract_contact(args: ExtractedContact) -> adk_tool::Result<serde_json::Value> {
    println!("  📋 提取的联系人信息:");
    println!("     姓名:      {}", args.name);
    if let Some(email) = &args.email {
        println!("     邮箱:     {}", email);
    }
    if let Some(company) = &args.company {
        println!("     公司:     {}", company);
    }
    if let Some(role) = &args.role {
        println!("     职位:     {}", role);
    }
    println!("     话题:    {:?}", args.topics);
    println!("     情感:    {}", args.sentiment);
    Ok(serde_json::json!({
        "status": "extracted",
        "name": args.name,
        "email": args.email,
        "company": args.company,
        "role": args.role,
        "topics": args.topics,
        "sentiment": args.sentiment,
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key =
        std::env::var("ANTHROPIC_API_KEY").expect("请在 .env 文件中设置 ANTHROPIC_API_KEY");

    let model = Arc::new(AnthropicClient::new(
        AnthropicConfig::new(&api_key, "claude-sonnet-4-20250514")
            .with_base_url("http://127.0.0.1:8000")
            .with_max_tokens(1024),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("data_extractor")
            .instruction(
                "你是一个数据提取 Agent。当给定非结构化文本时，\
                 使用 extract_contact 工具提取结构化信息。\
                 始终调用该工具——不要用纯文本回复。\
                 提取后，用一句话确认你找到的内容。",
            )
            .model(model)
            .tool(Arc::new(ExtractContact))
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

    println!("=== Anthropic 结构化输出 — 联系人信息提取 ===\n");

    let emails = [
        (
            "邮件 1 — 商务咨询",
            "你好！我是 Sarah Chen，Quantum Labs 的首席工程师。\
             我们正在探索将 Rust 用于新的分布式系统项目。\
             我很想聊聊你们的框架——可以通过 sarah@quantumlabs.io 联系我。\
             对你们的性能基准测试印象非常深刻！",
        ),
        (
            "邮件 2 — 支持请求",
            "你好，我是来自 CloudScale Inc. DevOps 团队的 Marcus Rivera。\
             我们在生产环境中遇到了内存泄漏的问题。\
             我们的团队很沮丧——我们已经花了数周时间调试这个问题。\
             谁能帮帮我们？marcus.r@cloudscale.com",
        ),
    ];

    for (label, email_text) in &emails {
        println!("── {} ──\n", label);
        println!("📧 输入: \"{}\"\n", &email_text[..email_text.floor_char_boundary(80)]);

        let message = Content::new("user").with_text(format!(
            "请从以下邮件中提取联系人信息：\n\n{}",
            email_text
        ));
        let mut stream = runner.run(uid.clone(), sid.clone(), message).await?;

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
        println!("\n");
    }

    println!("=== 模式：工具即模式 ===");
    println!("• 使用 #[derive(Deserialize, JsonSchema)] 定义 Rust 结构体");
    println!("• 将其用作 #[tool] 参数——Claude 自动填充模式");
    println!("• 无需为 JSON 格式进行提示工程即可实现类型化提取");
    Ok(())
}
