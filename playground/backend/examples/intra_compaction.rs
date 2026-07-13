//! # 帧内压缩示例
//!
//! 演示 ADK-Rust 的调用内上下文压缩功能——当预估 token 数超过阈值时，
//! 自动对较旧的对话事件进行摘要，在长对话期间保持上下文窗口可控。
//!
//! ## 演示内容
//!
//! - 使用较低的 token 阈值配置 `IntraCompactionConfig`，以便在演示期间快速触发压缩
//! - 使用 `estimate_tokens()` 监控预估 token 使用量
//! - 通过 `intra_compaction_config` 和 `intra_compaction_summarizer` 将 `IntraInvocationCompactor`
//!   接入 `Runner`
//! - 重叠保留：压缩后保留最近的事件以保证连续性
//! - 压缩后的连贯性：Agent 仍然能引用之前的上下文
//!
//! ## 前提条件
//!
//! - 设置 `GOOGLE_API_KEY` 环境变量（用于 LLM 提供商）
//!
//! ## 运行
//!
//! ```bash
//! cargo run --manifest-path examples/intra_compaction/Cargo.toml
//! ```

use std::collections::HashMap;
use std::sync::Arc;

use adk_agent::LlmAgentBuilder;
use adk_core::intra_compaction::estimate_tokens;
use adk_core::{Content, IntraCompactionConfig, Part, SessionId, UserId};
// use adk_model::GeminiModel;
use adk_runner::Runner;
use adk_session::{CreateRequest, InMemorySessionService, SessionService};
use futures::StreamExt;
use tracing_subscriber::EnvFilter;

const APP_NAME: &str = "intra-compaction-example";

// ---------------------------------------------------------------------------
// 辅助：要求环境变量必须存在，否则退出并显示描述性消息
// ---------------------------------------------------------------------------

fn require_env(name: &str) -> anyhow::Result<String> {
    std::env::var(name).map_err(|_| {
        anyhow::anyhow!(
            "缺少必需的环境变量: {name}\n\
             请在 .env 文件中设置或在 shell 中导出。\n\
             参见 .env.example 了解所有必需的变量。"
        )
    })
}

// ---------------------------------------------------------------------------
// 主函数
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // --- 环境设置 ---
    dotenvy::dotenv().ok();
    // tracing_subscriber::fmt()
    //     .with_env_filter(
    //         EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
    //     )
    //     .init();

    println!("╔══════════════════════════════════════════╗");
    println!("║  帧内压缩 — ADK-Rust v0.8.0              ║");
    println!("╚══════════════════════════════════════════╝\n");

    let api_key = require_env("GOOGLE_API_KEY")?;

    // -----------------------------------------------------------------------
    // 第 1 步：使用较低阈值配置帧内压缩
    // -----------------------------------------------------------------------
    //
    // 在生产环境中应使用更高的阈值（例如 50_000–100_000）。
    // 这里使用低值以便在演示期间快速触发压缩。

    let compaction_config =
        IntraCompactionConfig { token_threshold: 2000, overlap_event_count: 3, chars_per_token: 4 };

    println!("--- 第 1 步：压缩配置 ---\n");
    println!("  Token 阈值:     {} 个 token", compaction_config.token_threshold);
    println!(
        "  重叠事件数: 压缩后保留 {} 个事件",
        compaction_config.overlap_event_count
    );
    println!(
        "  每 token 字符数: {}（用于预估的启发式比率）",
        compaction_config.chars_per_token
    );

    // -----------------------------------------------------------------------
    // 第 2 步：创建 LLM 模型、Agent 和摘要器
    // -----------------------------------------------------------------------
    //
    // 摘要器使用同一个 LLM 来生成较旧事件的摘要。
    // 在生产环境中，你可能为摘要使用更便宜/更快的模型。

    println!("\n--- 第 2 步：创建 Agent 和摘要器 ---\n");

    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-2.0-flash")?);
    let model = Arc::new(adk_model::deepseek::DeepSeekClient::new(
        adk_model::deepseek::DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    println!("  ✓ 已创建 DeepSeek 模型");

    // LlmEventSummarizer 复用了 adk-core 中的 BaseEventsSummarizer trait。
    // 它将对话事件格式化为提示词，然后要求 LLM 进行摘要。
    let summarizer: Arc<dyn adk_core::BaseEventsSummarizer> =
        Arc::new(adk_agent::LlmEventSummarizer::new(model.clone()));
    println!("  ✓ 已创建 LlmEventSummarizer（使用同一模型进行摘要）");

    let agent = Arc::new(
        LlmAgentBuilder::new("compaction-demo")
            .description("一个用于演示帧内压缩的乐于助人的助手")
            .instruction(
                "你是一名知识渊博的助手。用详细的解释全面回答问题。\
                 当被问及对话中之前讨论过的话题时，引用之前的内容以展示连贯性。",
            )
            .model(model.clone())
            .build()?,
    );
    println!("  ✓ 已创建 LlmAgent 'compaction-demo'");

    // -----------------------------------------------------------------------
    // 第 3 步：启用压缩的 Runner 设置
    // -----------------------------------------------------------------------

    println!("\n--- 第 3 步：设置启用压缩的 Runner ---\n");

    let sessions: Arc<dyn SessionService> = Arc::new(InMemorySessionService::new());
    let session_id = "compaction-session";
    sessions
        .create(CreateRequest {
            app_name: APP_NAME.into(),
            user_id: "user".into(),
            session_id: Some(session_id.into()),
            state: HashMap::new(),
        })
        .await?;

    let runner = Runner::builder()
        .app_name(APP_NAME)
        .agent(agent.clone())
        .session_service(sessions.clone())
        .intra_compaction_config(compaction_config.clone())
        .intra_compaction_summarizer(summarizer)
        .build()?;

    println!("  ✓ 已创建启用帧内压缩的 Runner");

    // -----------------------------------------------------------------------
    // 第 4 步：多轮对话以触发压缩
    // -----------------------------------------------------------------------
    //
    // 发送几条较长的提示词以累积上下文。Runner 在每次 Agent 调用前
    // 预估 token 数，并在超过阈值时触发压缩。

    println!("\n--- 第 4 步：多轮对话 ---\n");

    let prompts = [
        "解释计算机网络中 TCP 和 UDP 协议之间的关键区别。\
         涵盖可靠性、排序、连接建立以及各自的典型用例。\
         包括 TCP 的三次握手、流量控制和拥塞控制机制的细节，\
         以及为什么 UDP 被优先用于视频流和在线游戏等实时应用。",
        "现在解释 HTTP/2 相对于 HTTP/1.1 的改进。讨论多路复用、\
         使用 HPACK 的头部压缩、服务端推送、流优先级以及二进制分帧层。\
         同时解释为什么 HTTP/2 仍然使用 TCP 以及这带来了哪些问题，\
         特别是传输层的队头阻塞问题。",
        "基于我们刚才讨论的 TCP 局限性，解释 QUIC 协议和 HTTP/3 \
         如何解决这些问题。涵盖将 UDP 作为传输层、内置 TLS 1.3、\
         连接迁移、无队头阻塞的独立流多路复用以及 0-RTT 连接建立。\
         与基于 TCP 的 HTTP/2 比较延迟特性。",
        "解释 WebSocket 的概念以及它与普通 HTTP 请求的区别。\
         涵盖升级握手、全双工通信、帧类型（文本、二进制、ping/pong、关闭）\
         以及聊天应用、实时仪表板和协作编辑等常见用例。\
         同时讨论 WebSocket 与我们之前讨论的协议（HTTP/1.1、HTTP/2、QUIC）之间的关系。",
    ];

    let chars_per_token = compaction_config.chars_per_token;

    for (i, prompt) in prompts.iter().enumerate() {
        let turn = i + 1;
        println!("  ┌─ 第 {turn} 轮 ─────────────────────────────────────");
        println!("  │ 用户: {}...", {
            let mut e = 60.min(prompt.len());
            while e > 0 && !prompt.is_char_boundary(e) {
                e -= 1;
            }
            &prompt[..e]
        });

        // 通过检查会话事件预估本轮之前的 token 数
        let session = sessions
            .get(adk_session::GetRequest {
                app_name: APP_NAME.into(),
                user_id: "user".into(),
                session_id: session_id.into(),
                num_recent_events: None,
                after: None,
            })
            .await?;
        let events_before = session.events().all();
        let tokens_before = estimate_tokens(&events_before, chars_per_token);
        println!("  │ 本轮之前预估 token 数: {tokens_before}");
        println!("  │ 会话中的事件数: {}", events_before.len());

        // 通过 runner 发送提示词
        let user_content = Content {
            role: "user".to_string(),
            parts: vec![Part::Text { text: prompt.to_string() }],
        };

        let mut stream =
            runner.run(UserId::new("user")?, SessionId::new(session_id)?, user_content).await?;

        let mut response_text = String::new();
        while let Some(result) = stream.next().await {
            match result {
                Ok(event) => {
                    if let Some(content) = &event.llm_response.content {
                        for part in &content.parts {
                            if let Part::Text { text } = part {
                                response_text.push_str(text);
                            }
                        }
                    }
                }
                Err(e) => {
                    println!("  │ ⚠ 错误: {e}");
                    break;
                }
            }
        }

        // 显示截断后的回复
        let preview = if response_text.len() > 120 {
            let mut end = 120;
            while end > 0 && !response_text.is_char_boundary(end) {
                end -= 1;
            }
            format!("{}...", &response_text[..end])
        } else {
            response_text.clone()
        };
        println!("  │ Agent: {preview}");

        // 检查本轮之后的 token 数
        let session_after = sessions
            .get(adk_session::GetRequest {
                app_name: APP_NAME.into(),
                user_id: "user".into(),
                session_id: session_id.into(),
                num_recent_events: None,
                after: None,
            })
            .await?;
        let events_after = session_after.events().all();
        let tokens_after = estimate_tokens(&events_after, chars_per_token);
        println!("  │ 本轮之后预估 token 数:  {tokens_after}");
        println!("  │ 本轮之后会话中的事件数: {}", events_after.len());

        // 检查是否发生了压缩（事件数少于预期）
        // 每轮增加 2 个事件（用户 + Agent），因此无压缩时预期为 2 * 轮次
        let expected_without_compaction = 2 * turn;
        if events_after.len() < expected_without_compaction {
            println!(
                "  │ 🗜️  检测到压缩！事件数从预期 {expected_without_compaction} 减少到 {}",
                events_after.len()
            );
            println!(
                "  │    保留的近期事件（重叠）: {}",
                compaction_config.overlap_event_count.min(events_after.len())
            );
        }

        println!("  └──────────────────────────────────────────────\n");
    }

    // -----------------------------------------------------------------------
    // 第 5 步：连贯性检查——压缩后引用之前的上下文
    // -----------------------------------------------------------------------
    //
    // 压缩后，Agent 仍应通过摘要保留相关的上下文。
    // 我们提出一个引用第一个话题（TCP/UDP）的后续问题。

    println!("--- 第 5 步：压缩后的连贯性检查 ---\n");

    let followup = "基于我们讨论的所有网络协议——\
         从 TCP/UDP 到 HTTP/2、QUIC 和 WebSocket——\
         你会推荐哪种协议栈来构建实时协作文档编辑器，为什么？\
         请引用我们之前讨论的具体权衡点。";

    println!("  用户: {followup}\n");

    let followup_content = Content {
        role: "user".to_string(),
        parts: vec![Part::Text { text: followup.to_string() }],
    };

    let mut stream =
        runner.run(UserId::new("user")?, SessionId::new(session_id)?, followup_content).await?;

    let mut followup_response = String::new();
    while let Some(result) = stream.next().await {
        match result {
            Ok(event) => {
                if let Some(content) = &event.llm_response.content {
                    for part in &content.parts {
                        if let Part::Text { text } = part {
                            followup_response.push_str(text);
                        }
                    }
                }
            }
            Err(e) => {
                println!("  ⚠ 错误: {e}");
                break;
            }
        }
    }

    // 打印完整的后续回复以展示连贯性
    let preview = if followup_response.len() > 500 {
        let mut end = 500;
        while end > 0 && !followup_response.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}...", &followup_response[..end])
    } else {
        followup_response.clone()
    };
    println!("  Agent: {preview}");

    // 最终会话统计
    let final_session = sessions
        .get(adk_session::GetRequest {
            app_name: APP_NAME.into(),
            user_id: "user".into(),
            session_id: session_id.into(),
            num_recent_events: None,
            after: None,
        })
        .await?;
    let final_events = final_session.events().all();
    let final_tokens = estimate_tokens(&final_events, chars_per_token);

    println!("\n--- 最终会话统计 ---\n");
    println!("  会话中的总事件数: {}", final_events.len());
    println!("  预估 token 数:   {final_tokens}");
    println!("  完成的总轮次:   5（4 轮对话 + 1 轮后续）");

    println!("\n✅ 帧内压缩示例成功完成。");
    Ok(())
}
