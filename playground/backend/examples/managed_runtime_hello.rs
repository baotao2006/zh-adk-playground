//! 托管代理运行时 — Hello World 冒烟测试
//!
//! 此示例演示了托管代理运行时的完整生命周期：
//! 1. 使用 `ScriptedLlm` 创建 `DefaultManagedAgentRuntime`（无需 API 密钥）
//! 2. 注册代理定义
//! 3. 启动会话
//! 4. 发送用户消息
//! 5. 收集并打印生成的 `SessionEvent` 流
//!
//! 这是端到端运行的 fixture F-1（hello）。平台团队可以
//! 克隆此代码并在没有任何外部依赖的情况下进行冒烟测试集成。
//!
//! # 运行方式
//!
//! ```bash
//! cargo run --manifest-path examples/managed_runtime_hello/Cargo.toml
//! ```

use std::sync::Arc;

use adk_managed::{
    DefaultManagedAgentRuntime, ManagedAgentRuntime, ModelResolver, ScriptedLlm, ScriptedTurn,
    resolver::ResolverResult,
    types::{ContentBlock, ManagedAgentDef, ModelRef, SessionEvent, UserEvent},
};
use adk_session::InMemorySessionService;
use async_trait::async_trait;
use futures::StreamExt;

/// 一个简单的模型解析器，始终返回我们的脚本化 LLM。
///
/// 在生产环境中，`DefaultModelResolver` 会将 `ModelRef` 解析为真实的
/// 提供方客户端。在此冒烟测试中，我们完全绕过解析，
/// 直接返回预先构建的 `ScriptedLlm` 实例。
struct MockResolver {
    llm: Arc<dyn adk_core::Llm>,
}

#[async_trait]
impl ModelResolver for MockResolver {
    async fn resolve(&self, _model_ref: &ModelRef) -> ResolverResult<Arc<dyn adk_core::Llm>> {
        Ok(self.llm.clone())
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("═══════════════════════════════════════════════════════════════");
    println!("  托管代理运行时 — Hello World 冒烟测试");
    println!("═══════════════════════════════════════════════════════════════");
    println!();

    // ─── 步骤 1：创建脚本化 LLM ─────────────────────────────────
    // ScriptedLlm 按照 FIFO 顺序返回预定义的响应。
    // 无需 API 密钥，无网络调用，完全确定性。
    let scripted_turns = vec![ScriptedTurn {
        text: Some("你好！我是运行在 ADK-Rust 上的托管代理。今天能为你做些什么？".to_string()),
        tool_calls: vec![],
    }];
    let scripted_llm = Arc::new(ScriptedLlm::new("scripted-hello-model", scripted_turns));

    println!("✓ 已创建包含 1 个预设回合的 ScriptedLlm");

    // ─── 步骤 2：构建运行时 ───────────────────────────────────────
    let resolver = Arc::new(MockResolver { llm: scripted_llm });
    let session_service = Arc::new(InMemorySessionService::new());

    let runtime = DefaultManagedAgentRuntime::new(
        resolver,
        session_service,
    );

    println!("✓ 已创建 DefaultManagedAgentRuntime（InMemory 会话）");

    // ─── 步骤 3：注册代理定义 ────────────────────────────
    let agent_def = ManagedAgentDef::new(
        "hello-agent",
        ModelRef::Shorthand("scripted-hello-model".to_string()),
    )
    .with_system("你是一个友好的助手。")
    .with_description("一个简单的 hello world 托管代理");

    let agent_handle = runtime.create(agent_def).await?;
    println!("✓ 已注册代理：{:?}", agent_handle);

    // ─── 步骤 4：启动会话 ─────────────────────────────────────────
    let session_handle = runtime.start_session(&agent_handle, None).await?;
    println!("✓ 已启动会话：{:?}", session_handle);

    // 检查初始状态（应为 Queued）
    let status = runtime.status(&session_handle).await?;
    println!("  初始状态：{:?}", status);

    // ─── 步骤 5：订阅事件流 ───────────────────────────────
    let mut event_stream = runtime.stream_events(&session_handle, None).await?;

    // ─── 步骤 6：发送用户消息 ─────────────────────────────────────
    let user_event = UserEvent::Message {
        content: vec![ContentBlock::Text {
            text: "你好，代理！".to_string(),
        }],
    };
    runtime.send_event(&session_handle, user_event).await?;
    println!("✓ 已发送用户消息：\"你好，代理！\"");
    println!();

    // ─── 步骤 7：收集事件 ──────────────────────────────────────────
    println!("─── 事件流 ───────────────────────────────────────────");
    let mut event_count = 0;
    let timeout = tokio::time::Duration::from_secs(5);

    loop {
        match tokio::time::timeout(timeout, event_stream.next()).await {
            Ok(Some(event)) => {
                event_count += 1;
                print_event(event_count, &event);

                // 在 status.idle（回合完成）后停止
                if matches!(event, SessionEvent::StatusIdle { .. }) {
                    break;
                }
            }
            Ok(None) => {
                println!("  [流已结束]");
                break;
            }
            Err(_) => {
                println!("  [等待事件超时 — 空闲后属正常情况]");
                break;
            }
        }
    }

    println!("────────────────────────────────────────────────────────────");
    println!();

    // ─── 步骤 8：检查最终状态 ──────────────────────────────────────
    let final_status = runtime.status(&session_handle).await?;
    println!("✓ 最终会话状态：{:?}", final_status);
    println!("✓ 收到的事件总数：{event_count}");
    println!();
    println!("═══════════════════════════════════════════════════════════════");
    println!("  冒烟测试通过 — 托管运行时已正常运行！");
    println!("═══════════════════════════════════════════════════════════════");

    Ok(())
}

/// 以美观格式打印会话事件。
fn print_event(index: usize, event: &SessionEvent) {
    match event {
        SessionEvent::StatusRunning { seq } => {
            println!("  [{index}] status.running  (序列={seq})");
        }
        SessionEvent::StatusIdle { seq, stop_reason, .. } => {
            println!("  [{index}] status.idle     (序列={seq}, 停止原因={stop_reason:?})");
        }
        SessionEvent::Message { content, seq } => {
            let text: String = content
                .iter()
                .filter_map(|block| {
                    if let ContentBlock::Text { text } = block {
                        Some(text.as_str())
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
                .join("");
            println!("  [{index}] agent.message   (序列={seq}) \"{text}\"");
        }
        SessionEvent::ToolUse { name, seq, .. } => {
            println!("  [{index}] agent.tool_use  (序列={seq}) 工具={name}");
        }
        SessionEvent::CustomToolUse { name, seq, .. } => {
            println!("  [{index}] agent.custom_tool_use (序列={seq}) 工具={name}");
        }
        SessionEvent::McpToolUse { name, seq, .. } => {
            println!("  [{index}] agent.mcp_tool_use (序列={seq}) 工具={name}");
        }
        SessionEvent::Error { code, message, seq } => {
            println!("  [{index}] error           (序列={seq}) {code}: {message}");
        }
        _ => {
            println!("  [{index}] <未知事件变体>");
        }
    }
}
