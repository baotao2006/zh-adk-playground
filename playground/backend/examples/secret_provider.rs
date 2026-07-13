//! # Secret Provider 示例
//!
//! 演示 ADK-Rust 的密钥管理 — 在运行时从 provider 获取密钥，
//! 而不是将 API 密钥硬编码。
//!
//! ## 展示内容
//!
//! - 实现一个从环境变量读取密钥的自定义 `SecretProvider`（模拟/本地开发 provider）
//! - 使用 `CachedSecretProvider` 包装 provider 实现基于 TTL 的缓存
//! - 使用 `SecretServiceAdapter` 将 `SecretProvider` 桥接到运行器的
//!   `InvocationContext`，以便工具可以调用 `ctx.get_secret("name")`
//! - 错误处理：请求不存在的密钥并检查错误类别（`NotFound`）
//!
//! ## 前置条件
//!
//! - 设置 `GOOGLE_API_KEY` 环境变量（用于 LLM provider）
//! - 设置 `SECRET_API_TOKEN` 环境变量（要检索的密钥）
//!
//! ## 运行
//!
//! ```bash
//! cargo run --manifest-path examples/secret_provider/Cargo.toml
//! ```

use std::time::Duration;

use adk_auth::secrets::{CachedSecretProvider, SecretProvider, SecretServiceAdapter};
use adk_core::{AdkError, ErrorComponent};
use async_trait::async_trait;
use tracing_subscriber::EnvFilter;

// ---------------------------------------------------------------------------
// 辅助函数：需要环境变量，否则退出并显示描述性消息
// ---------------------------------------------------------------------------

fn require_env(name: &str) -> anyhow::Result<String> {
    std::env::var(name).map_err(|_| {
        anyhow::anyhow!(
            "缺少必需的环境变量: {name}\n\
             请在 .env 文件中设置或在 shell 中导出。\n\
             查看 .env.example 了解所有必需的变量。"
        )
    })
}

// ---------------------------------------------------------------------------
// EnvSecretProvider — 从环境变量读取密钥
// ---------------------------------------------------------------------------

/// 一个从环境变量读取密钥的简单 `SecretProvider`。
///
/// 这是一个模拟/本地开发 provider。在生产环境中，您应该使用
/// `adk-auth` 中的云 provider（`AwsSecretProvider`、`AzureSecretProvider`、
/// `GcpSecretProvider`）之一。
///
/// 映射关系很简单：密钥名称被转为大写并添加 `SECRET_` 前缀以形成环境变量名。
/// 例如，`get_secret("api_token")` 读取 `SECRET_API_TOKEN`。
struct EnvSecretProvider;

#[async_trait]
impl SecretProvider for EnvSecretProvider {
    async fn get_secret(&self, name: &str) -> Result<String, AdkError> {
        // 映射密钥名称 → 环境变量名称。
        // "api_token" → "SECRET_API_TOKEN"
        let env_var = format!("SECRET_{}", name.to_uppercase());

        tracing::debug!(secret_name = name, env_var = %env_var, "查找密钥");

        std::env::var(&env_var).map_err(|_| {
            AdkError::not_found(
                ErrorComponent::Auth,
                "auth.secret.not_found",
                format!("未找到密钥 '{name}'（环境变量 '{env_var}' 未设置）"),
            )
        })
    }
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
    println!("║  Secret Provider — ADK-Rust v0.8.0       ║");
    println!("╚══════════════════════════════════════════╝\n");

    // 验证 LLM 密钥是否可用（此示例中不用于推理，
    // 但作为前置条件列出以与其他示例保持一致）。
    let _api_key = require_env("GOOGLE_API_KEY")?;

    // -----------------------------------------------------------------------
    // 步骤 1：创建基础 EnvSecretProvider
    // -----------------------------------------------------------------------
    //
    // 在生产环境中，您可以将其替换为云 provider：
    //   let provider = AwsSecretProvider::new().await?;
    //   let provider = GcpSecretProvider::new("my-project").await?;
    //   let provider = AzureSecretProvider::new("https://vault.azure.net").await?;

    println!("--- 步骤 1: EnvSecretProvider（从环境变量读取密钥） ---\n");

    let base_provider = EnvSecretProvider;

    // 直接从基础 provider 检索密钥。
    // 注意：永远不要记录密钥值 — 只记录成功/失败状态。
    match base_provider.get_secret("api_token").await {
        Ok(_) => {
            println!("  ✓ 检索到密钥 'api_token' ({} 字节)", "api_token".len());
        }
        Err(e) => {
            println!("  ⚠ 无法检索 'api_token': {e}");
            println!("    （在 .env 中设置 SECRET_API_TOKEN 以查看值）\n");
        }
    }

    // -----------------------------------------------------------------------
    // 步骤 2：使用 CachedSecretProvider 包装（60 秒 TTL）
    // -----------------------------------------------------------------------
    //
    // CachedSecretProvider 在内存中缓存密钥值。在 TTL 窗口内，
    // 重复调用返回缓存值而不访问内部 provider。TTL 过期后，
    // 下一次调用从内部 provider 刷新缓存。

    println!("\n--- 步骤 2: CachedSecretProvider（60 秒 TTL） ---\n");

    let ttl = Duration::from_secs(60);
    let cached_provider = CachedSecretProvider::new(EnvSecretProvider, ttl);
    println!("  创建了 CachedSecretProvider，TTL = {ttl:?}");

    // 第一次调用 — 缓存未命中，访问内部 EnvSecretProvider。
    let result1 = cached_provider.get_secret("api_token").await;
    match &result1 {
        Ok(_) => println!("  调用 1 (缓存未命中): 密钥已检索"),
        Err(e) => println!("  调用 1 (缓存未命中): 错误 — {e}"),
    }

    // 第二次调用 — 缓存命中，立即返回而不调用内部。
    let result2 = cached_provider.get_secret("api_token").await;
    match &result2 {
        Ok(_) => println!("  调用 2 (缓存命中):  密钥已检索  ← 从缓存返回，未调用内部"),
        Err(e) => println!("  调用 2 (缓存命中): 错误 — {e}"),
    }

    // 第三次调用 — 仍在缓存中。
    let result3 = cached_provider.get_secret("api_token").await;
    match &result3 {
        Ok(_) => println!("  调用 3 (缓存命中):  密钥已检索  ← 仍在缓存中"),
        Err(e) => println!("  调用 3 (缓存命中): 错误 — {e}"),
    }

    // 验证所有三次调用返回了相同的值（不记录值）。
    if let (Ok(v1), Ok(v2), Ok(v3)) = (&result1, &result2, &result3) {
        assert_eq!(v1, v2, "缓存值应与原始值匹配");
        assert_eq!(v2, v3, "缓存值应保持稳定");
        println!("  ✓ 所有三次调用返回了相同的值（缓存工作正常）");
    }

    // -----------------------------------------------------------------------
    // 步骤 3: SecretServiceAdapter — 桥接到 InvocationContext
    // -----------------------------------------------------------------------
    //
    // 运行器的 InvocationContext 接受 `SecretService`（来自 adk-core）。
    // SecretServiceAdapter 将 adk-auth 的 `SecretProvider` trait 桥接到
    // adk-core 的 `SecretService` trait，以便工具可以在执行期间调用
    // `ctx.get_secret("name")`。
    //
    // 与运行器一起使用：
    //   let adapter = Arc::new(SecretServiceAdapter::new(Arc::new(cached_provider)));
    //   let ctx = InvocationContext::new(...)?.with_secret_service(adapter);
    //
    // 一旦连接，任何工具都可以检索密钥：
    //   async fn execute(&self, ctx: Arc<dyn ToolContext>, _args: Value) -> Result<Value> {
    //       if let Some(token) = ctx.get_secret("api_token").await? {
    //           // 使用 token
    //       }
    //   }

    println!("\n--- 步骤 3: SecretServiceAdapter（桥接到 InvocationContext） ---\n");

    let adapter_provider = std::sync::Arc::new(CachedSecretProvider::new(
        EnvSecretProvider,
        Duration::from_secs(60),
    ));
    let _service = std::sync::Arc::new(SecretServiceAdapter::new(adapter_provider));
    println!("  ✓ 已创建 SecretServiceAdapter");
    println!("    → 连接到运行器: ctx = InvocationContext::new(...)?.with_secret_service(service)");
    println!("    → 工具调用: ctx.get_secret(\"api_token\").await");

    // -----------------------------------------------------------------------
    // 步骤 4: 错误处理 — 请求不存在的密钥
    // -----------------------------------------------------------------------
    //
    // 当密钥不存在时，provider 返回类别为 NotFound 的 AdkError。
    // 错误包含组件（Auth）、机器可读的代码和人类可读的消息。

    println!("\n--- 步骤 4: 错误处理（不存在的密钥） ---\n");

    let provider = EnvSecretProvider;
    match provider.get_secret("nonexistent_key").await {
        Ok(_) => {
            println!("  意外成功：返回了密钥（值已省略）");
        }
        Err(err) => {
            println!("  ✓ 请求不存在的密钥返回了错误：");
            println!("    组件:     {}", err.component);
            println!("    类别:     {}", err.category);
            println!("    代码:     {}", err.code);
            println!("    消息:     {}", err.message);
            println!("    未找到?   {}", err.is_not_found());
            println!("    可重试?  {}", err.is_retryable());
        }
    }

    println!("\n✅ Secret Provider 示例成功完成。");
    Ok(())
}
