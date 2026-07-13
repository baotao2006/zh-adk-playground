//! 后台运行示例
//!
//! 演示 `adk-server` 中的后台运行 REST API：
//! - BackgroundState 和 BackgroundRunner
//! - 使用 background_runs_router 的 Axum 服务器
//! - 通过 POST /runs 提交运行
//! - 通过 GET /runs/{run_id} 轮询状态
//! - 通过 DELETE /runs/{run_id} 取消运行
//!
//! 完全自包含 —— 无需 API 密钥。

use anyhow::Result;
use axum::Router;
use serde_json::Value;
use tokio::net::TcpListener;

use adk_server::background::{
    BackgroundState, background_runs_router_with_state,
};

fn print_banner() {
    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║         后台运行 REST API — 完整示例                        ║");
    println!("║                                                              ║");
    println!("║  演示内容：BackgroundState、BackgroundRunner、                ║");
    println!("║  POST /runs、GET /runs/{{id}}、DELETE /runs/{{id}}                ║");
    println!("╚══════════════════════════════════════════════════════════════╝");
    println!();
}

fn print_section(title: &str) {
    println!("\n┌─────────────────────────────────────────────────────────────┐");
    println!("│ {title:<60}│");
    println!("└─────────────────────────────────────────────────────────────┘");
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter("info")
        .with_target(false)
        .init();

    print_banner();

    // ─── 步骤 1：创建 BackgroundState 和服务器 ───────────────────────
    print_section("步骤 1：创建 BackgroundState 和 Axum 服务器");

    let bg_state = BackgroundState::new();
    println!("  ✓ 已创建 BackgroundState（RunStore + BackgroundRunner）");

    let app: Router = Router::new()
        .merge(background_runs_router_with_state(bg_state.clone()));

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    println!("  ✓ Axum 服务器已绑定到 {addr}");

    // 在后台启动服务器
    let server_handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let base_url = format!("http://{addr}");
    let client = reqwest::Client::new();

    // 等待服务器启动
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;

    // ─── 步骤 2：通过 POST /runs 提交运行 ─────────────────────────────
    print_section("步骤 2：提交后台运行（POST /runs）");

    let submit_body = serde_json::json!({
        "workflowId": "data-pipeline-v1",
        "input": {
            "source": "s3://bucket/data.csv",
            "format": "csv"
        },
        "timeoutSecs": 60,
        "maxRetries": 2
    });

    let resp = client
        .post(format!("{base_url}/runs"))
        .json(&submit_body)
        .send()
        .await?;

    let status_code = resp.status();
    let body: Value = resp.json().await?;
    println!("  ✓ POST /runs → HTTP {status_code}");
    println!("    响应：{}", serde_json::to_string_pretty(&body)?);

    let run_id = body["runId"].as_str().unwrap().to_string();
    println!("  ✓ 运行 ID：{run_id}");

    // ─── 步骤 3：通过 GET /runs/{run_id} 轮询状态 ──────────────────────
    print_section("步骤 3：轮询运行状态（GET /runs/{run_id}）");

    // 轮询几次以展示状态变化
    for attempt in 1..=3 {
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;

        let resp = client
            .get(format!("{base_url}/runs/{run_id}"))
            .send()
            .await?;

        let status_code = resp.status();
        let body: Value = resp.json().await?;
        let run_status = body["status"].as_str().unwrap_or("unknown");
        println!("  [{attempt}] GET /runs/{run_id} → HTTP {status_code}");
        println!("      状态：{run_status}");
        println!("      更新时间：{}", body["updatedAt"].as_str().unwrap_or(""));

        if run_status == "completed" || run_status == "failed" {
            if let Some(result) = body.get("result") {
                println!("      结果：{result}");
            }
            break;
        }
    }

    // ─── 步骤 4：提交另一个运行并取消它 ────────────────────────
    print_section("步骤 4：取消运行（DELETE /runs/{run_id}）");

    // 提交第二个运行，使用更长的超时以确保可以取消它
    let submit_body2 = serde_json::json!({
        "workflowId": "long-running-analysis",
        "input": {
            "dataset": "production-logs",
            "window": "7d"
        },
        "timeoutSecs": 300
    });

    let resp = client
        .post(format!("{base_url}/runs"))
        .json(&submit_body2)
        .send()
        .await?;

    let body: Value = resp.json().await?;
    let run_id_2 = body["runId"].as_str().unwrap().to_string();
    println!("  ✓ 已提交第二个运行：{run_id_2}");

    // 短暂延迟后取消
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;

    let resp = client
        .delete(format!("{base_url}/runs/{run_id_2}"))
        .send()
        .await?;

    let status_code = resp.status();
    let body: Value = resp.json().await?;
    let run_status = body["status"].as_str().unwrap_or("unknown");
    println!("  ✓ DELETE /runs/{run_id_2} → HTTP {status_code}");
    println!("    取消后状态：{run_status}");

    // ─── 步骤 5：验证第一个运行已完成 ──────────────────────────
    print_section("步骤 5：最终状态检查");

    tokio::time::sleep(std::time::Duration::from_millis(100)).await;

    let resp = client
        .get(format!("{base_url}/runs/{run_id}"))
        .send()
        .await?;

    let body: Value = resp.json().await?;
    println!("  运行 1（{run_id}）：");
    println!("    状态：{}", body["status"].as_str().unwrap_or("unknown"));
    if let Some(result) = body.get("result") {
        if !result.is_null() {
            println!("    结果：{result}");
        }
    }

    let resp = client
        .get(format!("{base_url}/runs/{run_id_2}"))
        .send()
        .await?;

    let body: Value = resp.json().await?;
    println!("  运行 2（{run_id_2}）：");
    println!("    状态：{}", body["status"].as_str().unwrap_or("unknown"));

    // ─── 步骤 6：错误处理 —— 不存在的运行 ───────────────────────
    print_section("步骤 6：错误处理（不存在的运行）");

    let resp = client
        .get(format!("{base_url}/runs/non-existent-id"))
        .send()
        .await?;

    let status_code = resp.status();
    let body: Value = resp.json().await?;
    println!("  ✓ GET /runs/non-existent-id → HTTP {status_code}");
    println!("    错误：{}", body["error"].as_str().unwrap_or(""));

    // ─── 总结 ─────────────────────────────────────────────────────────
    print_section("总结");
    println!("  所有后台运行 API 功能已演示：");
    println!("    ✓ 带 RunStore + BackgroundRunner 的 BackgroundState");
    println!("    ✓ POST /runs — 提交工作流运行");
    println!("    ✓ GET /runs/{{run_id}} — 轮询运行状态");
    println!("    ✓ DELETE /runs/{{run_id}} — 取消正在运行的工作流");
    println!("    ✓ 对不存在运行的错误处理");
    println!("    ✓ 运行生命周期：queued（排队中）→ running（运行中）→ completed/cancelled（已完成/已取消）");
    println!();

    // 关闭服务器
    server_handle.abort();

    Ok(())
}
