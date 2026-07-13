//! Cron 调度示例
//!
//! 演示 `adk-server` 提供的 Cron 调度 API：
//! - CronState 和 CronJobStore
//! - Axum 服务器，合并了 background_runs_router + cron_jobs_router
//! - 通过 POST /cron 创建定时任务
//! - 通过 GET /cron 列出任务
//! - 校验：无效的 cron 表达式 → 400
//! - 通过 PATCH /cron/{job_id} 暂停/恢复
//! - 通过 DELETE /cron/{job_id} 删除
//! - 短暂启动 cron 调度器循环
//!
//! 完全自包含——无需 API 密钥。

use anyhow::Result;
use axum::Router;
use serde_json::Value;
use tokio::net::TcpListener;

use adk_server::background::{
    BackgroundState, CronState, background_runs_router_with_state,
    cron_jobs_router_with_state, start_cron_scheduler, validate_cron_expression,
};

fn print_banner() {
    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║        Cron 调度 REST API — 完整示例                         ║");
    println!("║                                                              ║");
    println!("║  演示：CronState、CronJobStore、POST/GET/PATCH/               ║");
    println!("║  DELETE /cron、校验以及 cron 调度器循环。                      ║");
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

    // ─── 步骤 1：创建共享状态和服务器 ────────────────────────────────────
    print_section("步骤 1：创建 BackgroundState + CronState 和服务器");

    let bg_state = BackgroundState::new();
    let cron_state = CronState::new(bg_state.clone());
    println!("  ✓ BackgroundState 已创建");
    println!("  ✓ CronState 已创建（包装了 BackgroundState + CronJobStore）");

    let app: Router = Router::new()
        .merge(background_runs_router_with_state(bg_state.clone()))
        .merge(cron_jobs_router_with_state(cron_state.clone()));

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    println!("  ✓ Axum 服务器已绑定到 {addr}（路由：/runs + /cron）");

    // 在后台启动服务器
    let server_handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let base_url = format!("http://{addr}");
    let client = reqwest::Client::new();

    tokio::time::sleep(std::time::Duration::from_millis(50)).await;

    // ─── 步骤 2：校验 cron 表达式（编程方式）──────────────────────────────
    print_section("步骤 2：Cron 表达式校验（编程方式）");

    let valid_exprs = [
        "0 */5 * * * *",    // 每 5 分钟（6 字段）
        "0 0 * * * *",      // 每小时
        "0 30 9 * * Mon-Fri", // 工作日上午 9:30
    ];

    for expr in &valid_exprs {
        match validate_cron_expression(expr) {
            Ok(_schedule) => println!("  ✓ 有效：\"{expr}\""),
            Err(e) => println!("  ✗ 无效：\"{expr}\" → {e}"),
        }
    }

    let invalid_exprs = [
        "not a cron",
        "60 * * * *",       // 60 分钟无效
        "",                  // 空字符串
    ];

    for expr in &invalid_exprs {
        match validate_cron_expression(expr) {
            Ok(_) => println!("  ✗ 应该失败但通过了：\"{expr}\""),
            Err(e) => println!("  ✓ 已被拒绝：\"{expr}\" → {e}"),
        }
    }

    // ─── 步骤 3：通过 HTTP 创建定时任务 ───────────────────────────────────
    print_section("步骤 3：创建 Cron 任务（POST /cron）");

    let job1_body = serde_json::json!({
        "name": "每日报告生成器",
        "workflowId": "report-gen-v2",
        "cronExpression": "0 0 9 * * *",
        "input": {
            "reportType": "daily-summary",
            "recipients": ["team@example.com"]
        },
        "concurrencyPolicy": "skip"
    });

    let resp = client
        .post(format!("{base_url}/cron"))
        .json(&job1_body)
        .send()
        .await?;

    let status_code = resp.status();
    let body: Value = resp.json().await?;
    println!("  ✓ POST /cron → HTTP {status_code}");
    println!("    任务名称：{}", body["name"].as_str().unwrap_or(""));
    println!("    任务 ID： {}", body["jobId"].as_str().unwrap_or(""));
    println!("    状态：{}", body["status"].as_str().unwrap_or(""));
    let job1_id = body["jobId"].as_str().unwrap().to_string();

    // 创建第二个任务
    let job2_body = serde_json::json!({
        "name": "每小时健康检查",
        "workflowId": "health-check-v1",
        "cronExpression": "0 0 * * * *",
        "concurrencyPolicy": "allow"
    });

    let resp = client
        .post(format!("{base_url}/cron"))
        .json(&job2_body)
        .send()
        .await?;

    let body: Value = resp.json().await?;
    let job2_id = body["jobId"].as_str().unwrap().to_string();
    println!("  ✓ 已创建第二个任务：{}（ID：{job2_id}）", body["name"].as_str().unwrap_or(""));

    // ─── 步骤 4：校验错误——无效的 cron 表达式 ─────────────────────────────
    print_section("步骤 4：校验错误（无效 Cron → 400）");

    let bad_body = serde_json::json!({
        "name": "错误的任务",
        "workflowId": "some-workflow",
        "cronExpression": "this is not valid cron"
    });

    let resp = client
        .post(format!("{base_url}/cron"))
        .json(&bad_body)
        .send()
        .await?;

    let status_code = resp.status();
    let body: Value = resp.json().await?;
    println!("  ✓ POST /cron（无效表达式）→ HTTP {status_code}");
    println!("    错误：{}", body["error"].as_str().unwrap_or(""));
    println!("    原因：{}", body["reason"].as_str().unwrap_or(""));
    assert_eq!(status_code, 400);

    // ─── 步骤 5：列出所有定时任务 ─────────────────────────────────────────
    print_section("步骤 5：列出 Cron 任务（GET /cron）");

    let resp = client
        .get(format!("{base_url}/cron"))
        .send()
        .await?;

    let status_code = resp.status();
    let body: Value = resp.json().await?;
    let jobs = body.as_array().unwrap();
    println!("  ✓ GET /cron → HTTP {status_code}");
    println!("    任务总数：{}", jobs.len());
    for job in jobs {
        println!(
            "    • {}（{}）：表达式=\"{}\"，状态={}",
            job["name"].as_str().unwrap_or(""),
            job["jobId"].as_str().unwrap_or(""),
            job["cronExpression"].as_str().unwrap_or(""),
            job["status"].as_str().unwrap_or(""),
        );
    }

    // ─── 步骤 6：通过 PATCH 暂停/恢复 ─────────────────────────────────────
    print_section("步骤 6：暂停/恢复（PATCH /cron/{job_id}）");

    // 暂停第一个任务
    let patch_body = serde_json::json!({"status": "paused"});
    let resp = client
        .patch(format!("{base_url}/cron/{job1_id}"))
        .json(&patch_body)
        .send()
        .await?;

    let status_code = resp.status();
    let body: Value = resp.json().await?;
    println!("  ✓ PATCH /cron/{job1_id}（暂停）→ HTTP {status_code}");
    println!("    新状态：{}", body["status"].as_str().unwrap_or(""));
    assert_eq!(body["status"].as_str().unwrap(), "paused");

    // 恢复
    let patch_body = serde_json::json!({"status": "active"});
    let resp = client
        .patch(format!("{base_url}/cron/{job1_id}"))
        .json(&patch_body)
        .send()
        .await?;

    let status_code = resp.status();
    let body: Value = resp.json().await?;
    println!("  ✓ PATCH /cron/{job1_id}（恢复）→ HTTP {status_code}");
    println!("    新状态：{}", body["status"].as_str().unwrap_or(""));
    assert_eq!(body["status"].as_str().unwrap(), "active");

    // ─── 步骤 7：删除定时任务 ─────────────────────────────────────────────
    print_section("步骤 7：删除 Cron 任务（DELETE /cron/{job_id}）");

    let resp = client
        .delete(format!("{base_url}/cron/{job2_id}"))
        .send()
        .await?;

    let status_code = resp.status();
    println!("  ✓ DELETE /cron/{job2_id} → HTTP {status_code}");
    assert_eq!(status_code, 204);

    // 确认已删除
    let resp = client
        .get(format!("{base_url}/cron"))
        .send()
        .await?;

    let body: Value = resp.json().await?;
    let remaining = body.as_array().unwrap().len();
    println!("  ✓ 删除后剩余任务数：{remaining}");
    assert_eq!(remaining, 1);

    // 验证删除不存在的任务返回 404
    let resp = client
        .delete(format!("{base_url}/cron/{job2_id}"))
        .send()
        .await?;

    let status_code = resp.status();
    println!("  ✓ DELETE（已删除）→ HTTP {status_code}");
    assert_eq!(status_code, 404);

    // ─── 步骤 8：短暂启动 cron 调度器循环 ─────────────────────────────────
    print_section("步骤 8：Cron 调度器循环（简要演示）");

    println!("  启动 cron 调度器循环，持续 2 秒...");
    let scheduler_handle = start_cron_scheduler(cron_state.clone());

    // 让它跳动几次
    tokio::time::sleep(std::time::Duration::from_secs(2)).await;

    // 中止调度器
    scheduler_handle.abort();
    println!("  ✓ 调度器循环已运行 2 秒（每秒检查待执行的任务）");

    // 检查是否有任何执行发生（cron 表达式面向未来，
    // 因此很可能没有执行，但循环运行成功）
    let resp = client
        .get(format!("{base_url}/cron"))
        .send()
        .await?;

    let body: Value = resp.json().await?;
    let jobs = body.as_array().unwrap();
    for job in jobs {
        println!(
            "  任务 '{}'：已执行次数={}，活跃运行数={}",
            job["name"].as_str().unwrap_or(""),
            job["executionCount"].as_u64().unwrap_or(0),
            job["activeRunCount"].as_u64().unwrap_or(0),
        );
    }

    // ─── 总结 ─────────────────────────────────────────────────────────────
    print_section("总结");
    println!("  所有 Cron 调度 API 功能已演示：");
    println!("    ✓ BackgroundState + CronState 设置");
    println!("    ✓ 合并的 Axum 路由器（background_runs + cron_jobs）");
    println!("    ✓ POST /cron — 创建定时任务");
    println!("    ✓ GET /cron — 列出所有定时任务");
    println!("    ✓ 校验：无效的 cron 表达式 → HTTP 400");
    println!("    ✓ PATCH /cron/{{job_id}} — 暂停/恢复");
    println!("    ✓ DELETE /cron/{{job_id}} — 删除任务");
    println!("    ✓ start_cron_scheduler() — 后台调度循环");
    println!("    ✓ 并发策略：skip、allow、queue");
    println!();

    // 关闭服务器
    server_handle.abort();

    Ok(())
}
