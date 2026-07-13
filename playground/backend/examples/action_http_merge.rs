use adk_action::*;
use serde_json::json;
use std::collections::HashMap;

// ── Action 节点：HTTP 与 Merge ──
//
// 演示集成动作节点：
//   1. HTTP — 通过认证、标头和速率限制发起 API 调用
//   2. Merge — 合并来自并行分支的结果
//   3. Wait — 暂停执行（固定延迟、条件轮询）
//   4. Error handling — 重试、回退和停止模式

const THIN: &str = "────────────────────────────────────────────────────────";
const THICK: &str = "════════════════════════════════════════════════════════";

fn main() -> anyhow::Result<()> {
    println!("{THICK}");
    println!("  🌐 Action 节点：HTTP、Merge 与 Wait");
    println!("  API 调用、并行合并、延迟、错误处理");
    println!("{THICK}");

    // ── 1. HTTP 节点 — API 请求 ──
    println!("\n  ┌─ 1. HTTP 节点 — 带认证的 API 请求");

    let http_get = HttpNodeConfig {
        standard: make_standard_with_retry("fetch_users", "Fetch Users", 3),
        method: HttpMethod::Get,
        url: "https://api.example.com/users?active=true".into(),
        auth: HttpAuth::Bearer(BearerAuth {
            token: "{{secrets.api_token}}".into(),
        }),
        headers: HashMap::from([
            ("Accept".into(), "application/json".into()),
            ("X-Request-ID".into(), "{{request_id}}".into()),
        ]),
        body: HttpBody::None,
        response: HttpResponse {
            response_type: "json".into(),
            status_validation: Some("2xx".into()),
        },
        rate_limit: Some(RateLimit {
            max_requests: 100,
            window_ms: 60000,
        }),
    };

    println!("  │  {} {}", format!("{:?}", http_get.method), http_get.url);
    println!("  │  认证：Bearer（来自 secrets 的 token）");
    println!("  │  标头：{} 个自定义", http_get.headers.len());
    if let Some(rl) = &http_get.rate_limit {
        println!("  │  速率限制：{} 次请求 / {}ms", rl.max_requests, rl.window_ms);
    }
    println!("  │  重试：{:?}", http_get.standard.error_handling.mode);
    println!("  └─ ✅ GET 请求已配置\n");

    // ── 2. HTTP POST 带 JSON 请求体 ──
    println!("  ┌─ 2. HTTP POST — 发送 JSON 负载");

    let http_post = HttpNodeConfig {
        standard: make_standard("create_order", "Create Order"),
        method: HttpMethod::Post,
        url: "https://api.example.com/orders".into(),
        auth: HttpAuth::ApiKey(ApiKeyAuth {
            header: "X-API-Key".into(),
            value: "{{secrets.order_api_key}}".into(),
        }),
        headers: HashMap::from([("Content-Type".into(), "application/json".into())]),
        body: HttpBody::Json {
            data: json!({
                "customer_id": "{{customer.id}}",
                "items": "{{cart.items}}",
                "total": "{{cart.total}}"
            }),
        },
        response: HttpResponse {
            response_type: "json".into(),
            status_validation: Some("201".into()),
        },
        rate_limit: None,
    };

    println!("  │  {} {}", format!("{:?}", http_post.method), http_post.url);
    println!("  │  认证：API Key 标头");
    if let HttpBody::Json { data } = &http_post.body {
        println!("  │  请求体：{}", serde_json::to_string(data)?);
    }
    println!("  └─ ✅ POST 请求已配置\n");

    // ── 3. Merge 节点 — 合并并行结果 ──
    println!("  ┌─ 3. MERGE 节点 — 合并并行分支");

    let merge = MergeNodeConfig {
        standard: make_standard("combine_results", "Combine Search Results"),
        mode: MergeMode::WaitAll,
        required_count: None,
        combine_strategy: CombineStrategy::Array,
        timeout: Some(MergeTimeout {
            timeout_ms: 10000,
            on_timeout: "partial".into(),
        }),
    };

    println!("  │  模式：{:?} — 等待所有分支", merge.mode);
    println!("  │  策略：{:?} — 收集到数组", merge.combine_strategy);
    if let Some(t) = &merge.timeout {
        println!("  │  超时：{}ms → {}", t.timeout_ms, t.on_timeout);
    }

    // 模拟合并
    let branch_results = vec![
        json!({"source": "web", "results": 42}),
        json!({"source": "db", "results": 18}),
        json!({"source": "cache", "results": 7}),
    ];
    println!("  │");
    for r in &branch_results {
        println!(
            "  │  ← {} 返回了 {} 个结果",
            r["source"].as_str().unwrap_or("?"),
            r["results"]
        );
    }
    let total: i64 = branch_results
        .iter()
        .filter_map(|r| r["results"].as_i64())
        .sum();
    println!("  │  → 合并后：{} 个分支共 {} 个结果", branch_results.len(), total);
    println!("  └─ ✅ 所有分支已合并\n");

    // ── 4. Wait 节点 — 延迟执行 ──
    println!("  ┌─ 4. WAIT 节点 — 暂停执行");

    let wait_fixed = WaitNodeConfig {
        standard: make_standard("rate_limit_pause", "Rate Limit Pause"),
        wait_type: WaitType::Fixed,
        fixed: Some(FixedDuration {
            duration: 2000,
            unit: "ms".into(),
        }),
        until: None,
        webhook: None,
        condition: None,
    };

    let wait_condition = WaitNodeConfig {
        standard: make_standard("poll_deploy", "Poll Deployment"),
        wait_type: WaitType::Condition,
        fixed: None,
        until: None,
        webhook: None,
        condition: Some(ConditionPolling {
            condition: "deploy.status == 'complete'".into(),
            interval_ms: 5000,
            max_wait_ms: 300000,
        }),
    };

    if let Some(f) = &wait_fixed.fixed {
        println!("  │  固定延迟：{}{}", f.duration, f.unit);
    }
    if let Some(c) = &wait_condition.condition {
        println!("  │  轮询条件：\"{}\" 每 {}ms（最长 {}ms）",
            c.condition, c.interval_ms, c.max_wait_ms);
    }
    println!("  └─ ✅ Wait 节点已配置\n");

    // ── 5. 错误处理模式 ──
    println!("  ┌─ 5. 错误处理 — 重试、回退、停止");

    let modes = [
        ("Stop", ErrorHandling {
            mode: ErrorMode::Stop,
            retry_count: None,
            retry_delay: None,
            fallback_value: None,
        }),
        ("Retry", ErrorHandling {
            mode: ErrorMode::Retry,
            retry_count: Some(3),
            retry_delay: Some(1000),
            fallback_value: None,
        }),
        ("Fallback", ErrorHandling {
            mode: ErrorMode::Fallback,
            retry_count: None,
            retry_delay: None,
            fallback_value: Some(json!({"status": "default", "data": []})),
        }),
        ("Continue", ErrorHandling {
            mode: ErrorMode::Continue,
            retry_count: None,
            retry_delay: None,
            fallback_value: None,
        }),
    ];

    for (label, eh) in &modes {
        let detail = match eh.mode {
            ErrorMode::Stop => "出错时停止工作流".into(),
            ErrorMode::Retry => format!(
                "重试 {} 次，每次间隔 {}ms",
                eh.retry_count.unwrap_or(0),
                eh.retry_delay.unwrap_or(0)
            ),
            ErrorMode::Fallback => format!(
                "使用默认值：{}",
                eh.fallback_value.as_ref().map(|v| v.to_string()).unwrap_or_default()
            ),
            ErrorMode::Continue => "跳过错误，继续工作流".into(),
        };
        println!("  │  {label:10} → {detail}");
    }
    println!("  └─ ✅ 所有错误模式均可用\n");

    // ── 摘要 ──
    println!("{THICK}");
    println!("  ✅ HTTP、Merge 与 Wait 动作节点已演示");
    println!("  • HTTP 支持 GET/POST，使用 Bearer、Basic、API Key 认证");
    println!("  • Merge 合并并行分支（WaitAll/WaitAny/WaitN）");
    println!("  • Wait 通过固定延迟或条件轮询暂停");
    println!("  • 错误处理：停止、重试、回退或继续");
    println!("{THICK}");
    Ok(())
}

fn make_standard(id: &str, name: &str) -> StandardProperties {
    StandardProperties {
        id: id.into(),
        name: name.into(),
        description: None,
        position: None,
        error_handling: ErrorHandling {
            mode: ErrorMode::Stop,
            retry_count: None,
            retry_delay: None,
            fallback_value: None,
        },
        tracing: Tracing {
            enabled: true,
            log_level: LogLevel::Info,
        },
        callbacks: Callbacks::default(),
        execution: ExecutionControl {
            timeout: 30000,
            condition: None,
        },
        mapping: InputOutputMapping {
            input_mapping: None,
            output_key: format!("{id}_output"),
        },
    }
}

fn make_standard_with_retry(id: &str, name: &str, retries: u32) -> StandardProperties {
    StandardProperties {
        error_handling: ErrorHandling {
            mode: ErrorMode::Retry,
            retry_count: Some(retries),
            retry_delay: Some(1000),
            fallback_value: None,
        },
        ..make_standard(id, name)
    }
}
