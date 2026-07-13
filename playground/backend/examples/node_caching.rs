//! # 节点缓存示例
//!
//! 演示 ADK-Rust 基于 blake3 键的图节点结果 LRU 缓存，
//! 展示如何通过基于输入状态的哈希缓存节点输出来避免图工作流中的冗余计算。
//!
//! ## 演示内容
//!
//! - 配置带有 TTL 和内存 LRU 后端的 `NodeCachePolicy`
//! - 缓存命中行为：相同的输入状态立即返回缓存结果
//! - 缓存未命中行为：不同的输入状态触发重新执行
//! - TTL 过期：缓存条目在配置的持续时间后过期
//! - 基于节点名称 + 输入状态的 blake3 缓存键计算
//!
//! ## 前提条件
//!
//! - 设置 `GOOGLE_API_KEY` 环境变量（用于 Gemini LLM 提供程序）
//!
//! ## 运行
//!
//! ```bash
//! cargo run --manifest-path examples/node_caching/Cargo.toml
//! ```

use std::collections::HashMap;
use std::time::{Duration, Instant};

use tracing_subscriber::EnvFilter;

// ---------------------------------
// 共享辅助函数
// ---------------------------------

/// 要求一个环境变量，否则返回可操作性的错误消息。
///
/// 错误消息包含变量名和对 `.env.example` 的引用，
/// 使用户确切知道需要设置什么以及在哪里找到模板。
fn require_env(name: &str) -> anyhow::Result<String> {
    std::env::var(name).map_err(|_| {
        anyhow::anyhow!(
            "缺少必需的环境变量：{name}\n\
             请在您的 .env 文件中设置或通过 shell 导出。\n\
             请参阅 .env.example 了解所有必需的变量。"
        )
    })
}

/// 将 LLM 错误分类为人类可读的类别，并提供可操作的建议。
///
/// 检查错误消息中的常见模式（HTTP 状态码、关键词）
/// 并返回用户友好的解释和建议的修复方法。
#[allow(dead_code)]
fn classify_llm_error(err: &anyhow::Error) -> &'static str {
    let msg = err.to_string().to_lowercase();
    if msg.contains("401") || msg.contains("unauthorized") || msg.contains("invalid api key") {
        "身份验证失败。请检查 GOOGLE_API_KEY 是否有效且未过期。"
    } else if msg.contains("429") || msg.contains("rate limit") || msg.contains("quota") {
        "请求频率受限。请稍等片刻后重试，或检查您的 API 配额。"
    } else if msg.contains("token") || msg.contains("context length") {
        "上下文过长。对话超出了模型的 token 限制。"
    } else {
        "意外错误。请检查上面的错误详情。"
    }
}

/// 打印示例横幅，包含功能名称和版本号。
fn print_banner(feature_name: &str) {
    let title = format!("  {feature_name} — ADK-Rust v0.8.0");
    let width = title.len().max(42);
    let border = "═".repeat(width);
    let padded_title = format!("{title:<width$}");
    println!("╔═{border}═╗");
    println!("║ {padded_title} ║");
    println!("╚═{border}═╝\n");
}

/// 打印带编号的步骤标题。
fn print_step(number: usize, description: &str) {
    println!("--- 步骤 {number}：{description} ---\n");
}

/// 打印成功指示器。
fn print_success(message: &str) {
    println!("  ✓ {message}");
}

/// 打印进度指示器。
fn print_progress(message: &str) {
    println!("  → {message}");
}

/// 打印警告指示器。
#[allow(dead_code)]
fn print_warning(message: &str) {
    println!("  ⚠ {message}");
}

/// 打印总结部分。
fn print_summary(lines: &[&str]) {
    println!("\n--- 总结 ---\n");
    for line in lines {
        println!("  {line}");
    }
    println!("\n✅ 示例成功完成。");
}

// -----------------------------
// 节点缓存类型
// -----------------------------

/// 节点结果缓存的缓存后端配置。
#[derive(Debug, Clone)]
#[allow(dead_code)]
enum CacheBackend {
    /// 具有最大条目数的内存 LRU 缓存。
    InMemory { max_entries: usize },
}

/// 控制节点结果缓存方式的策略。
#[derive(Debug, Clone)]
#[allow(dead_code)]
struct NodeCachePolicy {
    /// 缓存结果的后端存储。
    backend: CacheBackend,
    /// 缓存条目的生存时间。`None` 表示条目永不过期。
    ttl: Option<Duration>,
}

/// 存储结果及其过期时间的缓存条目。
#[derive(Debug, Clone)]
struct CacheEntry {
    /// 缓存的结果值。
    value: String,
    /// 此条目的存储时间。
    stored_at: Instant,
    /// 此条目的 TTL。
    ttl: Option<Duration>,
}

impl CacheEntry {
    /// 检查此条目是否已过期。
    fn is_expired(&self) -> bool {
        match self.ttl {
            Some(ttl) => self.stored_at.elapsed() > ttl,
            None => false,
        }
    }
}

/// 内存 LRU 节点缓存。
///
/// 以 (node_name, input_state) 的 blake3 哈希为键存储节点执行结果。
/// 当缓存超过 `max_entries` 或 TTL 过期时，条目被逐出。
struct NodeCache {
    /// LRU 逐出前的最大条目数。
    max_entries: usize,
    /// 新条目的 TTL。
    ttl: Option<Duration>,
    /// 缓存存储（键 → 条目）。使用插入顺序实现 LRU。
    entries: HashMap<String, CacheEntry>,
    /// LRU 逐出的插入顺序。
    order: Vec<String>,
    /// 缓存统计信息。
    hits: usize,
    misses: usize,
}

impl NodeCache {
    /// 从策略创建新的节点缓存。
    fn new(policy: &NodeCachePolicy) -> Self {
        let max_entries = match policy.backend {
            CacheBackend::InMemory { max_entries } => max_entries,
        };
        Self {
            max_entries,
            ttl: policy.ttl,
            entries: HashMap::new(),
            order: Vec::new(),
            hits: 0,
            misses: 0,
        }
    }

    /// 按键查找缓存结果。未命中或过期时返回 `None`。
    fn get(&mut self, key: &str) -> Option<&str> {
        // 检查条目是否存在且未过期
        if let Some(entry) = self.entries.get(key) {
            if entry.is_expired() {
                // 移除过期条目
                self.entries.remove(key);
                self.order.retain(|k| k != key);
                self.misses += 1;
                return None;
            }
            self.hits += 1;
            Some(&self.entries[key].value)
        } else {
            self.misses += 1;
            None
        }
    }

    /// 将结果存入缓存，如果达到容量则逐出最旧条目。
    fn put(&mut self, key: String, value: String) {
        // 如果已存在则移除（以更新顺序）
        if self.entries.contains_key(&key) {
            self.order.retain(|k| k != &key);
        }

        // 如果达到容量且键尚不存在，逐出最旧条目
        if self.entries.len() >= self.max_entries && !self.entries.contains_key(&key) {
            if let Some(oldest_key) = self.order.first().cloned() {
                self.entries.remove(&oldest_key);
                self.order.remove(0);
            }
        }

        self.entries.insert(
            key.clone(),
            CacheEntry {
                value,
                stored_at: Instant::now(),
                ttl: self.ttl,
            },
        );
        self.order.push(key);
    }
}

/// 使用 blake3 从节点名称和输入状态计算缓存键。
///
/// 该键是节点名称与 JSON 序列化的输入状态拼接后的确定性哈希，
/// 确保相同输入产生相同键。
fn compute_cache_key(node_name: &str, input_state: &HashMap<String, String>) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(node_name.as_bytes());
    hasher.update(b":");

    // 排序键以确保哈希的确定性
    let mut keys: Vec<&String> = input_state.keys().collect();
    keys.sort();
    for key in keys {
        hasher.update(key.as_bytes());
        hasher.update(b"=");
        hasher.update(input_state[key].as_bytes());
        hasher.update(b";");
    }

    hasher.finalize().to_hex().to_string()
}

// ------------------------------
// 模拟节点执行
// ------------------------------

/// 模拟开销较大的 LLM 分析节点。
///
/// 在实际场景中，这会调用 Gemini API 来分析输入文本。
/// 人为延迟模拟 LLM 推理延迟。
async fn expensive_analysis_node(input: &str) -> String {
    // 模拟 LLM 处理时间
    tokio::time::sleep(Duration::from_millis(500)).await;
    format!("Analysis of '{input}': This is a comprehensive analysis result.")
}

// ---------------------------
// 主程序
// ---------------------------

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // --- 环境设置 ---
    dotenvy::dotenv().ok();
    // tracing_subscriber::fmt()
    //     .with_env_filter(
    //         EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
    //     )
    //     .init();

    print_banner("节点缓存");

    let api_key = require_env("GOOGLE_API_KEY")?;
    print_success(&format!("GOOGLE_API_KEY 已加载（{} 个字符）", api_key.len()));
    println!();

    // -----------------------------
    // 步骤 1：配置节点缓存
    // -----------------------------

    print_step(1, "配置节点缓存策略");

    let policy = NodeCachePolicy {
        backend: CacheBackend::InMemory { max_entries: 64 },
        ttl: Some(Duration::from_secs(5)),
    };

    let mut cache = NodeCache::new(&policy);

    print_success("NodeCachePolicy 已创建：");
    println!("      backend: InMemory {{ max_entries: 64 }}");
    println!("      ttl: 5s（为演示设置为较短时间）");
    println!();

    // ----------------------------------
    // 步骤 2：演示缓存未命中（首次执行）
    // ----------------------------------

    print_step(2, "执行节点 —— 缓存未命中（首次运行）");

    let input_state_1: HashMap<String, String> = HashMap::from([
        ("topic".to_string(), "rust concurrency".to_string()),
        ("depth".to_string(), "detailed".to_string()),
    ]);

    let cache_key_1 = compute_cache_key("analysis_node", &input_state_1);
    print_progress(&format!("缓存键（blake3）：{}", &cache_key_1[..16]));
    print_progress("正在查找缓存...");

    let start = Instant::now();
    let result_1 = match cache.get(&cache_key_1) {
        Some(cached) => {
            print_success("缓存命中 —— 返回缓存结果");
            cached.to_string()
        }
        None => {
            print_progress("缓存未命中 —— 正在执行节点...");
            let result = expensive_analysis_node("rust concurrency").await;
            cache.put(cache_key_1.clone(), result.clone());
            result
        }
    };
    let elapsed_1 = start.elapsed();

    print_success(&format!("结果：{result_1}"));
    print_success(&format!("耗时：{:.3}s（完整执行）", elapsed_1.as_secs_f64()));
    println!();

    // -------------------------------
    // 步骤 3：演示缓存命中（相同输入）
    // -------------------------------

    print_step(3, "执行节点 —— 缓存命中（相同输入）");

    let cache_key_2 = compute_cache_key("analysis_node", &input_state_1);
    print_progress(&format!("缓存键（blake3）：{}", &cache_key_2[..16]));
    assert_eq!(cache_key_1, cache_key_2, "相同输入应产生相同键");
    print_progress("正在查找缓存...");

    let start = Instant::now();
    let result_2 = match cache.get(&cache_key_2) {
        Some(cached) => {
            print_success("缓存命中 —— 返回缓存结果");
            cached.to_string()
        }
        None => {
            print_progress("缓存未命中 —— 正在执行节点...");
            let result = expensive_analysis_node("rust concurrency").await;
            cache.put(cache_key_2.clone(), result.clone());
            result
        }
    };
    let elapsed_2 = start.elapsed();

    print_success(&format!("结果：{result_2}"));
    print_success(&format!(
        "耗时：{:.6}s（来自缓存，即时！）",
        elapsed_2.as_secs_f64()
    ));
    print_success(&format!(
        "加速比：比首次执行快 {:.0}x",
        elapsed_1.as_secs_f64() / elapsed_2.as_secs_f64().max(0.000001)
    ));
    println!();

    // -----------------------------------------------------------------------
    // 步骤 4：演示缓存未命中（不同输入）
    // -----------------------------------------------------------------------

    print_step(4, "执行节点 —— 缓存未命中（不同输入）");

    let input_state_2: HashMap<String, String> = HashMap::from([
        ("topic".to_string(), "async runtime design".to_string()),
        ("depth".to_string(), "overview".to_string()),
    ]);

    let cache_key_3 = compute_cache_key("analysis_node", &input_state_2);
    print_progress(&format!("缓存键（blake3）：{}", &cache_key_3[..16]));
    print_progress("不同输入 → 不同缓存键");
    print_progress("正在查找缓存...");

    let start = Instant::now();
    let result_3 = match cache.get(&cache_key_3) {
        Some(cached) => {
            print_success("缓存命中 —— 返回缓存结果");
            cached.to_string()
        }
        None => {
            print_progress("缓存未命中 —— 正在执行节点...");
            let result = expensive_analysis_node("async runtime design").await;
            cache.put(cache_key_3.clone(), result.clone());
            result
        }
    };
    let elapsed_3 = start.elapsed();

    print_success(&format!("结果：{result_3}"));
    print_success(&format!("耗时：{:.3}s（完整执行，新输入）", elapsed_3.as_secs_f64()));
    println!();

    // ----------------------------
    // 步骤 5：演示 TTL 过期
    // ----------------------------

    print_step(5, "演示 TTL 过期");

    print_progress("等待 6 秒让 TTL（5 秒）过期...");
    tokio::time::sleep(Duration::from_secs(6)).await;
    print_success("TTL 已过期。使用原始输入重新执行...");

    let cache_key_4 = compute_cache_key("analysis_node", &input_state_1);
    print_progress(&format!("缓存键（blake3）：{}", &cache_key_4[..16]));
    print_progress("与步骤 2 相同的键，但条目应已过期");

    let start = Instant::now();
    let result_4 = match cache.get(&cache_key_4) {
        Some(cached) => {
            print_success("缓存命中 —— 返回缓存结果");
            cached.to_string()
        }
        None => {
            print_progress("缓存未命中（TTL 已过期）—— 正在重新执行节点...");
            let result = expensive_analysis_node("rust concurrency").await;
            cache.put(cache_key_4.clone(), result.clone());
            result
        }
    };
    let elapsed_4 = start.elapsed();

    print_success(&format!("结果：{result_4}"));
    print_success(&format!(
        "耗时：{:.3}s（TTL 过期后的完整执行）",
        elapsed_4.as_secs_f64()
    ));
    println!();

    // --------------------------------
    // 总结
    // --------------------------------

    print_summary(&[
        &format!("缓存命中次数：{}", cache.hits),
        &format!("缓存未命中次数：{}", cache.misses),
        &format!(
            "首次执行：{:.3}s（缓存未命中，完整 LLM 调用）",
            elapsed_1.as_secs_f64()
        ),
        &format!(
            "缓存执行：{:.6}s（缓存命中，即时）",
            elapsed_2.as_secs_f64()
        ),
        &format!(
            "不同输入：{:.3}s（缓存未命中，新键）",
            elapsed_3.as_secs_f64()
        ),
        &format!(
            "TTL 过期后：{:.3}s（缓存未命中，条目已过期）",
            elapsed_4.as_secs_f64()
        ),
        "blake3 哈希确保从输入状态生成确定性的缓存键。",
        "TTL 防止过时结果无限期保留。",
        "LRU 逐出将内存限制在 max_entries 以内。",
    ]);

    Ok(())
}

// -------------------------------
// 测试
// -------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_require_env_missing_variable() {
        let result = require_env("ADK_TEST_NONEXISTENT_VAR_CACHE_12345");
        assert!(result.is_err());
        let err = result.unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("ADK_TEST_NONEXISTENT_VAR_CACHE_12345"),
            "错误消息应包含变量名，实际得到：{msg}"
        );
        assert!(
            msg.contains(".env.example"),
            "错误消息应引用 .env.example，实际得到：{msg}"
        );
    }

    #[test]
    fn test_require_env_present_variable() {
        unsafe { std::env::set_var("ADK_TEST_CACHE_PRESENT_VAR", "test_value") };
        let result = require_env("ADK_TEST_CACHE_PRESENT_VAR");
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "test_value");
        unsafe { std::env::remove_var("ADK_TEST_CACHE_PRESENT_VAR") };
    }

    #[test]
    fn test_classify_llm_error_auth() {
        let err = anyhow::anyhow!("HTTP 401 Unauthorized");
        let classification = classify_llm_error(&err);
        assert!(classification.contains("身份验证"));
    }

    #[test]
    fn test_classify_llm_error_rate_limit() {
        let err = anyhow::anyhow!("HTTP 429 rate limit exceeded");
        let classification = classify_llm_error(&err);
        assert!(classification.contains("请求频率受限"));
    }

    #[test]
    fn test_classify_llm_error_context_length() {
        let err = anyhow::anyhow!("context length exceeded maximum token limit");
        let classification = classify_llm_error(&err);
        assert!(classification.contains("上下文过长"));
    }

    #[test]
    fn test_classify_llm_error_unknown() {
        let err = anyhow::anyhow!("some random network error");
        let classification = classify_llm_error(&err);
        assert!(classification.contains("意外错误"));
    }

    #[test]
    fn test_compute_cache_key_deterministic() {
        let state: HashMap<String, String> = HashMap::from([
            ("key1".to_string(), "value1".to_string()),
            ("key2".to_string(), "value2".to_string()),
        ]);

        let key_a = compute_cache_key("node_a", &state);
        let key_b = compute_cache_key("node_a", &state);
        assert_eq!(key_a, key_b, "相同输入应产生相同的缓存键");
    }

    #[test]
    fn test_compute_cache_key_different_node_names() {
        let state: HashMap<String, String> =
            HashMap::from([("key".to_string(), "value".to_string())]);

        let key_a = compute_cache_key("node_a", &state);
        let key_b = compute_cache_key("node_b", &state);
        assert_ne!(key_a, key_b, "不同的节点名称应产生不同的键");
    }

    #[test]
    fn test_compute_cache_key_different_state() {
        let state_a: HashMap<String, String> =
            HashMap::from([("key".to_string(), "value_a".to_string())]);
        let state_b: HashMap<String, String> =
            HashMap::from([("key".to_string(), "value_b".to_string())]);

        let key_a = compute_cache_key("node", &state_a);
        let key_b = compute_cache_key("node", &state_b);
        assert_ne!(key_a, key_b, "不同的状态应产生不同的键");
    }

    #[test]
    fn test_node_cache_miss_then_hit() {
        let policy = NodeCachePolicy {
            backend: CacheBackend::InMemory { max_entries: 10 },
            ttl: None,
        };
        let mut cache = NodeCache::new(&policy);

        // 首次查找应未命中
        assert!(cache.get("key1").is_none());
        assert_eq!(cache.misses, 1);

        // 存入值
        cache.put("key1".to_string(), "result1".to_string());

        // 第二次查找应命中
        assert_eq!(cache.get("key1"), Some("result1"));
        assert_eq!(cache.hits, 1);
    }

    #[test]
    fn test_node_cache_lru_eviction() {
        let policy = NodeCachePolicy {
            backend: CacheBackend::InMemory { max_entries: 2 },
            ttl: None,
        };
        let mut cache = NodeCache::new(&policy);

        cache.put("key1".to_string(), "val1".to_string());
        cache.put("key2".to_string(), "val2".to_string());
        // 这应逐出 key1（最旧）
        cache.put("key3".to_string(), "val3".to_string());

        assert!(cache.get("key1").is_none(), "key1 应被逐出");
        assert_eq!(cache.get("key2"), Some("val2"));
        assert_eq!(cache.get("key3"), Some("val3"));
    }

    #[test]
    fn test_node_cache_ttl_expiration() {
        let policy = NodeCachePolicy {
            backend: CacheBackend::InMemory { max_entries: 10 },
            ttl: Some(Duration::from_millis(1)), // 非常短的 TTL
        };
        let mut cache = NodeCache::new(&policy);

        cache.put("key1".to_string(), "val1".to_string());

        // 等待 TTL 过期
        std::thread::sleep(Duration::from_millis(10));

        // 现在应已过期
        assert!(cache.get("key1").is_none(), "条目应已过期");
        assert_eq!(cache.misses, 1);
    }

    #[test]
    fn test_cache_entry_not_expired() {
        let entry = CacheEntry {
            value: "test".to_string(),
            stored_at: Instant::now(),
            ttl: Some(Duration::from_secs(60)),
        };
        assert!(!entry.is_expired());
    }

    #[test]
    fn test_cache_entry_no_ttl_never_expires() {
        let entry = CacheEntry {
            value: "test".to_string(),
            stored_at: Instant::now() - Duration::from_secs(3600),
            ttl: None,
        };
        assert!(!entry.is_expired());
    }
}
