//! 评估展示——演示 `adk-eval` 中的评估竞争对等功能。
//!
//! 本示例演练所有 10 项新功能，无需 API 密钥或外部服务。
//! 需要 LLM 的功能（StructuredJudge、ConversationScorer）直接演示了解析/配置逻辑。
//!
//! 运行：`cargo run -p eval-showcase`

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use adk_eval::ab_comparator::wilcoxon_signed_rank;
use adk_eval::annotation::{AnnotationRecord, AnnotationStore, HumanVerdict};
use adk_eval::baseline::BaselineStore;
use adk_eval::conversation_scorer::{ConversationMetrics, ConversationScorerConfig};
use adk_eval::cost_tracker::CostTracker;
use adk_eval::embedding_scorer::cosine_similarity;
use adk_eval::junit_reporter::JunitReporter;
use adk_eval::report::{EvaluationReport, EvaluationResult, Failure};
use adk_eval::structured_judge::{StructuredVerdict, extract_json_from_text};
use adk_eval::test_generator::{EvalCaseMetadata, GeneratorConfig, TestGenerator};
use adk_eval::trace_analyzer::{ToolCallRecord, TraceAnalyzer};

use adk_core::{Content, Event, LlmRequest, LlmResponse, Part};

fn main() {
    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║           ADK-Eval 竞争对等功能展示                        ║");
    println!("╚══════════════════════════════════════════════════════════════╝");
    println!();

    demo_structured_judge();
    demo_cost_tracker();
    demo_trace_analyzer();
    demo_baseline_store();
    demo_junit_reporter();
    demo_annotation_store();
    demo_wilcoxon();
    demo_test_generator();
    demo_conversation_scorer();
    demo_embedding_scorer();

    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║                   所有演示完成！                            ║");
    println!("╚══════════════════════════════════════════════════════════════╝");
}

// ────────────────────────────────────────────────
// 1. StructuredJudge — extract_json_from_text() 与 verdict 解析
// ───────────────────────────────────────────────

fn demo_structured_judge() {
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  1. StructuredJudge — 从 LLM 文本中提取 JSON");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!();

    // 模拟的 LLM 输出，JSON 包裹在 Markdown 围栏中
    let llm_output = r#"经过仔细分析，以下是我的评估：

```json
{"score": 0.85, "reasoning": "响应抓住了关键点，但遗漏了一些细微差别。", "verdict": "partial"}
```

评估到此结束。"#;

    let json = extract_json_from_text(llm_output).expect("应能提取 JSON");
    let verdict: StructuredVerdict =
        serde_json::from_value(json).expect("应能反序列化 verdict");

    println!("  输入：     LLM 文本，内嵌 JSON 于 Markdown 围栏中");
    println!("  分数：     {:.2}", verdict.score);
    println!("  裁决：     {:?}", verdict.verdict);
    println!("  推理：     {}", verdict.reasoning);
    println!();

    // 原始 JSON 提取
    let raw = r#"{"score": 1.0, "reasoning": "完美匹配", "verdict": "pass"}"#;
    let json2 = extract_json_from_text(raw).expect("原始 JSON 提取");
    let verdict2: StructuredVerdict = serde_json::from_value(json2).unwrap();
    println!("  原始 JSON：分数={:.2}，裁决={:?}", verdict2.score, verdict2.verdict);

    // 无 JSON 时的回退
    let garbage = "我认为总体上还不错。";
    let result = extract_json_from_text(garbage);
    println!("  无 JSON：  extract 返回 None = {}", result.is_none());
    println!();
}

// ───────────────────────────────────────────────
// 2. CostTracker — compute_cost() 与 token 计数
// ───────────────────────────────────────────────

fn demo_cost_tracker() {
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  2. CostTracker — token 成本计算");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!();

    let tracker = CostTracker::new();

    // 计算已知模型的成本
    let models = [
        ("gpt-4o", 2000u64, 800u64),
        ("gemini-2.5-flash", 5000, 1200),
        ("claude-3.5-sonnet", 3000, 1000),
    ];

    for (model, prompt, completion) in models {
        match tracker.compute_cost(model, prompt, completion) {
            Some(cost) => {
                println!(
                    "  {:<20} prompt={:<5} completion={:<5} → ${:.6}",
                    model, prompt, completion, cost
                );
            }
            None => {
                println!("  {:<20}（未配置定价）", model);
            }
        }
    }

    // 未知模型返回 None
    let unknown = tracker.compute_cost("unknown-model-xyz", 100, 50);
    println!();
    println!("  未知模型成本：{:?}", unknown);
    println!();
}

// ───────────────────────────────────────────
// 3. TraceAnalyzer — 检测冗余工具调用和循环
// ───────────────────────────────────────────

fn demo_trace_analyzer() {
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  3. TraceAnalyzer — 效率评分");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!();

    let analyzer = TraceAnalyzer::new();

    // 包含冗余调用的序列
    let calls = vec![
        ToolCallRecord {
            name: "read_file".into(),
            args: serde_json::json!({"path": "config.toml"}),
        },
        ToolCallRecord {
            name: "read_file".into(),
            args: serde_json::json!({"path": "config.toml"}),
        },
        ToolCallRecord {
            name: "read_file".into(),
            args: serde_json::json!({"path": "config.toml"}),
        },
        ToolCallRecord {
            name: "write_file".into(),
            args: serde_json::json!({"path": "output.txt", "content": "hello"}),
        },
        ToolCallRecord { name: "search".into(), args: serde_json::json!({"query": "rust async"}) },
        ToolCallRecord { name: "search".into(), args: serde_json::json!({"query": "rust async"}) },
    ];

    let analysis = analyzer.analyze_tool_calls(&calls);

    println!("  工具调用数：     {}", analysis.total_tool_calls);
    println!("  唯一工具数：    {}", analysis.unique_tools);
    println!("  有效调用数：    {}", analysis.useful_tool_calls);
    println!("  效率：          {:.1}%", analysis.efficiency_score * 100.0);
    println!("  诊断信息：");
    for diag in &analysis.diagnostics {
        println!("    [{:?}] {}", diag.pattern_type, diag.description);
    }
    println!();
}

// ─────────────────────────────────────────
// 4. BaselineStore — 保存、加载、检查回归
// ─────────────────────────────────────────

fn demo_baseline_store() {
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  4. BaselineStore — 回归检测");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!();

    let dir = tempfile::tempdir().expect("创建临时目录");
    let baseline_path = dir.path().join("baseline.json");
    let store = BaselineStore::new(&baseline_path);

    // 保存基线指标
    let mut metrics = HashMap::new();
    let mut accuracy = HashMap::new();
    accuracy.insert("case_1".to_string(), 0.95);
    accuracy.insert("case_2".to_string(), 0.88);
    metrics.insert("accuracy".to_string(), accuracy);

    store.save("weather_agent_eval", &metrics).expect("保存基线");
    println!("  已保存基线：accuracy case_1=0.95，case_2=0.88");

    // 重新加载
    let loaded = store.load().expect("加载").expect("基线存在");
    println!("  已加载基线：eval_set_id={}", loaded.eval_set_id);

    // 使用略低的指标检查
    let mut degraded = metrics.clone();
    degraded.get_mut("accuracy").unwrap().insert("case_1".to_string(), 0.78);

    let regressions = store.check_regressions(&degraded, 0.05).expect("检查");
    println!("  将 case_1 降至 0.78（容差=0.05）：");
    for reg in &regressions {
        println!(
            "    回归：{} / {} — 基线={:.2}，当前={:.2}，差值={:.2}",
            reg.metric_name, reg.case_id, reg.baseline_value, reg.current_value, reg.delta
        );
    }

    // 在容差范围内无回归
    let mut within_tolerance = metrics.clone();
    within_tolerance.get_mut("accuracy").unwrap().insert("case_1".to_string(), 0.92);
    let no_reg = store.check_regressions(&within_tolerance, 0.05).expect("检查");
    println!("  在容差范围内（0.92）：回归数={}", no_reg.len());
    println!();
}

// ────────────────────────────────────────────
// 5. JunitReporter — 从评估报告生成 JUnit XML
// ────────────────────────────────────────────

fn demo_junit_reporter() {
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  5. JunitReporter — 面向 CI 的 XML 输出");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!();

    let results = vec![
        EvaluationResult::passed(
            "greeting_test",
            HashMap::from([("quality".to_string(), 0.95)]),
            Duration::from_millis(120),
        ),
        EvaluationResult::failed(
            "math_test",
            HashMap::from([("accuracy".to_string(), 0.3)]),
            vec![Failure::new(
                "accuracy",
                serde_json::Value::String("42".to_string()),
                serde_json::Value::String("41".to_string()),
                0.3,
                0.8,
            )],
            Duration::from_millis(200),
        ),
    ];

    let started_at = chrono::Utc::now();
    let report = EvaluationReport::new("demo-run-001", results, started_at);
    let xml = JunitReporter::generate(&report, "eval_showcase_suite").expect("生成 XML");

    println!("  已生成 JUnit XML（{} 字节）：", xml.len());
    println!();
    // 打印前几行
    for line in xml.lines().take(8) {
        println!("    {line}");
    }
    if xml.lines().count() > 8 {
        println!("    ……");
    }
    println!();
}

// ──────────────────────────────────────────
// 6. AnnotationStore — JSONL 导出和导入
// ──────────────────────────────────────────

fn demo_annotation_store() {
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  6. AnnotationStore — JSONL 导出/导入");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!();

    let dir = tempfile::tempdir().expect("创建临时目录");
    let jsonl_path = dir.path().join("annotations.jsonl");

    // 手动创建样本注释记录（模拟导出 + 人工审核）
    let records = vec![
        AnnotationRecord {
            case_id: "case_weather".to_string(),
            input: "巴黎的天气怎么样？".to_string(),
            expected_response: Some("巴黎的天气晴朗，22°C。".to_string()),
            actual_response: Some("今天巴黎天气晴朗温暖。".to_string()),
            verdict: Some(HumanVerdict {
                score: 0.85,
                reasoning: "捕获了关键信息，但遗漏了确切温度。".to_string(),
                annotator_id: "reviewer_1".to_string(),
            }),
        },
        AnnotationRecord {
            case_id: "case_joke".to_string(),
            input: "给我讲个笑话".to_string(),
            expected_response: Some(
                "为什么科学家不相信原子？因为它们组成了万物！".to_string(),
            ),
            actual_response: Some(
                "给你讲个笑话：假面条叫什么？意大利面（impasta）！".to_string(),
            ),
            verdict: Some(HumanVerdict {
                score: 0.7,
                reasoning: "不同的笑话，但仍然有趣且合适。".to_string(),
                annotator_id: "reviewer_2".to_string(),
            }),
        },
    ];

    // 写入 JSONL
    let content: String =
        records.iter().map(|r| serde_json::to_string(r).unwrap()).collect::<Vec<_>>().join("\n");
    std::fs::write(&jsonl_path, &content).expect("写入 jsonl");
    println!("  已导出 {} 条记录到 JSONL", records.len());

    // 使用有效的 case ID 导入
    let valid_ids: HashSet<String> =
        ["case_weather", "case_joke", "case_unknown"].iter().map(|s| s.to_string()).collect();
    let (imported, warnings) = AnnotationStore::import(&jsonl_path, &valid_ids).expect("导入");

    println!("  已导入 {} 条记录，{} 条警告", imported.len(), warnings.len());
    for rec in &imported {
        if let Some(verdict) = &rec.verdict {
            println!(
                "    {} — 分数={:.2}，标注者={}",
                rec.case_id, verdict.score, verdict.annotator_id
            );
        }
    }
    println!();
}

// ─────────────────────────────────────────────
// 7. Wilcoxon 符号秩检验 — A/B 统计比较
// ─────────────────────────────────────────────

fn demo_wilcoxon() {
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  7. Wilcoxon 符号秩检验 — A/B 显著性测试");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!();

    // 场景 1：明显胜出（智能体 A 持续更好）
    let diffs_clear = vec![0.3, 0.25, 0.4, 0.35, 0.28, 0.32, 0.38, 0.27, 0.31, 0.29];
    let p_clear = wilcoxon_signed_rank(&diffs_clear);
    println!("  持续正差值：p={:.6}（显著={}）", p_clear, p_clear < 0.05);

    // 场景 2：混合结果（无明显胜出）
    let diffs_mixed = vec![0.1, -0.15, 0.05, -0.08, 0.12, -0.1, 0.03, -0.07, 0.09, -0.11];
    let p_mixed = wilcoxon_signed_rank(&diffs_mixed);
    println!("  混合差值：         p={:.6}（显著={}）", p_mixed, p_mixed < 0.05);

    // 场景 3：全零（无差异）
    let diffs_zero = vec![0.0, 0.0, 0.0, 0.0, 0.0];
    let p_zero = wilcoxon_signed_rank(&diffs_zero);
    println!("  全零：             p={:.6}（显著={}）", p_zero, p_zero < 0.05);

    // 空输入
    let p_empty = wilcoxon_signed_rank(&[]);
    println!("  空输入：           p={:.6}", p_empty);
    println!();
}

// ───────────────────────────────────────────
// 8. TestGenerator — 无需 LLM 的 generate_from_events()
// ────────────────────────────────────────────

fn demo_test_generator() {
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  8. TestGenerator — 从事件生成（无需 LLM）");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!();

    // TestGenerator 结构需要一个模拟 LLM（实际不会被调用）
    let mock_llm = std::sync::Arc::new(MockLlm);

    let config = GeneratorConfig { cases_per_description: 3, include_tool_expectations: true };
    let generator = TestGenerator::with_config(mock_llm, config);

    // 模拟生产事件
    let mut events = Vec::new();

    // 用户询问天气
    let mut user_event = Event::new("inv_1");
    user_event.llm_response = LlmResponse {
        content: Some(Content::new("user").with_text("东京的天气怎么样？")),
        ..Default::default()
    };
    events.push(user_event);

    // 智能体调用工具并回复
    let mut model_event = Event::new("inv_1");
    model_event.llm_response = LlmResponse {
        content: Some(Content {
            role: "model".to_string(),
            parts: vec![
                Part::FunctionCall {
                    name: "get_weather".to_string(),
                    args: serde_json::json!({"city": "Tokyo", "units": "metric"}),
                    id: Some("call_1".to_string()),
                    thought_signature: None,
                },
                Part::Text { text: "东京的天气是 18°C，部分多云。".to_string() },
            ],
        }),
        ..Default::default()
    };
    events.push(model_event);

    let cases = generator.generate_from_events(&events).expect("从事件生成");

    println!("  从 {} 个事件生成了 {} 个评估用例", events.len(), cases.len());
    for case in &cases {
        println!("  用例 ID：{}", case.eval_id);
        println!("  标签：{:?}", case.tags);
        for turn in &case.conversation {
            println!("    轮次：输入=\"{}\"", turn.user_content.get_text());
            if let Some(resp) = &turn.final_response {
                println!("            响应=\"{}\"", resp.get_text());
            }
            if let Some(data) = &turn.intermediate_data {
                for tool in &data.tool_uses {
                    println!("            工具调用：{}({})", tool.name, tool.args);
                }
            }
        }
    }

    // 展示元数据结构
    let meta = EvalCaseMetadata { generated: true, source: Some("events".to_string()) };
    println!("  元数据：{:?}", meta);
    println!();
}

// ───────────────────────────────────────────
// 9. ConversationScorer — 配置创建与指标结构
// ───────────────────────────────────────────

fn demo_conversation_scorer() {
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  9. ConversationScorer — 配置与指标");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!();

    // 展示配置
    let config = ConversationScorerConfig::default();
    println!("  默认配置：");
    println!("    context_retention_threshold: {}", config.context_retention_threshold);
    println!("    goal_completion_threshold:   {}", config.goal_completion_threshold);
    println!("    coherence_threshold:         {}", config.coherence_threshold);
    println!("    topic_drift_threshold:       {}", config.topic_drift_threshold);
    println!();

    // 自定义配置
    let custom = ConversationScorerConfig {
        context_retention_threshold: 0.8,
        goal_completion_threshold: 0.9,
        coherence_threshold: 0.75,
        topic_drift_threshold: 0.85,
    };
    let json = serde_json::to_string_pretty(&custom).unwrap();
    println!("  自定义配置 JSON：");
    for line in json.lines() {
        println!("    {line}");
    }
    println!();

    // 展示指标结构
    let metrics = ConversationMetrics {
        context_retention: 0.92,
        goal_completion: 0.87,
        coherence: 0.95,
        topic_drift: 0.88,
    };
    println!("  示例指标：");
    println!("    context_retention：{:.2}", metrics.context_retention);
    println!("    goal_completion：  {:.2}", metrics.goal_completion);
    println!("    coherence：        {:.2}", metrics.coherence);
    println!("    topic_drift：      {:.2}", metrics.topic_drift);
    println!();
}

// ─────────────────────────────────────────────
// 10. EmbeddingScorer — cosine_similarity() 与示例向量
// ─────────────────────────────────────────────

fn demo_embedding_scorer() {
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  10. EmbeddingScorer — 余弦相似度");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!();

    // 相同向量 → 相似度 1.0
    let v1 = vec![0.5_f32, 0.8, 0.3, 0.9, 0.1];
    let sim_identical = cosine_similarity(&v1, &v1);
    println!("  相同向量：         {:.6}", sim_identical);

    // 相似向量（小扰动）
    let v2 = vec![0.52_f32, 0.78, 0.31, 0.88, 0.12];
    let sim_similar = cosine_similarity(&v1, &v2);
    println!("  相似向量：         {:.6}", sim_similar);

    // 正交向量
    let a = vec![1.0_f32, 0.0, 0.0];
    let b = vec![0.0_f32, 1.0, 0.0];
    let sim_orthogonal = cosine_similarity(&a, &b);
    println!("  正交向量：         {:.6}", sim_orthogonal);

    // 相反向量（截断为 0.0）
    let c = vec![1.0_f32, 0.0, 0.0];
    let d = vec![-1.0_f32, 0.0, 0.0];
    let sim_opposite = cosine_similarity(&c, &d);
    println!("  相反向量：         {:.6}（从 -1.0 截断）", sim_opposite);

    // 零向量边界情况
    let zero = vec![0.0_f32, 0.0, 0.0];
    let sim_zero = cosine_similarity(&v1[..3], &zero);
    println!("  零向量：           {:.6}", sim_zero);

    // 维度不匹配
    let short = vec![1.0_f32, 2.0];
    let long = vec![1.0_f32, 2.0, 3.0];
    let sim_mismatch = cosine_similarity(&short, &long);
    println!("  维度不匹配：       {:.6}", sim_mismatch);
    println!();
}

// ────────────────────────────────────────────
// TestGenerator 的模拟 LLM（在 generate_from_events 中实际不会被调用）
// ────────────────────────────────────────────

struct MockLlm;

#[async_trait::async_trait]
impl adk_core::Llm for MockLlm {
    fn name(&self) -> &str {
        "mock-llm"
    }

    async fn generate_content(
        &self,
        _request: LlmRequest,
        _stream: bool,
    ) -> adk_core::Result<adk_core::LlmResponseStream> {
        unimplemented!("MockLlm 不打算在本示例中被调用")
    }
}
