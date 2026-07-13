//! # Schema Normalization 演示
//!
//! 演示 ADK-Rust 的 provider 感知 schema 标准化功能。
//!
//! 每个 LLM provider 对函数调用的 JSON Schema 要求都不同。
//! ADK-Rust 在请求时使用 provider 特定的适配器来标准化 schema，
//! 使得 MCP 工具能在所有 provider 间无缝工作，无需手动调整 schema。
//!
//! ## 本示例展示的内容：
//!
//! 1. 同一原始 MCP 工具 schema 在不同 provider 下被标准化为不同结果
//! 2. Gemini 应用破坏性变换（解析 $ref、折叠组合器）
//! 3. OpenAI Strict 保留结构但添加 `additionalProperties: false`
//! 4. Anthropic 以最小改动传递大多数特性
//! 5. 工具名称截断安全处理多字节 UTF-8
//!
//! ## 运行
//!
//! ```bash
//! cargo run -p schema-normalization-example
//! ```

use adk_core::{GenericSchemaAdapter, SchemaAdapter, SchemaCache};
use adk_gemini::schema_adapter::GeminiSchemaAdapter;
use adk_model::anthropic::AnthropicSchemaAdapter;
use adk_model::openai::{OpenAiSchemaAdapter, OpenAiStrictSchemaAdapter};
use serde_json::json;

fn main() {
    tracing_subscriber::fmt().with_env_filter("info").with_target(false).init();

    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║       ADK-Rust: Provider 感知的 Schema 标准化               ║");
    println!("╚══════════════════════════════════════════════════════════════╝\n");

    // 一个复杂的 MCP 工具 schema，包含不同 provider 处理方式不同的特性
    let raw_schema = json!({
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "definitions": {
            "Address": {
                "type": "object",
                "properties": {
                    "street": { "type": "string" },
                    "city": { "type": "string" },
                    "zip": { "type": "string", "format": "postal-code" }
                },
                "additionalProperties": false
            }
        },
        "properties": {
            "name": { "type": ["string", "null"], "description": "客户名称" },
            "email": { "type": "string", "format": "email" },
            "age": { "type": "integer", "exclusiveMinimum": 0, "exclusiveMaximum": 150 },
            "address": { "$ref": "#/definitions/Address" },
            "status": { "const": "active" },
            "tags": {
                "type": "array",
                "items": { "type": "string", "format": "hostname" }
            },
            "metadata": {
                "anyOf": [
                    { "type": "null" },
                    { "type": "object", "additionalProperties": true }
                ]
            }
        },
        "required": ["name", "email"],
        "additionalProperties": false,
        "if": { "properties": { "status": { "const": "active" } } },
        "then": { "required": ["address"] }
    });

    println!("━━━ 原始 MCP 工具 Schema ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");
    println!("{}\n", serde_json::to_string_pretty(&raw_schema).unwrap());

    // --- Gemini 适配器 ---
    demo_adapter(
        "Gemini (标准)",
        &GeminiSchemaAdapter::new(),
        &raw_schema,
        &[
            "• 解析 $ref → 内联 Address 定义",
            "• 折叠 anyOf → 选取第一个非 null 子 schema",
            "• 折叠类型数组 → [\"string\", \"null\"] 变为 \"string\"",
            "• 移除: $schema, additionalProperties, exclusiveMin/Max, if/then",
            "• 将 const 转换为单元素 enum",
            "• 移除不支持的格式 (postal-code, hostname)",
            "• 保留允许的格式 (email)",
        ],
    );

    // --- Gemini Vertex AI 适配器 ---
    demo_adapter(
        "Gemini (Vertex AI)",
        &GeminiSchemaAdapter::vertex_ai(),
        &raw_schema,
        &[
            "• 与标准 Gemini 相同，但以下除外：",
            "• 设置 additionalProperties: false（而不是移除它）",
        ],
    );

    // --- OpenAI Strict 适配器 ---
    demo_adapter(
        "OpenAI (严格模式)",
        &OpenAiStrictSchemaAdapter,
        &raw_schema,
        &[
            "• 保留 $ref 和 definitions（OpenAI 支持它们）",
            "• 保留 anyOf（OpenAI 支持可空模式）",
            "• 保留类型数组 [\"string\", \"null\"]",
            "• 为所有对象 schema 添加 additionalProperties: false",
            "• 移除: $schema, if/then/else, 不支持的格式",
            "• 将 const 转换为 enum",
        ],
    );

    // --- OpenAI 非严格适配器 ---
    demo_adapter(
        "OpenAI (非严格)",
        &OpenAiSchemaAdapter,
        &raw_schema,
        &[
            "• 仅进行最小安全修复",
            "• 保留 $ref, anyOf, additionalProperties, 类型数组",
            "• 移除: $schema, if/then/else, 不支持的格式",
            "• 将 const 转换为 enum",
        ],
    );

    // --- Anthropic 适配器 ---
    demo_adapter(
        "Anthropic",
        &AnthropicSchemaAdapter,
        &raw_schema,
        &[
            "• 几乎直通 — Anthropic 支持大部分 JSON Schema",
            "• 保留: $ref, definitions, anyOf, additionalProperties, 类型数组, const, 所有格式",
            "• 仅移除: $schema, if/then/else",
        ],
    );

    // --- 通用适配器 ---
    demo_adapter(
        "通用 (Ollama 等)",
        &GenericSchemaAdapter,
        &raw_schema,
        &[
            "• 针对未知 provider 的保守安全变换",
            "• 移除: $schema, if/then/else, 不支持的格式",
            "• 将 const 转换为 enum",
            "• 添加隐式 type: object",
            "• 不解析 $ref 或折叠组合器",
        ],
    );

    // --- 工具名称截断演示 ---
    println!("\n━━━ 工具名称截断 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");

    let adapters: Vec<(&str, Box<dyn SchemaAdapter>)> = vec![
        ("Gemini", Box::new(GeminiSchemaAdapter::new())),
        ("OpenAI", Box::new(OpenAiSchemaAdapter)),
        ("Anthropic", Box::new(AnthropicSchemaAdapter)),
    ];

    let long_name =
        "mcp_server_github_com_organization_repository_pull_request_review_comments_list_all";
    let emoji_name = "🔧_tool_with_emoji_名前が長いツール_herramienta_larga";

    for (provider, adapter) in &adapters {
        let truncated = adapter.normalize_tool_name(long_name);
        println!("  {provider:12} │ \"{long_name}\"");
        println!("  {:12} │ → \"{}\" ({} 字节)\n", "", truncated, truncated.len());
    }

    println!("  多字节 UTF-8 处理:");
    for (provider, adapter) in &adapters {
        let truncated = adapter.normalize_tool_name(emoji_name);
        println!("  {provider:12} │ \"{emoji_name}\"");
        println!("  {:12} │ → \"{}\" ({} 字节)\n", "", truncated, truncated.len());
    }

    // --- Schema 缓存演示 ---
    println!("\n━━━ Schema 缓存 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");

    let cache = SchemaCache::new();
    let adapter = GeminiSchemaAdapter::new();

    println!("  缓存为空: {} 条目", cache.len());

    let _result1 = cache.get_or_normalize(&raw_schema, &adapter);
    println!("  首次标准化后: {} 条目 (已计算)", cache.len());

    let _result2 = cache.get_or_normalize(&raw_schema, &adapter);
    println!("  第二次标准化后: {} 条目 (缓存命中!)", cache.len());

    let different_schema = json!({"type": "string", "format": "email"});
    let _result3 = cache.get_or_normalize(&different_schema, &adapter);
    println!("  不同 schema 后: {} 条目", cache.len());

    cache.clear();
    println!("  调用 cache.clear() 后: {} 条目", cache.len());

    println!("\n✅ 所有 provider 在请求时正确标准化 schema!");
    println!("   MCP 工具在 Gemini、OpenAI、Anthropic 等上无缝工作。\n");
}

fn demo_adapter(
    name: &str,
    adapter: &dyn SchemaAdapter,
    schema: &serde_json::Value,
    notes: &[&str],
) {
    println!("━━━ {} ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n", name);

    for note in notes {
        println!("  {note}");
    }
    println!();

    let normalized = adapter.normalize_schema(schema.clone());
    println!("{}\n", serde_json::to_string_pretty(&normalized).unwrap());
}
