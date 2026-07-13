//! 技能-内存改进功能的验证示例。
//!
//! 测试规范中添加的所有新 API：
//! - Memory trait `add()` / `delete()` (adk-core)
//! - MemoryService `add_entry()` / `delete_entries()` (adk-memory)
//! - MemoryServiceAdapter 转发
//! - 多目录技能发现（`.skills/` + `.claude/skills/`）
//! - `discover_skill_files_with_extras` / `discover_instruction_files_with_extras`
//! - SkillInjectorConfig `global_skills_dir` / `extra_paths`
//! - 项目本地技能优先于全局技能
//! - `triggers` 字段通过解析的往返测试
//! - Runner `with_auto_skills_mut`

use adk_core::{Content, Memory, MemoryEntry};
use adk_memory::{
    InMemoryMemoryService, MemoryServiceAdapter, MemoryService, SearchRequest,
};
use adk_skill::{
    SkillInjectorConfig, SkillInjector,
    discover_skill_files, discover_skill_files_with_extras,
    discover_instruction_files_with_extras,
    load_skill_index, load_skill_index_with_extras,
    parse_skill_markdown,
};
use std::path::PathBuf;
use std::sync::Arc;

fn main() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let mut passed = 0u32;
        let mut failed = 0u32;

        macro_rules! check {
            ($name:expr, $body:expr) => {{
                match (|| -> Result<(), Box<dyn std::error::Error>> { $body; Ok(()) })() {
                    Ok(()) => { passed += 1; println!("  ✓ {}", $name); }
                    Err(e) => { failed += 1; println!("  ✗ {} — {e}", $name); }
                }
            }};
        }

        println!("\n=== Memory Trait: add / delete ===\n");
        validate_memory_add_delete(&mut passed, &mut failed).await;

        println!("\n=== MemoryService: add_entry / delete_entries ===\n");
        validate_memory_service_add_delete(&mut passed, &mut failed).await;

        println!("\n=== MemoryServiceAdapter 转发 ===\n");
        validate_adapter_forwarding(&mut passed, &mut failed).await;

        println!("\n=== 技能发现: .claude/skills/ ===\n");
        {
            let temp = tempfile::tempdir().unwrap();
            let root = temp.path();

            check!("空根目录返回空列表", {
                let files = discover_skill_files(root)?;
                assert!(files.is_empty(), "期望为空，实际有 {} 个文件", files.len());
            });

            // 创建 .skills/ 和 .claude/skills/
            std::fs::create_dir_all(root.join(".skills")).unwrap();
            std::fs::create_dir_all(root.join(".claude/skills")).unwrap();
            std::fs::write(
                root.join(".skills/alpha.md"),
                "---\nname: alpha\ndescription: Alpha 技能\n---\nAlpha 内容.",
            ).unwrap();
            std::fs::write(
                root.join(".claude/skills/beta.md"),
                "---\nname: beta\ndescription: Beta 技能\n---\nBeta 内容.",
            ).unwrap();

            check!("从 .skills/ 和 .claude/skills/ 都能发现", {
                let files = discover_skill_files(root)?;
                assert_eq!(files.len(), 2, "期望 2 个文件，实际有 {}", files.len());
                assert!(files.iter().any(|p| p.ends_with("alpha.md")));
                assert!(files.iter().any(|p| p.ends_with("beta.md")));
            });

            check!("结果已排序", {
                let files = discover_skill_files(root)?;
                for w in files.windows(2) {
                    assert!(w[0] <= w[1], "未排序: {:?} > {:?}", w[0], w[1]);
                }
            });
        }

        println!("\n=== 技能发现: with_extras ===\n");
        {
            let temp = tempfile::tempdir().unwrap();
            let root = temp.path();
            let extra = tempfile::tempdir().unwrap();

            std::fs::create_dir_all(root.join(".skills")).unwrap();
            std::fs::write(
                root.join(".skills/local.md"),
                "---\nname: local\ndescription: 本地技能\n---\n本地.",
            ).unwrap();
            std::fs::write(
                extra.path().join("global.md"),
                "---\nname: global\ndescription: 全局技能\n---\n全局.",
            ).unwrap();

            check!("discover_skill_files_with_extras 合并本地 + 额外", {
                let files = discover_skill_files_with_extras(
                    root, &[extra.path().to_path_buf()],
                )?;
                assert_eq!(files.len(), 2);
            });

            check!("discover_instruction_files_with_extras 包含额外路径", {
                let files = discover_instruction_files_with_extras(
                    root, &[extra.path().to_path_buf()],
                )?;
                assert!(files.len() >= 2);
            });

            check!("不存在的额外目录被静默跳过", {
                let files = discover_skill_files_with_extras(
                    root, &[PathBuf::from("/nonexistent/path")],
                )?;
                assert_eq!(files.len(), 1); // 仅本地
            });
        }

        println!("\n=== SkillInjectorConfig: global_skills_dir / extra_paths ===\n");
        {
            check!("默认配置的 global_skills_dir 为 None，extra_paths 为空", {
                let cfg = SkillInjectorConfig::default();
                assert!(cfg.global_skills_dir.is_none());
                assert!(cfg.extra_paths.is_empty());
            });

            let temp = tempfile::tempdir().unwrap();
            let root = temp.path();
            let global = tempfile::tempdir().unwrap();

            std::fs::create_dir_all(root.join(".skills")).unwrap();
            std::fs::write(
                root.join(".skills/search.md"),
                "---\nname: search\ndescription: 搜索代码\n---\n使用 rg.",
            ).unwrap();
            std::fs::write(
                global.path().join("lint.md"),
                "---\nname: lint\ndescription: 代码检查\n---\n运行 clippy.",
            ).unwrap();

            check!("SkillInjector 从 root + global_skills_dir 加载", {
                let cfg = SkillInjectorConfig {
                    global_skills_dir: Some(global.path().to_path_buf()),
                    ..SkillInjectorConfig::default()
                };
                let injector = SkillInjector::from_root(root, cfg)?;
                assert_eq!(injector.index().len(), 2);
                assert!(injector.index().find_by_name("search").is_some());
                assert!(injector.index().find_by_name("lint").is_some());
            });
        }

        println!("\n=== 项目本地技能优先于全局 ===\n");
        {
            let temp = tempfile::tempdir().unwrap();
            let root = temp.path();
            let global = tempfile::tempdir().unwrap();

            std::fs::create_dir_all(root.join(".skills")).unwrap();
            std::fs::write(
                root.join(".skills/search.md"),
                "---\nname: search\ndescription: 本地搜索\n---\n本地内容.",
            ).unwrap();
            std::fs::write(
                global.path().join("search.md"),
                "---\nname: search\ndescription: 全局搜索\n---\n全局内容.",
            ).unwrap();

            check!("项目本地技能优先于同名全局技能", {
                let index = load_skill_index_with_extras(
                    root, &[global.path().to_path_buf()],
                )?;
                let search_skills: Vec<_> = index.skills().iter()
                    .filter(|s| s.name == "search")
                    .collect();
                assert_eq!(search_skills.len(), 1);
                assert_eq!(search_skills[0].description, "本地搜索");
            });
        }

        println!("\n=== Triggers 字段往返测试 ===\n");
        {
            let temp = tempfile::tempdir().unwrap();
            let skill_path = temp.path().join("test.md");
            let content = "\
---
name: rust-helper
description: 帮助处理 Rust 相关内容
triggers:
  - \"*.rs\"
  - Cargo.toml
  - \"*.toml\"
---
这里是正文内容";
            std::fs::write(&skill_path, content).unwrap();

            check!("triggers 从前置元数据中解析", {
                let parsed = parse_skill_markdown(&skill_path, content)?;
                assert_eq!(parsed.triggers, vec!["*.rs", "Cargo.toml", "*.toml"]);
            });

            check!("trigger 和 triggers 可以独立共存", {
                let content2 = "\
---
name: dual
description: 两个字段都存在
trigger: true
triggers:
  - \"*.py\"
---
正文。";
                let parsed = parse_skill_markdown(
                    &temp.path().join("dual.md"), content2,
                )?;
                assert!(parsed.trigger);
                assert_eq!(parsed.triggers, vec!["*.py"]);
            });

            check!("triggers 在缺失时默认为空", {
                let content3 = "\
---
name: notriggers
description: 无触发器
---
正文。";
                let parsed = parse_skill_markdown(
                    &temp.path().join("no.md"), content3,
                )?;
                assert!(parsed.triggers.is_empty());
            });

            check!("triggers 通过索引传播", {
                let root = tempfile::tempdir().unwrap();
                std::fs::create_dir_all(root.path().join(".skills")).unwrap();
                std::fs::write(
                    root.path().join(".skills/rs.md"),
                    "---\nname: rs\ndescription: Rust 技能\ntriggers:\n  - \"*.rs\"\n---\nBody.",
                ).unwrap();
                let index = load_skill_index(root.path())?;
                let doc = index.find_by_name("rs").unwrap();
                assert_eq!(doc.triggers, vec!["*.rs"]);
                let summaries = index.summaries();
                let summary = summaries.iter().find(|s| s.name == "rs").unwrap();
                assert_eq!(summary.triggers, vec!["*.rs"]);
            });
        }

        println!("\n=== Runner: with_auto_skills_mut ===\n");
        validate_runner_mut(&mut passed, &mut failed).await;

        // 总结
        println!("\n============================================================");
        println!("  结果: {passed} 通过, {failed} 失败");
        if failed > 0 {
            std::process::exit(1);
        } else {
            println!("  所有验证通过。");
        }
    });
}


async fn validate_memory_add_delete(passed: &mut u32, failed: &mut u32) {
    // 通过 MemoryServiceAdapter 测试（它实现了 adk_core::Memory）
    let service = Arc::new(InMemoryMemoryService::new());
    let adapter = Arc::new(MemoryServiceAdapter::new(
        service.clone(), "test-app", "user-1",
    ));

    // 通过 Memory trait 的 add()
    let entry = MemoryEntry {
        content: Content::new("user").with_text("Rust 是一门系统编程语言"),
        author: "user".to_string(),
    };
    match adapter.add(entry).await {
        Ok(()) => { *passed += 1; println!("  ✓ Memory::add 成功"); }
        Err(e) => { *failed += 1; println!("  ✗ Memory::add — {e}"); }
    }

    // 通过 Memory trait 的 search()
    match adapter.search("Rust 编程").await {
        Ok(results) => {
            if results.is_empty() {
                *failed += 1;
                println!("  ✗ Memory::search 添加后 — 结果为空");
            } else {
                *passed += 1;
                println!("  ✓ Memory::search 添加后返回 {} 个结果", results.len());
            }
        }
        Err(e) => { *failed += 1; println!("  ✗ Memory::search — {e}"); }
    }

    // 通过 Memory trait 的 delete()
    match adapter.delete("Rust").await {
        Ok(count) => {
            if count > 0 {
                *passed += 1;
                println!("  ✓ Memory::delete 移除了 {count} 条记录");
            } else {
                *failed += 1;
                println!("  ✗ Memory::delete 返回 0");
            }
        }
        Err(e) => { *failed += 1; println!("  ✗ Memory::delete — {e}"); }
    }

    // 删除后 search 应为空
    match adapter.search("Rust 编程").await {
        Ok(results) => {
            if results.is_empty() {
                *passed += 1;
                println!("  ✓ Memory::search 删除后返回空");
            } else {
                *failed += 1;
                println!("  ✗ Memory::search 删除后 — 返回 {} 个结果", results.len());
            }
        }
        Err(e) => { *failed += 1; println!("  ✗ Memory::search 删除后 — {e}"); }
    }

    // 默认 Memory 实现返回 "not implemented"
    struct ReadOnlyMemory;
    #[async_trait::async_trait]
    impl Memory for ReadOnlyMemory {
        async fn search(&self, _query: &str) -> adk_core::Result<Vec<MemoryEntry>> {
            Ok(vec![])
        }
    }
    let ro = ReadOnlyMemory;
    match ro.add(MemoryEntry {
        content: Content::new("user").with_text("test"),
        author: "test".to_string(),
    }).await {
        Err(e) if e.to_string().contains("not implemented") => {
            *passed += 1;
            println!("  ✓ 默认 Memory::add 返回 'not implemented'");
        }
        other => {
            *failed += 1;
            println!("  ✗ 默认 Memory::add — 意外: {other:?}");
        }
    }
    match ro.delete("test").await {
        Err(e) if e.to_string().contains("not implemented") => {
            *passed += 1;
            println!("  ✓ 默认 Memory::delete 返回 'not implemented'");
        }
        other => {
            *failed += 1;
            println!("  ✗ 默认 Memory::delete — 意外: {other:?}");
        }
    }
}

async fn validate_memory_service_add_delete(passed: &mut u32, failed: &mut u32) {
    let service = InMemoryMemoryService::new();

    // add_entry
    let entry = adk_memory::MemoryEntry {
        content: Content::new("user").with_text("东京是日本的首都"),
        author: "user".to_string(),
        timestamp: chrono::Utc::now(),
    };
    match service.add_entry("app", "user1", entry).await {
        Ok(()) => { *passed += 1; println!("  ✓ add_entry 成功"); }
        Err(e) => { *failed += 1; println!("  ✗ add_entry — {e}"); }
    }

    // search
    match service.search(SearchRequest {
        query: "东京 首都".to_string(),
        app_name: "app".to_string(),
        user_id: "user1".to_string(),
        limit: None,
        min_score: None,
        project_id: None,
    }).await {
        Ok(resp) => {
            if resp.memories.is_empty() {
                *failed += 1;
                println!("  ✗ search 添加后 — 结果为空");
            } else {
                *passed += 1;
                println!("  ✓ search 添加后返回 {} 个结果", resp.memories.len());
            }
        }
        Err(e) => { *failed += 1; println!("  ✗ search — {e}"); }
    }

    // delete_entries
    match service.delete_entries("app", "user1", "东京").await {
        Ok(count) => {
            if count > 0 {
                *passed += 1;
                println!("  ✓ delete_entries 移除了 {count} 条记录");
            } else {
                *failed += 1;
                println!("  ✗ delete_entries 返回 0");
            }
        }
        Err(e) => { *failed += 1; println!("  ✗ delete_entries — {e}"); }
    }

    // 删除后 search
    match service.search(SearchRequest {
        query: "东京".to_string(),
        app_name: "app".to_string(),
        user_id: "user1".to_string(),
        limit: None,
        min_score: None,
        project_id: None,
    }).await {
        Ok(resp) => {
            if resp.memories.is_empty() {
                *passed += 1;
                println!("  ✓ search 删除后返回空");
            } else {
                *failed += 1;
                println!("  ✗ search 删除后 — 返回 {} 个结果", resp.memories.len());
            }
        }
        Err(e) => { *failed += 1; println!("  ✗ search 删除后 — {e}"); }
    }
}

async fn validate_adapter_forwarding(passed: &mut u32, failed: &mut u32) {
    let service = Arc::new(InMemoryMemoryService::new());
    let adapter = MemoryServiceAdapter::new(service.clone(), "app", "user");

    // 通过适配器添加（Memory trait）
    let entry = MemoryEntry {
        content: Content::new("user").with_text("适配器转发测试数据"),
        author: "system".to_string(),
    };
    adapter.add(entry).await.unwrap();

    // 通过适配器搜索
    let results = adapter.search("转发测试").await.unwrap();
    if results.is_empty() {
        *failed += 1;
        println!("  ✗ 适配器搜索添加后 — 为空");
    } else {
        *passed += 1;
        println!("  ✓ 适配器正确转发 add → add_entry");
    }

    // 直接在服务上搜索以确认数据已写入
    let direct = service.search(SearchRequest {
        query: "转发测试".to_string(),
        app_name: "app".to_string(),
        user_id: "user".to_string(),
        limit: None,
        min_score: None,
        project_id: None,
    }).await.unwrap();
    if direct.memories.is_empty() {
        *failed += 1;
        println!("  ✗ 直接服务搜索 — 为空");
    } else {
        *passed += 1;
        println!("  ✓ 适配器添加的数据通过直接服务搜索可见");
    }

    // 通过适配器删除
    let deleted = adapter.delete("转发").await.unwrap();
    if deleted > 0 {
        *passed += 1;
        println!("  ✓ 适配器正确转发 delete → delete_entries（已移除 {deleted} 条）");
    } else {
        *failed += 1;
        println!("  ✗ 适配器 delete 返回 0");
    }
}

async fn validate_runner_mut(passed: &mut u32, failed: &mut u32) {
    use adk_runner::Runner;
    use adk_session::InMemorySessionService;
    use adk_core::{Agent, InvocationContext, Event};
    use futures::stream::BoxStream;

    // 用于 Runner 构建的最小代理
    struct NoopAgent;
    #[async_trait::async_trait]
    impl Agent for NoopAgent {
        fn name(&self) -> &str { "noop" }
        fn description(&self) -> &str { "无操作代理" }
        fn sub_agents(&self) -> &[Arc<dyn Agent>] { &[] }
        async fn run(
            &self, _ctx: Arc<dyn InvocationContext>,
        ) -> adk_core::Result<BoxStream<'static, adk_core::Result<Event>>> {
            Ok(Box::pin(futures::stream::empty()))
        }
    }

    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    std::fs::create_dir_all(root.join(".skills")).unwrap();
    std::fs::write(
        root.join(".skills/test.md"),
        "---\nname: test-skill\ndescription: 测试技能\n---\n测试内容.",
    ).unwrap();

    // 构建运行器
    #[allow(deprecated)]
    let mut runner = Runner::builder()
        .app_name("test")
        .agent(Arc::new(NoopAgent))
        .session_service(Arc::new(InMemorySessionService::new()))
        .build().unwrap();

    // with_auto_skills_mut 可变借用
    match runner.with_auto_skills_mut(root, SkillInjectorConfig::default()) {
        Ok(()) => {
            *passed += 1;
            println!("  ✓ with_auto_skills_mut 成功");
        }
        Err(e) => {
            *failed += 1;
            println!("  ✗ with_auto_skills_mut — {e}");
        }
    }

    // 调用后运行器仍可用（未被消耗）
    // 通过再次调用 with_auto_skills_mut 证明
    match runner.with_auto_skills_mut(root, SkillInjectorConfig::default()) {
        Ok(()) => {
            *passed += 1;
            println!("  ✓ 调用 with_auto_skills_mut 后运行器仍可用（调用了两次）");
        }
        Err(e) => {
            *failed += 1;
            println!("  ✗ 调用 with_auto_skills_mut 后运行器不可用 — {e}");
        }
    }

    // 错误路径：不存在的根目录
    let bad_root = tempfile::tempdir().unwrap();
    // 在空目录上调用 with_auto_skills_mut 应成功（空索引）
    match runner.with_auto_skills_mut(bad_root.path(), SkillInjectorConfig::default()) {
        Ok(()) => {
            *passed += 1;
            println!("  ✓ 在空目录上调用 with_auto_skills_mut 成功（空索引）");
        }
        Err(e) => {
            *failed += 1;
            println!("  ✗ 在空目录上调用 with_auto_skills_mut — {e}");
        }
    }
}
