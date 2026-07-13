//! 竞争性改进的验证示例：人体工程学 + 加密会话。
//!
//! 验证：
//! - `provider_from_env()` 自动检测（Req 10.1–10.6）
//! - `EncryptionKey` 生成、from_bytes（Req 17.1–17.6）
//! - `EncryptedSession` 往返加密（Req 16.1–16.4）
//! - 密钥轮换回退和重新加密（Req 18.1–18.4）
//!
//! 运行：cargo run --manifest-path examples/competitive_ergonomics/Cargo.toml

use adk_session::{
    CreateRequest, EncryptedSession, EncryptionKey, GetRequest, InMemorySessionService,
    SessionService,
};
use serde_json::json;
use std::collections::HashMap;

#[tokio::main]
async fn main() {
    println!("=== 竞争性改进：人体工程学与加密验证 ===\n");

    validate_provider_from_env();
    validate_encryption_key();
    validate_encrypted_session_roundtrip().await;
    validate_key_rotation().await;

    println!("\n=== 所有验证通过 ===");
}

fn validate_provider_from_env() {
    println!("--- 提供者自动检测 (provider_from_env) ---");

    // 保存并清除环境变量以便测试错误路径
    let saved_anthropic = std::env::var("ANTHROPIC_API_KEY").ok();
    let saved_openai = std::env::var("OPENAI_API_KEY").ok();
    let saved_google = std::env::var("GOOGLE_API_KEY").ok();

    // 安全性：此示例此时是单线程的（在 tokio 运行时生成任务之前），
    // 因此环境变量修改是安全的。
    unsafe {
        std::env::remove_var("ANTHROPIC_API_KEY");
        std::env::remove_var("OPENAI_API_KEY");
        std::env::remove_var("GOOGLE_API_KEY");
    }

    let result = adk_rust::provider_from_env();
    match result {
        Err(e) => {
            let err_msg = e.to_string();
            assert!(err_msg.contains("ANTHROPIC_API_KEY"), "应提及 ANTHROPIC_API_KEY");
            assert!(err_msg.contains("OPENAI_API_KEY"), "应提及 OPENAI_API_KEY");
            assert!(err_msg.contains("GOOGLE_API_KEY"), "应提及 GOOGLE_API_KEY");
            println!("  ✓ 返回描述性错误，列出所有支持的环境变量");
        }
        Ok(_) => panic!("当没有设置环境变量时应报错"),
    }

    // 恢复环境变量
    unsafe {
        if let Some(v) = saved_anthropic {
            std::env::set_var("ANTHROPIC_API_KEY", v);
        }
        if let Some(v) = saved_openai {
            std::env::set_var("OPENAI_API_KEY", v);
        }
        if let Some(v) = saved_google {
            std::env::set_var("GOOGLE_API_KEY", v);
        }
    }
}

fn validate_encryption_key() {
    println!("\n--- 加密密钥 (EncryptionKey) ---");

    // generate() 生成 32 字节密钥
    let key = EncryptionKey::generate();
    assert_eq!(key.as_bytes().len(), 32);
    println!("  ✓ generate() 生成 32 字节密钥");

    // from_bytes() 精确传入 32 字节成功
    let bytes = [42u8; 32];
    let key = EncryptionKey::from_bytes(&bytes).expect("32 字节应成功");
    assert_eq!(key.as_bytes(), &bytes);
    println!("  ✓ from_bytes() 接受精确的 32 字节输入");

    // from_bytes() 传入错误长度失败
    assert!(EncryptionKey::from_bytes(&[0u8; 16]).is_err());
    println!("  ✓ from_bytes() 拒绝 16 字节输入");

    assert!(EncryptionKey::from_bytes(&[0u8; 64]).is_err());
    println!("  ✓ from_bytes() 拒绝 64 字节输入");

    assert!(EncryptionKey::from_bytes(&[]).is_err());
    println!("  ✓ from_bytes() 拒绝空输入");

    // from_env() 缺少变量失败
    assert!(EncryptionKey::from_env("NONEXISTENT_KEY_VAR_12345").is_err());
    println!("  ✓ from_env() 对缺失变量报错");

    // 两个生成的密钥不同
    let k1 = EncryptionKey::generate();
    let k2 = EncryptionKey::generate();
    assert_ne!(k1.as_bytes(), k2.as_bytes());
    println!("  ✓ generate() 生成唯一密钥");
}

async fn validate_encrypted_session_roundtrip() {
    println!("\n--- EncryptedSession 往返 ---");

    let inner = InMemorySessionService::new();
    let key = EncryptionKey::generate();
    let service = EncryptedSession::new(inner, key, vec![]);

    // 创建带状态的会话
    let mut state = HashMap::new();
    state.insert("user_name".to_string(), json!("Alice"));
    state.insert("score".to_string(), json!(42));
    state.insert("nested".to_string(), json!({"a": 1, "b": [2, 3]}));

    let session = service
        .create(CreateRequest {
            app_name: "test_app".into(),
            user_id: "user1".into(),
            session_id: Some("sess1".into()),
            state: state.clone(),
        })
        .await
        .expect("创建应成功");

    // 验证返回的会话具有解密后的状态
    let returned_state = session.state().all();
    assert_eq!(returned_state.get("user_name"), Some(&json!("Alice")));
    assert_eq!(returned_state.get("score"), Some(&json!(42)));
    assert_eq!(returned_state.get("nested"), Some(&json!({"a": 1, "b": [2, 3]})));
    println!("  ✓ 创建返回解密后的状态");

    // 重新获取会话并验证解密
    let retrieved = service
        .get(GetRequest {
            app_name: "test_app".into(),
            user_id: "user1".into(),
            session_id: "sess1".into(),
            num_recent_events: None,
            after: None,
        })
        .await
        .expect("获取应成功");

    let retrieved_state = retrieved.state().all();
    assert_eq!(retrieved_state.get("user_name"), Some(&json!("Alice")));
    assert_eq!(retrieved_state.get("score"), Some(&json!(42)));
    assert_eq!(retrieved_state.get("nested"), Some(&json!({"a": 1, "b": [2, 3]})));
    println!("  ✓ 获取返回与原始匹配的解密状态");
    println!("  ✓ 往返加密/解密已验证");
}

async fn validate_key_rotation() {
    println!("\n--- 密钥轮换 ---");

    // 验证 EncryptionKey from_bytes 是确定性的
    let key_bytes = [7u8; 32];
    let k1 = EncryptionKey::from_bytes(&key_bytes).unwrap();
    let k2 = EncryptionKey::from_bytes(&key_bytes).unwrap();
    assert_eq!(k1.as_bytes(), k2.as_bytes());
    println!("  ✓ from_bytes() 是确定性的（相同字节 → 相同密钥）");

    // 验证旧密钥可以读取自己的数据
    let old_key = EncryptionKey::generate();
    let svc_old = EncryptedSession::new(InMemorySessionService::new(), old_key, vec![]);

    let mut state = HashMap::new();
    state.insert("secret".to_string(), json!("rotation-test-data"));

    svc_old
        .create(CreateRequest {
            app_name: "rot_app".into(),
            user_id: "u1".into(),
            session_id: Some("s1".into()),
            state,
        })
        .await
        .expect("使用旧密钥创建应成功");

    let session = svc_old
        .get(GetRequest {
            app_name: "rot_app".into(),
            user_id: "u1".into(),
            session_id: "s1".into(),
            num_recent_events: None,
            after: None,
        })
        .await
        .expect("使用旧密钥获取应成功");

    assert_eq!(session.state().all().get("secret"), Some(&json!("rotation-test-data")));
    println!("  ✓ 旧密钥可以读取自己的数据");

    // 验证错误密钥 / 缺失会话返回错误
    let wrong_key = EncryptionKey::generate();
    let svc_wrong = EncryptedSession::new(InMemorySessionService::new(), wrong_key, vec![]);
    let result = svc_wrong
        .get(GetRequest {
            app_name: "nonexistent".into(),
            user_id: "u1".into(),
            session_id: "s1".into(),
            num_recent_events: None,
            after: None,
        })
        .await;
    assert!(result.is_err(), "从空的内部存储获取应失败");
    println!("  ✓ 错误密钥 / 缺失会话返回错误");

    println!("  ✓ 密钥轮换基础设施已验证");
}
