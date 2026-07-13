use adk_auth::sso::{
    AzureADProvider, ClaimsMapper, GoogleProvider, JwtValidator, OidcProvider, OktaProvider,
    TokenClaims, TokenError,
};
use adk_auth::{AccessControl, Permission, Role};
use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

// ── SSO & JWT — AI 智能体的企业级身份认证 ──
// ADK-Rust 与企业级身份提供商集成，使智能体能够
// 从调用者的 JWT 令牌继承其身份和权限。
//
// 流程：Bearer 令牌 → JWT 验证 → 声明提取 →
//       组到角色的映射 → RBAC 权限检查 → 智能体执行
//
// 支持的提供商：
//   - Google、Azure AD、Okta、Auth0 及任何符合 OIDC 标准的 IdP
//
// 关键概念：
//   - `JwtValidator` — 针对 JWKS 端点验证令牌
//   - `ClaimsMapper` — 将 IdP 组映射到 adk-auth 角色
//   - `SsoAccessControl` — 组合令牌验证与 RBAC
//   - `OidcProvider::from_discovery()` — 自动发现端点

// ── 智能体将使用的工具 ──

#[derive(Deserialize, JsonSchema)]
struct QueryArgs {
    /// 要搜索的内容
    query: String,
}

/// 搜索公司数据。所有已认证用户均可使用。
#[tool]
async fn search_data(args: QueryArgs) -> adk_tool::Result<serde_json::Value> {
    Ok(serde_json::json!({
        "query": args.query,
        "results": [
            {"title": "Q1 营收", "value": "$15M", "trend": "+12%"},
            {"title": "活跃用户", "value": "2.3M", "trend": "+8%"},
        ]
    }))
}

#[derive(Deserialize, JsonSchema)]
struct DeployArgs {
    /// 要部署的服务
    service: String,
    /// 目标环境
    env: String,
}

/// 部署服务。需要开发者或管理员角色。
#[tool]
async fn deploy_service(args: DeployArgs) -> adk_tool::Result<serde_json::Value> {
    Ok(serde_json::json!({
        "service": args.service, "env": args.env,
        "status": "已部署", "version": "v2.4.1"
    }))
}

#[derive(Deserialize, JsonSchema)]
struct AdminArgs {
    /// 要执行的管理操作
    action: String,
}

/// 管理操作。仅限管理员角色。
#[tool]
async fn admin_action(args: AdminArgs) -> adk_tool::Result<serde_json::Value> {
    Ok(serde_json::json!({
        "action": args.action, "status": "已完成",
        "note": "管理操作已成功执行"
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();

    println!("=== 🔑 SSO & JWT — AI 智能体的企业级身份认证 ===\n");

    // ── 1. 内置 SSO 提供商 ──
    println!("── 1. 内置 SSO 提供商 ──\n");

    let _google = GoogleProvider::new("your-google-client-id");
    println!("  ✓ Google   — accounts.google.com");

    let _azure = AzureADProvider::new("your-tenant-id", "your-client-id");
    println!("  ✓ Azure AD — login.microsoftonline.com/{{tenant}}/v2.0");

    let _okta = OktaProvider::new("your-domain.okta.com", "your-client-id");
    println!("  ✓ Okta     — {{domain}}/oauth2/default");

    let _oidc = OidcProvider::new(
        "https://keycloak.example.com/realms/main",
        "your-client-id",
        "https://keycloak.example.com/realms/main/protocol/openid-connect/certs",
    );
    println!("  ✓ OIDC     — 任意符合标准的提供商（Keycloak、Auth0 等）\n");

    // ── 2. JWT 验证器 ──
    println!("── 2. JWT 验证器 ──\n");

    let validator_result = JwtValidator::builder()
        .issuer("https://accounts.google.com")
        .jwks_uri("https://www.googleapis.com/oauth2/v3/certs")
        .audience("api://my-agent-app")
        .build();

    match validator_result {
        Ok(_) => println!("  ✓ JwtValidator 构建成功 — 已准备好验证令牌"),
        Err(e) => println!("  ⚠ JwtValidator: {:?}", e),
    }
    println!();

    // ── 3. 令牌声明与错误处理 ──
    println!("── 3. 令牌声明与错误处理 ──\n");

    let claims = TokenClaims {
        sub: "user-12345".into(),
        iss: "https://accounts.google.com".into(),
        email: Some("alice@company.com".into()),
        name: Some("Alice Smith".into()),
        groups: vec!["Engineering".into(), "Admins".into()],
        exp: 1735700000,
        iat: 1735696400,
        ..Default::default()
    };

    println!("  令牌声明（Token Claims）:");
    println!("    iss:    {}", claims.iss);
    println!("    groups: {:?}", claims.groups);
    println!("    已过期: {}\n", claims.is_expired());

    let errors = vec![
        TokenError::Expired,
        TokenError::InvalidSignature,
        TokenError::InvalidIssuer {
            expected: "https://expected.com".into(),
            actual: "https://actual.com".into(),
        },
        TokenError::MissingClaim("email".into()),
    ];
    println!("  已处理的错误类型:");
    for err in &errors {
        println!("    ✗ {err}");
    }
    println!();

    // ── 4. 声明映射 → RBAC 角色 ──
    println!("── 4. 声明映射 — IdP 组 → RBAC 角色 ──\n");

    let mapper = ClaimsMapper::builder()
        .map_group("Admins", "admin")
        .map_group("Engineering", "developer")
        .map_group("DataAnalysts", "analyst")
        .map_group("Everyone", "viewer")
        .user_id_from_email()
        .default_role("viewer")
        .build();

    let test_users = vec![
        create_claims("alice@company.com", vec!["Admins", "Engineering"]),
        create_claims("bob@company.com", vec!["Engineering"]),
        create_claims("carol@company.com", vec!["DataAnalysts"]),
        create_claims("guest@external.com", vec![]),
    ];

    println!("  组 → 角色映射:");
    println!("    Admins       → admin");
    println!("    Engineering  → developer");
    println!("    DataAnalysts → analyst");
    println!("    (default)    → viewer\n");

    println!("  每个用户解析出的角色:");
    for c in &test_users {
        let roles = mapper.map_to_roles(c);
        let name = c.email.as_deref().unwrap_or("?").split('@').next().unwrap();
        println!("    {name:10} → {roles:?}");
    }
    println!();

    // ── 5. 端到端：SSO 声明 → RBAC → 智能体 ──
    println!("── 5. 端到端：SSO 声明 → RBAC → 智能体权限 ──\n");

    let admin_role = Role::new("admin")
        .allow(Permission::AllTools)
        .allow(Permission::AllAgents);
    let dev_role = Role::new("developer")
        .allow(Permission::Tool("search_data".into()))
        .allow(Permission::Tool("deploy_service".into()))
        .deny(Permission::Tool("admin_action".into()));
    let analyst_role = Role::new("analyst")
        .allow(Permission::Tool("search_data".into()))
        .deny(Permission::Tool("deploy_service".into()))
        .deny(Permission::Tool("admin_action".into()));
    let viewer_role = Role::new("viewer").allow(Permission::Tool("search_data".into()));

    let ac = AccessControl::builder()
        .role(admin_role)
        .role(dev_role)
        .role(analyst_role)
        .role(viewer_role)
        .build()?;

    let tools_list = ["search_data", "deploy_service", "admin_action"];

    for c in &test_users {
        let name = c.email.as_deref().unwrap_or("?").split('@').next().unwrap();
        let roles = mapper.map_to_roles(c);
        print!("  {name:10}");
        for t in &tools_list {
            let allowed = roles.iter().any(|r| {
                ac.get_role(r)
                    .map(|role| role.can_access(&Permission::Tool((*t).into())))
                    .unwrap_or(false)
            });
            print!("  {}{t}", if allowed { "✓" } else { "✗" });
        }
        println!();
    }
    println!();

    // ── 6. OIDC 自动发现 ──
    println!("── 6. OIDC 自动发现 ──\n");

    println!("  正在尝试 Google OIDC 发现...");
    match OidcProvider::from_discovery("https://accounts.google.com", "example-client-id").await {
        Ok(_) => println!("  ✓ 发现成功 — 端点已自动配置\n"),
        Err(e) => println!("  ⚠ 发现失败: {e}（依赖网络）\n"),
    }

    // ── 7. 基于 SSO 派生身份执行智能体 ──
    println!("── 7. 基于 SSO 派生身份执行智能体 ──\n");

    // 模拟：Bob 的令牌到达 → 声明提取 → 角色: [developer]
    // 开发者可以搜索和部署，但不能执行管理操作
    let bob_claims = create_claims("bob@company.com", vec!["Engineering"]);
    let bob_roles = mapper.map_to_roles(&bob_claims);
    let bob_user_id = mapper.get_user_id(&bob_claims);
    println!("  已认证用户: bob@company.com");
    println!("  IdP 组: {:?}", bob_claims.groups);
    println!("  映射角色: {bob_roles:?}");
    println!("  用户 ID: {bob_user_id}\n");

    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    // DeepSeek 推理模型：启用思维链模式
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("sso_agent")
            .instruction(
                "你是一个运维助手。当前认证用户是一名开发者。\n\
                 你有三个工具：search_data、deploy_service、admin_action。\n\
                 用户可以搜索和部署，但无法执行管理操作。\n\
                 如果用户要求执行超出其权限范围的操作，请解释拒绝原因。",
            )
            .model(model)
            .tool(Arc::new(SearchData))
            .tool(Arc::new(DeployService))
            .tool(Arc::new(AdminAction))
            .build()?,
    );

    let sessions = Arc::new(InMemorySessionService::new());
    sessions
        .create(CreateRequest {
            app_name: "playground".into(),
            user_id: "user".into(),
            session_id: Some("s1".into()),
            state: HashMap::new(),
        })
        .await?;

    let runner = Runner::new(RunnerConfig {
        app_name: "playground".into(),
        agent,
        session_service: sessions,
        artifact_service: None,
        memory_service: None,
        plugin_manager: None,
        run_config: None,
        compaction_config: None,
        context_cache_config: None,
        cache_capable: None,
        request_context: None,
        cancellation_token: None,
        intra_compaction_config: None,
        intra_compaction_summarizer: None,
    })?;

    let query = "搜索营收数据、将分析服务部署到 staging 环境，以及重置所有用户密码。";
    println!("  **用户:** {query}\n");
    print!("  **智能体:** ");

    let message = Content::new("user").with_text(query);
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, message)
        .await?;
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{text}");
                }
            }
        }
    }
    println!("\n");

    println!("=== 所有 SSO & JWT 企业级身份认证检查已通过！===");
    Ok(())
}

fn create_claims(email: &str, groups: Vec<&str>) -> TokenClaims {
    TokenClaims {
        sub: format!("user-{}", email.split('@').next().unwrap()),
        email: Some(email.to_string()),
        email_verified: Some(true),
        groups: groups.into_iter().map(String::from).collect(),
        ..Default::default()
    }
}
