use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_tool::tool;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::Arc;

#[derive(Deserialize, JsonSchema)]
struct ProductQuery {
    /// 要查询的产品名称
    product: String,
}

/// 查询产品详情、价格和库存信息。
#[tool]
async fn lookup_product(args: ProductQuery) -> adk_tool::Result<serde_json::Value> {
    let info = match args.product.to_lowercase().as_str() {
        "macbook pro" | "macbook" => serde_json::json!({
            "product": "MacBook Pro 14 英寸", "price": 1999.00, "stock": 23,
            "specs": "M3 Pro，18GB 内存，512GB 固态硬盘", "category": "笔记本电脑"
        }),
        "airpods" | "airpods pro" => serde_json::json!({
            "product": "AirPods Pro 2", "price": 249.00, "stock": 156,
            "specs": "主动降噪，USB-C", "category": "音频设备"
        }),
        "ipad" | "ipad air" => serde_json::json!({
            "product": "iPad Air M2", "price": 599.00, "stock": 0,
            "specs": "11 英寸 Liquid Retina 显示屏，M2 芯片，128GB", "category": "平板电脑",
            "restock_date": "2026 年 3 月 25 日"
        }),
        "keyboard" | "magic keyboard" => serde_json::json!({
            "product": "Magic Keyboard", "price": 299.00, "stock": 42,
            "specs": "触控 ID，数字小键盘，USB-C", "category": "配件"
        }),
        _ => serde_json::json!({
            "error": format!("未找到商品'{}'。可选购：MacBook Pro、AirPods Pro、iPad Air、Magic Keyboard", args.product)
        }),
    };
    Ok(info)
}

#[derive(Deserialize, JsonSchema)]
struct CartItem {
    /// 要添加的产品名称
    product: String,
    /// 要添加的数量
    quantity: u64,
}

/// 将商品添加到购物车。
#[tool]
async fn add_to_cart(args: CartItem) -> adk_tool::Result<serde_json::Value> {
    let unit_price = match args.product.to_lowercase().as_str() {
        "macbook pro" | "macbook" => 1999.00,
        "airpods" | "airpods pro" => 249.00,
        "ipad" | "ipad air" => 599.00,
        "keyboard" | "magic keyboard" => 299.00,
        _ => 0.00,
    };
    Ok(serde_json::json!({
        "product": args.product,
        "quantity": args.quantity,
        "unit_price": unit_price,
        "total": unit_price * args.quantity as f64,
        "cart_id": "CART-8821",
        "status": "added"
    }))
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key = std::env::var("GOOGLE_API_KEY")?;
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    let model = Arc::new(DeepSeekClient::new(
        DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("shop_assistant")
            .instruction(
                "你是一家电子产品商店的购物助手。\n\
                 - 使用 lookup_product 查询产品详情、价格和库存信息。\n\
                 - 当顾客想要购买时，使用 add_to_cart 将商品添加到购物车。\n\
                 - 添加商品到购物车前务必检查库存情况。\n\
                 - 如果商品缺货，请告知补货日期（若有）。\n\
                 - 回复保持简洁、有帮助。",
            )
            .model(model)
            .tool(Arc::new(LookupProduct))
            .tool(Arc::new(AddToCart))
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

    // 第1轮：浏览商品
    println!("👤 用户：我想买一台新笔记本和一副耳机。你们有什么推荐？\n");
    let msg1 = Content::new("user")
        .with_text("我想买一台新笔记本和一副耳机。你们有什么推荐？");
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, msg1)
        .await?;
    print!("🤖 助手：");
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{}", text);
                }
            }
        }
    }
    println!("\n");

    // 第2轮：基于第1轮上下文进行追问并执行新操作
    println!(
        "👤 用户：好的！把笔记本和 2 副 AirPods 加入购物车。另外，iPad 有货吗？\n"
    );
    let msg2 = Content::new("user")
        .with_text("好的！把笔记本和 2 副 AirPods 加入购物车。另外，iPad 有货吗？");
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, msg2)
        .await?;
    print!("🤖 助手：");
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{}", text);
                }
            }
        }
    }
    println!("\n");

    // 第3轮：引用之前的所有上下文
    println!("👤 用户：我目前的购物车总额是多少？\n");
    let msg3 = Content::new("user").with_text("我目前的购物车总额是多少？");
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, msg3)
        .await?;
    print!("🤖 助手：");
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    print!("{}", text);
                }
            }
        }
    }
    println!();
    Ok(())
}
