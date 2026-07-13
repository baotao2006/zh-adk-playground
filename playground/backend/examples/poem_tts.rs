// 诗 → 语音 — LLM 创作诗歌，Gemini TTS 朗读
//
// 演示：
// - LLM agent 生成创意内容
// - Gemini TTS 文本转语音合成
// - 音频输出供浏览器播放
//
// 需要：GOOGLE_API_KEY

// ==============================================
// 诗歌 → 语音 —— LLM 创作诗歌，edge-tts 朗读
//
// 演示内容：
// - LLM 智能体生成创意内容
// - edge-tts（Microsoft Azure）文本转语音合成
// - 音频输出供浏览器播放
//
// 需要：DEEPSEEK_API_KEY，以及 edge-tts 命令行工具
//   pip install edge-tts

use adk_audio::{encode, AudioFormat, CloudTtsConfig, GeminiTts, TtsProvider, TtsRequest};
use adk_core::{SessionId, UserId};
use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use std::collections::HashMap;
use std::sync::Arc;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let api_key = std::env::var("GOOGLE_API_KEY")?;

    // ── 第 1 步：用 Gemini 创作诗歌 ──
    // let model = Arc::new(GeminiModel::new(&api_key, "gemini-3.1-flash-lite-preview")?);
    let model = Arc::new(adk_model::deepseek::DeepSeekClient::new(
        adk_model::deepseek::DeepSeekConfig::v4_flash(&api_key)
            .with_base_url("http://127.0.0.1:8000/v1")
            .with_max_tokens(4096),
    )?);

    let agent = Arc::new(
        LlmAgentBuilder::new("poet")
            .instruction(
                "你是一位世界级诗人，传承 Mary Oliver、Pablo Neruda 和 Rumi 的传统。\
                 创作一首 12–20 行的原创诗歌。选择一个生动的主题——\
                 黎明时分的海洋、被遗忘的花园、雪上的星光、铁皮屋顶的雨声、\
                 时间的流逝，或童年的记忆。运用丰富的意象、隐喻和感官细节。\
                 行长短变化以创造节奏。以引人共鸣的结尾意象收束。\
                 仅输出诗歌本身 — 不要标题、不要署名、不要评论。",
            )
            .model(model)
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

    println!("🎭 正在创作诗歌...\n");

    let message = Content::new("user").with_text("给我写一首优美的诗歌。");
    let mut stream = runner
        .run(UserId::new("user")?, SessionId::new("s1")?, message)
        .await?;
    let mut poem = String::new();
    while let Some(event) = stream.next().await {
        let event = event?;
        if let Some(content) = &event.llm_response.content {
            for part in &content.parts {
                if let Some(text) = part.text() {
                    poem.push_str(text);
                }
            }
        }
    }
    let poem = poem.trim().to_string();

    // 格式化为 Markdown 块引用，保留换行符
    // （两个尾随空格 = Markdown 中的 <br>）
    let md_poem: String = poem
        .lines()
        .map(|line| {
            if line.trim().is_empty() {
                ">".to_string()
            } else {
                format!("> *{}*  ", line)
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    println!("{md_poem}");
    println!();

    // // ── 第 2 步：用 Gemini TTS 朗读诗歌 ──
    // println!("---");
    // println!();
    // println!("🔊 正在合成语音（Gemini TTS，音色：Kore）...");
    // println!();

    // let tts = GeminiTts::new(CloudTtsConfig::new(api_key));
    // let request = TtsRequest {
    //     text: poem.clone(),
    //     voice: "Kore".into(),
    //     ..Default::default()
    // };
    // let frame = tts.synthesize(&request).await?;
    // let wav = encode(&frame, AudioFormat::Wav)?;

    // let duration_s = frame.duration_ms as f64 / 1000.0;
    // let size_kb = wav.len() / 1024;
    // println!(
    //     "✅ 音频：{duration_s:.1} 秒 · {}Hz · {size_kb}KB",
    //     frame.sample_rate
    // );
    // println!();

    // // 写入 WAV 文件供 playground 服务器提供
    // let audio_dir = std::path::PathBuf::from("audio-output");
    // std::fs::create_dir_all(&audio_dir)?;
    // let ts = std::time::SystemTime::now()
    //     .duration_since(std::time::UNIX_EPOCH)?
    //     .as_secs();
    // let filename = format!("poem-{ts}.wav");
    // std::fs::write(audio_dir.join(&filename), &wav)?;

    // ── 步骤 2：用 edge-tts 朗读诗歌 ──
    println!("---");
    println!();
    println!("🔊 正在合成语音（edge-tts，音色：zh-CN-XiaoxiaoNeural）...");
    println!();

    let audio_dir = std::path::PathBuf::from("audio-output");
    std::fs::create_dir_all(&audio_dir)?;
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs();

    let filename = format!("poem-{ts}.mp3");
    let media_path = audio_dir.join(&filename);
    let media_path_str = media_path.to_string_lossy().to_string();

    let mut cmd = tokio::process::Command::new("edge-tts");
    cmd.args(&[
        "--text", &poem,
        "--write-media", &media_path_str,
        "--voice", "zh-CN-XiaoxiaoNeural",
    ]);

    // 如果设置了代理，传递给 edge-tts
    if let Ok(proxy) = std::env::var("HTTPS_PROXY") {
        cmd.env("HTTPS_PROXY", &proxy);
        cmd.env("HTTP_PROXY", &proxy);
    }

    let output = cmd.output().await;

    match output {
        Ok(out) if out.status.success() => {
            let size_kb = std::fs::metadata(&media_path)?.len() / 1024;
            println!("✅ edge-tts 合成成功（{size_kb}KB）");
            println!();
        }
        Ok(out) => {
            let stderr = String::from_utf8_lossy(&out.stderr);
            println!("⚠️  edge-tts 失败: {stderr}");
            println!("    请确认已安装: pip install edge-tts");
            println!();
            println!("    其他替代方案：");
            println!("      • Piper — 完全离线: brew install piper");
            println!("      • Kokoro — ONNX: https://github.com/thewh1teagle/kokoro-onnx");
            return Ok(());
        }
        Err(e) => {
            println!("⚠️  edge-tts 命令执行失败: {e}");
            println!("    请确认已安装: pip install edge-tts");
            return Ok(());
        }
    }

    println!("<!--AUDIO_URL:/api/audio/{filename}-->");

    Ok(())
}
