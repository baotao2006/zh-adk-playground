// 实时语音 — OpenAI Realtime API 带流式音频
//
// 演示：：
// - OpenAI Realtime API（gpt-4o-realtime）通过 WebSocket
// - 文本输入 → 流式语音音频输出
// - PCM16 音频块流式传输到浏览器进行实时播放
// - 最后保存完整 WAV 供回放
//
// 需要：OPENAI_API_KEY

use adk_realtime::{
    openai::OpenAIRealtimeModel, RealtimeConfig, RealtimeModel, RealtimeSessionExt, ServerEvent,
};
use base64::Engine;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    rustls::crypto::ring::default_provider()
        .install_default()
        .expect("无法安装 rustls 加密提供者");
    let api_key = std::env::var("OPENAI_API_KEY")?;

    // 通知前端启动音频播放器（24kHz PCM16 单声道）
    println!("<!--AUDIO_STREAM_START:24000-->");

    println!("🎙️ **实时语音** — OpenAI Realtime API\n");

    let model = OpenAIRealtimeModel::new(&api_key, "gpt-4o-mini-realtime-preview-2024-12-17");

    let config = RealtimeConfig::default()
        .with_instruction(
            "你是一个温暖、富有表现力的讲故事者。用户将给你一个主题。\
             讲述一个生动、引人入胜的微故事（大约 30 秒的语音）。\
             使用戏剧性的停顿、变化的节奏和情感语调。\
             保持简洁但令人难忘。",
        )
        .with_voice("shimmer")
        .with_modalities(vec!["text".to_string(), "audio".to_string()]);

    println!("📡 正在连接到 OpenAI Realtime API...");
    let session = model.connect(config).await?;
    println!("✅ 已连接\n");

    let prompt = "一位灯塔看守人发现了一封来自未来的瓶中信";
    println!("💬 提示：*{}*\n", prompt);
    session.send_text(prompt).await?;
    session.create_response().await?;

    let mut audio_bytes: Vec<u8> = Vec::new();
    let b64 = base64::engine::general_purpose::STANDARD;

    print!("🗣️ ");
    while let Some(event) = session.next_event().await {
        match event? {
            ServerEvent::AudioDelta { delta, .. } => {
                // 将每个音频块流式传输到浏览器进行实时播放
                let encoded = b64.encode(&delta);
                println!("<!--AUDIO_CHUNK:{}-->", encoded);
                audio_bytes.extend_from_slice(&delta);
            }
            ServerEvent::TranscriptDelta { delta, .. } => {
                print!("{}", delta);
            }
            ServerEvent::ResponseDone { .. } => {
                println!("\n");
                break;
            }
            ServerEvent::Error { error, .. } => {
                println!("\n❌ 错误：{}", error.message);
                break;
            }
            _ => {}
        }
    }

    println!("<!--AUDIO_STREAM_END-->");

    if audio_bytes.is_empty() {
        println!("⚠️ 未收到音频");
        return Ok(());
    }

    let duration_s = audio_bytes.len() as f64 / (24000.0 * 2.0);
    let size_kb = audio_bytes.len() / 1024;
    println!("✅ 音频：{duration_s:.1} 秒 · 24000Hz · {size_kb}KB\n");

    // 同时保存完整 WAV 供流式结束后回放
    let wav = pcm16_to_wav(&audio_bytes, 24000, 1);
    let audio_dir = std::path::PathBuf::from("audio-output");
    std::fs::create_dir_all(&audio_dir)?;
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_secs();
    let filename = format!("realtime-{ts}.wav");
    std::fs::write(audio_dir.join(&filename), &wav)?;

    println!("<!--AUDIO_URL:/api/audio/{filename}-->");

    Ok(())
}

fn pcm16_to_wav(pcm: &[u8], sample_rate: u32, channels: u16) -> Vec<u8> {
    let bits_per_sample: u16 = 16;
    let byte_rate = sample_rate * channels as u32 * (bits_per_sample / 8) as u32;
    let block_align = channels * (bits_per_sample / 8);
    let data_size = pcm.len() as u32;
    let file_size = 36 + data_size;
    let mut wav = Vec::with_capacity(44 + pcm.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&file_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&bits_per_sample.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_size.to_le_bytes());
    wav.extend_from_slice(pcm);
    wav
}
