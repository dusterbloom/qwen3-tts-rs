//! MLX backend benchmark — measures generation speed vs candle Metal.
//!
//! Usage:
//! ```sh
//! cargo run --release --features mlx,cli --bin mlx_bench -- \
//!     --model-dir ~/.cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-CustomVoice/snapshots/85e237c12c027371202489a0ec509ded67b5e4b5
//! ```

use anyhow::Result;
use clap::Parser;
use std::path::Path;
use std::time::Instant;

use qwen3_tts::models::talker::{Language, Speaker};
use qwen3_tts::tokenizer::TextTokenizer;

#[cfg(feature = "mlx")]
use qwen3_tts::models::mlx::pipeline::{MlxGenerationTiming, MlxQwen3TTS, MlxSamplingConfig};

#[derive(Parser, Debug)]
#[command(name = "mlx_bench", about = "MLX backend TTS benchmark")]
struct Args {
    /// Path to model directory
    #[arg(long)]
    model_dir: String,

    /// Number of warmup runs
    #[arg(long, default_value_t = 1)]
    warmup: usize,

    /// Number of timed iterations
    #[arg(long, default_value_t = 3)]
    iterations: usize,

    /// Max frames to generate
    #[arg(long, default_value_t = 2048)]
    max_frames: usize,

    /// Speaker preset
    #[arg(long, default_value = "ryan")]
    speaker: String,

    /// Language
    #[arg(long, default_value = "english")]
    language: String,

    /// Sampling temperature (0 = greedy)
    #[arg(long, default_value_t = 0.7)]
    temperature: f32,

    /// Top-k sampling
    #[arg(long, default_value_t = 50)]
    top_k: usize,

    /// Random seed
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Output directory for WAV files (if set, decodes and saves audio)
    #[arg(long)]
    output_dir: Option<String>,

    /// Custom text to synthesize (skips benchmark texts)
    #[arg(long)]
    text: Option<String>,
}

/// Benchmark texts of increasing length.
fn benchmark_texts() -> Vec<(&'static str, &'static str)> {
    vec![
        ("short", "Hello, how are you today?"),
        (
            "medium",
            "The quick brown fox jumps over the lazy dog. This is a slightly longer sentence to test generation speed.",
        ),
        (
            "long",
            "In the heart of the ancient forest, where sunlight filtered through towering canopies of emerald leaves, a narrow path wound its way between moss-covered stones and gnarled roots. Birds sang their morning chorus as the first rays of dawn painted the sky in shades of amber and rose.",
        ),
    ]
}

#[cfg(feature = "mlx")]
fn run_benchmark(args: &Args) -> Result<()> {
    let speaker: Speaker = args.speaker.parse()?;
    let language: Language = args.language.parse()?;

    // Load tokenizer
    println!("Loading tokenizer from {}...", args.model_dir);
    let tokenizer = TextTokenizer::from_pretrained(&args.model_dir)?;

    // Load MLX model
    println!("Loading MLX model...");
    let load_start = Instant::now();
    let mut pipeline = MlxQwen3TTS::from_pretrained(&args.model_dir)?;
    let load_time = load_start.elapsed();
    println!("Model loaded in {:.2}s", load_time.as_secs_f64());
    println!(
        "Talker config: hidden={}",
        pipeline.talker_config().hidden_size
    );
    let sampling = MlxSamplingConfig {
        temperature: args.temperature,
        top_k: args.top_k,
        ..Default::default()
    };
    println!(
        "Sampling: temperature={}, top_k={}, seed={}",
        sampling.temperature, sampling.top_k, args.seed
    );
    println!();

    // Optionally load candle decoder for WAV output
    let decoder = if args.output_dir.is_some() {
        use candle_core::Device;
        use candle_core::safetensors::load;
        let decoder_path = Path::new(&args.model_dir).join("speech_tokenizer/model.safetensors");
        println!("Loading decoder from {:?}...", decoder_path);
        let decoder_weights = load(&decoder_path, &Device::Cpu)?;
        Some(qwen3_tts::models::codec::Decoder12Hz::from_weights(
            &decoder_weights,
            Default::default(),
        )?)
    } else {
        None
    };

    if let Some(ref dir) = args.output_dir {
        std::fs::create_dir_all(dir)?;
    }

    let custom_texts;
    let texts: Vec<(&str, &str)> = if let Some(ref t) = args.text {
        custom_texts = vec![("custom", t.as_str())];
        custom_texts.iter().map(|(a, b)| (*a, *b)).collect()
    } else {
        benchmark_texts()
    };

    for (label, text) in &texts {
        println!("=== {} ({} chars) ===", label, text.len());

        let input_ids = tokenizer.encode(text)?;
        println!("Tokens: {}", input_ids.len());

        // Warmup
        for i in 0..args.warmup {
            println!("  warmup {}/{}...", i + 1, args.warmup);
            let codes = pipeline.generate_with_voice_sampled(
                &input_ids,
                speaker,
                language,
                args.max_frames,
                &sampling,
                Some(args.seed + i as u64),
            )?;
            println!("    {} frames", codes.len());
        }

        // Timed runs
        let mut timings: Vec<MlxGenerationTiming> = Vec::new();
        let mut last_codes = None;

        for i in 0..args.iterations {
            let seed = args.seed + args.warmup as u64 + i as u64;
            let (codes, timing) = pipeline.generate_with_voice_timed(
                &input_ids,
                speaker,
                language,
                args.max_frames,
                &sampling,
                Some(seed),
            )?;
            let audio_duration = timing.num_frames as f64 / 12.5;
            let rtf = timing.total_ms / 1000.0 / audio_duration;
            let tok_per_sec = timing.num_frames as f64 / (timing.total_ms / 1000.0);
            println!(
                "  run {}/{}: {} frames, {:.0}ms wall, {:.2}s audio, RTF {:.3}, {:.1} tok/s, TTFT {:.0}ms",
                i + 1, args.iterations, timing.num_frames,
                timing.total_ms, audio_duration, rtf, tok_per_sec, timing.ttft_ms
            );
            last_codes = Some(codes);
            timings.push(timing);
        }

        // Decode and save WAV from last run
        if let (Some(ref decoder), Some(ref codes), Some(ref dir)) =
            (&decoder, &last_codes, &args.output_dir)
        {
            // Debug: print first 3 frames' codes
            for (i, frame) in codes.iter().take(3).enumerate() {
                println!("  frame[{}]: semantic={}, acoustic={:?}", i, frame[0], &frame[1..]);
            }
            if codes.len() > 3 {
                println!("  ... ({} more frames)", codes.len() - 3);
            }

            use candle_core::Device;
            let tensor = qwen3_tts::codes_to_tensor(codes, &Device::Cpu)?;
            let waveform = decoder.decode(&tensor)?;
            let audio = qwen3_tts::AudioBuffer::from_tensor(waveform, 24000)?;
            let wav_path = Path::new(dir).join(format!("mlx_{}.wav", label));
            audio.save(&wav_path)?;
            println!("  saved: {:?} ({:.2}s)", wav_path, audio.duration());
        }

        // Summary
        let n = timings.len() as f64;
        let avg_total: f64 = timings.iter().map(|t| t.total_ms).sum::<f64>() / n;
        let avg_frames: f64 = timings.iter().map(|t| t.num_frames as f64).sum::<f64>() / n;
        let avg_ttft: f64 = timings.iter().map(|t| t.ttft_ms).sum::<f64>() / n;
        let avg_audio = avg_frames / 12.5;
        let avg_rtf = avg_total / 1000.0 / avg_audio;
        let avg_tok_per_sec = avg_frames / (avg_total / 1000.0);

        println!();
        println!("  avg: {:.0}ms wall, {:.2}s audio", avg_total, avg_audio);
        println!("  avg RTF: {:.3}, avg TTFT: {:.0}ms", avg_rtf, avg_ttft);
        println!("  avg tok/s: {:.1}", avg_tok_per_sec);
        println!(
            "  vs candle Metal (RTF 1.44): {:.1}x {}",
            1.44 / avg_rtf,
            if avg_rtf < 1.44 { "faster" } else { "slower" }
        );
        println!();
    }

    Ok(())
}

#[cfg(not(feature = "mlx"))]
fn run_benchmark(_args: &Args) -> Result<()> {
    anyhow::bail!("mlx_bench requires --features mlx")
}

fn main() -> Result<()> {
    tracing_subscriber::fmt::init();
    let args = Args::parse();
    run_benchmark(&args)
}
