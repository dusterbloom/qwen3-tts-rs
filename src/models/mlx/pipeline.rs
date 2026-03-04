//! MLX pipeline facade — ties TalkerModel + CodePredictor together.
//!
//! Implements the generation loop using MLX arrays. For benchmarking,
//! uses greedy sampling (argmax). The Decoder12Hz stays on candle.

use anyhow::Result;
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::Array;
use std::path::Path;

use super::code_predictor::MlxCodePredictor;
use super::talker::MlxTalkerModel;
use super::weight_loader::MlxWeights;
use crate::models::code_predictor::CodePredictorConfig;
use crate::models::config::ParsedModelConfig;
use crate::models::talker::{codec_tokens, Language, Speaker, TalkerConfig};

/// Sampling configuration for MLX generation.
#[derive(Debug, Clone)]
pub struct MlxSamplingConfig {
    pub temperature: f32,
    pub top_k: usize,
}

impl Default for MlxSamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 50,
        }
    }
}

impl MlxSamplingConfig {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 1,
        }
    }
}

/// Type alias for generated frame codes.
pub type FrameCodes = Vec<Vec<u32>>;

/// Timing breakdown from generation.
#[derive(Debug, Clone)]
pub struct MlxGenerationTiming {
    /// Time to produce the first frame (prefill + first CP + first sample).
    pub ttft_ms: f64,
    /// Total wall-clock time.
    pub total_ms: f64,
    /// Number of frames generated.
    pub num_frames: usize,
}

/// MLX pipeline for Qwen3-TTS inference.
///
/// Owns the MLX TalkerModel and CodePredictor. The Decoder12Hz stays on candle
/// since it's always F32 convolutional and doesn't benefit from MLX's op fusion.
pub struct MlxQwen3TTS {
    talker: MlxTalkerModel,
    code_predictor: MlxCodePredictor,
    talker_config: TalkerConfig,
    cp_config: CodePredictorConfig,
}

impl MlxQwen3TTS {
    /// Load from a model directory (same format as candle's from_pretrained).
    pub fn from_pretrained(model_dir: &str) -> Result<Self> {
        let model_dir = Path::new(model_dir);

        // Parse config.json
        let config_path = model_dir.join("config.json");
        let parsed_config = if config_path.exists() {
            Some(ParsedModelConfig::from_file(&config_path)?)
        } else {
            None
        };

        // Load weights
        let weights = MlxWeights::from_dir(model_dir)?;

        Self::from_weights(weights, parsed_config.as_ref())
    }

    /// Load from pre-loaded weights.
    pub fn from_weights(
        weights: MlxWeights,
        parsed_config: Option<&ParsedModelConfig>,
    ) -> Result<Self> {
        // Detect config
        let talker_config = if let Some(cfg) = parsed_config {
            TalkerConfig::from_parsed(cfg)
        } else {
            // Detect from weight shapes
            let norm_shape = weights.get("talker.model.norm.weight")?;
            let hidden_size = norm_shape.shape()[0];
            if hidden_size == 2048 {
                TalkerConfig::custom_voice()
            } else {
                TalkerConfig::default()
            }
        };

        let cp_config = if let Some(cfg) = parsed_config {
            CodePredictorConfig::from_parsed(cfg)
        } else {
            let talker_hidden = talker_config.hidden_size;
            if talker_hidden != 1024 {
                CodePredictorConfig {
                    codec_embed_dim: Some(talker_hidden),
                    ..CodePredictorConfig::default()
                }
            } else {
                CodePredictorConfig::default()
            }
        };

        // Load talker (uses full keys like talker.model.layers.0...)
        let mut talker_weights = weights;
        let talker = MlxTalkerModel::load(talker_config.clone(), &mut talker_weights)?;

        // Load code predictor (needs prefix-stripped keys)
        let mut cp_weights = talker_weights.filter_prefix("talker.code_predictor.");
        let code_predictor = MlxCodePredictor::load(cp_config.clone(), &mut cp_weights)?;

        Ok(Self {
            talker,
            code_predictor,
            talker_config,
            cp_config,
        })
    }

    /// Build trailing text embeddings for the generation loop.
    ///
    /// Returns (trailing_text_hidden [1, N, H], trailing_text_len, tts_pad_embed [1, 1, H]).
    fn build_trailing_text(&mut self, input_ids: &[u32]) -> Result<(Array, usize, Array)> {
        let trailing_text_hidden = if input_ids.len() > 1 {
            let remaining_proj = self.talker.get_projected_text_embeddings(&input_ids[1..])?;
            let tts_eos_embed = self.talker.get_projected_text_embeddings(
                &[crate::models::talker::tts_tokens::TTS_EOS],
            )?;
            mlx_rs::ops::concatenate_axis(&[&remaining_proj, &tts_eos_embed], 1)
                .map_err(|e| anyhow::anyhow!("trailing text concat: {}", e))?
        } else {
            self.talker.get_projected_text_embeddings(
                &[crate::models::talker::tts_tokens::TTS_EOS],
            )?
        };
        let trailing_text_len = trailing_text_hidden.shape()[1] as usize;
        let tts_pad_embed = self.talker.get_tts_pad_embed()?;
        Ok((trailing_text_hidden, trailing_text_len, tts_pad_embed))
    }

    /// Synthesize with a preset voice, returning raw frame codes.
    pub fn generate_with_voice(
        &mut self,
        text_tokens: &[u32],
        speaker: Speaker,
        language: Language,
        max_new_tokens: usize,
    ) -> Result<FrameCodes> {
        self.generate_with_voice_sampled(
            text_tokens,
            speaker,
            language,
            max_new_tokens,
            &MlxSamplingConfig::default(),
            None,
        )
    }

    /// Synthesize with sampling, returning codes + timing.
    pub fn generate_with_voice_timed(
        &mut self,
        text_tokens: &[u32],
        speaker: Speaker,
        language: Language,
        max_new_tokens: usize,
        sampling: &MlxSamplingConfig,
        seed: Option<u64>,
    ) -> Result<(FrameCodes, MlxGenerationTiming)> {
        let gen_start = std::time::Instant::now();
        let (codes, ttft_ms) = self.generate_with_voice_inner(
            text_tokens, speaker, language, max_new_tokens, sampling, seed, Some(gen_start),
        )?;
        let total_ms = gen_start.elapsed().as_secs_f64() * 1000.0;
        let num_frames = codes.len();
        Ok((codes, MlxGenerationTiming {
            ttft_ms: ttft_ms.unwrap_or(total_ms),
            total_ms,
            num_frames,
        }))
    }

    /// Synthesize with sampling configuration.
    pub fn generate_with_voice_sampled(
        &mut self,
        text_tokens: &[u32],
        speaker: Speaker,
        language: Language,
        max_new_tokens: usize,
        sampling: &MlxSamplingConfig,
        seed: Option<u64>,
    ) -> Result<FrameCodes> {
        let (codes, _) = self.generate_with_voice_inner(
            text_tokens, speaker, language, max_new_tokens, sampling, seed, None,
        )?;
        Ok(codes)
    }

    fn generate_with_voice_inner(
        &mut self,
        text_tokens: &[u32],
        speaker: Speaker,
        language: Language,
        max_new_tokens: usize,
        sampling: &MlxSamplingConfig,
        seed: Option<u64>,
        gen_start: Option<std::time::Instant>,
    ) -> Result<(FrameCodes, Option<f64>)> {
        let (trailing_text_hidden, trailing_text_len, tts_pad_embed) =
            self.build_trailing_text(text_tokens)?;

        let mut rng = seed.unwrap_or(42);

        // Prefill
        let mut talker_kv_caches = self.talker.new_kv_caches();
        let (hidden, logits) = self.talker.prefill_custom_voice(
            text_tokens,
            speaker,
            language,
            &mut talker_kv_caches,
        )?;
        let prefill_len = hidden.shape()[1];
        let last_hidden = hidden.index((.., prefill_len - 1..prefill_len, ..));
        let mut offset = prefill_len as usize;

        // Sample first semantic token
        let first_token = self.sample_token(&logits, sampling, &mut rng)?;
        first_token.eval()
            .map_err(|e| anyhow::anyhow!("eval first token: {}", e))?;
        let mut semantic_token: u32 = first_token.as_slice::<u32>()[0];

        let mut last_hidden = last_hidden;
        let mut all_codes: FrameCodes = Vec::new();
        let mut cp_kv_caches = self.code_predictor.new_kv_caches();
        let mut ttft_ms: Option<f64> = None;

        let eos_id = codec_tokens::CODEC_EOS;

        for frame_idx in 0..max_new_tokens {
            if semantic_token == eos_id {
                break;
            }

            // Get codec embedding for semantic token
            let semantic_embed = self.talker.get_codec_embedding(semantic_token)?;

            // Generate 15 acoustic codes
            let acoustic_codes = self.code_predictor.generate_acoustic_codes(
                &last_hidden,
                &semantic_embed,
                &mut cp_kv_caches,
            )?;

            // Build frame: [semantic, ac0..14]
            let mut frame = Vec::with_capacity(16);
            frame.push(semantic_token);
            frame.extend_from_slice(&acoustic_codes);
            all_codes.push(frame);

            // Record TTFT after first frame completes
            if frame_idx == 0 {
                if let Some(start) = gen_start {
                    ttft_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
                }
            }

            // Residual VQ sum
            let acoustic_embed_sum = self.code_predictor
                .get_acoustic_embeddings_sum(&acoustic_codes)?;
            let summed = semantic_embed.add(&acoustic_embed_sum)
                .map_err(|e| anyhow::anyhow!("residual VQ sum: {}", e))?;

            // Trailing text fusion
            let text_addition = if frame_idx < trailing_text_len {
                trailing_text_hidden.index((.., frame_idx as i32..(frame_idx + 1) as i32, ..))
            } else {
                tts_pad_embed.clone()
            };
            let step_input = summed.add(&text_addition)
                .map_err(|e| anyhow::anyhow!("step input: {}", e))?;

            // Talker step
            let (h, new_logits) = self.talker.generate_step_with_embed(
                &step_input,
                &mut talker_kv_caches,
                offset,
            )?;
            offset += 1;
            last_hidden = h;

            // Sample next semantic token
            let next_token = self.sample_token(&new_logits, sampling, &mut rng)?;
            next_token.eval()
                .map_err(|e| anyhow::anyhow!("eval next token: {}", e))?;
            semantic_token = next_token.as_slice::<u32>()[0];

            // Periodically eval to prevent graph buildup
            if frame_idx % 8 == 7 {
                last_hidden.eval().map_err(|e| anyhow::anyhow!("periodic eval: {}", e))?;
            }
        }

        Ok((all_codes, ttft_ms))
    }

    /// Sample a token from logits using temperature + top-k.
    fn sample_token(
        &self,
        logits: &Array,
        config: &MlxSamplingConfig,
        rng: &mut u64,
    ) -> Result<Array> {
        // logits: [1, 1, vocab]
        let squeezed = logits.squeeze_axes(&[1])
            .map_err(|e| anyhow::anyhow!("squeeze: {}", e))?;

        if config.temperature <= 0.0 || config.top_k <= 1 {
            // Greedy
            return mlx_rs::ops::indexing::argmax_axis(&squeezed, -1, None)
                .map_err(|e| anyhow::anyhow!("argmax: {}", e));
        }

        // Convert to f32 for sampling
        let logits_f32 = squeezed.as_dtype(mlx_rs::Dtype::Float32)
            .map_err(|e| anyhow::anyhow!("to f32: {}", e))?;
        logits_f32.eval()
            .map_err(|e| anyhow::anyhow!("eval logits: {}", e))?;

        let data: &[f32] = logits_f32.as_slice();
        let vocab_size = data.len();

        // Apply temperature
        let scaled: Vec<f32> = data.iter().map(|&x| x / config.temperature).collect();

        // Top-k: find top-k indices
        let k = config.top_k.min(vocab_size);
        let mut indices: Vec<usize> = (0..vocab_size).collect();
        indices.select_nth_unstable_by(k, |&a, &b| scaled[b].partial_cmp(&scaled[a]).unwrap());
        indices.truncate(k);

        // Softmax over top-k
        let max_val = indices.iter().map(|&i| scaled[i]).fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = indices.iter().map(|&i| (scaled[i] - max_val).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let probs: Vec<f32> = exps.iter().map(|&e| e / sum).collect();

        // Sample using xorshift64
        let r = xorshift64(rng);
        let mut cumulative = 0.0;
        let mut selected = indices[0];
        for (i, &p) in probs.iter().enumerate() {
            cumulative += p;
            if r < cumulative {
                selected = indices[i];
                break;
            }
        }

        let result = Array::from_int(selected as i32);
        result.as_dtype(mlx_rs::Dtype::Uint32)
            .map_err(|e| anyhow::anyhow!("to u32: {}", e))
    }

    /// Get references for benchmarking.
    pub fn talker_config(&self) -> &TalkerConfig {
        &self.talker_config
    }

    pub fn cp_config(&self) -> &CodePredictorConfig {
        &self.cp_config
    }
}

/// Simple xorshift64 PRNG returning f64 in [0, 1).
fn xorshift64(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    (x as f64 / u64::MAX as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mlx_pipeline_struct() {
        // Just verify the types compile
        let _: fn() -> FrameCodes = || Vec::new();
    }
}
