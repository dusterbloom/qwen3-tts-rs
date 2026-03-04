//! MLX TalkerModel — autoregressive semantic token generation.
//!
//! Port of `src/models/talker.rs` using mlx-rs.
//! 28-layer transformer with text embedding + text projection + codec embedding.
//! Uses MRoPE (equivalent to standard RoPE for TTS since all 3 position dims are equal).

use anyhow::Result;
use mlx_rs::module::Module;
use mlx_rs::nn::{Embedding, Linear, RmsNorm};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::Array;

use super::kv_cache::MlxKVCache;
use super::transformer::{
    create_causal_mask, load_embedding, load_linear, load_linear_no_bias, load_rms_norm,
    MlxDecoderLayer, MlxRoPEConfig,
};
use super::weight_loader::MlxWeights;
use crate::models::talker::TalkerConfig;

// Re-use enums from the candle talker module
pub use crate::models::talker::{codec_tokens, special_tokens, tts_tokens, Language, Speaker};

/// Text projection with SwiGLU activation.
/// Maps text embeddings (2048) to hidden dimension (1024).
pub struct MlxTextProjection {
    fc1: Linear,
    fc2: Linear,
}

impl MlxTextProjection {
    pub fn load(weights: &mut MlxWeights, prefix: &str) -> Result<Self> {
        Ok(Self {
            fc1: load_linear(weights, &format!("{}.linear_fc1", prefix))?,
            fc2: load_linear(weights, &format!("{}.linear_fc2", prefix))?,
        })
    }

    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        let hidden = self.fc1.forward(x)
            .map_err(|e| anyhow::anyhow!("text_proj fc1: {}", e))?;
        let hidden = mlx_rs::nn::silu(&hidden)
            .map_err(|e| anyhow::anyhow!("text_proj silu: {}", e))?;
        self.fc2.forward(&hidden)
            .map_err(|e| anyhow::anyhow!("text_proj fc2: {}", e))
    }
}

/// MLX TalkerModel.
pub struct MlxTalkerModel {
    text_embedding: Embedding,
    text_projection: MlxTextProjection,
    codec_embedding: Embedding,
    layers: Vec<MlxDecoderLayer>,
    norm: RmsNorm,
    codec_head: Linear,
    config: TalkerConfig,
}

impl MlxTalkerModel {
    /// Load TalkerModel from weight map.
    pub fn load(config: TalkerConfig, weights: &mut MlxWeights) -> Result<Self> {
        let rms_norm_eps = config.rms_norm_eps as f32;

        let text_embedding = load_embedding(weights, "talker.model.text_embedding")?;
        let text_projection = MlxTextProjection::load(weights, "talker.text_projection")?;
        let codec_embedding = load_embedding(weights, "talker.model.codec_embedding")?;
        let norm = load_rms_norm(weights, "talker.model.norm", rms_norm_eps)?;
        let codec_head = load_linear_no_bias(weights, "talker.codec_head")?;

        let rope_config = MlxRoPEConfig {
            dims: config.head_dim as i32,
            base: config.rope_theta as f32,
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(MlxDecoderLayer::load(
                weights,
                &format!("talker.model.layers.{}", i),
                config.num_attention_heads,
                config.num_key_value_heads,
                config.head_dim,
                rms_norm_eps,
                rope_config.clone(),
            )?);
        }

        Ok(Self {
            text_embedding,
            text_projection,
            codec_embedding,
            layers,
            norm,
            codec_head,
            config,
        })
    }

    /// Create new KV caches (one per layer).
    pub fn new_kv_caches(&self) -> Vec<MlxKVCache> {
        (0..self.config.num_hidden_layers)
            .map(|_| MlxKVCache::new())
            .collect()
    }

    /// Get projected text embeddings for a sequence of token IDs.
    /// Returns [1, seq_len, hidden_size].
    pub fn get_projected_text_embeddings(&mut self, token_ids: &[u32]) -> Result<Array> {
        if token_ids.is_empty() {
            return Ok(Array::zeros::<f32>(&[1, 0, self.config.hidden_size as i32])
                .map_err(|e| anyhow::anyhow!("zeros: {}", e))?);
        }

        let ids = Array::from_slice(
            &token_ids.iter().map(|&id| id as i32).collect::<Vec<_>>(),
            &[token_ids.len() as i32],
        );
        let embeds = self.text_embedding.forward(&ids)
            .map_err(|e| anyhow::anyhow!("text_embedding: {}", e))?;
        // [seq_len, text_embed_dim] → [1, seq_len, text_embed_dim]
        let embeds = embeds.reshape(&[1, token_ids.len() as i32, self.config.text_embed_dim as i32])
            .map_err(|e| anyhow::anyhow!("unsqueeze: {}", e))?;
        self.text_projection.forward(&embeds)
    }

    /// Get projected special token embedding. Returns [1, 1, hidden_size].
    fn get_projected_special_embed(&mut self, token_id: u32) -> Result<Array> {
        self.get_projected_text_embeddings(&[token_id])
    }

    /// Get tts_pad embedding (projected).
    pub fn get_tts_pad_embed(&mut self) -> Result<Array> {
        self.get_projected_special_embed(tts_tokens::TTS_PAD)
    }

    /// Get codec embedding for a token ID. Returns [1, 1, hidden_size].
    pub fn get_codec_embedding(&mut self, token_id: u32) -> Result<Array> {
        let id = Array::from_int(token_id as i32);
        let embed = self.codec_embedding.forward(&id)
            .map_err(|e| anyhow::anyhow!("codec_embedding: {}", e))?;
        embed.reshape(&[1, 1, self.config.hidden_size as i32])
            .map_err(|e| anyhow::anyhow!("reshape: {}", e).into())
    }

    /// Get codec embedding from an array of token IDs. Returns [1, N, hidden_size].
    pub fn get_codec_embedding_batch(&mut self, token_ids: &Array) -> Result<Array> {
        let embed = self.codec_embedding.forward(token_ids)
            .map_err(|e| anyhow::anyhow!("codec_embedding: {}", e))?;
        let n = embed.shape()[0];
        embed.reshape(&[1, n, self.config.hidden_size as i32])
            .map_err(|e| anyhow::anyhow!("reshape: {}", e).into())
    }

    /// Build role prefix: text_proj([im_start, assistant, newline]). Returns [1, 3, hidden].
    fn build_role_prefix(&mut self) -> Result<Array> {
        use special_tokens::*;
        self.get_projected_text_embeddings(&[IM_START, ASSISTANT, NEWLINE])
    }

    /// Build tts_pad (pad_count copies) + tts_bos (1 copy), all projected.
    /// Returns [1, pad_count + 1, hidden_size].
    fn build_tts_pad_bos(&mut self, pad_count: usize) -> Result<Array> {
        use tts_tokens::*;
        let tts_pad_proj = self.get_projected_special_embed(TTS_PAD)?;
        let tts_bos_proj = self.get_projected_special_embed(TTS_BOS)?;

        let hidden = self.config.hidden_size as i32;
        let tts_pad_expanded = mlx_rs::ops::broadcast_to(
            &tts_pad_proj, &[1, pad_count as i32, hidden],
        ).map_err(|e| anyhow::anyhow!("broadcast: {}", e))?;

        mlx_rs::ops::concatenate_axis(&[&tts_pad_expanded, &tts_bos_proj], 1)
            .map_err(|e| anyhow::anyhow!("concat tts_pad_bos: {}", e))
    }

    /// Build first text token combined with codec_bos embedding.
    fn build_first_text_combined(
        &mut self,
        text_tokens: &[u32],
        codec_bos_embed: &Array,
    ) -> Result<Option<Array>> {
        if text_tokens.is_empty() {
            return Ok(None);
        }
        let first_text_proj = self.get_projected_text_embeddings(&[text_tokens[0]])?;
        Ok(Some(first_text_proj.add(codec_bos_embed)
            .map_err(|e| anyhow::anyhow!("first_text + codec_bos: {}", e))?))
    }

    /// Run prefill through all layers with causal mask.
    /// Returns (hidden [1, T, H], logits [1, 1, 3072]).
    fn run_prefill_layers(
        &mut self,
        mut hidden: Array,
        kv_caches: &mut [MlxKVCache],
    ) -> Result<(Array, Array)> {
        let seq_len = hidden.shape()[1];
        let mask = create_causal_mask(seq_len, 0)?;

        for (i, layer) in self.layers.iter_mut().enumerate() {
            hidden = layer.forward(&hidden, Some(&mask), Some(&mut kv_caches[i]), 0)?;
        }

        hidden = self.norm.forward(&hidden)
            .map_err(|e| anyhow::anyhow!("norm: {}", e))?;

        let last_hidden = hidden.index((.., seq_len - 1..seq_len, ..));
        let logits = self.codec_head.forward(&last_hidden)
            .map_err(|e| anyhow::anyhow!("codec_head: {}", e))?;

        Ok((hidden, logits))
    }

    /// Prefill for CustomVoice model.
    pub fn prefill_custom_voice(
        &mut self,
        text_tokens: &[u32],
        speaker: Speaker,
        language: Language,
        kv_caches: &mut [MlxKVCache],
    ) -> Result<(Array, Array)> {
        use codec_tokens::*;

        let role_prefix = self.build_role_prefix()?;

        // Codec: [think, think_bos, lang, think_eos, speaker, pad, bos]
        let codec_ids = Array::from_slice(
            &[
                CODEC_THINK as i32, CODEC_THINK_BOS as i32,
                language.token_id() as i32, CODEC_THINK_EOS as i32,
                speaker.token_id() as i32, CODEC_PAD as i32, CODEC_BOS as i32,
            ],
            &[7],
        );
        let codec_embed_raw = self.codec_embedding.forward(&codec_ids)
            .map_err(|e| anyhow::anyhow!("codec_embed: {}", e))?;
        let codec_embed = codec_embed_raw.reshape(&[1, 7, self.config.hidden_size as i32])
            .map_err(|e| anyhow::anyhow!("reshape: {}", e))?;

        // 5 × tts_pad + 1 × tts_bos overlaid on first 6 codec tokens
        let tts_text_embed = self.build_tts_pad_bos(5)?;
        let codec_first6 = codec_embed.index((.., ..6, ..));
        let codec_hidden = tts_text_embed.add(&codec_first6)
            .map_err(|e| anyhow::anyhow!("tts + codec: {}", e))?;

        let mut hidden = mlx_rs::ops::concatenate_axis(&[&role_prefix, &codec_hidden], 1)
            .map_err(|e| anyhow::anyhow!("concat role+codec: {}", e))?;

        // First text token + codec_bos
        let codec_bos_embed = codec_embed.index((.., 6..7, ..));
        if let Some(combined) = self.build_first_text_combined(text_tokens, &codec_bos_embed)? {
            hidden = mlx_rs::ops::concatenate_axis(&[&hidden, &combined], 1)
                .map_err(|e| anyhow::anyhow!("concat text: {}", e))?;
        }

        self.run_prefill_layers(hidden, kv_caches)
    }

    /// Generate step with pre-built input embedding.
    /// Returns (hidden [1, 1, H], logits [1, 1, 3072]).
    pub fn generate_step_with_embed(
        &mut self,
        input_embed: &Array,
        kv_caches: &mut [MlxKVCache],
        offset: usize,
    ) -> Result<(Array, Array)> {
        let mut hidden = input_embed.clone();
        for (i, layer) in self.layers.iter_mut().enumerate() {
            hidden = layer.forward(&hidden, None, Some(&mut kv_caches[i]), offset as i32)?;
        }

        hidden = self.norm.forward(&hidden)
            .map_err(|e| anyhow::anyhow!("norm: {}", e))?;
        let logits = self.codec_head.forward(&hidden)
            .map_err(|e| anyhow::anyhow!("codec_head: {}", e))?;

        Ok((hidden, logits))
    }

    /// Get config reference.
    pub fn config(&self) -> &TalkerConfig {
        &self.config
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_talker_kv_caches() {
        let config = TalkerConfig::default();
        let talker_caches_count = config.num_hidden_layers;
        let caches: Vec<MlxKVCache> = (0..talker_caches_count)
            .map(|_| MlxKVCache::new())
            .collect();
        assert_eq!(caches.len(), 28);
        assert!(caches[0].is_empty());
    }

    #[test]
    fn test_causal_mask_for_prefill() {
        // CustomVoice prefill: 3 role + 6 codec + 1 text = 10 positions
        let mask = create_causal_mask(10, 0).unwrap();
        assert_eq!(mask.shape(), &[1, 1, 10, 10]);
    }
}
