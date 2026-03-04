//! MLX CodePredictor — the 54% bottleneck.
//!
//! Port of `src/models/code_predictor.rs` using mlx-rs.
//! Key performance advantage: MLX's lazy evaluation fuses the 80+ kernel
//! dispatches per frame into optimized Metal shader graphs.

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
use crate::models::code_predictor::CodePredictorConfig;

/// MLX CodePredictor model.
pub struct MlxCodePredictor {
    codec_embeddings: Vec<Embedding>,
    small_to_mtp_projection: Option<Linear>,
    layers: Vec<MlxDecoderLayer>,
    norm: RmsNorm,
    lm_heads: Vec<Linear>,
    config: CodePredictorConfig,
    prefill_mask: Array,
}

impl MlxCodePredictor {
    /// Load CodePredictor from weight map.
    pub fn load(config: CodePredictorConfig, weights: &mut MlxWeights) -> Result<Self> {
        let num_acoustic_groups = config.num_code_groups - 1;
        let codec_embed_dim = config.codec_embed_dim();
        let rms_norm_eps = config.rms_norm_eps as f32;

        let mut codec_embeddings = Vec::with_capacity(num_acoustic_groups);
        for i in 0..num_acoustic_groups {
            codec_embeddings.push(load_embedding(
                weights,
                &format!("model.codec_embedding.{}", i),
            )?);
        }

        let small_to_mtp_projection = if codec_embed_dim != config.hidden_size {
            Some(load_linear(weights, "small_to_mtp_projection")?)
        } else {
            None
        };

        let rope_config = MlxRoPEConfig {
            dims: config.head_dim as i32,
            base: config.rope_theta as f32,
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            layers.push(MlxDecoderLayer::load(
                weights,
                &format!("model.layers.{}", i),
                config.num_attention_heads,
                config.num_key_value_heads,
                config.head_dim,
                rms_norm_eps,
                rope_config.clone(),
            )?);
        }

        let norm = load_rms_norm(weights, "model.norm", rms_norm_eps)?;

        let mut lm_heads = Vec::with_capacity(num_acoustic_groups);
        for i in 0..num_acoustic_groups {
            lm_heads.push(load_linear_no_bias(weights, &format!("lm_head.{}", i))?);
        }

        let prefill_mask = create_causal_mask(2, 0)?;

        Ok(Self {
            codec_embeddings,
            small_to_mtp_projection,
            layers,
            norm,
            lm_heads,
            config,
            prefill_mask,
        })
    }

    /// Create a set of KV caches for the code predictor (one per layer).
    pub fn new_kv_caches(&self) -> Vec<MlxKVCache> {
        (0..self.config.num_hidden_layers)
            .map(|_| MlxKVCache::new())
            .collect()
    }

    /// Generate all 15 acoustic tokens autoregressively.
    ///
    /// MLX's lazy evaluation fuses the entire computation graph per frame,
    /// replacing candle Metal's 80+ individual kernel dispatches with
    /// optimized fused Metal shader invocations.
    pub fn generate_acoustic_codes(
        &mut self,
        talker_hidden: &Array,
        semantic_embed: &Array,
        kv_caches: &mut [MlxKVCache],
    ) -> Result<Vec<u32>> {
        for cache in kv_caches.iter_mut() {
            cache.reset();
        }

        let num_acoustic = self.config.num_code_groups - 1;

        // === PREFILL: [talker_hidden, semantic_embed] → [1, 2, hidden] ===
        let input = mlx_rs::ops::concatenate_axis(
            &[talker_hidden, semantic_embed], 1,
        )
        .map_err(|e| anyhow::anyhow!("prefill concat: {}", e))?;

        let input = if let Some(proj) = &mut self.small_to_mtp_projection {
            proj.forward(&input)
                .map_err(|e| anyhow::anyhow!("projection: {}", e))?
        } else {
            input
        };

        let mut hidden = input;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            hidden = layer.forward(&hidden, Some(&self.prefill_mask), Some(&mut kv_caches[i]), 0)?;
        }
        hidden = self.norm.forward(&hidden)
            .map_err(|e| anyhow::anyhow!("norm: {}", e))?;

        // Predict first acoustic code from semantic embed position (index 1)
        let last_h = hidden.index((.., 1..2, ..));
        let logits = self.lm_heads[0].forward(&last_h)
            .map_err(|e| anyhow::anyhow!("lm_head[0]: {}", e))?;
        let first_code = mlx_rs::ops::indexing::argmax_axis(&logits, -1, None)
            .map_err(|e| anyhow::anyhow!("argmax: {}", e))?
            .flatten(None, None)
            .map_err(|e| anyhow::anyhow!("flatten: {}", e))?;

        // Evaluate to materialize (needed for embedding lookup)
        first_code.eval()
            .map_err(|e| anyhow::anyhow!("eval first_code: {}", e))?;

        let mut all_codes = Vec::with_capacity(num_acoustic);
        all_codes.push(first_code.as_slice::<u32>()[0]);

        let mut prev_code = first_code;

        // === DECODE: Generate remaining 14 codes ===
        for group_idx in 1..num_acoustic {
            let code_embed = self.codec_embeddings[group_idx - 1].forward(&prev_code)
                .map_err(|e| anyhow::anyhow!("codec_embed[{}]: {}", group_idx - 1, e))?;
            let embed_dim = *code_embed.shape().last().unwrap();
            let code_embed = code_embed.reshape(&[1, 1, embed_dim])
                .map_err(|e| anyhow::anyhow!("embed reshape: {}", e))?;

            let code_embed = if let Some(proj) = &mut self.small_to_mtp_projection {
                proj.forward(&code_embed)
                    .map_err(|e| anyhow::anyhow!("embed projection: {}", e))?
            } else {
                code_embed
            };

            let offset = (group_idx + 1) as i32;
            let mut h = code_embed;
            for (i, layer) in self.layers.iter_mut().enumerate() {
                h = layer.forward(&h, None, Some(&mut kv_caches[i]), offset)?;
            }
            h = self.norm.forward(&h)
                .map_err(|e| anyhow::anyhow!("norm: {}", e))?;

            let logits = self.lm_heads[group_idx].forward(&h)
                .map_err(|e| anyhow::anyhow!("lm_head[{}]: {}", group_idx, e))?;
            let next_code = mlx_rs::ops::indexing::argmax_axis(&logits, -1, None)
                .map_err(|e| anyhow::anyhow!("argmax: {}", e))?
                .flatten(None, None)
                .map_err(|e| anyhow::anyhow!("flatten: {}", e))?;

            next_code.eval()
                .map_err(|e| anyhow::anyhow!("eval code: {}", e))?;

            all_codes.push(next_code.as_slice::<u32>()[0]);
            prev_code = next_code;
        }

        Ok(all_codes)
    }

    /// Get sum of all acoustic code embeddings.
    pub fn get_acoustic_embeddings_sum(&mut self, acoustic_codes: &[u32]) -> Result<Array> {
        if acoustic_codes.len() != self.codec_embeddings.len() {
            anyhow::bail!(
                "Expected {} acoustic codes, got {}",
                self.codec_embeddings.len(),
                acoustic_codes.len()
            );
        }

        let code0 = Array::from_int(acoustic_codes[0] as i32);
        let mut sum = self.codec_embeddings[0].forward(&code0)
            .map_err(|e| anyhow::anyhow!("embedding: {}", e))?;
        let embed_dim = *sum.shape().last().unwrap();
        sum = sum.reshape(&[1, 1, embed_dim])
            .map_err(|e| anyhow::anyhow!("reshape: {}", e))?;

        for (i, &code) in acoustic_codes[1..].iter().enumerate() {
            let code_arr = Array::from_int(code as i32);
            let embed = self.codec_embeddings[i + 1].forward(&code_arr)
                .map_err(|e| anyhow::anyhow!("embedding: {}", e))?;
            let embed = embed.reshape(&[1, 1, embed_dim])
                .map_err(|e| anyhow::anyhow!("reshape: {}", e))?;
            sum = sum.add(&embed)
                .map_err(|e| anyhow::anyhow!("embed sum: {}", e))?;
        }
        Ok(sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_default() {
        let config = CodePredictorConfig::default();
        assert_eq!(config.num_hidden_layers, 5);
        assert_eq!(config.num_code_groups, 16);
        assert_eq!(config.hidden_size, 1024);
    }

    #[test]
    fn test_kv_caches_creation() {
        let config = CodePredictorConfig { num_hidden_layers: 3, ..Default::default() };
        let caches: Vec<MlxKVCache> = (0..config.num_hidden_layers)
            .map(|_| MlxKVCache::new())
            .collect();
        assert_eq!(caches.len(), 3);
        assert!(caches[0].is_empty());
    }

    #[test]
    fn test_causal_mask_for_prefill() {
        let mask = create_causal_mask(2, 0).unwrap();
        assert_eq!(mask.shape(), &[1, 1, 2, 2]);
        let data: &[f32] = mask.as_slice();
        assert_eq!(data[0], 0.0);
        assert!(data[1].is_infinite() && data[1] < 0.0);
        assert_eq!(data[2], 0.0);
        assert_eq!(data[3], 0.0);
    }
}
