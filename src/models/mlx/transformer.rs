//! Transformer building blocks for MLX backend.
//!
//! Port of `src/models/transformer.rs` using mlx-rs native ops:
//! - `mlx_rs::fast::rope` for rotary position embeddings
//! - `mlx_rs::fast::scaled_dot_product_attention` for fused SDPA with native GQA
//! - `mlx_rs::fast::rms_norm` via `mlx_rs::nn::RmsNorm`
//!
//! These fused ops are the key performance advantage over candle Metal,
//! which dispatches 80+ individual kernel calls per CodePredictor frame.

use anyhow::Result;
use mlx_rs::module::Module;
use mlx_rs::nn::{Embedding, Linear, RmsNorm};
use mlx_rs::Array;

use super::kv_cache::MlxKVCache;
use super::weight_loader::MlxWeights;

/// Create an RmsNorm from loaded weights.
pub fn load_rms_norm(weights: &mut MlxWeights, prefix: &str, eps: f32) -> Result<RmsNorm> {
    let weight = weights.take(&format!("{}.weight", prefix))?;
    Ok(RmsNorm {
        weight: mlx_rs::module::Param::new(weight),
        eps,
    })
}

/// Create a Linear (no bias) from loaded weights.
pub fn load_linear_no_bias(weights: &mut MlxWeights, prefix: &str) -> Result<Linear> {
    let weight = weights.take(&format!("{}.weight", prefix))?;
    Ok(Linear {
        weight: mlx_rs::module::Param::new(weight),
        bias: mlx_rs::module::Param::new(None),
    })
}

/// Create a Linear (with bias) from loaded weights.
pub fn load_linear(weights: &mut MlxWeights, prefix: &str) -> Result<Linear> {
    let weight = weights.take(&format!("{}.weight", prefix))?;
    let bias = if weights.contains(&format!("{}.bias", prefix)) {
        Some(weights.take(&format!("{}.bias", prefix))?)
    } else {
        None
    };
    Ok(Linear {
        weight: mlx_rs::module::Param::new(weight),
        bias: mlx_rs::module::Param::new(bias),
    })
}

/// Create an Embedding from loaded weights.
pub fn load_embedding(weights: &mut MlxWeights, prefix: &str) -> Result<Embedding> {
    let weight = weights.take(&format!("{}.weight", prefix))?;
    Ok(Embedding {
        weight: mlx_rs::module::Param::new(weight),
    })
}

/// RoPE configuration.
#[derive(Debug, Clone)]
pub struct MlxRoPEConfig {
    /// Head dimension (number of dims to rotate)
    pub dims: i32,
    /// RoPE theta base frequency
    pub base: f32,
}

/// Apply RoPE to query and key tensors.
///
/// Uses `mlx_rs::fast::rope` which is a fused Metal kernel —
/// much faster than the manual cos/sin approach used in candle.
///
/// Input shape: `[batch, heads, seq, head_dim]` (post-transpose)
pub fn apply_rope(
    q: &Array,
    k: &Array,
    config: &MlxRoPEConfig,
    offset: i32,
) -> Result<(Array, Array)> {
    let q_rot = mlx_rs::fast::rope(
        q, config.dims, false, config.base, 1.0, offset, None::<&Array>,
    )
    .map_err(|e| anyhow::anyhow!("RoPE on Q failed: {}", e))?;
    let k_rot = mlx_rs::fast::rope(
        k, config.dims, false, config.base, 1.0, offset, None::<&Array>,
    )
    .map_err(|e| anyhow::anyhow!("RoPE on K failed: {}", e))?;
    Ok((q_rot, k_rot))
}

/// Multi-head attention with GQA and QK normalization.
pub struct MlxAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    rope_config: MlxRoPEConfig,
}

impl MlxAttention {
    /// Load attention weights from a weight map.
    pub fn load(
        weights: &mut MlxWeights,
        prefix: &str,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rms_norm_eps: f32,
        rope_config: MlxRoPEConfig,
    ) -> Result<Self> {
        Ok(Self {
            q_proj: load_linear_no_bias(weights, &format!("{}.q_proj", prefix))?,
            k_proj: load_linear_no_bias(weights, &format!("{}.k_proj", prefix))?,
            v_proj: load_linear_no_bias(weights, &format!("{}.v_proj", prefix))?,
            o_proj: load_linear_no_bias(weights, &format!("{}.o_proj", prefix))?,
            q_norm: load_rms_norm(weights, &format!("{}.q_norm", prefix), rms_norm_eps)?,
            k_norm: load_rms_norm(weights, &format!("{}.k_norm", prefix), rms_norm_eps)?,
            num_heads: num_heads as i32,
            num_kv_heads: num_kv_heads as i32,
            head_dim: head_dim as i32,
            scale: 1.0 / (head_dim as f32).sqrt(),
            rope_config,
        })
    }

    /// Forward pass.
    pub fn forward(
        &mut self,
        hidden_states: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut MlxKVCache>,
        offset: i32,
    ) -> Result<Array> {
        let shape = hidden_states.shape();
        let (batch, seq_len) = (shape[0], shape[1]);

        // Project Q, K, V
        let q = self.q_proj.forward(hidden_states)
            .map_err(|e| anyhow::anyhow!("q_proj: {}", e))?;
        let k = self.k_proj.forward(hidden_states)
            .map_err(|e| anyhow::anyhow!("k_proj: {}", e))?;
        let v = self.v_proj.forward(hidden_states)
            .map_err(|e| anyhow::anyhow!("v_proj: {}", e))?;

        // Reshape to [batch, seq, heads, head_dim]
        let q = q.reshape(&[batch, seq_len, self.num_heads, self.head_dim])
            .map_err(|e| anyhow::anyhow!("q reshape: {}", e))?;
        let k = k.reshape(&[batch, seq_len, self.num_kv_heads, self.head_dim])
            .map_err(|e| anyhow::anyhow!("k reshape: {}", e))?;
        let v = v.reshape(&[batch, seq_len, self.num_kv_heads, self.head_dim])
            .map_err(|e| anyhow::anyhow!("v reshape: {}", e))?;

        // Apply QK normalization (per-head RMSNorm)
        let q = self.q_norm.forward(&q)
            .map_err(|e| anyhow::anyhow!("q_norm: {}", e))?;
        let k = self.k_norm.forward(&k)
            .map_err(|e| anyhow::anyhow!("k_norm: {}", e))?;

        // Transpose to [batch, heads, seq, head_dim] BEFORE RoPE.
        // MLX fast::rope applies positional encoding along dim -2,
        // so we need seq in that position (not heads).
        let q = q.transpose_axes(&[0, 2, 1, 3])
            .map_err(|e| anyhow::anyhow!("q transpose: {}", e))?;
        let k = k.transpose_axes(&[0, 2, 1, 3])
            .map_err(|e| anyhow::anyhow!("k transpose: {}", e))?;
        let v = v.transpose_axes(&[0, 2, 1, 3])
            .map_err(|e| anyhow::anyhow!("v transpose: {}", e))?;

        // Apply RoPE on [batch, heads, seq, head_dim] — dim -2 is now seq
        let (q, k) = apply_rope(&q, &k, &self.rope_config, offset)?;

        // Update KV cache
        let (k, v) = if let Some(cache) = kv_cache {
            cache.update(&k, &v)?
        } else {
            (k, v)
        };

        // Scaled dot-product attention with native GQA support
        // Mask must match Q dtype (e.g. bf16 when weights are bf16)
        use mlx_rs::fast::ScaledDotProductAttentionMask;
        let attn_output = if let Some(m) = mask {
            let m = m.as_dtype(q.dtype())
                .map_err(|e| anyhow::anyhow!("mask dtype cast: {}", e))?;
            mlx_rs::fast::scaled_dot_product_attention(
                &q, &k, &v, self.scale,
                ScaledDotProductAttentionMask::Array(&m),
            )
            .map_err(|e| anyhow::anyhow!("SDPA with mask: {}", e))?
        } else {
            mlx_rs::fast::scaled_dot_product_attention(
                &q, &k, &v, self.scale,
                None::<ScaledDotProductAttentionMask>,
            )
            .map_err(|e| anyhow::anyhow!("SDPA: {}", e))?
        };

        // Transpose back: [batch, heads, seq, head_dim] -> [batch, seq, hidden]
        let attn_output = attn_output
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(|e| anyhow::anyhow!("attn transpose: {}", e))?
            .reshape(&[batch, seq_len, self.num_heads * self.head_dim])
            .map_err(|e| anyhow::anyhow!("attn reshape: {}", e))?;

        self.o_proj.forward(&attn_output)
            .map_err(|e| anyhow::anyhow!("o_proj: {}", e))
    }
}

/// MLP block with SwiGLU activation.
pub struct MlxMLP {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl MlxMLP {
    /// Load MLP weights.
    pub fn load(weights: &mut MlxWeights, prefix: &str) -> Result<Self> {
        Ok(Self {
            gate_proj: load_linear_no_bias(weights, &format!("{}.gate_proj", prefix))?,
            up_proj: load_linear_no_bias(weights, &format!("{}.up_proj", prefix))?,
            down_proj: load_linear_no_bias(weights, &format!("{}.down_proj", prefix))?,
        })
    }

    /// Forward pass with SwiGLU activation.
    pub fn forward(&mut self, x: &Array) -> Result<Array> {
        let gate = self.gate_proj.forward(x)
            .map_err(|e| anyhow::anyhow!("gate_proj: {}", e))?;
        let gate = mlx_rs::nn::silu(&gate)
            .map_err(|e| anyhow::anyhow!("silu: {}", e))?;
        let up = self.up_proj.forward(x)
            .map_err(|e| anyhow::anyhow!("up_proj: {}", e))?;
        let intermediate = gate.multiply(&up)
            .map_err(|e| anyhow::anyhow!("gate * up: {}", e))?;
        self.down_proj.forward(&intermediate)
            .map_err(|e| anyhow::anyhow!("down_proj: {}", e))
    }
}

/// Transformer decoder layer.
pub struct MlxDecoderLayer {
    self_attn: MlxAttention,
    mlp: MlxMLP,
    input_layernorm: RmsNorm,
    post_attention_layernorm: RmsNorm,
}

impl MlxDecoderLayer {
    /// Load decoder layer weights.
    pub fn load(
        weights: &mut MlxWeights,
        prefix: &str,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        rms_norm_eps: f32,
        rope_config: MlxRoPEConfig,
    ) -> Result<Self> {
        Ok(Self {
            self_attn: MlxAttention::load(
                weights, &format!("{}.self_attn", prefix),
                num_heads, num_kv_heads, head_dim, rms_norm_eps, rope_config,
            )?,
            mlp: MlxMLP::load(weights, &format!("{}.mlp", prefix))?,
            input_layernorm: load_rms_norm(weights, &format!("{}.input_layernorm", prefix), rms_norm_eps)?,
            post_attention_layernorm: load_rms_norm(weights, &format!("{}.post_attention_layernorm", prefix), rms_norm_eps)?,
        })
    }

    /// Forward pass with pre-norm residual connections.
    pub fn forward(
        &mut self,
        hidden_states: &Array,
        mask: Option<&Array>,
        kv_cache: Option<&mut MlxKVCache>,
        offset: i32,
    ) -> Result<Array> {
        // Self-attention with residual
        let residual = hidden_states;
        let normed = self.input_layernorm.forward(hidden_states)
            .map_err(|e| anyhow::anyhow!("input_layernorm: {}", e))?;
        let attn_out = self.self_attn.forward(&normed, mask, kv_cache, offset)?;
        let hidden_states = attn_out.add(residual)
            .map_err(|e| anyhow::anyhow!("attn residual: {}", e))?;

        // MLP with residual
        let residual = &hidden_states;
        let normed = self.post_attention_layernorm.forward(&hidden_states)
            .map_err(|e| anyhow::anyhow!("post_attn_layernorm: {}", e))?;
        let mlp_out = self.mlp.forward(&normed)?;
        mlp_out.add(residual)
            .map_err(|e| anyhow::anyhow!("mlp residual: {}", e).into())
    }
}

/// Create a causal attention mask.
///
/// Returns `[1, 1, seq_len, offset + seq_len]` with 0.0 for allowed, -inf for masked.
pub fn create_causal_mask(seq_len: i32, offset: i32) -> Result<Array> {
    let total_len = offset + seq_len;
    let mask_data: Vec<f32> = (0..seq_len)
        .flat_map(|i| {
            (0..total_len).map(move |j| {
                if j <= offset + i { 0.0 } else { f32::NEG_INFINITY }
            })
        })
        .collect();

    Ok(Array::from_slice(&mask_data, &[1, 1, seq_len, total_len]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_causal_mask_shape() {
        let mask = create_causal_mask(4, 0).unwrap();
        assert_eq!(mask.shape(), &[1, 1, 4, 4]);
    }

    #[test]
    fn test_causal_mask_values() {
        let mask = create_causal_mask(3, 0).unwrap();
        let data: &[f32] = mask.as_slice();
        assert_eq!(data[0], 0.0);
        assert!(data[1].is_infinite() && data[1] < 0.0);
        assert!(data[2].is_infinite() && data[2] < 0.0);
        assert_eq!(data[3], 0.0);
        assert_eq!(data[4], 0.0);
        assert!(data[5].is_infinite() && data[5] < 0.0);
        assert_eq!(data[6], 0.0);
        assert_eq!(data[7], 0.0);
        assert_eq!(data[8], 0.0);
    }

    #[test]
    fn test_causal_mask_with_offset() {
        let mask = create_causal_mask(2, 3).unwrap();
        assert_eq!(mask.shape(), &[1, 1, 2, 5]);
        let data: &[f32] = mask.as_slice();
        assert_eq!(data[0], 0.0);
        assert_eq!(data[3], 0.0);
        assert!(data[4].is_infinite() && data[4] < 0.0);
        assert_eq!(data[9], 0.0);
    }

    #[test]
    fn test_rope_apply() {
        let config = MlxRoPEConfig { dims: 8, base: 10000.0 };
        let q = Array::zeros::<f32>(&[1, 4, 2, 8]).unwrap();
        let k = Array::zeros::<f32>(&[1, 4, 2, 8]).unwrap();
        let (q_rot, k_rot) = apply_rope(&q, &k, &config, 0).unwrap();
        assert_eq!(q_rot.shape(), &[1, 4, 2, 8]);
        assert_eq!(k_rot.shape(), &[1, 4, 2, 8]);
    }
}
