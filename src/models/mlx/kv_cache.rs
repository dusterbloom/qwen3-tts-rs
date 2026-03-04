//! KV cache for MLX backend.
//!
//! Uses concat-based approach. MLX's lazy evaluation and operation fusion
//! make concat efficient — no eager copies until eval() is called.

use anyhow::Result;
use mlx_rs::Array;

/// Concat-based KV cache for MLX arrays.
///
/// Stores K and V tensors with shape `[batch, heads, seq, head_dim]`.
/// On each update, concatenates new K/V along the sequence dimension.
///
/// MLX's lazy evaluation means the concat is fused with downstream ops,
/// avoiding the per-step allocation overhead that plagues candle's Metal backend.
pub struct MlxKVCache {
    k: Option<Array>,
    v: Option<Array>,
}

impl Default for MlxKVCache {
    fn default() -> Self {
        Self::new()
    }
}

impl MlxKVCache {
    /// Create an empty KV cache.
    pub fn new() -> Self {
        Self { k: None, v: None }
    }

    /// Update the cache with new K and V values.
    ///
    /// `k` and `v` have shape `[batch, heads, new_seq, head_dim]`.
    /// Returns the full K and V sequences (including all cached values).
    pub fn update(&mut self, k: &Array, v: &Array) -> Result<(Array, Array)> {
        let k_out = if let Some(prev_k) = &self.k {
            mlx_rs::ops::concatenate_axis(&[prev_k, k], 2)
                .map_err(|e| anyhow::anyhow!("KV cache K concat failed: {}", e))?
        } else {
            k.clone()
        };

        let v_out = if let Some(prev_v) = &self.v {
            mlx_rs::ops::concatenate_axis(&[prev_v, v], 2)
                .map_err(|e| anyhow::anyhow!("KV cache V concat failed: {}", e))?
        } else {
            v.clone()
        };

        self.k = Some(k_out.clone());
        self.v = Some(v_out.clone());

        Ok((k_out, v_out))
    }

    /// Reset the cache (e.g., between code predictor frames).
    pub fn reset(&mut self) {
        self.k = None;
        self.v = None;
    }

    /// Whether the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.k.is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kv_cache_new() {
        let cache = MlxKVCache::new();
        assert!(cache.is_empty());
    }

    #[test]
    fn test_kv_cache_update_and_reset() {
        let mut cache = MlxKVCache::new();

        // First update: [1, 2, 4, 8]
        let k1 = Array::zeros::<f32>(&[1, 2, 4, 8]).unwrap();
        let v1 = Array::zeros::<f32>(&[1, 2, 4, 8]).unwrap();
        let (k_out, v_out) = cache.update(&k1, &v1).unwrap();
        assert_eq!(k_out.shape(), &[1, 2, 4, 8]);
        assert_eq!(v_out.shape(), &[1, 2, 4, 8]);
        assert!(!cache.is_empty());

        // Second update: [1, 2, 3, 8] — seq grows from 4 to 7
        let k2 = Array::zeros::<f32>(&[1, 2, 3, 8]).unwrap();
        let v2 = Array::zeros::<f32>(&[1, 2, 3, 8]).unwrap();
        let (k_out, v_out) = cache.update(&k2, &v2).unwrap();
        assert_eq!(k_out.shape(), &[1, 2, 7, 8]);
        assert_eq!(v_out.shape(), &[1, 2, 7, 8]);

        // Reset
        cache.reset();
        assert!(cache.is_empty());
    }
}
