//! Weight loading from SafeTensors into mlx Arrays.
//!
//! Loads model weights and provides them to MLX model constructors.
//! Follows the same weight key naming convention as the candle implementation.

use anyhow::{Context, Result};
use mlx_rs::Array;
use std::collections::HashMap;
use std::path::Path;

/// Container for loaded model weights as MLX arrays.
#[derive(Debug)]
pub struct MlxWeights {
    weights: HashMap<String, Array>,
}

impl MlxWeights {
    /// Load all SafeTensors files from a model directory.
    ///
    /// Scans for `*.safetensors` files and loads all tensors into MLX arrays.
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let mut weights = HashMap::new();

        let mut safetensor_files: Vec<_> = std::fs::read_dir(model_dir)
            .with_context(|| format!("Failed to read model directory: {}", model_dir.display()))?
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.path()
                    .extension()
                    .is_some_and(|ext| ext == "safetensors")
            })
            .map(|e| e.path())
            .collect();
        safetensor_files.sort();

        if safetensor_files.is_empty() {
            anyhow::bail!(
                "No .safetensors files found in {}",
                model_dir.display()
            );
        }

        for path in &safetensor_files {
            let file_weights = Array::load_safetensors(path)
                .map_err(|e| anyhow::anyhow!("Failed to load {}: {}", path.display(), e))?;
            weights.extend(file_weights);
        }

        Ok(Self { weights })
    }

    /// Get a weight by key, returning an error if not found.
    pub fn get(&self, key: &str) -> Result<&Array> {
        self.weights
            .get(key)
            .with_context(|| format!("Weight not found: {}", key))
    }

    /// Take a weight by key, removing it from the map.
    pub fn take(&mut self, key: &str) -> Result<Array> {
        self.weights
            .remove(key)
            .with_context(|| format!("Weight not found: {}", key))
    }

    /// Check if a weight key exists.
    pub fn contains(&self, key: &str) -> bool {
        self.weights.contains_key(key)
    }

    /// Get the number of loaded weights.
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// Check if no weights are loaded.
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// List all weight keys (for debugging).
    pub fn keys(&self) -> Vec<&str> {
        let mut keys: Vec<&str> = self.weights.keys().map(|s| s.as_str()).collect();
        keys.sort();
        keys
    }

    /// Extract weights with a given prefix, stripping the prefix from keys.
    ///
    /// E.g., `filter_prefix("talker.code_predictor.")` extracts all CP weights
    /// with keys like `model.layers.0...` (prefix stripped).
    pub fn filter_prefix(&self, prefix: &str) -> Self {
        let weights = self
            .weights
            .iter()
            .filter_map(|(k, v)| {
                k.strip_prefix(prefix)
                    .map(|stripped| (stripped.to_string(), v.clone()))
            })
            .collect();
        Self { weights }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_weights_from_nonexistent_dir() {
        let result = MlxWeights::from_dir(Path::new("/nonexistent/path"));
        assert!(result.is_err());
    }

    #[test]
    fn test_weights_empty_dir() {
        let dir = tempfile::tempdir().unwrap();
        let result = MlxWeights::from_dir(dir.path());
        assert!(result.is_err());
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("No .safetensors files found")
        );
    }
}
