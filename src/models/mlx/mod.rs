//! MLX backend for Qwen3-TTS models.
//!
//! Parallel implementation using mlx-rs for Apple Silicon GPU inference.
//! Feature-gated behind `mlx` — all existing candle code is unmodified.
//!
//! Architecture mirrors the candle implementation:
//! - `transformer`: Attention, MLP, DecoderLayer with native MLX SDPA + RoPE
//! - `kv_cache`: Concat-based KV cache (MLX lazy eval makes this efficient)
//! - `code_predictor`: CodePredictor generating 15 acoustic codes per frame
//! - `weight_loader`: SafeTensors → mlx Array loading

pub mod code_predictor;
pub mod kv_cache;
pub mod pipeline;
pub mod talker;
pub mod transformer;
pub mod weight_loader;

pub use code_predictor::MlxCodePredictor;
pub use kv_cache::MlxKVCache;
pub use pipeline::MlxQwen3TTS;
pub use talker::MlxTalkerModel;
pub use weight_loader::MlxWeights;
