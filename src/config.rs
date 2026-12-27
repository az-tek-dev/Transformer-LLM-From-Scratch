use crate::error::{msg, Result};

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub layer_norm_eps: f32,
}

impl ModelConfig {
    pub fn tiny(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            d_model: 64,
            n_heads: 4,
            n_layers: 2,
            d_ff: 256,
            max_seq_len: 64,
            layer_norm_eps: 1e-5,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 {
            return msg("vocab_size must be greater than 0");
        }
        if self.n_heads == 0 || self.d_model % self.n_heads != 0 {
            return msg("d_model must be divisible by n_heads");
        }
        if self.n_layers == 0 || self.d_ff == 0 || self.max_seq_len == 0 {
            return msg("n_layers, d_ff, and max_seq_len must be greater than 0");
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub data_path: String,
    pub out_path: String,
    pub tokenizer: TokenizerKind,
    pub vocab_size: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub lr: f32,
    pub seed: u64,
    pub log_every: usize,
    pub grad_clip: f32,
    pub model: ModelConfig,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            data_path: "data/corpus.txt".to_string(),
            out_path: "checkpoints/model.ckpt".to_string(),
            tokenizer: TokenizerKind::Char,
            vocab_size: 256,
            epochs: 30,
            batch_size: 8,
            seq_len: 32,
            lr: 3e-4,
            seed: 42,
            log_every: 10,
            grad_clip: 1.0,
            model: ModelConfig::tiny(0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenizerKind {
    Char,
    Bpe,
}

impl TokenizerKind {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "char" => Ok(Self::Char),
            "bpe" => Ok(Self::Bpe),
            other => msg(format!("unknown tokenizer '{other}', expected char or bpe")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Char => "char",
            Self::Bpe => "bpe",
        }
    }

    pub fn to_u8(self) -> u8 {
        match self {
            Self::Char => 0,
            Self::Bpe => 1,
        }
    }

    pub fn from_u8(value: u8) -> Result<Self> {
        match value {
            0 => Ok(Self::Char),
            1 => Ok(Self::Bpe),
            other => msg(format!("unknown tokenizer id {other}")),
        }
    }
}

#[derive(Clone, Debug)]
pub struct GenerateConfig {
    pub ckpt_path: String,
    pub prompt: String,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub seed: u64,
}

impl Default for GenerateConfig {
    fn default() -> Self {
        Self {
            ckpt_path: "checkpoints/model.ckpt".to_string(),
            prompt: "The river".to_string(),
            max_tokens: 80,
            temperature: 0.9,
            top_k: 20,
            seed: 7,
        }
    }
}
