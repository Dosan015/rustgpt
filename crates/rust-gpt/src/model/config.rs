use crate::dataset::json::{self, Json, MAX_EXACT};
use crate::{Error, Result};

/// Where LayerNorm sits in a transformer block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormPosition {
    /// GPT-2: `x + Attn(LN(x))`, `x + MLP(LN(x))`, plus a final LayerNorm. Trains more stably.
    Pre,
    /// Original transformer: `LN(x + Attn(x))`, `LN(x + MLP(x))`.
    Post,
}

/// Hyper-parameters of a [`Gpt`](super::Gpt).
#[derive(Debug, Clone, PartialEq)]
pub struct GptConfig {
    /// Number of distinct tokens.
    pub vocab_size: usize,
    /// Maximum context length (positions).
    pub block_size: usize,
    /// Number of transformer blocks.
    pub n_layer: usize,
    /// Attention heads per block; must divide `n_embd`.
    pub n_head: usize,
    /// Embedding (model) width.
    pub n_embd: usize,
    /// Dropout probability in `[0, 1)`.
    pub dropout: f64,
    /// LayerNorm placement.
    pub norm: NormPosition,
    /// Seed for weight initialisation and dropout masks.
    pub seed: u64,
}

impl GptConfig {
    /// A small configuration for experiments: 2 layers, 2 heads, width 32, no dropout.
    pub fn tiny(vocab_size: usize, block_size: usize) -> Self {
        Self {
            vocab_size,
            block_size,
            n_layer: 2,
            n_head: 2,
            n_embd: 32,
            dropout: 0.0,
            norm: NormPosition::Pre,
            seed: 42,
        }
    }

    /// Width of one attention head (`n_embd / n_head`).
    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }

    /// Checks that the configuration describes a buildable model.
    ///
    /// # Errors
    /// [`Error::Config`] if a size is 0, `n_head` does not divide `n_embd`, or
    /// `dropout` is outside `[0, 1)`.
    pub fn validate(&self) -> Result<()> {
        let sizes = [
            ("vocab_size", self.vocab_size),
            ("block_size", self.block_size),
            ("n_layer", self.n_layer),
            ("n_head", self.n_head),
            ("n_embd", self.n_embd),
        ];
        if let Some((name, _)) = sizes.iter().find(|(_, v)| *v == 0) {
            return Err(Error::Config(format!("{name} must be > 0")));
        }
        if !self.n_embd.is_multiple_of(self.n_head) {
            return Err(Error::Config(format!(
                "n_head {} must divide n_embd {}",
                self.n_head, self.n_embd
            )));
        }
        if !(0.0..1.0).contains(&self.dropout) {
            return Err(Error::Config(format!("dropout must be in [0, 1), got {}", self.dropout)));
        }
        Ok(())
    }
}

impl GptConfig {
    /// Serialises to the `config.json` format.
    ///
    /// # Errors
    /// [`Error::Config`] if `seed` exceeds 2⁵³ (JSON numbers are `f64`).
    pub fn to_json(&self) -> Result<String> {
        if self.seed as f64 > MAX_EXACT {
            return Err(Error::Config(format!("seed {} is too large to store exactly in JSON", self.seed)));
        }
        let n = |v: usize| Json::Number(v as f64);
        let norm = match self.norm {
            NormPosition::Pre => "pre",
            NormPosition::Post => "post",
        };
        Ok(Json::Object(vec![
            ("vocab_size".into(), n(self.vocab_size)),
            ("block_size".into(), n(self.block_size)),
            ("n_layer".into(), n(self.n_layer)),
            ("n_head".into(), n(self.n_head)),
            ("n_embd".into(), n(self.n_embd)),
            ("dropout".into(), Json::Number(self.dropout)),
            ("norm".into(), Json::String(norm.into())),
            ("seed".into(), Json::Number(self.seed as f64)),
        ])
        .to_string())
    }

    /// Parses and validates the `config.json` format.
    ///
    /// # Errors
    /// [`Error::Format`] for invalid JSON or a missing/mistyped field;
    /// [`Error::Config`] if the values fail [`GptConfig::validate`].
    pub fn from_json(text: &str) -> Result<Self> {
        let bad = |what: String| Error::Format(format!("config.json: {what}"));
        let v = json::parse(text).map_err(bad)?;
        let int = |k: &str| v.get(k).and_then(Json::as_usize).ok_or_else(|| bad(format!("{k:?} must be a non-negative integer")));
        let config = Self {
            vocab_size: int("vocab_size")?,
            block_size: int("block_size")?,
            n_layer: int("n_layer")?,
            n_head: int("n_head")?,
            n_embd: int("n_embd")?,
            dropout: v.get("dropout").and_then(Json::as_f64).ok_or_else(|| bad("\"dropout\" must be a number".into()))?,
            norm: match v.get("norm").and_then(Json::as_str) {
                Some("pre") => NormPosition::Pre,
                Some("post") => NormPosition::Post,
                other => return Err(bad(format!("\"norm\" must be \"pre\" or \"post\", got {other:?}"))),
            },
            seed: int("seed")? as u64,
        };
        config.validate()?;
        Ok(config)
    }
}
