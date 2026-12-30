//! A checkpoint directory (`config.json`, `model.safetensors`, `tokens.json`) and the way from audio to text.

use std::path::Path;

use rust_gpt::dataset::json::{self, Json};

use crate::decoder::Decoder;
use crate::embed::{Embed, Trace, no_trace};
use crate::encoder::{Encoder, StackConfig};
use crate::fbank::{Fbank, FbankConfig};
use crate::joiner::Joiner;
use crate::search::{Search, search};
use crate::vocabulary::Vocabulary;
use crate::weights::Weights;
use crate::{Error, Result};

/// Samples per second of the model's input.
pub const SAMPLE_RATE: u32 = 16000;
/// The longest segment in seconds. Attention over the full context needs `T²` scores (T = 50 per second),
/// so longer audio must be cut into segments first.
pub const MAX_SECONDS: usize = 30;

/// What `config.json` says about the encoder and the languages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelConfig {
    /// The encoder's stacks.
    pub stacks: Vec<StackConfig>,
    /// Language codes; the position is the language's index in the model.
    pub languages: Vec<String>,
    /// The characters each language is written with (`text_config.lang.N.own`); `None` if the file does not say.
    pub characters: Vec<Option<String>>,
}

impl ModelConfig {
    /// Parses the text of `config.json`.
    ///
    /// # Errors
    /// [`Error::Format`] for malformed JSON, [`Error::Config`] for a missing field or another architecture.
    pub fn parse(text: &str) -> Result<Self> {
        let root = json::parse(text).map_err(|e| Error::Format(format!("config.json: {e}")))?;
        let arch = root.get("architecture").and_then(Json::as_str).unwrap_or("none");
        if arch != "zapformer" {
            return Err(Error::Config(format!("architecture {arch:?} is not supported (zapformer)")));
        }
        let get = |k: &str| root.get("runtime_config").and_then(|r| r.get(k)).and_then(Json::as_usize).ok_or_else(|| Error::Config(format!("config.json: no number runtime_config.{k}")));
        let ratio = get("output_downsampling_factor")?;
        if ratio != 2 {
            return Err(Error::Config(format!("output_downsampling_factor {ratio} is not supported (2)")));
        }
        let stacks = (0..get("n_stacks")?)
            .map(|s| {
                let f = |k: &str| get(&format!("{k}.{s}"));
                Ok(StackConfig {
                    dim: f("encoder_dim")?,
                    layers: f("num_encoder_layers")?,
                    downsampling: f("downsampling_factor")?,
                    heads: f("num_heads")?,
                    query: f("query_head_dim")?,
                    value: f("value_head_dim")?,
                    position: f("pos_head_dim")?,
                    kernel: f("cnn_module_kernel")?,
                })
            })
            .collect::<Result<_>>()?;
        let n_langs = get("n_langs")?;
        let languages = (0..n_langs)
            .map(|i| {
                let k = format!("lang.{i}");
                root.get("text_config").and_then(|t| t.get(&k)).and_then(Json::as_str).map(String::from).ok_or_else(|| Error::Config(format!("config.json: no text_config.{k}")))
            })
            .collect::<Result<_>>()?;
        let characters = (0..n_langs)
            .map(|i| {
                let k = format!("lang.{i}.own");
                root.get("text_config").and_then(|t| t.get(&k)).map(|v| v.as_str().map(String::from).ok_or_else(|| Error::Config(format!("config.json: text_config.{k} is not a string")))).transpose()
            })
            .collect::<Result<_>>()?;
        Ok(Self { stacks, languages, characters })
    }
}

/// Recognised speech.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transcript {
    /// Token ids as the search found them, without blanks.
    pub tokens: Vec<u32>,
    /// Their text, without the tokens that have a character outside the language's
    /// [`characters`](ModelConfig::characters) (RESEARCH.md 3.17: mostly a stray final `"`).
    pub text: String,
}

/// The whole model: filterbank, subsampling, encoder, decoder, joiner, vocabulary.
#[derive(Debug)]
pub struct Model {
    config: ModelConfig,
    fbank: Fbank,
    embed: Embed,
    encoder: Encoder,
    decoder: Decoder,
    joiner: Joiner,
    vocabulary: Vocabulary,
}

impl Model {
    /// Loads a checkpoint directory.
    ///
    /// # Errors
    /// [`Error::Io`], [`Error::Format`] or [`Error::Config`] if a file is missing, malformed or does
    /// not describe a supported model.
    pub fn load(dir: impl AsRef<Path>) -> Result<Self> {
        Self::load_with(dir, false)
    }

    /// As [`load`](Self::load); `q8` stores the encoder's linear layers in 8 bits and quantises their inputs: about a
    /// quarter of the memory, slightly different results.
    ///
    /// # Errors
    /// As [`load`](Self::load).
    pub fn load_with(dir: impl AsRef<Path>, q8: bool) -> Result<Self> {
        let dir = dir.as_ref();
        let config = ModelConfig::parse(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let mut weights = Weights::open(dir.join("model.safetensors"))?;
        weights.set_q8(q8);
        let encoder = Encoder::load(&weights, &config.stacks)?;
        weights.set_q8(false);
        let decoder = Decoder::load(&weights)?;
        let joiner = Joiner::load(&weights, encoder.output_width(), decoder.width(), decoder.tokens())?;
        let vocabulary = Vocabulary::open(dir.join("tokens.json"))?;
        if vocabulary.len() != decoder.tokens() {
            return Err(Error::Config(format!("tokens.json has {} tokens, the decoder {}", vocabulary.len(), decoder.tokens())));
        }
        // lhotse's settings (RESEARCH.md)
        let fbank = Fbank::new(FbankConfig { sample_rate: SAMPLE_RATE, high_freq: -400.0, snip_edges: false, ..FbankConfig::default() })?;
        Ok(Self { embed: Embed::load(&weights, fbank.config().num_bins, encoder.input_width())?, encoder, decoder, joiner, vocabulary, fbank, config })
    }

    /// The configuration.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Values per encoder output row.
    pub fn encoder_width(&self) -> usize {
        self.encoder.output_width()
    }

    /// The prediction network.
    pub fn decoder(&self) -> &Decoder {
        &self.decoder
    }

    /// The joint network.
    pub fn joiner(&self) -> &Joiner {
        &self.joiner
    }

    /// The index of a language in the model.
    ///
    /// # Errors
    /// [`Error::Config`] if the model does not have it.
    pub fn language(&self, code: &str) -> Result<usize> {
        self.config.languages.iter().position(|l| l == code).ok_or_else(|| Error::Config(format!("language {code:?} is not in the model ({})", self.config.languages.join(", "))))
    }

    /// One segment (16 kHz mono in [−1, 1]) to text.
    ///
    /// # Errors
    /// As [`encode`](Self::encode) and [`decode`](Self::decode).
    pub fn transcribe(&self, samples: &[f32], language: &str, how: Search) -> Result<Transcript> {
        self.decode(&self.encode(samples, language, &mut no_trace)?, language, how)
    }

    /// The text of the rows that [`encode`](Self::encode) gives.
    ///
    /// # Errors
    /// [`Error::Config`] for an unknown language, incomplete rows or an impossible beam.
    pub fn decode(&self, encoded: &[f32], language: &str, how: Search) -> Result<Transcript> {
        let lang = self.language(language)?;
        let tokens = search(&self.decoder, &self.joiner, encoded, lang, how)?;
        let text = match &self.config.characters[lang] {
            Some(characters) => self.vocabulary.text_within(&tokens, characters)?,
            None => self.vocabulary.text(&tokens)?,
        };
        Ok(Transcript { text, tokens })
    }

    /// Encodes one segment (16 kHz mono in [−1, 1]) into rows of [`encoder_width`](Self::encoder_width),
    /// 25 per second. `trace` sees every module's output.
    ///
    /// # Errors
    /// [`Error::Config`] for an unknown language, samples that are not finite, and audio that is too
    /// short or longer than [`MAX_SECONDS`].
    pub fn encode(&self, samples: &[f32], language: &str, trace: &mut Trace) -> Result<Vec<f32>> {
        let lang = self.language(language)?;
        if samples.len() > MAX_SECONDS * SAMPLE_RATE as usize {
            return Err(Error::Config(format!("the segment is {:.1} s long, the limit is {MAX_SECONDS} s: cut the audio into shorter segments", samples.len() as f64 / f64::from(SAMPLE_RATE))));
        }
        if samples.iter().any(|v| !v.is_finite()) {
            return Err(Error::Config("the audio has samples that are not finite".into()));
        }
        let features = self.fbank.compute(samples)?;
        trace("fbank", &features.data);
        let x = self.embed.forward(&features.data, trace)?;
        self.encoder.forward(&x, lang, trace)
    }
}
