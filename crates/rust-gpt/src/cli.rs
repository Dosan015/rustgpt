//! The `rustgpt` command line (stage 20). Parsing and execution live in the library
//! so they can be tested; `src/bin/rustgpt.rs` only forwards `std::env::args`.

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Instant;

use rust_grad::nn::Module;
use rust_math::Rng;

use crate::checkpoint::DataFingerprint;
use crate::dataset::{load_corpus, load_documents, load_special_corpus, TokenDataset};
use crate::inference::{generate_naive, generate_with, generate_until, Decoder};
use crate::model::{Architecture, Gpt, GptConfig, MoeConfig, NormPosition};
use crate::sampling::{Penalties, Sampler};
use crate::tokenizer::{AnyTokenizer, BpeTokenizer, ByteBpeTokenizer, Case, CharTokenizer, Pretokenizer, Tokenizer, UnigramTokenizer, Utf8Stream};
use crate::trainer::{train_resumable, OptimizerKind, TrainConfig, TrainState};
use crate::{checkpoint, token_cache, Error, Result};

/// Help text.
pub const USAGE: &str = "\
rustgpt — a GPT written from scratch in Rust

USAGE:
  rustgpt train     --data FILE [options]   train a model and save it
  rustgpt train     --resume DIR --data FILE [--key --save-interval --log --cache]   continue a stopped run
  rustgpt sft       --model DIR --data FILE.jsonl [training options]   fine-tune for chat
  rustgpt sft       --resume DIR --data FILE.jsonl [--save-interval --log --replay …]
  rustgpt chat      --model DIR [generation options]   talk to a fine-tuned model
  rustgpt generate  --model DIR --prompt TEXT [options]
  rustgpt tokenize  (--model DIR | --data FILE) --text TEXT
  rustgpt eval      --model DIR [--text FILE] [--belebele FILE] [--sib200 FILE] [--limit N]
                    held-out nats/char and zero-shot benchmarks
  rustgpt clean     --data FILE --out FILE [--exclude FILE,FILE …] [--val FILE]
                    drop near duplicates and texts overlapping held-out ones
  rustgpt benchmark [model options]
  rustgpt help

DATA:      --data FILE (.txt | .jsonl | .csv)   --key NAME (jsonl field / csv column, default text)
           --cache DIR|off (train: tokenizer and tokens of the corpus, reused by later runs on the
           same text; default FILE.cache beside the corpus)
TOKENIZER: --tokenizer char|bpe|byte-bpe|unigram (default char)  --vocab-size N (bpe: 256,
           byte-bpe and unigram: 512; unigram: a byte-level unigram language model)
           --pretokenizer space|words (space: pieces start at whitespace; words: letters, single
           digits and other symbols are separate pieces, each with one leading space at most)
           --case keep|marker (byte-bpe, unigram with --pretokenizer words; marker: capitalised
           and all-capital words become a marker token + the lower-case word)
           --phrases N (unigram with --pretokenizer words, default 0): N places of the
           vocabulary are for frequent phrases of 2-4 words
           --special on|off (train, default off): FILE.jsonl holds {'source': 'wiki'|'web', 'text': TEXT}
           and {'source': 'chat', 'messages': [...]} lines; <|doc|>, the source and the chat roles become
           tokens of the model from the start (scripts/build_corpus.py)
MODEL:     --block N (64) --layers N (2) --heads N (4) --embd N (64) --dropout F (0.1) --norm pre|post
           --arch gpt2|llama (gpt2; llama: RoPE, RMSNorm, SwiGLU, no biases, pre-norm only)
           --experts N (llama: a mixture of N experts in every block) --expert-top-k K (2)
           --expert-hidden N (dense width / K, the dense MLP's compute) --aux-loss F (0.01)
           --expert-bias-rate F (0 = off; DeepSeek-V3's loss-free balancing, e.g. 0.001 with
           --aux-loss 0: a per-expert routing bias moved by F towards balance after every step)
           --shared-expert N (0 = none; a shared expert of width N that every token passes
           through, added to the routed experts' output)
TRAINING:  --steps N (1000) --batch N (16) --lr F (3e-3) --min-lr F (3e-4) --warmup N (100)
           --weight-decay F (0.01) --clip F (1.0, 0 = off) --eval-interval N (100) --log N (50)
           --grad-accum N (1): sum the gradients of N batches per step (batch N × --batch
           sequences, memory of one batch)
           --optimizer adamw|muon (adamw; muon: Muon for the block matrices, AdamW for the rest,
           one --lr) --muon-momentum F (0.95)
           --seed N (42) --out DIR (model) --save-interval N (500, 0 = only at the end)
SFT:       --data FILE.jsonl: one conversation per line, {'messages': [{'role': 'user' or
           'assistant', 'content': TEXT}, ...]} (JSON with double quotes);
           the model gets the chat tokens <|user|> <|assistant|> <|end|> (embedding rows = the
           mean row) and learns only the assistant's replies. --out DIR (MODEL-chat), training
           options as for train (defaults --steps 1000 --lr 1e-3 --min-lr 1e-4 --warmup 50
           --batch 8). --replay FILE [--replay-ratio F (0.25)] [--cache DIR|off]: that share of the
           training windows comes from a plain corpus (e.g. the base model's), so the model keeps
           its base knowledge; validation stays on the conversations; give it again with --resume
CHAT:      --tokens N (reply limit, 200) --temperature F (0.7) --top-k N --top-p F (0.9) --seed N;
           --repeat-penalty F (1 = none) over the last --repeat-window N (256) reply tokens, positive
           logits divided by F, others multiplied; --presence-penalty F (default 1, 0 = none)
           subtracted from the logit of every token already in the reply; each token once.
           type a message per line, /clear forgets the conversation, /exit (or end of input) quits
GENERATE:  --tokens N (200) --temperature F (0.8, 0 = greedy) --top-k N --top-p F --seed N
WEIGHTS:   --weights f32|bf16 (generate, chat, eval; default f32): bf16 keeps the linear layers'
           weights as bf16 (half the memory read per token); eval rounds them to measure the cost
           --kv-cache f32|bf16 (generate, chat; default f32): attention keys/values as bf16; given to
           eval, it scores through the generation decoder instead (slower) with that cache
EVAL:      --text FILE (held-out documents: .txt split at blank lines, .jsonl/.csv with --key;
           nats/char and chars/token, comparable across tokenizers)
           --belebele FILE (Belebele kaz_Cyrl jsonl; also nats/char on its passages)
           --sib200 FILE (SIB-200 kaz_Cyrl tsv: index_id, category, text) --limit N (first N items)
CLEAN:     --data FILE (.txt: documents at blank lines; .jsonl: a document per line, its strings
           compared, the line written back unchanged) --out FILE (same format)
           --threshold F (0.8): a document whose estimated word-5-gram Jaccard similarity (MinHash)
           to an earlier kept one is ≥ F is dropped; same words (case, punctuation aside) too
           --exclude FILE,… (held-out or benchmark texts: .txt documents, every string of a .jsonl
           line, every .tsv field): documents sharing a run of --ngram N (13) words with one go;
           texts of 8 to N-1 words ban their whole word sequence
           --val FILE [--val-fraction F (0.02)]: a fixed share of the kept documents (chosen by
           their words) goes there; a conversation whose question is a near duplicate (≥ 0.6) of a
           training question stays in training
BENCHMARK: model options plus --batch N (4) --iters N (5)
ALL:       --threads N (default 2; 1 = single-threaded; 0 = auto: all cores if that measurably helps)";

/// Which tokenizer `train`/`tokenize` should build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    /// [`CharTokenizer`].
    Char,
    /// [`BpeTokenizer`] (character-level) with the given vocabulary size and pre-tokenizer.
    Bpe(usize, Pretokenizer),
    /// [`ByteBpeTokenizer`] with the given vocabulary size (≥ 256), pre-tokenizer and case mode.
    ByteBpe(usize, Pretokenizer, Case),
    /// [`UnigramTokenizer`] with the given vocabulary size (> 256), pre-tokenizer and case mode.
    Unigram(usize, Pretokenizer, Case),
    /// [`UnigramTokenizer::train_phrases`]: vocabulary size and the most phrase tokens.
    UnigramPhrases(usize, usize),
}

/// Arguments of `rustgpt train`.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainArgs {
    /// Corpus file.
    pub data: PathBuf,
    /// JSONL field / CSV column.
    pub key: String,
    /// Checkpoint directory.
    pub out: PathBuf,
    /// Tokenizer to build from the corpus.
    pub tokenizer: TokenizerKind,
    /// Model hyper-parameters (`vocab_size` is filled in from the tokenizer).
    pub model: GptConfig,
    /// Training hyper-parameters.
    pub train: TrainConfig,
    /// Print a log line every this many steps.
    pub log_interval: usize,
    /// The corpus is structured and its special tokens join the vocabulary (`--special on`).
    pub special: bool,
    /// Tokenizer and token cache directory (`--cache`; `None` with `--cache off`).
    pub cache: Option<PathBuf>,
}

/// Arguments of `rustgpt train --resume`. Everything else comes from the saved run.
#[derive(Debug, Clone, PartialEq)]
pub struct ResumeArgs {
    /// Checkpoint directory of the unfinished run.
    pub dir: PathBuf,
    /// The corpus file the run was started on.
    pub data: PathBuf,
    /// JSONL field / CSV column.
    pub key: String,
    /// Replaces the stored save interval (0 = only at the end).
    pub save_interval: Option<usize>,
    /// Print a log line every this many steps.
    pub log_interval: usize,
    /// Token cache directory (`--cache`; `None` with `--cache off`).
    pub cache: Option<PathBuf>,
}

/// Arguments of `rustgpt generate`.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateArgs {
    /// Checkpoint directory.
    pub model: PathBuf,
    /// Text to continue.
    pub prompt: String,
    /// Number of tokens to generate.
    pub tokens: usize,
    /// Decoding strategy.
    pub sampler: Sampler,
    /// Sampling seed.
    pub seed: u64,
    /// Linear weights as `bf16` (`--weights bf16`).
    pub bf16: bool,
    /// Attention keys/values cached as `bf16` (`--kv-cache bf16`).
    pub kv_bf16: bool,
}

/// Where `rustgpt tokenize` gets its tokenizer.
#[derive(Debug, Clone, PartialEq)]
pub enum TokenizerSource {
    /// From a checkpoint's `vocab.json`.
    Model(PathBuf),
    /// Trained on a corpus file.
    Data {
        /// Corpus file.
        path: PathBuf,
        /// JSONL field / CSV column.
        key: String,
        /// Tokenizer type.
        kind: TokenizerKind,
    },
}

/// Arguments of `rustgpt tokenize`.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenizeArgs {
    /// Tokenizer source.
    pub source: TokenizerSource,
    /// Text to tokenize.
    pub text: String,
}

/// Arguments of `rustgpt clean`.
#[derive(Debug, Clone, PartialEq)]
pub struct CleanArgs {
    /// The corpus (`.txt` or `.jsonl`).
    pub data: PathBuf,
    /// The cleaned corpus (same format).
    pub out: PathBuf,
    /// Held-out or benchmark texts no kept document may overlap.
    pub exclude: Vec<PathBuf>,
    /// Near-duplicate threshold (estimated Jaccard similarity).
    pub threshold: f64,
    /// Overlap length in words.
    pub ngram: usize,
    /// The validation file and the share of kept documents that goes there.
    pub val: Option<(PathBuf, f64)>,
}

/// Arguments of `rustgpt eval`.
#[derive(Debug, Clone, PartialEq)]
pub struct EvalArgs {
    /// Checkpoint directory.
    pub model: PathBuf,
    /// Belebele items (JSONL), also the texts for nats per character.
    pub belebele: Option<PathBuf>,
    /// A SIB-200 split (TSV).
    pub sib200: Option<PathBuf>,
    /// Held-out documents for nats per character (`--text`, see [`load_documents`]).
    pub text: Option<PathBuf>,
    /// JSONL field / CSV column of `text`.
    pub key: String,
    /// Only the first N items of each task (a quick check).
    pub limit: Option<usize>,
    /// Score with the linear weights rounded to `bf16` (`--weights bf16`).
    pub bf16: bool,
    /// `--kv-cache`: score through the generation decoder, its cache `bf16` if `Some(true)`.
    pub kv_cache: Option<bool>,
}

/// Arguments of `rustgpt benchmark`.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchmarkArgs {
    /// Model to time (random weights).
    pub model: GptConfig,
    /// Sequences per batch.
    pub batch_size: usize,
    /// Timed iterations per measurement.
    pub iters: usize,
}

/// How `rustgpt sft` starts.
#[derive(Debug, Clone, PartialEq)]
pub enum SftStart {
    /// From a trained model (`--model DIR`); chat tokens are added if it has none.
    Model(PathBuf),
    /// Continue an unfinished fine-tuning run (`--resume DIR`).
    Resume(PathBuf),
}

/// Arguments of `rustgpt sft`.
#[derive(Debug, Clone, PartialEq)]
pub struct SftArgs {
    /// Where the weights come from.
    pub start: SftStart,
    /// Conversations (JSON lines, see [`crate::chat::parse_conversations`]).
    pub data: PathBuf,
    /// Checkpoint directory (the run's directory when resuming).
    pub out: PathBuf,
    /// Training hyper-parameters (`None` when resuming: they come from the saved run).
    pub train: Option<TrainConfig>,
    /// Replaces the stored save interval when resuming (0 = only at the end).
    pub save_interval: Option<usize>,
    /// Print a log line every this many steps.
    pub log_interval: usize,
    /// Base-corpus windows mixed into the batches (`--replay`), so the model keeps its base
    /// knowledge; must be given again, unchanged, when resuming.
    pub replay: Option<ReplayArgs>,
}

/// `rustgpt sft --replay FILE [--replay-ratio F] [--cache DIR|off]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplayArgs {
    /// Plain-text corpus (txt/jsonl/csv, the `text` field), usually the base model's.
    pub data: PathBuf,
    /// Share of the training windows taken from it, in `(0, 1)` (default 0.25).
    pub ratio: f64,
    /// Token cache directory (`--cache`; `None` with `--cache off`).
    pub cache: Option<PathBuf>,
}

/// Arguments of `rustgpt chat`.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatArgs {
    /// Checkpoint directory of a model with chat tokens.
    pub model: PathBuf,
    /// Most tokens per reply.
    pub tokens: usize,
    /// Decoding strategy.
    pub sampler: Sampler,
    /// Penalties against repeating the reply's tokens (`--repeat-penalty`, `--repeat-window`, `--presence-penalty`).
    pub penalties: Penalties,
    /// Sampling seed.
    pub seed: u64,
    /// Linear weights as `bf16` (`--weights bf16`).
    pub bf16: bool,
    /// Attention keys/values cached as `bf16` (`--kv-cache bf16`).
    pub kv_bf16: bool,
}

/// `rustgpt chat`'s default `--presence-penalty`: on 100 held-out questions (the 12.5M chat model of
/// SPEC §5f, temperature 0.7, top-p 0.9) it cut repeated word 3-grams from 0.094 to 0.018 without the
/// broken words a repetition penalty of 1.3 gave (`examples/reply_repetition.rs`).
pub const CHAT_PRESENCE: f64 = 1.0;

/// A parsed command line: the command and the `--threads` setting (`None` = not given).
#[derive(Debug, Clone, PartialEq)]
pub struct Invocation {
    /// What to do.
    pub command: Command,
    /// Matmul threads (see [`rust_math::parallel::set_num_threads`]).
    pub threads: Option<usize>,
}

/// A parsed command.
// parsed once per run: the size of `Train` (model and training configuration) does not matter
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    /// `rustgpt train`
    Train(TrainArgs),
    /// `rustgpt train --resume`
    Resume(ResumeArgs),
    /// `rustgpt sft`
    Sft(SftArgs),
    /// `rustgpt chat`
    Chat(ChatArgs),
    /// `rustgpt generate`
    Generate(GenerateArgs),
    /// `rustgpt eval`
    Eval(EvalArgs),
    /// `rustgpt tokenize`
    Tokenize(TokenizeArgs),
    /// `rustgpt clean`
    Clean(CleanArgs),
    /// `rustgpt benchmark`
    Benchmark(BenchmarkArgs),
    /// `rustgpt help` (or no arguments)
    Help,
}

const MODEL_FLAGS: &[&str] = &["block", "layers", "heads", "embd", "dropout", "norm", "arch", "seed", "experts", "expert-top-k", "expert-hidden", "aux-loss", "expert-bias-rate", "shared-expert"];
const DATA_FLAGS: &[&str] = &["data", "key", "tokenizer", "vocab-size", "pretokenizer", "case", "phrases"];
const TRAIN_FLAGS: &[&str] = &[
    "steps", "batch", "lr", "min-lr", "warmup", "weight-decay", "clip", "eval-interval", "log", "out", "save-interval", "grad-accum", "optimizer",
    "muon-momentum",
];

struct Flags {
    command: &'static str,
    values: HashMap<String, String>,
}

impl Flags {
    fn parse(command: &'static str, args: &[String], allowed: &[&[&str]]) -> Result<Self> {
        let mut values = HashMap::new();
        let mut it = args.iter();
        while let Some(arg) = it.next() {
            let key = arg
                .strip_prefix("--")
                .ok_or_else(|| Error::Config(format!("{command}: expected an option, found {arg:?}")))?;
            if !allowed.iter().any(|group| group.contains(&key)) {
                return Err(Error::Config(format!("{command}: unknown option --{key}")));
            }
            let value = it.next().ok_or_else(|| Error::Config(format!("{command}: --{key} needs a value")))?;
            if values.insert(key.to_string(), value.clone()).is_some() {
                return Err(Error::Config(format!("{command}: --{key} given twice")));
            }
        }
        Ok(Self { command, values })
    }

    fn opt<T: FromStr>(&self, key: &str) -> Result<Option<T>> {
        self.values
            .get(key)
            .map(|v| {
                v.parse()
                    .map_err(|_| Error::Config(format!("{}: invalid value {v:?} for --{key}", self.command)))
            })
            .transpose()
    }

    /// `--cache DIR`, `None` for `--cache off`, else the corpus's default cache directory.
    fn cache(&self, data: &Path) -> Option<PathBuf> {
        match self.values.get("cache").map(String::as_str) {
            Some("off") => None,
            Some(dir) => Some(dir.into()),
            None => Some(crate::token_cache::default_dir(data)),
        }
    }

    fn get<T: FromStr>(&self, key: &str, default: T) -> Result<T> {
        Ok(self.opt(key)?.unwrap_or(default))
    }

    /// `--weights f32|bf16` (default `f32`): whether linear weights are `bf16`.
    fn bf16(&self) -> Result<bool> {
        match self.values.get("weights").map(String::as_str) {
            None | Some("f32") => Ok(false),
            Some("bf16") => Ok(true),
            Some(other) => Err(Error::Config(format!("{}: --weights must be f32 or bf16, not {other:?}", self.command))),
        }
    }

    /// `--kv-cache f32|bf16`: `Some(true)` for `bf16`, `None` if not given.
    fn kv_cache(&self) -> Result<Option<bool>> {
        match self.values.get("kv-cache").map(String::as_str) {
            None => Ok(None),
            Some("f32") => Ok(Some(false)),
            Some("bf16") => Ok(Some(true)),
            Some(other) => Err(Error::Config(format!("{}: --kv-cache must be f32 or bf16, not {other:?}", self.command))),
        }
    }

    fn required(&self, key: &str) -> Result<String> {
        self.values
            .get(key)
            .cloned()
            .ok_or_else(|| Error::Config(format!("{}: --{key} is required", self.command)))
    }

    /// The training hyper-parameters, `defaults` for flags not given (`--seed` defaults to 42).
    fn train_config(&self, defaults: TrainConfig) -> Result<TrainConfig> {
        let command = self.command;
        let clip: f64 = self.get("clip", defaults.grad_clip.unwrap_or(0.0))?;
        let optimizer = match self.get("optimizer", "adamw".to_string())?.as_str() {
            "adamw" if self.values.contains_key("muon-momentum") => {
                return Err(Error::Config(format!("{command}: --muon-momentum needs --optimizer muon")));
            }
            "adamw" => OptimizerKind::AdamW,
            "muon" => OptimizerKind::Muon { momentum: self.get("muon-momentum", 0.95)? },
            other => return Err(Error::Config(format!("{command}: --optimizer must be adamw or muon, got {other}"))),
        };
        let train = TrainConfig {
            steps: self.get("steps", defaults.steps)?,
            batch_size: self.get("batch", defaults.batch_size)?,
            grad_accum: self.get("grad-accum", defaults.grad_accum)?,
            learning_rate: self.get("lr", defaults.learning_rate)?,
            min_learning_rate: self.get("min-lr", defaults.min_learning_rate)?,
            warmup_steps: self.get("warmup", defaults.warmup_steps)?,
            weight_decay: self.get("weight-decay", defaults.weight_decay)?,
            optimizer,
            grad_clip: (clip > 0.0).then_some(clip),
            eval_interval: self.get("eval-interval", defaults.eval_interval)?,
            eval_batches: defaults.eval_batches,
            seed: self.get("seed", 42)?,
            save_interval: Some(self.get("save-interval", 500)?).filter(|&n| n > 0),
        };
        train.validate()?;
        Ok(train)
    }

    fn model(&self) -> Result<GptConfig> {
        let norm = match self.values.get("norm").map(String::as_str) {
            None | Some("pre") => NormPosition::Pre,
            Some("post") => NormPosition::Post,
            Some(other) => return Err(Error::Config(format!("{}: --norm must be pre or post, got {other:?}", self.command))),
        };
        let arch = match self.values.get("arch") {
            None => Architecture::Gpt2,
            Some(name) => Architecture::from_name(name).ok_or_else(|| {
                Error::Config(format!("{}: --arch must be gpt2 or llama, got {name:?}", self.command))
            })?,
        };
        let mut config = GptConfig {
            vocab_size: 1, // replaced once the tokenizer exists
            block_size: self.get("block", 64)?,
            n_layer: self.get("layers", 2)?,
            n_head: self.get("heads", 4)?,
            n_embd: self.get("embd", 64)?,
            dropout: self.get("dropout", 0.1)?,
            norm,
            arch,
            seed: self.get("seed", 42)?,
            moe: None,
        };
        match self.opt::<usize>("experts")? {
            None | Some(0) => {
                if let Some(k) = ["expert-top-k", "expert-hidden", "aux-loss", "expert-bias-rate", "shared-expert"].iter().find(|k| self.values.contains_key(**k)) {
                    return Err(Error::Config(format!("{}: --{k} needs --experts N", self.command)));
                }
            }
            Some(experts) => {
                let top_k = self.get("expert-top-k", 2)?;
                let default = MoeConfig::for_model(&config, experts, top_k);
                config.moe = Some(MoeConfig {
                    hidden: self.get("expert-hidden", default.hidden)?,
                    aux_weight: self.get("aux-loss", default.aux_weight)?,
                    bias_rate: self.get("expert-bias-rate", default.bias_rate)?,
                    shared: self.get("shared-expert", default.shared)?,
                    ..default
                });
            }
        }
        config.validate()?;
        Ok(config)
    }

    fn tokenizer(&self) -> Result<TokenizerKind> {
        let pre = || -> Result<Pretokenizer> {
            match self.values.get("pretokenizer") {
                None => Ok(Pretokenizer::Space),
                Some(p) => Pretokenizer::from_name(p).map_err(|e| Error::Config(format!("{}: {e}", self.command))),
            }
        };
        let case = || -> Result<Case> {
            let case = match self.values.get("case") {
                None => Case::Keep,
                Some(c) => Case::from_name(c).map_err(|e| Error::Config(format!("{}: {e}", self.command)))?,
            };
            if case == Case::Marker && pre()? != Pretokenizer::Words {
                return Err(Error::Config(format!("{}: --case marker needs --pretokenizer words", self.command)));
            }
            Ok(case)
        };
        let kind = self.values.get("tokenizer").map(String::as_str);
        if matches!(kind, None | Some("char")) && self.values.contains_key("pretokenizer") {
            return Err(Error::Config(format!("{}: --pretokenizer needs --tokenizer bpe, byte-bpe or unigram", self.command)));
        }
        if matches!(kind, None | Some("char") | Some("bpe")) && self.values.contains_key("case") {
            return Err(Error::Config(format!("{}: --case needs --tokenizer byte-bpe or unigram", self.command)));
        }
        let phrases = self.get("phrases", 0)?;
        if phrases > 0 && (kind != Some("unigram") || pre()? != Pretokenizer::Words || case()? != Case::Keep) {
            return Err(Error::Config(format!("{}: --phrases needs --tokenizer unigram --pretokenizer words without case markers", self.command)));
        }
        match kind {
            None | Some("char") => Ok(TokenizerKind::Char),
            Some("bpe") => Ok(TokenizerKind::Bpe(self.get("vocab-size", 256)?, pre()?)),
            Some("byte-bpe") => Ok(TokenizerKind::ByteBpe(self.get("vocab-size", 512)?, pre()?, case()?)),
            Some("unigram") if phrases > 0 => Ok(TokenizerKind::UnigramPhrases(self.get("vocab-size", 512)?, phrases)),
            Some("unigram") => Ok(TokenizerKind::Unigram(self.get("vocab-size", 512)?, pre()?, case()?)),
            Some(other) => Err(Error::Config(format!("{}: --tokenizer must be char, bpe, byte-bpe or unigram, got {other:?}", self.command))),
        }
    }
}

/// Parses command-line arguments (without the program name), including `--threads`.
///
/// # Errors
/// As [`parse`].
pub fn parse_invocation(args: &[String]) -> Result<Invocation> {
    let mut threads = None;
    let mut rest = Vec::with_capacity(args.len());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--threads" {
            let v = it.next().ok_or_else(|| Error::Config("--threads needs a value".into()))?;
            let n = v.parse().map_err(|_| Error::Config(format!("invalid value {v:?} for --threads")))?;
            if threads.replace(n).is_some() {
                return Err(Error::Config("--threads given twice".into()));
            }
        } else {
            rest.push(a.clone());
        }
    }
    let command = parse(&rest)?;
    if threads.is_some() && command == Command::Help {
        return Err(Error::Config("--threads needs a command".into()));
    }
    Ok(Invocation { command, threads })
}

/// Parses command-line arguments (without the program name and without `--threads`;
/// see [`parse_invocation`]).
///
/// # Errors
/// [`Error::Config`] for an unknown command or option, a missing or malformed value,
/// or an invalid configuration.
pub fn parse(args: &[String]) -> Result<Command> {
    let Some((command, rest)) = args.split_first() else { return Ok(Command::Help) };
    match command.as_str() {
        "help" | "--help" | "-h" => Ok(Command::Help),
        "train" => {
            let f = Flags::parse("train", rest, &[MODEL_FLAGS, DATA_FLAGS, TRAIN_FLAGS, &["resume", "cache", "special"]])?;
            if let Some(dir) = f.values.get("resume") {
                let allowed = ["resume", "data", "key", "save-interval", "log", "cache"];
                if let Some(k) = f.values.keys().filter(|k| !allowed.contains(&k.as_str())).min() {
                    return Err(Error::Config(format!("train: --{k} cannot be changed with --resume")));
                }
                let data: PathBuf = f.required("data")?.into();
                return Ok(Command::Resume(ResumeArgs {
                    dir: dir.into(),
                    cache: f.cache(&data),
                    data,
                    key: f.get("key", "text".to_string())?,
                    save_interval: f.opt("save-interval")?,
                    log_interval: f.get::<usize>("log", 50)?.max(1),
                }));
            }
            let train = f.train_config(TrainConfig::default())?;
            let data: PathBuf = f.required("data")?.into();
            Ok(Command::Train(TrainArgs {
                cache: f.cache(&data),
                data,
                key: f.get("key", "text".to_string())?,
                out: f.get("out", "model".to_string())?.into(),
                tokenizer: f.tokenizer()?,
                special: match f.values.get("special").map(String::as_str) {
                    None | Some("off") => false,
                    Some("on") => true,
                    Some(other) => return Err(Error::Config(format!("train: --special must be on or off, not {other:?}"))),
                },
                model: f.model()?,
                train,
                log_interval: f.get::<usize>("log", 50)?.max(1),
            }))
        }
        "sft" => {
            let f = Flags::parse("sft", rest, &[TRAIN_FLAGS, &["model", "resume", "data", "seed", "replay", "replay-ratio", "cache"]])?;
            let data: PathBuf = f.required("data")?.into();
            let log_interval = f.get::<usize>("log", 50)?.max(1);
            let replay = match f.values.get("replay") {
                Some(path) => {
                    let ratio = f.get("replay-ratio", 0.25)?;
                    if !(ratio > 0.0 && ratio < 1.0) {
                        return Err(Error::Config(format!("sft: --replay-ratio must be in (0, 1), got {ratio}")));
                    }
                    let path = PathBuf::from(path);
                    Some(ReplayArgs { cache: f.cache(&path), data: path, ratio })
                }
                None if f.values.contains_key("replay-ratio") || f.values.contains_key("cache") => {
                    return Err(Error::Config("sft: --replay-ratio and --cache need --replay FILE".into()));
                }
                None => None,
            };
            match (f.values.get("model"), f.values.get("resume")) {
                (None, Some(dir)) => {
                    let allowed = ["resume", "data", "save-interval", "log", "replay", "replay-ratio", "cache"];
                    if let Some(k) = f.values.keys().filter(|k| !allowed.contains(&k.as_str())).min() {
                        return Err(Error::Config(format!("sft: --{k} cannot be changed with --resume")));
                    }
                    Ok(Command::Sft(SftArgs { start: SftStart::Resume(dir.into()), data, out: dir.into(), train: None, save_interval: f.opt("save-interval")?, log_interval, replay }))
                }
                (Some(model), None) => {
                    let defaults = TrainConfig { learning_rate: 1e-3, min_learning_rate: 1e-4, warmup_steps: 50, batch_size: 8, ..TrainConfig::default() };
                    let out = f.get("out", format!("{}-chat", model.trim_end_matches('/')))?.into();
                    Ok(Command::Sft(SftArgs { start: SftStart::Model(model.into()), data, out, train: Some(f.train_config(defaults)?), save_interval: None, log_interval, replay }))
                }
                _ => Err(Error::Config("sft: give exactly one of --model or --resume".into())),
            }
        }
        "chat" => {
            let f = Flags::parse(
                "chat",
                rest,
                &[&["model", "tokens", "temperature", "top-k", "top-p", "seed", "weights", "kv-cache", "repeat-penalty", "repeat-window", "presence-penalty"]],
            )?;
            let sampler = Sampler { temperature: f.get("temperature", 0.7)?, top_k: f.opt("top-k")?, top_p: Some(f.get("top-p", 0.9)?) };
            sampler.validate()?;
            let n = Penalties::NONE;
            let penalties = Penalties {
                repetition: f.get("repeat-penalty", n.repetition)?,
                window: f.get("repeat-window", n.window)?,
                presence: f.get("presence-penalty", CHAT_PRESENCE)?,
            };
            penalties.validate()?;
            let (tokens, seed, bf16, kv_bf16) = (f.get("tokens", 200)?, f.get("seed", 42)?, f.bf16()?, f.kv_cache()?.unwrap_or(false));
            Ok(Command::Chat(ChatArgs { model: f.required("model")?.into(), tokens, sampler, penalties, seed, bf16, kv_bf16 }))
        }
        "generate" => {
            let f = Flags::parse("generate", rest, &[&["model", "prompt", "tokens", "temperature", "top-k", "top-p", "seed", "weights", "kv-cache"]])?;
            let sampler = Sampler {
                temperature: f.get("temperature", 0.8)?,
                top_k: f.opt("top-k")?,
                top_p: f.opt("top-p")?,
            };
            sampler.validate()?;
            Ok(Command::Generate(GenerateArgs {
                model: f.required("model")?.into(),
                prompt: f.required("prompt")?,
                tokens: f.get("tokens", 200)?,
                sampler,
                seed: f.get("seed", 42)?,
                bf16: f.bf16()?,
                kv_bf16: f.kv_cache()?.unwrap_or(false),
            }))
        }
        "tokenize" => {
            let f = Flags::parse("tokenize", rest, &[DATA_FLAGS, &["model", "text"]])?;
            let source = match (f.values.get("model"), f.values.get("data")) {
                (Some(m), None) => TokenizerSource::Model(m.into()),
                (None, Some(d)) => TokenizerSource::Data {
                    path: d.into(),
                    key: f.get("key", "text".to_string())?,
                    kind: f.tokenizer()?,
                },
                _ => return Err(Error::Config("tokenize: give exactly one of --model or --data".into())),
            };
            Ok(Command::Tokenize(TokenizeArgs { source, text: f.required("text")? }))
        }
        "clean" => {
            let f = Flags::parse("clean", rest, &[&["data", "out", "exclude", "threshold", "ngram", "val", "val-fraction"]])?;
            let data: PathBuf = f.required("data")?.into();
            let out: PathBuf = f.required("out")?.into();
            let jsonl = |p: &Path| p.extension().and_then(|e| e.to_str()) == Some("jsonl");
            let txt = |p: &Path| p.extension().and_then(|e| e.to_str()) == Some("txt");
            if !(jsonl(&data) || txt(&data)) {
                return Err(Error::Config("clean: --data must be a .txt or .jsonl file".into()));
            }
            if jsonl(&data) != jsonl(&out) || !(jsonl(&out) || txt(&out)) {
                return Err(Error::Config("clean: --out must have the extension of --data".into()));
            }
            let val = match (f.opt::<String>("val")?, f.opt::<f64>("val-fraction")?) {
                (None, Some(_)) => return Err(Error::Config("clean: --val-fraction needs --val FILE".into())),
                (None, None) => None,
                (Some(v), fraction) => {
                    let v = PathBuf::from(v);
                    if jsonl(&v) != jsonl(&data) || !(jsonl(&v) || txt(&v)) {
                        return Err(Error::Config("clean: --val must have the extension of --data".into()));
                    }
                    Some((v, fraction.unwrap_or(0.02)))
                }
            };
            let mut paths = vec![&data, &out];
            paths.extend(val.as_ref().map(|(v, _)| v));
            if (1..paths.len()).any(|i| paths[..i].contains(&paths[i])) {
                return Err(Error::Config("clean: --data, --out and --val must be different files".into()));
            }
            let a = CleanArgs {
                exclude: f.values.get("exclude").map_or(Vec::new(), |e| e.split(',').filter(|p| !p.is_empty()).map(PathBuf::from).collect()),
                threshold: f.get("threshold", 0.8)?,
                ngram: f.get("ngram", 13)?,
                data,
                out,
                val,
            };
            if !(a.threshold > 0.0 && a.threshold <= 1.0) {
                return Err(Error::Config("clean: --threshold must be in (0, 1]".into()));
            }
            if a.ngram < crate::dataset::hygiene::MIN_OVERLAP_WORDS {
                return Err(Error::Config(format!("clean: --ngram must be at least {}", crate::dataset::hygiene::MIN_OVERLAP_WORDS)));
            }
            if a.val.as_ref().is_some_and(|(_, f)| !(*f > 0.0 && *f < 1.0)) {
                return Err(Error::Config("clean: --val-fraction must be in (0, 1)".into()));
            }
            Ok(Command::Clean(a))
        }
        "eval" => {
            let f = Flags::parse("eval", rest, &[&["model", "belebele", "sib200", "text", "key", "limit", "weights", "kv-cache"]])?;
            let a = EvalArgs {
                model: f.required("model")?.into(),
                belebele: f.opt::<String>("belebele")?.map(PathBuf::from),
                sib200: f.opt::<String>("sib200")?.map(PathBuf::from),
                text: f.opt::<String>("text")?.map(PathBuf::from),
                key: f.get("key", "text".to_string())?,
                limit: f.opt("limit")?,
                bf16: f.bf16()?,
                kv_cache: f.kv_cache()?,
            };
            if a.belebele.is_none() && a.sib200.is_none() && a.text.is_none() {
                return Err(Error::Config("eval: give --text FILE, --belebele FILE and/or --sib200 FILE".into()));
            }
            if a.limit == Some(0) {
                return Err(Error::Config("eval: --limit must be > 0".into()));
            }
            Ok(Command::Eval(a))
        }
        "benchmark" => {
            let f = Flags::parse("benchmark", rest, &[MODEL_FLAGS, &["batch", "iters"]])?;
            let model = GptConfig { vocab_size: 256, ..f.model()? };
            let batch_size = f.get("batch", 4)?;
            let iters = f.get("iters", 5)?;
            if batch_size == 0 || iters == 0 {
                return Err(Error::Config("benchmark: --batch and --iters must be > 0".into()));
            }
            Ok(Command::Benchmark(BenchmarkArgs { model, batch_size, iters }))
        }
        other => Err(Error::Config(format!("unknown command {other:?}"))),
    }
}

/// Trains the tokenizer `train` builds from a corpus (also used by `rustgpt-gpu`).
///
/// # Errors
/// [`Error::Config`] for an invalid vocabulary size; tokenizer training errors.
pub fn build_tokenizer(text: &str, kind: TokenizerKind) -> Result<AnyTokenizer> {
    Ok(match kind {
        TokenizerKind::Char => AnyTokenizer::Char(CharTokenizer::from_text(text)),
        TokenizerKind::Bpe(n, pre) => AnyTokenizer::Bpe(BpeTokenizer::train_with(text, n, pre)?),
        TokenizerKind::ByteBpe(n, pre, case) => AnyTokenizer::ByteBpe(ByteBpeTokenizer::train_cased(text, n, pre, case)?),
        TokenizerKind::UnigramPhrases(n, phrases) => AnyTokenizer::Unigram(UnigramTokenizer::train_phrases(text, n, phrases)?),
        TokenizerKind::Unigram(n, pre, case) => AnyTokenizer::Unigram(UnigramTokenizer::train(text, n, pre, case)?),
    })
}

/// Applies the thread setting, then runs the command.
///
/// # Errors
/// As [`run`].
pub fn run_invocation(invocation: Invocation, out: &mut dyn Write) -> Result<()> {
    if let Some(n) = invocation.threads {
        rust_math::parallel::set_num_threads(n);
    }
    run(invocation.command, out)
}

/// Executes a command, writing human-readable output to `out`.
///
/// # Errors
/// Any error of the underlying operation (I/O, data, model, …).
pub fn run(command: Command, out: &mut dyn Write) -> Result<()> {
    match command {
        Command::Help => writeln!(out, "{USAGE}")?,
        Command::Train(a) => run_train(a, out)?,
        Command::Resume(a) => run_resume(a, out)?,
        Command::Sft(a) => run_sft(a, out)?,
        Command::Chat(a) => run_chat(a, &mut std::io::stdin().lock(), out)?,
        Command::Generate(a) => run_generate(a, out)?,
        Command::Eval(a) => {
            let (gpt, tokenizer) = checkpoint::load::<f32>(&a.model)?;
            if let Some(kv_bf16) = a.kv_cache {
                let mut scorer = crate::eval::DecoderScorer::new(decoder(&gpt, a.bf16, kv_bf16));
                run_eval(&a, &tokenizer, &mut scorer, out)?
            } else {
                if a.bf16 {
                    crate::inference::round_linear_weights_to_bf16(&gpt)?;
                }
                run_eval(&a, &tokenizer, &mut crate::eval::GptScorer::new(&gpt), out)?
            }
        }
        Command::Tokenize(a) => run_tokenize(a, out)?,
        Command::Clean(a) => run_clean(&a, out)?,
        Command::Benchmark(a) => run_benchmark(a, out)?,
    }
    Ok(())
}

fn run_train(a: TrainArgs, out: &mut dyn Write) -> Result<()> {
    if checkpoint::has_training(&a.out) {
        return Err(Error::Config(format!(
            "{0} holds an unfinished run: continue it with --resume {0}, or choose another --out",
            a.out.display()
        )));
    }
    let (tokenizer, data, chars) = training_corpus(&a, out)?;
    let config = GptConfig { vocab_size: tokenizer.vocab_size(), ..a.model };
    let gpt = Gpt::<f32>::new(config)?;
    writeln!(
        out,
        "corpus: {} chars → {} tokens (vocab {}), model: {} parameters",
        chars,
        data.len(),
        tokenizer.vocab_size(),
        gpt.num_parameters()
    )?;
    let job = TrainJob { gpt, tokenizer, data, config: a.train, dir: a.out, log_interval: a.log_interval };
    job.run(None, out)
}

/// Loads the corpus of a fresh run (structured with `--special on`), trains its tokenizer and
/// encodes it, both through the cache; returns them with the number of characters. Shared by
/// all training binaries.
///
/// # Errors
/// The errors of loading the corpus, of tokenizer training and of encoding.
pub fn training_corpus(a: &TrainArgs, out: &mut dyn Write) -> Result<(AnyTokenizer, TokenDataset, usize)> {
    let (text, prepared) = if a.special {
        let text = load_special_corpus(&a.data)?;
        let prepared = token_cache::prepare_special(&text, a.tokenizer, a.cache.as_deref())?;
        (text, prepared)
    } else {
        let text = load_corpus(&a.data, &a.key)?;
        let prepared = token_cache::prepare(&text, a.tokenizer, a.cache.as_deref())?;
        (text, prepared)
    };
    writeln!(out, "{}", prepared.summary())?;
    Ok((prepared.tokenizer, TokenDataset::new(prepared.tokens), text.chars().count()))
}

fn run_resume(a: ResumeArgs, out: &mut dyn Write) -> Result<()> {
    let run = checkpoint::load_training::<f32>(&a.dir)?;
    let data = TokenDataset::new(resume_tokens(&a, &run.tokenizer, out)?);
    if fingerprint(&data) != run.data {
        return Err(Error::Data(format!("{} is not the corpus this run was started on", a.data.display())));
    }
    let mut config = run.config;
    if let Some(n) = a.save_interval {
        config.save_interval = Some(n).filter(|&n| n > 0);
    }
    writeln!(out, "resuming at step {} of {}, model: {} parameters", run.state.step, config.steps, run.gpt.num_parameters())?;
    let job = TrainJob { gpt: run.gpt, tokenizer: run.tokenizer, data, config, dir: a.dir, log_interval: a.log_interval };
    job.run(Some(run.state), out)
}

/// The corpus of a resumed run, encoded with its tokenizer (through the cache, if any);
/// a failed cache write is reported on `out`. Also used by `rustgpt-gpu`.
///
/// # Errors
/// The errors of loading and encoding the corpus.
pub fn resume_tokens(a: &ResumeArgs, tokenizer: &AnyTokenizer, out: &mut dyn Write) -> Result<Vec<usize>> {
    let text = if matches!(tokenizer, AnyTokenizer::Special(_)) { load_special_corpus(&a.data)? } else { load_corpus(&a.data, &a.key)? };
    let (tokens, source, warning) = token_cache::encode(&text, tokenizer, a.cache.as_deref())?;
    if source == token_cache::Source::Cached {
        writeln!(out, "tokens from the cache")?;
    }
    if let Some(w) = warning {
        writeln!(out, "cache not written: {w}")?;
    }
    Ok(tokens)
}

/// The data identity stored with a run: the tokens, and for a masked dataset also the mask
/// and the window starts (so a run from before v0.17.0, with windows anywhere, is refused),
/// and the replay stream with its ratio ([`TokenDataset::with_replay`]). Datasets without a
/// mask or replay keep the fingerprint of earlier versions. Also used by `rustgpt-vk`.
pub fn fingerprint(data: &TokenDataset) -> DataFingerprint {
    if data.mask().is_none() && data.replay().is_none() {
        return DataFingerprint::new(data.tokens());
    }
    let mut marked: Vec<usize> = match data.mask() {
        None => data.tokens().to_vec(),
        Some(mask) => data.tokens().iter().zip(mask).map(|(&t, &m)| if m { t } else { t | 1 << 62 }).collect(),
    };
    for &s in data.starts().unwrap_or_default() {
        marked[s] |= 1 << 61;
    }
    if let Some((tokens, ratio)) = data.replay() {
        marked.extend(tokens.iter().map(|&t| t | 1 << 60));
        marked.push(ratio.to_bits() as usize);
    }
    DataFingerprint::new(&marked)
}

/// A fine-tuning run ready to train (see [`prepare_sft`]).
pub struct SftRun {
    /// The model, with rows for the chat tokens.
    pub gpt: Gpt<f32>,
    /// Its tokenizer, with the chat tokens.
    pub tokenizer: AnyTokenizer,
    /// The encoded conversations; only the replies are targets.
    pub data: TokenDataset,
    /// Training hyper-parameters.
    pub config: TrainConfig,
    /// Where an unfinished run continues (`None` for a fresh one).
    pub state: Option<TrainState<f32>>,
}

/// Loads the model (or the unfinished run) and the conversations of `rustgpt sft`, adds the
/// chat tokens if the model has none, and reports both to `out`. Also used by `rustgpt-vk`.
///
/// # Errors
/// [`Error::Config`] if `a.out` holds an unfinished run that is not being resumed or a fresh
/// run has no training configuration, [`Error::Data`] if a resumed run was started on other
/// data; loading, encoding and I/O errors.
pub fn prepare_sft(a: &SftArgs, out: &mut dyn Write) -> Result<SftRun> {
    let conversations = crate::chat::load_conversations(&a.data)?;
    let (gpt, tokenizer, config, resume) = match &a.start {
        SftStart::Model(dir) => {
            if checkpoint::has_training(&a.out) {
                return Err(Error::Config(format!(
                    "{0} holds an unfinished run: continue it with `sft --resume {0}`, or choose another --out",
                    a.out.display()
                )));
            }
            let (gpt, tokenizer) = checkpoint::load::<f32>(dir)?;
            let (gpt, tokenizer) = if tokenizer.chat_ids().is_some() {
                (gpt, tokenizer)
            } else {
                let tokenizer = tokenizer.with_chat_tokens();
                (gpt.with_vocab_size(tokenizer.vocab_size())?, tokenizer)
            };
            (gpt, tokenizer, a.train.clone().ok_or_else(|| Error::Config("sft: a fresh run needs a training configuration".into()))?, None)
        }
        SftStart::Resume(dir) => {
            let run = checkpoint::load_training::<f32>(dir)?;
            let mut config = run.config;
            if let Some(n) = a.save_interval {
                config.save_interval = Some(n).filter(|&n| n > 0);
            }
            (run.gpt, run.tokenizer, config, Some((run.state, run.data)))
        }
    };
    let start = Instant::now();
    let mut data = crate::chat::chat_dataset(&tokenizer, &conversations)?;
    let learnt = data.mask().map_or(0, |m| m.iter().filter(|&&m| m).count());
    writeln!(
        out,
        "{} conversations → {} tokens ({} learnt, the replies) in {:.1?}, model: {} parameters (vocab {})",
        conversations.len(),
        data.len(),
        learnt,
        start.elapsed(),
        gpt.num_parameters(),
        tokenizer.vocab_size()
    )?;
    if let Some(r) = &a.replay {
        let start = Instant::now();
        let text = load_corpus(&r.data, "text")?;
        let (tokens, source, warning) = token_cache::encode(&text, &tokenizer, r.cache.as_deref())?;
        if let Some(w) = warning {
            writeln!(out, "cache not written: {w}")?;
        }
        writeln!(
            out,
            "replay: {} → {} tokens{} in {:.1?}, {:.0}% of the training windows",
            r.data.display(),
            tokens.len(),
            if source == token_cache::Source::Cached { " (cached)" } else { "" },
            start.elapsed(),
            r.ratio * 100.0
        )?;
        data = data.with_replay(tokens, r.ratio)?;
    }
    let state = match resume {
        Some((state, saved)) => {
            if fingerprint(&data) != saved {
                return Err(Error::Data(format!("{} is not the data this run was started on", a.data.display())));
            }
            writeln!(out, "resuming at step {} of {}", state.step, config.steps)?;
            Some(state)
        }
        None => None,
    };
    Ok(SftRun { gpt, tokenizer, data, config, state })
}

/// `rustgpt clean` (see [`crate::dataset::hygiene::clean`]); writes the files through `.tmp` names.
///
/// # Errors
/// I/O and parse errors of the files.
pub fn run_clean(a: &CleanArgs, out: &mut dyn Write) -> Result<()> {
    use crate::dataset::hygiene::{clean, parse_held_out, parse_records, Overlap, MIN_OVERLAP_WORDS};
    let start = Instant::now();
    let jsonl = a.data.extension().and_then(|e| e.to_str()) == Some("jsonl");
    let mut held = Vec::new();
    for path in &a.exclude {
        let kind = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        held.extend(parse_held_out(&std::fs::read_to_string(path)?, kind).map_err(|e| Error::Config(format!("{}: {e}", path.display())))?);
    }
    let overlap = Overlap::new(held.iter().map(String::as_str), a.ngram)?;
    if !a.exclude.is_empty() {
        writeln!(
            out,
            "exclude: {} texts → {} banned word sequences ({} texts under {MIN_OVERLAP_WORDS} words not used)",
            held.len(),
            overlap.len(),
            overlap.too_short()
        )?;
    }
    let records = parse_records(&std::fs::read_to_string(&a.data)?, jsonl).map_err(|e| Error::Config(format!("{}: {e}", a.data.display())))?;
    let c = clean(&records, &overlap, a.threshold, a.val.as_ref().map(|v| v.1))?;
    let write = |path: &Path, ids: &[usize]| -> Result<()> {
        let tmp = PathBuf::from(format!("{}.tmp", path.display()));
        let mut text = String::new();
        for &i in ids {
            text.push_str(&records[i].raw);
            text.push_str(if jsonl { "\n" } else { "\n\n" });
        }
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    };
    write(&a.out, &c.train)?;
    if let Some((path, _)) = &a.val {
        write(path, &c.val)?;
    }
    writeln!(
        out,
        "{}: {} documents → {} kept in {} ({} chars){}",
        a.data.display(),
        records.len(),
        c.train.len(),
        a.out.display(),
        c.train.iter().map(|&i| records[i].text.chars().count()).sum::<usize>(),
        a.val.as_ref().map_or(String::new(), |(p, _)| format!(", {} in {} ({} moved back: a near-duplicate question in training)", c.val.len(), p.display(), c.moved))
    )?;
    writeln!(
        out,
        "dropped: {} overlapping an --exclude text, {} repeats, {} near duplicates (similarity ≥ {}), {} without words; {:.1?}",
        c.overlapping.len(),
        c.repeats.len(),
        c.near.len(),
        a.threshold,
        c.empty.len(),
        start.elapsed()
    )?;
    let short = |i: usize| {
        let t: String = records[i].text.split_whitespace().collect::<Vec<_>>().join(" ");
        if t.chars().count() > 120 { format!("{}…", t.chars().take(120).collect::<String>()) } else { t }
    };
    let step = (c.near.len() / 3).max(1);
    for &(i, j, s) in c.near.iter().step_by(step).take(3) {
        writeln!(out, "  near duplicate ({s:.2}): #{} {}\n                   of #{} {}", i + 1, short(i), j + 1, short(j))?;
    }
    Ok(())
}

fn run_sft(a: SftArgs, out: &mut dyn Write) -> Result<()> {
    let SftRun { gpt, tokenizer, data, config, state } = prepare_sft(&a, out)?;
    let job = TrainJob { gpt, tokenizer, data, config, dir: a.out, log_interval: a.log_interval };
    job.run(state, out)
}

/// `rustgpt chat`: reads one message per line from `input` and writes the replies to `out`.
///
/// # Errors
/// Loading errors, a model without chat tokens, I/O and model errors.
pub fn run_chat(a: ChatArgs, input: &mut dyn std::io::BufRead, out: &mut dyn Write) -> Result<()> {
    use crate::chat::{chat_ids, reply_penalized, reply_prompt, Message};
    let (gpt, tokenizer) = checkpoint::load::<f32>(&a.model)?;
    let mut decoder = decoder(&gpt, a.bf16, a.kv_bf16);
    let ids = chat_ids(&tokenizer)?;
    let block = gpt.config().block_size;
    writeln!(out, "{} parameters, context {block} tokens. /clear forgets the conversation, /exit quits.", gpt.num_parameters())?;
    let mut rng = Rng::new(a.seed);
    let mut history: Vec<Message> = Vec::new();
    let mut line = String::new();
    loop {
        write!(out, "> ")?;
        out.flush()?;
        line.clear();
        if input.read_line(&mut line)? == 0 {
            writeln!(out)?;
            break;
        }
        let text = line.trim();
        match text {
            "" => continue,
            "/exit" => break,
            "/clear" => {
                history.clear();
                writeln!(out, "(cleared)")?;
                continue;
            }
            _ => {}
        }
        history.push(Message::user(text));
        // forget the oldest exchanges (user + reply) while the prompt leaves less than a
        // quarter of the context for the reply
        let mut prompt = reply_prompt(&tokenizer, &history)?;
        while history.len() > 1 && prompt.len() + block / 4 > block {
            history.drain(..2);
            prompt = reply_prompt(&tokenizer, &history)?;
        }
        let mut stream = Utf8Stream::new();
        let whole = needs_whole_decoding(&tokenizer);
        let mut write_err = None;
        let tokens = reply_penalized(&mut decoder, ids, &prompt, a.tokens, &a.sampler, &a.penalties, &mut rng, |id| {
            if !whole {
                let text = stream.push(&tokenizer.decode_bytes(&[id]).unwrap_or_default());
                if let Err(e) = write!(out, "{text}").and_then(|()| out.flush()) {
                    write_err.get_or_insert(e);
                }
            }
        })?;
        if let Some(e) = write_err {
            return Err(e.into());
        }
        let answer = tokenizer.decode(&tokens)?;
        if whole {
            write!(out, "{answer}")?;
        } else {
            write!(out, "{}", stream.finish())?;
        }
        writeln!(out)?;
        history.push(Message::assistant(answer.trim()));
    }
    Ok(())
}

/// A training run, fresh or resumed.
struct TrainJob {
    gpt: Gpt<f32>,
    tokenizer: AnyTokenizer,
    data: TokenDataset,
    config: TrainConfig,
    dir: PathBuf,
    log_interval: usize,
}

impl TrainJob {
    fn run(&self, resume: Option<TrainState<f32>>, out: &mut dyn Write) -> Result<()> {
        if let OptimizerKind::Muon { momentum } = self.config.optimizer {
            writeln!(out, "optimizer: Muon (momentum {momentum}) for the block matrices, AdamW for the rest")?;
        }
        let (train_set, val_set) = self.data.split(0.9)?;
        let fingerprint = fingerprint(&self.data);
        let start = Instant::now();
        let mut write_err = None;
        let on_save = |state: &TrainState<f32>| {
            checkpoint::save_training(&self.dir, &self.gpt, &self.tokenizer, &self.config, fingerprint, state)
        };
        let logs = train_resumable(&self.gpt, &train_set, Some(&val_set), &self.config, resume, |log| {
            if log.skipped {
                if let Err(e) = writeln!(
                    out,
                    "warning: step {} skipped (loss {}, |g| {}: not finite, or no trained target); no update",
                    log.step, log.train_loss, log.grad_norm
                ) {
                    write_err.get_or_insert(e);
                }
            }
            if log.step % self.log_interval == 0 || log.val_loss.is_some() {
                let val = log.val_loss.map_or(String::new(), |v| format!("  val {v:.4}"));
                let moe = log.expert_imbalance.map_or(String::new(), |m| format!("  experts max/mean {m:.2}"));
                if let Err(e) = writeln!(
                    out,
                    "step {:>5}  loss {:.4}{val}  lr {:.2e}  |g| {:.3}{moe}",
                    log.step, log.train_loss, log.learning_rate, log.grad_norm
                ) {
                    write_err.get_or_insert(e);
                }
            }
        }, on_save)?;
        if let Some(e) = write_err {
            return Err(e.into());
        }
        checkpoint::save(&self.dir, &self.gpt, &self.tokenizer)?;
        let last = logs.last().expect("at least one step");
        writeln!(
            out,
            "done in {:.1?}: final loss {:.4}{}; saved to {}",
            start.elapsed(),
            last.train_loss,
            last.val_loss.map_or(String::new(), |v| format!(", val {v:.4}")),
            self.dir.display()
        )?;
        Ok(())
    }
}

/// Runs the tasks of `a` with `scorer` and writes the report (also used by `rustgpt-gpu`).
///
/// # Errors
/// The errors of loading the task files and of scoring.
pub fn run_eval(a: &EvalArgs, tokenizer: &AnyTokenizer, scorer: &mut dyn crate::eval::Scorer, out: &mut dyn Write) -> Result<()> {
    use crate::eval::{evaluate_mc, evaluate_text, load_belebele, load_sib200, report_mc, report_text};
    let cut = |n: usize| a.limit.map_or(n, |l| l.min(n));
    let quiet = |_: usize, _: usize| {};
    if let Some(path) = &a.text {
        let mut docs = load_documents(path, &a.key)?;
        docs.truncate(cut(docs.len()));
        let start = Instant::now();
        let r = evaluate_text(&docs, tokenizer, scorer, quiet)?;
        writeln!(
            out,
            "{}, {:.3} chars/token ({:.0} s)",
            report_text(&path.display().to_string(), &r),
            r.chars as f64 / r.tokens.max(1) as f64,
            start.elapsed().as_secs_f64()
        )?;
    }
    if let Some(path) = &a.belebele {
        let (mut task, mut passages) = load_belebele(path)?;
        task.items.truncate(cut(task.items.len()));
        passages.truncate(cut(passages.len()));
        let start = Instant::now();
        let text = evaluate_text(&passages, tokenizer, scorer, quiet)?;
        writeln!(out, "{} ({:.0} s)", report_text("Belebele passages (FLORES)", &text), start.elapsed().as_secs_f64())?;
        let start = Instant::now();
        let r = evaluate_mc(&task, tokenizer, scorer, quiet)?;
        writeln!(out, "{}({:.0} s)", report_mc(&r), start.elapsed().as_secs_f64())?;
    }
    if let Some(path) = &a.sib200 {
        let mut task = load_sib200(path)?;
        task.items.truncate(cut(task.items.len()));
        let start = Instant::now();
        let r = evaluate_mc(&task, tokenizer, scorer, quiet)?;
        writeln!(out, "{}({:.0} s)", report_mc(&r), start.elapsed().as_secs_f64())?;
    }
    Ok(())
}

fn run_generate(a: GenerateArgs, out: &mut dyn Write) -> Result<()> {
    let (gpt, tokenizer) = checkpoint::load::<f32>(&a.model)?;
    let mut prompt = tokenizer.encode(&a.prompt)?;
    let stop = tokenizer.document_start();
    if let (Some(id), false) = (stop, prompt.is_empty()) {
        prompt.insert(0, id);
    }
    write!(out, "{}", a.prompt)?;
    let mut rng = Rng::new(a.seed);
    let mut write_err = None;
    let mut stream = Utf8Stream::new();
    // with case markers a token's text depends on the next ones: decode the whole output and
    // write what is new (the decoded text only grows; the last character may be incomplete)
    let whole = needs_whole_decoding(&tokenizer);
    let (mut ids, mut written) = (Vec::new(), 0);
    let mut decoder = decoder(&gpt, a.bf16, a.kv_bf16);
    generate_until(&mut decoder, &prompt, a.tokens, stop, &a.sampler, &mut rng, |id| {
        let text = if whole {
            ids.push(id);
            let bytes = tokenizer.decode_bytes(&ids).unwrap_or_default();
            // hold back an incomplete last character: its marker is not applied yet
            let end = match std::str::from_utf8(&bytes) {
                Err(e) if e.error_len().is_none() => e.valid_up_to(),
                _ => bytes.len(),
            };
            let new = String::from_utf8_lossy(bytes.get(written..end).unwrap_or_default()).into_owned();
            written = end.max(written);
            new
        } else {
            stream.push(&tokenizer.decode_bytes(&[id]).unwrap_or_default())
        };
        if let Err(e) = write!(out, "{text}").and_then(|()| out.flush()) {
            write_err.get_or_insert(e);
        }
    })?;
    if let Some(e) = write_err {
        return Err(e.into());
    }
    let rest = if whole { String::from_utf8_lossy(tokenizer.decode_bytes(&ids)?.get(written..).unwrap_or_default()).into_owned() } else { stream.finish() };
    writeln!(out, "{rest}")?;
    Ok(())
}

/// A generation decoder for `gpt` with `bf16` weights and/or key/value cache.
fn decoder(gpt: &Gpt<f32>, bf16_weights: bool, bf16_cache: bool) -> Decoder<'_, f32> {
    let d = if bf16_weights { Decoder::with_bf16_weights(gpt) } else { Decoder::new(gpt) };
    if bf16_cache { d.with_bf16_cache() } else { d }
}

/// With case markers a token's text depends on the next ones: output must be decoded as a
/// whole, not token by token.
fn needs_whole_decoding(tokenizer: &AnyTokenizer) -> bool {
    matches!(tokenizer.base(), AnyTokenizer::ByteBpe(t) if t.case() == Case::Marker)
        || matches!(tokenizer.base(), AnyTokenizer::Unigram(t) if t.case() == Case::Marker)
}

fn run_tokenize(a: TokenizeArgs, out: &mut dyn Write) -> Result<()> {
    let tokenizer = match a.source {
        TokenizerSource::Model(dir) => {
            AnyTokenizer::from_json(&std::fs::read_to_string(dir.join("vocab.json"))?)?
        }
        TokenizerSource::Data { path, key, kind } => build_tokenizer(&load_corpus(path, &key)?, kind)?,
    };
    let ids = tokenizer.encode(&a.text)?;
    let pieces = ids
        .iter()
        .map(|&id| tokenizer.decode_bytes(&[id]).map(|b| String::from_utf8_lossy(&b).into_owned()))
        .collect::<Result<Vec<_>>>()?;
    writeln!(out, "vocab:   {}", tokenizer.vocab_size())?;
    writeln!(out, "tokens:  {} (from {} chars)", ids.len(), a.text.chars().count())?;
    writeln!(out, "ids:     {ids:?}")?;
    writeln!(out, "pieces:  {pieces:?}")?;
    writeln!(out, "decoded: {}", tokenizer.decode(&ids)?)?;
    Ok(())
}

fn run_benchmark(a: BenchmarkArgs, out: &mut dyn Write) -> Result<()> {
    let config = a.model.clone();
    let gpt = Gpt::<f32>::new(config.clone())?;
    let (b, t, v) = (a.batch_size, config.block_size, config.vocab_size);
    let ids: Vec<usize> = (0..b * t).map(|i| (i * 7) % v).collect();
    let targets: Vec<usize> = ids.iter().map(|i| (i + 1) % v).collect();
    writeln!(
        out,
        "model: {} layers, {} heads, width {}, context {} → {} parameters; matmul threads: {}, simd: {}",
        config.n_layer,
        config.n_head,
        config.n_embd,
        t,
        gpt.num_parameters(),
        rust_math::parallel::effective_threads(),
        if rust_math::simd::enabled() { rust_math::simd::backend() } else { "off" }
    )?;
    let time = |f: &mut dyn FnMut() -> Result<()>| -> Result<f64> {
        f()?; // warm-up
        let start = Instant::now();
        for _ in 0..a.iters {
            f()?;
        }
        Ok(start.elapsed().as_secs_f64() / a.iters as f64)
    };
    let fwd = time(&mut || gpt.forward(&ids, b).map(|_| ()))?;
    let train_step = time(&mut || {
        gpt.loss(&ids, &targets, b)?.backward()?;
        gpt.zero_grad();
        Ok(())
    })?;
    let mut rng = Rng::new(0);
    let gen_tokens = t.clamp(1, 64);
    let generation = time(&mut || generate_with(&gpt, &[0], gen_tokens, &Sampler::greedy(), &mut rng, |_| {}).map(|_| ()))?;
    writeln!(out, "forward          [B={b}, T={t}]: {:>9.2} ms  ({:.0} tokens/s)", fwd * 1e3, (b * t) as f64 / fwd)?;
    writeln!(out, "forward+backward [B={b}, T={t}]: {:>9.2} ms  ({:.0} tokens/s)", train_step * 1e3, (b * t) as f64 / train_step)?;
    let naive = time(&mut || generate_naive(&gpt, &[0], gen_tokens, &Sampler::greedy(), &mut rng).map(|_| ()))?;
    writeln!(out, "generate {gen_tokens} tokens (decoder):   {:>9.2} ms  ({:.1} tokens/s)", generation * 1e3, gen_tokens as f64 / generation)?;
    writeln!(out, "generate {gen_tokens} tokens (no cache):  {:>9.2} ms  ({:.1} tokens/s)", naive * 1e3, gen_tokens as f64 / naive)?;
    Ok(())
}
