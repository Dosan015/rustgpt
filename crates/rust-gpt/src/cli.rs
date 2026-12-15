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
use crate::dataset::{load_corpus, load_documents, TokenDataset};
use crate::inference::{generate_naive, generate_with};
use crate::model::{Architecture, Gpt, GptConfig, MoeConfig, NormPosition};
use crate::sampling::Sampler;
use crate::tokenizer::{AnyTokenizer, BpeTokenizer, ByteBpeTokenizer, Case, CharTokenizer, Pretokenizer, Tokenizer, UnigramTokenizer, Utf8Stream};
use crate::trainer::{train_resumable, OptimizerKind, TrainConfig, TrainState};
use crate::{checkpoint, token_cache, Error, Result};

/// Help text.
pub const USAGE: &str = "\
rustgpt — a GPT written from scratch in Rust

USAGE:
  rustgpt train     --data FILE [options]   train a model and save it
  rustgpt train     --resume DIR --data FILE [--key --save-interval --log --cache]   continue a stopped run
  rustgpt generate  --model DIR --prompt TEXT [options]
  rustgpt tokenize  (--model DIR | --data FILE) --text TEXT
  rustgpt eval      --model DIR [--text FILE] [--belebele FILE] [--sib200 FILE] [--limit N]
                    held-out nats/char and zero-shot benchmarks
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
GENERATE:  --tokens N (200) --temperature F (0.8, 0 = greedy) --top-k N --top-p F --seed N
EVAL:      --text FILE (held-out documents: .txt split at blank lines, .jsonl/.csv with --key;
           nats/char and chars/token, comparable across tokenizers)
           --belebele FILE (Belebele kaz_Cyrl jsonl; also nats/char on its passages)
           --sib200 FILE (SIB-200 kaz_Cyrl tsv: index_id, category, text) --limit N (first N items)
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
    /// `rustgpt generate`
    Generate(GenerateArgs),
    /// `rustgpt eval`
    Eval(EvalArgs),
    /// `rustgpt tokenize`
    Tokenize(TokenizeArgs),
    /// `rustgpt benchmark`
    Benchmark(BenchmarkArgs),
    /// `rustgpt help` (or no arguments)
    Help,
}

const MODEL_FLAGS: &[&str] = &["block", "layers", "heads", "embd", "dropout", "norm", "arch", "seed", "experts", "expert-top-k", "expert-hidden", "aux-loss", "expert-bias-rate", "shared-expert"];
const DATA_FLAGS: &[&str] = &["data", "key", "tokenizer", "vocab-size", "pretokenizer", "case"];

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

    fn required(&self, key: &str) -> Result<String> {
        self.values
            .get(key)
            .cloned()
            .ok_or_else(|| Error::Config(format!("{}: --{key} is required", self.command)))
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
        match kind {
            None | Some("char") => Ok(TokenizerKind::Char),
            Some("bpe") => Ok(TokenizerKind::Bpe(self.get("vocab-size", 256)?, pre()?)),
            Some("byte-bpe") => Ok(TokenizerKind::ByteBpe(self.get("vocab-size", 512)?, pre()?, case()?)),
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
            let train_flags: &[&str] = &[
                "steps", "batch", "lr", "min-lr", "warmup", "weight-decay", "clip", "eval-interval", "log", "out",
                "save-interval", "resume", "grad-accum", "cache", "optimizer", "muon-momentum",
            ];
            let f = Flags::parse("train", rest, &[MODEL_FLAGS, DATA_FLAGS, train_flags])?;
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
            let clip: f64 = f.get("clip", 1.0)?;
            let defaults = TrainConfig::default();
            let optimizer = match f.get("optimizer", "adamw".to_string())?.as_str() {
                "adamw" if f.values.contains_key("muon-momentum") => {
                    return Err(Error::Config("train: --muon-momentum needs --optimizer muon".into()));
                }
                "adamw" => OptimizerKind::AdamW,
                "muon" => OptimizerKind::Muon { momentum: f.get("muon-momentum", 0.95)? },
                other => return Err(Error::Config(format!("train: --optimizer must be adamw or muon, got {other}"))),
            };
            let train = TrainConfig {
                steps: f.get("steps", defaults.steps)?,
                batch_size: f.get("batch", defaults.batch_size)?,
                grad_accum: f.get("grad-accum", defaults.grad_accum)?,
                learning_rate: f.get("lr", defaults.learning_rate)?,
                min_learning_rate: f.get("min-lr", defaults.min_learning_rate)?,
                warmup_steps: f.get("warmup", defaults.warmup_steps)?,
                weight_decay: f.get("weight-decay", defaults.weight_decay)?,
                optimizer,
                grad_clip: (clip > 0.0).then_some(clip),
                eval_interval: f.get("eval-interval", defaults.eval_interval)?,
                eval_batches: defaults.eval_batches,
                seed: f.get("seed", 42)?,
                save_interval: Some(f.get("save-interval", 500)?).filter(|&n| n > 0),
            };
            train.validate()?;
            let data: PathBuf = f.required("data")?.into();
            Ok(Command::Train(TrainArgs {
                cache: f.cache(&data),
                data,
                key: f.get("key", "text".to_string())?,
                out: f.get("out", "model".to_string())?.into(),
                tokenizer: f.tokenizer()?,
                model: f.model()?,
                train,
                log_interval: f.get::<usize>("log", 50)?.max(1),
            }))
        }
        "generate" => {
            let f = Flags::parse("generate", rest, &[&["model", "prompt", "tokens", "temperature", "top-k", "top-p", "seed"]])?;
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
        "eval" => {
            let f = Flags::parse("eval", rest, &[&["model", "belebele", "sib200", "text", "key", "limit"]])?;
            let a = EvalArgs {
                model: f.required("model")?.into(),
                belebele: f.opt::<String>("belebele")?.map(PathBuf::from),
                sib200: f.opt::<String>("sib200")?.map(PathBuf::from),
                text: f.opt::<String>("text")?.map(PathBuf::from),
                key: f.get("key", "text".to_string())?,
                limit: f.opt("limit")?,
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
        Command::Generate(a) => run_generate(a, out)?,
        Command::Eval(a) => {
            let (gpt, tokenizer) = checkpoint::load::<f32>(&a.model)?;
            run_eval(&a, &tokenizer, &mut crate::eval::GptScorer::new(&gpt), out)?
        }
        Command::Tokenize(a) => run_tokenize(a, out)?,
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
    let text = load_corpus(&a.data, &a.key)?;
    let prepared = token_cache::prepare(&text, a.tokenizer, a.cache.as_deref())?;
    writeln!(out, "{}", prepared.summary())?;
    let (tokenizer, data) = (prepared.tokenizer, TokenDataset::new(prepared.tokens));
    let config = GptConfig { vocab_size: tokenizer.vocab_size(), ..a.model };
    let gpt = Gpt::<f32>::new(config)?;
    writeln!(
        out,
        "corpus: {} chars → {} tokens (vocab {}), model: {} parameters",
        text.chars().count(),
        data.len(),
        tokenizer.vocab_size(),
        gpt.num_parameters()
    )?;
    let job = TrainJob { gpt, tokenizer, data, config: a.train, dir: a.out, log_interval: a.log_interval };
    job.run(None, out)
}

fn run_resume(a: ResumeArgs, out: &mut dyn Write) -> Result<()> {
    let run = checkpoint::load_training::<f32>(&a.dir)?;
    let data = TokenDataset::new(resume_tokens(&a, &run.tokenizer, out)?);
    if DataFingerprint::new(data.tokens()) != run.data {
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
    let text = load_corpus(&a.data, &a.key)?;
    let (tokens, source, warning) = token_cache::encode(&text, tokenizer, a.cache.as_deref())?;
    if source == token_cache::Source::Cached {
        writeln!(out, "tokens from the cache")?;
    }
    if let Some(w) = warning {
        writeln!(out, "cache not written: {w}")?;
    }
    Ok(tokens)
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
        let fingerprint = DataFingerprint::new(self.data.tokens());
        let start = Instant::now();
        let mut write_err = None;
        let on_save = |state: &TrainState<f32>| {
            checkpoint::save_training(&self.dir, &self.gpt, &self.tokenizer, &self.config, fingerprint, state)
        };
        let logs = train_resumable(&self.gpt, &train_set, Some(&val_set), &self.config, resume, |log| {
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
    let prompt = tokenizer.encode(&a.prompt)?;
    write!(out, "{}", a.prompt)?;
    let mut rng = Rng::new(a.seed);
    let mut write_err = None;
    let mut stream = Utf8Stream::new();
    // with case markers a token's text depends on the next ones: decode the whole output and
    // write what is new (the decoded text only grows; the last character may be incomplete)
    let whole = matches!(&tokenizer, AnyTokenizer::ByteBpe(t) if t.case() == Case::Marker)
        || matches!(&tokenizer, AnyTokenizer::Unigram(t) if t.case() == Case::Marker);
    let (mut ids, mut written) = (Vec::new(), 0);
    generate_with(&gpt, &prompt, a.tokens, &a.sampler, &mut rng, |id| {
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
