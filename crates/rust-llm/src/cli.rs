//! The `rustllm` command line: pure argument parsing ([`parse`]) and execution ([`run`]).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::checkpoint::Checkpoint;
use crate::convert::{self, Options, Target};
use crate::rglm::{is_rglm, Rglm};
use crate::tokenizer::chat::{qwen3_prompt, Message, Role};
use crate::qwen3::Qwen3;
use crate::tokenizer::{AddedTokens, Tokenizer};
use rust_gpt::sampling::Sampler;
use rust_gpt::tokenizer::Utf8Stream;
use rust_math::Rng;
use crate::{Error, Result};

/// Usage text.
pub const USAGE: &str = "rustllm — open-weight language models in pure Rust

USAGE:
  rustllm convert --input PATH --output FILE.rglm [--dtype keep|f32|bf16|q8|q4] [--skip PREFIX]...
  rustllm inspect PATH [--tensors]
  rustllm tokenize --tokenizer PATH (--text TEXT | --file FILE) [--chat] [--plain] [--ids]
  rustllm generate --model FILE.rglm --prompt TEXT [--chat] [--think] [--tokens N]
                   [--temperature F] [--top-k N] [--top-p F] [--seed N] [--threads N]
  rustllm perplexity --model FILE.rglm --file TEXT [--context N] [--max-tokens N] [--threads N]
  rustllm help

convert  reads a Hugging Face checkpoint (a .safetensors file, or a directory with
         model.safetensors or model.safetensors.index.json) and writes one .rglm file.
         config.json, tokenizer.json, tokenizer_config.json and generation_config.json
         from the same directory are stored inside it.
         --dtype keep (default): F32 and BF16 as they are, F16/F64 as F32;
                 q8: 8-bit matrices (blocks of 32 with a scale), the rest F32;
                 q4: 4-bit matrices, but 8-bit embedding/output tables
         --skip PREFIX: leave out tensors whose name starts with PREFIX (repeatable)
inspect  summarises a checkpoint or an .rglm file; --tensors lists every tensor.
tokenize encodes text with a tokenizer.json, a model directory, or an .rglm file.
         --chat wraps the text as a user message in the Qwen3 chat format (no thinking)
         --plain treats <|im_start|> and other added tokens in the text as plain text
         --ids prints every id (by default only for up to 100 tokens)
perplexity measures how well a model predicts a text: the text is cut into windows of
         --context tokens (default 256), each predicted from its own start; reports
         the mean negative log-likelihood (nats) and exp of it. --max-tokens limits
         the tokens scored (default all).
generate runs a Qwen3 model and prints the text as it is produced.
         --chat wraps the prompt as a user message; --think lets the model reason first
         --tokens N (default 200); --temperature 0 (default) is greedy;
         --top-k/--top-p filter the distribution; --seed N (default 0)
         --threads N: matrix threads (default 1; 0 = all cores if that helps)
";

/// Text files of a model directory that `convert` stores in the `.rglm` file.
pub const MODEL_FILES: [&str; 4] = ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"];

/// A parsed command.
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    /// Convert a checkpoint to `.rglm`.
    Convert {
        /// Checkpoint file or directory.
        input: PathBuf,
        /// Output `.rglm` file.
        output: PathBuf,
        /// Stored element type.
        target: Target,
        /// Name prefixes to leave out.
        skip: Vec<String>,
    },
    /// Summarise a checkpoint or `.rglm` file.
    Inspect {
        /// What to inspect.
        path: PathBuf,
        /// List every tensor.
        tensors: bool,
    },
    /// Encode text and report the tokens.
    Tokenize {
        /// `tokenizer.json`, a model directory, or an `.rglm` file.
        tokenizer: PathBuf,
        /// The text, or a file to read it from.
        input: Input,
        /// Wrap the text as a user message in the chat format.
        chat: bool,
        /// Encode added tokens in the text as plain text.
        plain: bool,
        /// Print every id.
        ids: bool,
    },
    /// Generate text with a model.
    Generate(GenerateArgs),
    /// Measure a model's perplexity on a text file.
    Perplexity {
        /// The `.rglm` model.
        model: PathBuf,
        /// The text.
        file: PathBuf,
        /// Tokens per window.
        context: usize,
        /// Most tokens to score.
        max_tokens: Option<usize>,
        /// Matrix threads.
        threads: usize,
    },
    /// Print usage.
    Help,
}

/// Options of `generate`.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateArgs {
    /// The `.rglm` model.
    pub model: PathBuf,
    /// The prompt.
    pub prompt: String,
    /// Wrap the prompt as a user message.
    pub chat: bool,
    /// Let the model reason first (chat only).
    pub think: bool,
    /// Most tokens to produce.
    pub tokens: usize,
    /// Sampling settings.
    pub sampler: Sampler,
    /// Random seed.
    pub seed: u64,
    /// Matrix threads (see [`rust_math::parallel::set_num_threads`]).
    pub threads: usize,
}

/// Where `tokenize` reads its text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Input {
    /// Given on the command line.
    Text(String),
    /// Read from a file.
    File(PathBuf),
}

/// Parses the arguments after the program name.
///
/// # Errors
/// [`Error::Config`] for an unknown command or flag, a missing value or required flag,
/// or an invalid `--dtype`.
pub fn parse(args: &[String]) -> Result<Command> {
    let Some((cmd, rest)) = args.split_first() else {
        return Ok(Command::Help);
    };
    match cmd.as_str() {
        "help" | "--help" | "-h" => Ok(Command::Help),
        "convert" => {
            let (mut input, mut output, mut target, mut skip) = (None, None, Target::Keep, Vec::new());
            let mut it = rest.iter();
            while let Some(flag) = it.next() {
                let mut value = || it.next().cloned().ok_or_else(|| Error::Config(format!("{flag} needs a value")));
                match flag.as_str() {
                    "--input" => input = Some(PathBuf::from(value()?)),
                    "--output" => output = Some(PathBuf::from(value()?)),
                    "--dtype" => {
                        target = match value()?.as_str() {
                            "keep" => Target::Keep,
                            "f32" => Target::F32,
                            "bf16" => Target::BF16,
                            "q8" => Target::Q8,
                            "q4" => Target::Q4,
                            other => return Err(Error::Config(format!("--dtype must be keep, f32, bf16, q8 or q4, not {other:?}"))),
                        }
                    }
                    "--skip" => skip.push(value()?),
                    other => return Err(Error::Config(format!("unknown flag {other:?} for convert"))),
                }
            }
            let input = input.ok_or_else(|| Error::Config("convert needs --input".into()))?;
            let output = output.ok_or_else(|| Error::Config("convert needs --output".into()))?;
            Ok(Command::Convert { input, output, target, skip })
        }
        "inspect" => {
            let (mut path, mut tensors) = (None, false);
            for arg in rest {
                match arg.as_str() {
                    "--tensors" => tensors = true,
                    flag if flag.starts_with("--") => return Err(Error::Config(format!("unknown flag {flag:?} for inspect"))),
                    p if path.is_none() => path = Some(PathBuf::from(p)),
                    extra => return Err(Error::Config(format!("unexpected argument {extra:?}"))),
                }
            }
            let path = path.ok_or_else(|| Error::Config("inspect needs a PATH".into()))?;
            Ok(Command::Inspect { path, tensors })
        }
        "tokenize" => {
            let (mut tokenizer, mut input, mut chat, mut plain, mut ids) = (None, None, false, false, false);
            let mut it = rest.iter();
            while let Some(flag) = it.next() {
                let mut value = || it.next().cloned().ok_or_else(|| Error::Config(format!("{flag} needs a value")));
                match flag.as_str() {
                    "--tokenizer" => tokenizer = Some(PathBuf::from(value()?)),
                    "--text" => input = Some(Input::Text(value()?)),
                    "--file" => input = Some(Input::File(PathBuf::from(value()?))),
                    "--chat" => chat = true,
                    "--plain" => plain = true,
                    "--ids" => ids = true,
                    other => return Err(Error::Config(format!("unknown flag {other:?} for tokenize"))),
                }
            }
            let tokenizer = tokenizer.ok_or_else(|| Error::Config("tokenize needs --tokenizer".into()))?;
            let input = input.ok_or_else(|| Error::Config("tokenize needs --text or --file".into()))?;
            Ok(Command::Tokenize { tokenizer, input, chat, plain, ids })
        }
        "generate" => {
            let mut a = GenerateArgs {
                model: PathBuf::new(),
                prompt: String::new(),
                chat: false,
                think: false,
                tokens: 200,
                sampler: Sampler::greedy(),
                seed: 0,
                threads: rust_math::parallel::DEFAULT_THREADS,
            };
            let (mut model, mut prompt) = (None, None);
            let mut it = rest.iter();
            while let Some(flag) = it.next() {
                let mut value = || it.next().cloned().ok_or_else(|| Error::Config(format!("{flag} needs a value")));
                let number = |s: String| s.parse::<f64>().map_err(|_| Error::Config(format!("{flag} needs a number, not {s:?}")));
                let count = |s: String| s.parse::<usize>().map_err(|_| Error::Config(format!("{flag} needs a whole number, not {s:?}")));
                match flag.as_str() {
                    "--model" => model = Some(PathBuf::from(value()?)),
                    "--prompt" => prompt = Some(value()?),
                    "--chat" => a.chat = true,
                    "--think" => a.think = true,
                    "--tokens" => a.tokens = count(value()?)?,
                    "--temperature" => a.sampler.temperature = number(value()?)?,
                    "--top-k" => a.sampler.top_k = Some(count(value()?)?),
                    "--top-p" => a.sampler.top_p = Some(number(value()?)?),
                    "--threads" => a.threads = count(value()?)?,
                    "--seed" => a.seed = value()?.parse().map_err(|_| Error::Config(format!("{flag} needs a whole number")))?,
                    other => return Err(Error::Config(format!("unknown flag {other:?} for generate"))),
                }
            }
            a.model = model.ok_or_else(|| Error::Config("generate needs --model".into()))?;
            a.prompt = prompt.ok_or_else(|| Error::Config("generate needs --prompt".into()))?;
            if a.think && !a.chat {
                return Err(Error::Config("--think needs --chat".into()));
            }
            a.sampler.validate().map_err(|e| Error::Config(e.to_string()))?;
            Ok(Command::Generate(a))
        }
        "perplexity" => {
            let (mut model, mut file, mut context, mut max_tokens, mut threads) = (None, None, 256, None, 1);
            let mut it = rest.iter();
            while let Some(flag) = it.next() {
                let mut value = || it.next().cloned().ok_or_else(|| Error::Config(format!("{flag} needs a value")));
                let count = |s: String| s.parse::<usize>().map_err(|_| Error::Config(format!("{flag} needs a whole number, not {s:?}")));
                match flag.as_str() {
                    "--model" => model = Some(PathBuf::from(value()?)),
                    "--file" => file = Some(PathBuf::from(value()?)),
                    "--context" => context = count(value()?)?,
                    "--max-tokens" => max_tokens = Some(count(value()?)?),
                    "--threads" => threads = count(value()?)?,
                    other => return Err(Error::Config(format!("unknown flag {other:?} for perplexity"))),
                }
            }
            if context < 2 {
                return Err(Error::Config("--context must be at least 2".into()));
            }
            let model = model.ok_or_else(|| Error::Config("perplexity needs --model".into()))?;
            let file = file.ok_or_else(|| Error::Config("perplexity needs --file".into()))?;
            Ok(Command::Perplexity { model, file, context, max_tokens, threads })
        }
        other => Err(Error::Config(format!("unknown command {other:?}; see `rustllm help`"))),
    }
}

/// Runs `cmd`, writing its output to `out`.
///
/// # Errors
/// Errors from opening, validating or converting files; [`Error::Io`] if writing to
/// `out` fails.
pub fn run(cmd: Command, out: &mut dyn Write) -> Result<()> {
    match cmd {
        Command::Help => write!(out, "{USAGE}")?,
        Command::Convert { input, output, target, skip } => {
            let checkpoint = Checkpoint::open(&input)?;
            let mut metadata = Vec::new();
            if let Some(dir) = checkpoint.directory() {
                for name in MODEL_FILES {
                    let file = dir.join(name);
                    if file.is_file() {
                        metadata.push((name.to_string(), std::fs::read_to_string(file)?));
                    }
                }
            }
            let options = Options { target, skip_prefixes: skip, metadata };
            let r = convert::convert(&checkpoint, &output, &options)?;
            writeln!(
                out,
                "wrote {}: {} tensors ({} skipped), {} parameters, {}",
                output.display(),
                r.tensors,
                r.skipped,
                r.elements,
                human_bytes(r.bytes)
            )?;
        }
        Command::Inspect { path, tensors } => inspect(&path, tensors, out)?,
        Command::Generate(a) => generate(&a, out)?,
        Command::Perplexity { model, file, context, max_tokens, threads } => {
            rust_math::parallel::set_num_threads(threads);
            let tok = Tokenizer::from_model_path(&model)?;
            let m = Qwen3::load(&Rglm::open(&model)?)?;
            let mut ids = tok.encode(&std::fs::read_to_string(file)?, AddedTokens::AsText);
            if let Some(n) = max_tokens {
                // n scored tokens need n + 1 in total (the first of each window is not scored)
                ids.truncate(n + n.div_ceil(context - 1));
            }
            let vocab = m.config().vocab_size;
            let (mut nll, mut scored) = (0.0f64, 0usize);
            let start = std::time::Instant::now();
            for window in ids.chunks(context).filter(|w| w.len() >= 2) {
                let logits = m.forward_all(window, &mut m.new_cache())?;
                for (i, &target) in window.iter().enumerate().skip(1) {
                    let row = &logits[(i - 1) * vocab..i * vocab];
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                    let lse = max + row.iter().map(|&l| (l as f64 - max).exp()).sum::<f64>().ln();
                    nll += lse - row[target as usize] as f64;
                    scored += 1;
                }
            }
            if scored == 0 {
                return Err(Error::Config("the text is too short to score".into()));
            }
            let mean = nll / scored as f64;
            writeln!(
                out,
                "{scored} tokens scored in {:.1?}: mean NLL {mean:.4} nats, perplexity {:.3}",
                start.elapsed(),
                mean.exp()
            )?;
        }
        Command::Tokenize { tokenizer, input, chat, plain, ids } => {
            let start = std::time::Instant::now();
            let tok = Tokenizer::from_model_path(&tokenizer)?;
            let loaded = start.elapsed();
            let text = match input {
                Input::Text(t) => t,
                Input::File(f) => std::fs::read_to_string(f)?,
            };
            let text = if chat { qwen3_prompt(&[Message::new(Role::User, text)], true, false) } else { text };
            // In chat mode the template's own control tokens must be recognised.
            let mode = if plain && !chat { AddedTokens::AsText } else { AddedTokens::Recognise };
            let start = std::time::Instant::now();
            let encoded = tok.encode(&text, mode);
            let took = start.elapsed();
            let chars = text.chars().count();
            writeln!(
                out,
                "{} tokens for {chars} characters ({:.2} characters per token); vocabulary {}; loaded in {:.2?}, encoded in {:.2?}",
                encoded.len(),
                chars as f64 / encoded.len().max(1) as f64,
                tok.len(),
                loaded,
                took
            )?;
            if ids || encoded.len() <= 100 {
                writeln!(out, "ids: {encoded:?}")?;
                let pieces: Vec<String> = encoded.iter().map(|&id| String::from_utf8_lossy(tok.token_bytes(id).unwrap_or_default()).into_owned()).collect();
                writeln!(out, "pieces: {pieces:?}")?;
            }
            let round_trip = tok.decode(&encoded, false)? == crate::unicode::nfc(&text);
            writeln!(out, "decode(encode(text)) == NFC(text): {round_trip}")?;
        }
    }
    Ok(())
}

fn generate(a: &GenerateArgs, out: &mut dyn Write) -> Result<()> {
    rust_math::parallel::set_num_threads(a.threads);
    let start = std::time::Instant::now();
    let file = Rglm::open(&a.model)?;
    let tok = Tokenizer::from_model_path(&a.model)?;
    let model = Qwen3::load(&file)?;
    if tok.len() > model.config().vocab_size {
        return Err(Error::Config(format!(
            "the tokenizer has {} tokens but the model only {} embeddings",
            tok.len(),
            model.config().vocab_size
        )));
    }
    let loaded = start.elapsed();
    let ids = if a.chat {
        // The template's control tokens are recognised; the user's text is plain text.
        let wrapped = qwen3_prompt(&[Message::new(Role::User, "\u{0}")], true, a.think);
        let (before, after) = wrapped.split_once('\u{0}').expect("placeholder");
        let mut ids = tok.encode(before, AddedTokens::Recognise);
        ids.extend(tok.encode(&a.prompt, AddedTokens::AsText));
        ids.extend(tok.encode(after, AddedTokens::Recognise));
        ids
    } else {
        tok.encode(&a.prompt, AddedTokens::AsText)
    };
    if ids.is_empty() {
        return Err(Error::Config("the prompt is empty".into()));
    }
    let stops: Vec<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| tok.added_token_id(t)).collect();
    let mut cache = model.new_cache();
    let start = std::time::Instant::now();
    let mut logits = model.forward(&ids, &mut cache)?;
    let prefill = start.elapsed();
    let mut rng = Rng::new(a.seed);
    let mut stream = Utf8Stream::new();
    let start = std::time::Instant::now();
    let mut produced = 0;
    while produced < a.tokens {
        // Only real tokens can be sampled (the table may be padded past the vocabulary).
        let next = a.sampler.sample(&logits[..tok.len()], &mut rng).map_err(|e| Error::Config(e.to_string()))? as u32;
        if stops.contains(&next) {
            break;
        }
        write!(out, "{}", stream.push(tok.token_bytes(next).unwrap_or_default()))?;
        out.flush()?;
        produced += 1;
        if produced < a.tokens {
            logits = model.forward(&[next], &mut cache)?;
        }
    }
    writeln!(out, "{}", stream.finish())?;
    let took = start.elapsed().as_secs_f64();
    eprintln!(
        "[{} threads; loaded in {loaded:.1?}; prompt {} tokens in {prefill:.2?}; {produced} tokens in {took:.2}s, {:.2} tokens/s]",
        rust_math::parallel::effective_threads(),
        ids.len(),
        produced as f64 / took.max(1e-9)
    );
    Ok(())
}

fn inspect(path: &Path, list: bool, out: &mut dyn Write) -> Result<()> {
    // (name, dtype, shape, bytes)
    let mut rows: Vec<(String, &'static str, Vec<usize>, u64)> = Vec::new();
    if is_rglm(path) {
        let file = Rglm::open(path)?;
        writeln!(out, "{}: .rglm v{}", path.display(), crate::rglm::VERSION)?;
        for (k, v) in file.metadata() {
            writeln!(out, "metadata {k}: {}", human_bytes(v.len() as u64))?;
        }
        rows.extend(file.tensors().iter().map(|t| (t.name.clone(), t.dtype.name(), t.shape.clone(), t.len)));
    } else {
        let checkpoint = Checkpoint::open(path)?;
        writeln!(out, "{}: safetensors, {} file(s)", path.display(), checkpoint.files().len())?;
        rows.extend(checkpoint.tensors().map(|(_, t)| (t.name.clone(), t.dtype.name(), t.shape.clone(), t.len)));
    }
    let elements: u64 = rows.iter().map(|r| r.2.iter().product::<usize>() as u64).sum();
    let bytes: u64 = rows.iter().map(|r| r.3).sum();
    let mut by_type: BTreeMap<&str, usize> = BTreeMap::new();
    for r in &rows {
        *by_type.entry(r.1).or_default() += 1;
    }
    let types: Vec<String> = by_type.iter().map(|(t, n)| format!("{n} {t}")).collect();
    writeln!(out, "tensors: {} ({}), parameters: {elements}, data: {}", rows.len(), types.join(", "), human_bytes(bytes))?;
    if list {
        for (name, dtype, shape, _) in &rows {
            writeln!(out, "  {name}  {dtype} {shape:?}")?;
        }
    }
    Ok(())
}

/// `1234567` → `"1.2 MB"`.
fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = n as f64;
    let mut unit = 0;
    while v >= 1000.0 && unit + 1 < UNITS.len() {
        v /= 1000.0;
        unit += 1;
    }
    if unit == 0 { format!("{n} B") } else { format!("{v:.1} {}", UNITS[unit]) }
}
