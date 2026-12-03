//! The `rustllm` command line: pure argument parsing ([`parse`]) and execution ([`run`]).

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::checkpoint::Checkpoint;
use crate::convert::{self, Options, Target};
use crate::rglm::{is_rglm, Rglm};
use crate::tokenizer::chat::{qwen3_prompt, Message, Role};
use crate::tokenizer::{AddedTokens, Tokenizer};
use crate::{Error, Result};

/// Usage text.
pub const USAGE: &str = "rustllm — open-weight language models in pure Rust

USAGE:
  rustllm convert --input PATH --output FILE.rglm [--dtype keep|f32|bf16] [--skip PREFIX]...
  rustllm inspect PATH [--tensors]
  rustllm tokenize --tokenizer PATH (--text TEXT | --file FILE) [--chat] [--plain] [--ids]
  rustllm help

convert  reads a Hugging Face checkpoint (a .safetensors file, or a directory with
         model.safetensors or model.safetensors.index.json) and writes one .rglm file.
         config.json, tokenizer.json, tokenizer_config.json and generation_config.json
         from the same directory are stored inside it.
         --dtype keep (default): F32 and BF16 as they are, F16/F64 as F32
         --skip PREFIX: leave out tensors whose name starts with PREFIX (repeatable)
inspect  summarises a checkpoint or an .rglm file; --tensors lists every tensor.
tokenize encodes text with a tokenizer.json, a model directory, or an .rglm file.
         --chat wraps the text as a user message in the Qwen3 chat format (no thinking)
         --plain treats <|im_start|> and other added tokens in the text as plain text
         --ids prints every id (by default only for up to 100 tokens)
";

/// Text files of a model directory that `convert` stores in the `.rglm` file.
pub const MODEL_FILES: [&str; 4] = ["config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"];

/// A parsed command.
#[derive(Debug, Clone, PartialEq, Eq)]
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
    /// Print usage.
    Help,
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
                            other => return Err(Error::Config(format!("--dtype must be keep, f32 or bf16, not {other:?}"))),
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
