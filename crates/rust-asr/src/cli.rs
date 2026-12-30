//! The `rustasr` command line (also reached as `rustllm asr`).

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use crate::model::{Model, SAMPLE_RATE};
use crate::search::Search;
use crate::{Error, Result, audio, resample, segment};

/// Usage text.
pub const USAGE: &str = "rustasr — speech to text in pure Rust

USAGE:
  rustasr --model DIR [--lang CODE] [--beam N | --greedy] [--weights q8|f32] [--threads N] [--times] FILE...

--model DIR  a TinyASR checkpoint directory (config.json, model.safetensors, tokens.json)
--lang CODE  the language spoken (default kk; the Kazakh-Kyrgyz model has kk and ky)
--beam N     hypotheses kept by the search (default 4); --greedy is faster and slightly worse
--weights W  q8 (default): the encoder's weights in 8 bits, about half the memory and a little faster; f32: as stored,
             the reference to compare with
--threads N  threads (default 2; 0 = all cores if that helps)
--times      one line per segment, with its start and end in seconds

FILE is a WAV file (16-bit PCM or 32-bit float, any sample rate) or an Opus voice message (Telegram's .ogg, WhatsApp's
.opus); channels are mixed down. Other formats (.mp3, .m4a) must be converted first.
Audio longer than 30 s is cut at its quietest places. The text goes to standard output (after the file's name if
there are several files), the time taken to standard error.
`rustllm asr …` is the same command.
";

/// What to transcribe and how.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Options {
    /// The checkpoint directory.
    pub model: PathBuf,
    /// The language's code.
    pub language: String,
    /// How to search for the text.
    pub search: Search,
    /// The encoder's linear layers in 8 bits (see [`Model::load_with`]), else as stored.
    pub q8: bool,
    /// See [`rust_math::parallel::set_num_threads`].
    pub threads: usize,
    /// Print each segment with its times.
    pub times: bool,
    /// Audio files (see [`audio::read`]).
    pub files: Vec<PathBuf>,
}

/// A parsed command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    /// Print [`USAGE`].
    Help,
    /// Transcribe files.
    Transcribe(Options),
}

/// Parses the arguments after the program's name.
///
/// # Errors
/// [`Error::Config`] for an unknown option, a missing or malformed value, no model or no file.
pub fn parse(args: &[String]) -> Result<Command> {
    let bad = |m: String| Error::Config(m);
    let (mut model, mut language, mut beam, mut greedy) = (None, "kk".to_string(), None, false);
    let (mut q8, mut threads, mut times, mut files) = (true, rust_math::parallel::DEFAULT_THREADS, false, Vec::new());
    if args.is_empty() || args[0] == "help" {
        return Ok(Command::Help);
    }
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| bad(format!("{arg} needs a value")));
        let number = |v: &String| v.parse::<usize>().map_err(|_| bad(format!("{arg}: {v:?} is not a number")));
        match arg.as_str() {
            "--help" | "-h" => return Ok(Command::Help),
            "--model" => model = Some(PathBuf::from(value()?)),
            "--lang" => language = value()?.clone(),
            "--beam" => beam = Some(number(value()?)?),
            "--weights" => {
                q8 = match value()?.as_str() {
                    "q8" => true,
                    "f32" => false,
                    other => return Err(bad(format!("--weights: {other:?} is not q8 or f32"))),
                }
            }
            "--threads" => threads = number(value()?)?,
            "--greedy" => greedy = true,
            "--times" => times = true,
            flag if flag.starts_with("--") => return Err(bad(format!("unknown option {flag}"))),
            file => files.push(PathBuf::from(file)),
        }
    }
    let search = match (greedy, beam) {
        (true, Some(_)) => return Err(bad("--greedy and --beam exclude each other".into())),
        (true, None) => Search::Greedy,
        (false, Some(0)) => return Err(bad("--beam needs at least 1".into())),
        (false, n) => Search::Beam(n.unwrap_or(4)),
    };
    if files.is_empty() {
        return Err(bad("no audio FILE given".into()));
    }
    Ok(Command::Transcribe(Options { model: model.ok_or_else(|| bad("--model DIR is missing".into()))?, language, search, q8, threads, times, files }))
}

/// Runs a command; the text goes to `out`, timings to standard error.
///
/// # Errors
/// As [`Model::load_with`], [`audio::read`] and [`Model::transcribe`], or [`Error::Io`] from `out`. An unreadable file
/// stops the run; the files before it have been printed.
pub fn run(command: Command, out: &mut dyn Write) -> Result<()> {
    let o = match command {
        Command::Help => return Ok(write!(out, "{USAGE}")?),
        Command::Transcribe(o) => o,
    };
    rust_math::parallel::set_num_threads(o.threads);
    let start = Instant::now();
    let model = Model::load_with(&o.model, o.q8)?;
    model.language(&o.language)?;
    eprintln!("loaded in {:.1} s ({} encoder)", start.elapsed().as_secs_f64(), if o.q8 { "q8" } else { "f32" });
    for file in &o.files {
        let start = Instant::now();
        let audio = audio::read(file)?;
        let samples = resample::resample(&audio.samples, audio.sample_rate, SAMPLE_RATE)?;
        let seconds = |n: usize| n as f64 / f64::from(SAMPLE_RATE);
        if o.files.len() > 1 {
            write!(out, "{}:{}", file.display(), if o.times { "\n" } else { " " })?;
        }
        let mut first = true;
        for range in segment::split(&samples, SAMPLE_RATE) {
            let text = model.transcribe(&samples[range.clone()], &o.language, o.search)?.text;
            if o.times {
                writeln!(out, "[{:.2} – {:.2}] {text}", seconds(range.start), seconds(range.end))?;
            } else if !text.is_empty() {
                write!(out, "{}{text}", if first { "" } else { " " })?;
                first = false;
            }
            // long audio: show each segment as soon as it is ready
            out.flush()?;
        }
        if !o.times {
            writeln!(out)?;
        }
        let (audio, taken) = (seconds(samples.len()), start.elapsed().as_secs_f64());
        eprintln!("{audio:.1} s of audio in {taken:.1} s (RTF {:.2})", if audio > 0.0 { taken / audio } else { 0.0 });
    }
    Ok(())
}
