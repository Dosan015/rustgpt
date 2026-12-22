//! Speed and memory measurements of a model on an [`Engine`](crate::session::Engine) (`rustllm bench`).
//!
//! One run measures, for every thread count in turn (interleaved, so clock and thermal
//! drift hit all settings alike):
//!
//! * **prefill**: a fresh cache, one call with `P` prompt tokens; the time until its logits
//!   are back is the time to first token (TTFT);
//! * **decode**: a cache filled with `C` tokens (not timed, at the largest thread count),
//!   then greedy steps of one token each, and separately the time the sampler takes on
//!   each step's logits.
//!
//! Each row also records the process's peak resident memory (`VmHWM`, reset before every
//! row where the kernel allows it), the hottest thermal zone and the CPU clocks, read from
//! Linux's `/proc` and `/sys` files (absent values print as `-`).

use std::fmt::Write as _;
use std::time::Instant;

use rust_gpt::sampling::Sampler;
use rust_math::random::Rng;

use crate::qwen3::{LayerKind, Qwen3Config};
use crate::session::Model;
use crate::{Error, Result};

/// What to measure.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchPlan {
    /// Prompt lengths for the prefill rows.
    pub prompts: Vec<usize>,
    /// Cache lengths before the decode rows.
    pub contexts: Vec<usize>,
    /// Timed decode steps per row.
    pub tokens: usize,
    /// Rounds over all settings.
    pub repeat: usize,
    /// Matrix thread counts, measured in turn within each round.
    pub threads: Vec<usize>,
    /// The sampler timed on each decode step's logits (the step itself is greedy).
    pub sampler: Sampler,
}

/// One measured row.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchRow {
    /// `"prefill"` or `"decode"`.
    pub kind: &'static str,
    /// Matrix threads.
    pub threads: usize,
    /// Round, from 1.
    pub round: usize,
    /// Prompt length (prefill) or cache length before the steps (decode).
    pub size: usize,
    /// Seconds per call: one for prefill, one per step for decode.
    pub seconds: Vec<f64>,
    /// Tokens per call (prompt length for prefill, 1 for decode).
    pub tokens_per_call: usize,
    /// Seconds the sampler took per decode step (empty for prefill).
    pub sample_seconds: Vec<f64>,
    /// Peak resident memory after the row, bytes.
    pub peak_rss: Option<u64>,
    /// Hottest thermal zone after the row, °C.
    pub temperature: Option<f64>,
    /// CPU clocks after the row, MHz.
    pub clocks: Vec<u32>,
}

impl BenchRow {
    /// Tokens per second over all calls of the row.
    pub fn tokens_per_second(&self) -> f64 {
        let total: f64 = self.seconds.iter().sum();
        (self.seconds.len() * self.tokens_per_call) as f64 / total.max(1e-12)
    }
}

/// The median of `v` (mean of the middle pair for an even count); 0 for none.
pub fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let m = s.len() / 2;
    if s.len() % 2 == 1 { s[m] } else { (s[m - 1] + s[m]) / 2.0 }
}

/// Bytes of an `f32` key/value cache per position: keys and values of every attention
/// layer (DeltaNet layers keep a fixed-size state instead).
pub fn kv_bytes_per_position(c: &Qwen3Config) -> usize {
    let attention = c.layer_kinds.iter().filter(|k| **k == LayerKind::Attention).count();
    attention * 2 * c.num_kv_heads * c.head_dim * std::mem::size_of::<f32>()
}

/// A `kB` field of `/proc/self/status`, in bytes.
fn status_field(name: &str) -> Option<u64> {
    let text = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = text.lines().find(|l| l.starts_with(name))?;
    let kb: u64 = line[name.len()..].trim().trim_end_matches("kB").trim().parse().ok()?;
    Some(kb * 1024)
}

/// The process's peak resident memory (`VmHWM`) in bytes, where Linux reports it.
pub fn peak_rss() -> Option<u64> {
    status_field("VmHWM:")
}

/// The process's current resident memory (`VmRSS`) in bytes, where Linux reports it.
pub fn current_rss() -> Option<u64> {
    status_field("VmRSS:")
}

/// Resets the peak resident memory to the current one (`/proc/self/clear_refs`); returns
/// whether the kernel accepted it.
pub fn reset_peak_rss() -> bool {
    std::fs::write("/proc/self/clear_refs", "5").is_ok()
}

/// Degrees Celsius from a thermal zone's reading: zones report millidegrees, decidegrees
/// (Qualcomm `tsens`) or degrees, and no real temperature reaches 200 °C.
pub fn celsius(reading: f64) -> f64 {
    if reading.abs() >= 1000.0 {
        reading / 1000.0
    } else if reading.abs() >= 200.0 {
        reading / 10.0
    } else {
        reading
    }
}

/// The hottest CPU thermal zone, °C: zones whose type names a CPU sensor (`tsens`, `cpu`,
/// `x86_pkg_temp`), or all readable zones if none does; zero readings are skipped.
pub fn temperature() -> Option<f64> {
    let zones: Vec<(String, f64)> = std::fs::read_dir("/sys/class/thermal")
        .ok()?
        .filter_map(|z| z.ok())
        .filter(|z| z.file_name().to_string_lossy().starts_with("thermal_zone"))
        .filter_map(|z| {
            let kind = std::fs::read_to_string(z.path().join("type")).unwrap_or_default().trim().to_lowercase();
            let t = std::fs::read_to_string(z.path().join("temp")).ok()?.trim().parse::<f64>().ok()?;
            (t != 0.0).then(|| (kind, celsius(t)))
        })
        .collect();
    let cpu = |k: &str| k.contains("tsens") || k.contains("cpu") || k.contains("x86_pkg");
    let pick: Vec<f64> = if zones.iter().any(|(k, _)| cpu(k)) { zones.iter().filter(|(k, _)| cpu(k)).map(|z| z.1).collect() } else { zones.iter().map(|z| z.1).collect() };
    pick.into_iter().reduce(f64::max)
}

/// The current clock of every CPU that reports one, in CPU order, MHz.
pub fn clocks() -> Vec<u32> {
    (0..256)
        .map_while(|i| {
            let dir = format!("/sys/devices/system/cpu/cpu{i}");
            std::path::Path::new(&dir).exists().then(|| {
                std::fs::read_to_string(format!("{dir}/cpufreq/scaling_cur_freq")).ok().and_then(|s| s.trim().parse::<u64>().ok()).map(|khz| (khz / 1000) as u32)
            })
        })
        .flatten()
        .collect()
}

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0 as u32
}

impl BenchPlan {
    /// Checks the plan.
    ///
    /// # Errors
    /// [`Error::Config`] for an empty list, a zero prompt length, thread count, step or
    /// round count, or an invalid sampler.
    pub fn validate(&self) -> Result<()> {
        if self.prompts.is_empty() && self.contexts.is_empty() {
            return Err(Error::Config("bench needs --prompts or --contexts".into()));
        }
        if self.prompts.contains(&0) {
            return Err(Error::Config("prompt lengths must be at least 1".into()));
        }
        if self.threads.is_empty() || self.threads.contains(&0) {
            return Err(Error::Config("--threads needs counts of at least 1".into()));
        }
        if self.repeat == 0 || (!self.contexts.is_empty() && self.tokens == 0) {
            return Err(Error::Config("--repeat and --tokens must be at least 1".into()));
        }
        self.sampler.validate().map_err(|e| Error::Config(e.to_string()))
    }

    /// The most prompt tokens any row needs.
    pub fn prompt_tokens_needed(&self) -> usize {
        self.prompts.iter().copied().chain(self.contexts.iter().map(|&c| c.max(1))).max().unwrap_or(1).max(2)
    }

    /// Runs the plan on `model`, feeding prompt tokens from `ids` and sampling only among
    /// the first `vocab` logits. `report` gets every row as it is measured.
    ///
    /// # Errors
    /// [`Error::Config`] if `ids` is shorter than [`BenchPlan::prompt_tokens_needed`];
    /// any error of the model's engines.
    pub fn run(&self, model: &dyn Model, ids: &[u32], vocab: usize, report: &mut dyn FnMut(&BenchRow) -> Result<()>) -> Result<Vec<BenchRow>> {
        self.validate()?;
        let need = self.prompt_tokens_needed();
        if ids.len() < need {
            return Err(Error::Config(format!("the prompt text gives {} tokens, but the plan needs {need}", ids.len())));
        }
        let most = *self.threads.iter().max().expect("validated");
        let mut rng = Rng::new(0);
        let mut rows = Vec::new();
        let mut push = |row: BenchRow, rows: &mut Vec<BenchRow>| -> Result<()> {
            report(&row)?;
            rows.push(row);
            Ok(())
        };
        // warm-up: clocks, page faults, lazily compiled kernels
        rust_math::parallel::set_num_threads(most);
        let mut engine = model.engine(4)?;
        let logits = engine.forward(&ids[..2])?;
        engine.forward(&[argmax(&logits[..vocab])])?;
        drop(engine);
        for round in 1..=self.repeat {
            for &threads in &self.threads {
                for &p in &self.prompts {
                    rust_math::parallel::set_num_threads(threads);
                    let mut engine = model.engine(p)?;
                    reset_peak_rss();
                    let start = Instant::now();
                    engine.forward(&ids[..p])?;
                    let seconds = vec![start.elapsed().as_secs_f64()];
                    drop(engine);
                    let row = BenchRow { kind: "prefill", threads, round, size: p, seconds, tokens_per_call: p, sample_seconds: Vec::new(), peak_rss: peak_rss(), temperature: temperature(), clocks: clocks() };
                    push(row, &mut rows)?;
                }
                for &c in &self.contexts {
                    let fill = c.max(1);
                    rust_math::parallel::set_num_threads(most);
                    let mut engine = model.engine(fill + self.tokens)?;
                    reset_peak_rss();
                    let mut logits = engine.forward(&ids[..fill])?;
                    rust_math::parallel::set_num_threads(threads);
                    let (mut seconds, mut sample_seconds) = (Vec::with_capacity(self.tokens), Vec::with_capacity(self.tokens));
                    for _ in 0..self.tokens {
                        let start = Instant::now();
                        self.sampler.sample(&logits[..vocab], &mut rng).map_err(|e| Error::Config(e.to_string()))?;
                        sample_seconds.push(start.elapsed().as_secs_f64());
                        let next = argmax(&logits[..vocab]);
                        let start = Instant::now();
                        logits = engine.forward(&[next])?;
                        seconds.push(start.elapsed().as_secs_f64());
                    }
                    drop(engine);
                    let row = BenchRow { kind: "decode", threads, round, size: c, seconds, tokens_per_call: 1, sample_seconds, peak_rss: peak_rss(), temperature: temperature(), clocks: clocks() };
                    push(row, &mut rows)?;
                }
            }
        }
        Ok(rows)
    }
}

/// The header line of [`format_row`].
pub const HEADER: &str = "kind\tthreads\tround\tsize\ttokens/s\tms median\tms min\tsample ms\tpeak MB\ttemp C\tclocks MHz";

/// One row as tab-separated values under [`HEADER`]; times are per call.
pub fn format_row(r: &BenchRow) -> String {
    let ms = |v: &[f64]| median(v) * 1e3;
    let min = r.seconds.iter().copied().fold(f64::INFINITY, f64::min) * 1e3;
    let opt = |v: Option<String>| v.unwrap_or_else(|| "-".into());
    let mut clocks = String::new();
    for (i, c) in r.clocks.iter().enumerate() {
        let _ = write!(clocks, "{}{c}", if i > 0 { "," } else { "" });
    }
    format!(
        "{}\t{}\t{}\t{}\t{:.2}\t{:.1}\t{:.1}\t{}\t{}\t{}\t{}",
        r.kind,
        r.threads,
        r.round,
        r.size,
        r.tokens_per_second(),
        ms(&r.seconds),
        min,
        if r.sample_seconds.is_empty() { "-".into() } else { format!("{:.2}", ms(&r.sample_seconds)) },
        opt(r.peak_rss.map(|b| format!("{:.0}", b as f64 / 1e6))),
        opt(r.temperature.map(|t| format!("{t:.1}"))),
        if clocks.is_empty() { "-".into() } else { clocks },
    )
}

/// The summary: for every kind, thread count and size, the median over rounds of the
/// rows' tokens per second (and of the sampler's median milliseconds for decode).
pub fn summary(rows: &[BenchRow]) -> String {
    let mut keys: Vec<(&str, usize, usize)> = Vec::new();
    for r in rows {
        if !keys.contains(&(r.kind, r.threads, r.size)) {
            keys.push((r.kind, r.threads, r.size));
        }
    }
    let mut out = String::from("summary (median over rounds)\nkind\tthreads\tsize\ttokens/s\tsample ms\n");
    for (kind, threads, size) in keys {
        let mine: Vec<&BenchRow> = rows.iter().filter(|r| (r.kind, r.threads, r.size) == (kind, threads, size)).collect();
        let tps = median(&mine.iter().map(|r| r.tokens_per_second()).collect::<Vec<_>>());
        let sample = if kind == "decode" { format!("{:.2}", median(&mine.iter().map(|r| median(&r.sample_seconds) * 1e3).collect::<Vec<_>>())) } else { "-".into() };
        let _ = writeln!(out, "{kind}\t{threads}\t{size}\t{tps:.2}\t{sample}");
    }
    out
}
