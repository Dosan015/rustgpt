//! The Zapformer encoder with full context (RESEARCH.md 3.9, 3.14): four stacks that read a common
//! 50 Hz stream at their own rate, and an RMSNorm over pairs of frames (25 Hz output).
//!
//! Self-attention looks at the whole segment, so its time and memory grow with the square of the
//! length; [`model`](crate::model) limits the length of a segment.

use std::f64::consts::PI;

use rust_math::parallel;

use crate::embed::Trace;
use crate::nn::{Linear, add, add_cumulative_mean, causal_depthwise, for_each_row, gate, gemm, gemm_serial, map, mean_square, rms_norm, silu_slice, softmax, split_columns, zip};
use crate::weights::Weights;
use crate::{Error, Result};

/// The sizes of one stack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StackConfig {
    /// Width of its layers.
    pub dim: usize,
    /// Number of layers.
    pub layers: usize,
    /// Stream frames per stack frame.
    pub downsampling: usize,
    /// Attention heads.
    pub heads: usize,
    /// Query (and key) width per head.
    pub query: usize,
    /// Value width per head.
    pub value: usize,
    /// Position width per head.
    pub position: usize,
    /// Taps of the depthwise convolution; 0: no convolution module and no second feed-forward.
    pub kernel: usize,
}

/// Fourier terms of the relative-position basis.
const FREQUENCIES: usize = 64;

/// Relative-position basis for `frames` frames: `[2·64, 2T − 1]`, column `T − 1 + (source − target)`.
/// Each frequency is a triangular band of cosines (rows 0..64) or sines (64..128), integrated in
/// closed form.
pub fn position_basis(frames: usize) -> Vec<f32> {
    let (n, low) = (FREQUENCIES, 0.001f64);
    let (a, b) = (low.ln(), (1.0 + low).ln());
    let mut c: Vec<f64> = (0..n).map(|i| PI * ((a + (b - a) * i as f64 / (n - 1) as f64).exp() - low)).collect();
    c[0] = 0.0;
    let columns = 2 * frames - 1;
    let mut out = vec![0.0f32; 2 * n * columns];
    for i in 0..n {
        let left = if i == 0 { c[1] - c[0] } else { c[i] - c[i - 1] };
        let right = if i + 1 == n { c[n - 1] - c[n - 2] } else { c[i + 1] - c[i] };
        let s = 0.5 * (left + right);
        for j in 0..columns {
            let t = j as f64 - (frames - 1) as f64;
            let (re, im) = if t == 0.0 {
                (1.0, 0.0)
            } else {
                let (mid, hi, lo) = ((c[i] * t).sin_cos(), ((c[i] - right) * t).sin_cos(), ((c[i] + left) * t).sin_cos());
                let part = |m: f64, r: f64, l: f64| ((m - r) / (right * t * t) + (m - l) / (left * t * t)) / s;
                (part(mid.1, hi.1, lo.1), part(mid.0, hi.0, lo.0))
            };
            out[i * columns + j] = re as f32;
            out[(n + i) * columns + j] = im as f32;
        }
    }
    out
}

#[derive(Debug, Clone)]
struct FeedForward {
    name: String,
    input: Linear,
    output: Linear,
}

impl FeedForward {
    fn load(w: &Weights, name: String, dim: usize) -> Result<Self> {
        let hidden = *w.shape(&format!("{name}.in_proj.weight"))?.first().unwrap_or(&0);
        Ok(Self { input: w.linear(&format!("{name}.in_proj"), dim, hidden)?, output: w.linear(&format!("{name}.out_proj"), hidden, dim)?, name })
    }

    fn forward(&self, x: &[f32], trace: &mut Trace) -> Vec<f32> {
        let mut h = self.input.apply(x);
        silu_slice(&mut h);
        let y = self.output.apply(&h);
        trace(&self.name, &y);
        y
    }
}

#[derive(Debug, Clone)]
struct Attention {
    name: String,
    norm: (f32, f32),
    qkp: Linear,
    vg: Linear,
    /// `[heads, position, 128]`
    rel_pos: Vec<f32>,
    mean: Vec<f32>,
    output: Linear,
    config: StackConfig,
}

impl Attention {
    fn load(w: &Weights, name: String, c: &StackConfig) -> Result<Self> {
        let n = |s: &str| format!("{name}.{s}");
        let values = c.heads * c.value;
        Ok(Self {
            norm: (w.scalar(&n("in_norm.scale"))?, w.scalar(&n("in_norm.eps"))?),
            qkp: w.linear(&n("qkp_in_proj"), c.dim, c.heads * (2 * c.query + c.position))?,
            vg: w.linear(&n("vg_in_proj"), c.dim, 3 * values)?,
            rel_pos: w.tensor(&n("rel_pos.weight"), &[c.heads, c.position, 2 * FREQUENCIES])?,
            mean: w.tensor(&n("weighted_mean.weights"), &[values])?,
            output: w.linear(&n("out_proj"), values, c.dim)?,
            config: c.clone(),
            name,
        })
    }

    /// `x` gives queries, keys and positions, `h` values and gates; both `[T, dim]`.
    fn forward(&self, x: &[f32], h: &[f32], basis: &[f32], trace: &mut Trace) -> Vec<f32> {
        let c = &self.config;
        let frames = x.len() / c.dim;
        let normed = rms_norm(x, c.dim, self.norm.0, self.norm.1);
        trace(&format!("{}.in_norm", self.name), &normed);
        let [q, k, p] = split_columns(&self.qkp.apply(&normed), [c.heads * c.query, c.heads * c.query, c.heads * c.position]);
        let values = c.heads * c.value;
        let [mut v, gate_in, gate_out] = split_columns(&self.vg.apply(h), [values; 3]);
        gate(&mut v, &gate_in);
        let columns = 2 * frames - 1;
        let factor = (c.query as f32).sqrt().recip();
        let head = |m: &[f32], width: usize, i: usize| -> Vec<f32> { m.chunks_exact(width * c.heads).flat_map(|r| &r[i * width..(i + 1) * width]).copied().collect() };
        // [heads, T, value]: one head per task
        let mut heads = vec![0.0f32; frames * values];
        parallel::for_each_chunk(&mut heads, frames * c.value, |i, out| {
            let (hq, hk, hp, hv) = (head(&q, c.query, i), head(&k, c.query, i), head(&p, c.position, i), head(&v, c.value, i));
            let keys: Vec<f32> = (0..c.query).flat_map(|d| (0..frames).map(move |t| t * c.query + d)).map(|at| hk[at] * factor).collect();
            let mut scores = vec![0.0f32; frames * frames];
            gemm_serial(&hq, &keys, &mut scores, c.query, frames);
            let mut curves = vec![0.0f32; c.position * columns];
            let len = c.position * 2 * FREQUENCIES;
            gemm_serial(&self.rel_pos[i * len..(i + 1) * len], basis, &mut curves, 2 * FREQUENCIES, columns);
            let mut positions = vec![0.0f32; frames * columns];
            gemm_serial(&hp, &curves, &mut positions, c.position, columns);
            for (t, row) in scores.chunks_exact_mut(frames).enumerate() {
                row.iter_mut().zip(&positions[t * columns + frames - 1 - t..]).for_each(|(s, p)| *s += p);
                softmax(row);
            }
            gemm_serial(&scores, &hv, out, frames, c.value);
        });
        let mut out = vec![0.0f32; frames * values];
        for_each_row(&mut out, values, |t, row| {
            for (i, o) in row.chunks_exact_mut(c.value).enumerate() {
                o.copy_from_slice(&heads[(i * frames + t) * c.value..][..c.value]);
            }
        });
        add_cumulative_mean(&mut out, &v, &self.mean);
        gate(&mut out, &gate_out);
        let y = self.output.apply(&out);
        trace(&self.name, &y);
        y
    }
}

#[derive(Debug, Clone)]
struct ConvModule {
    name: String,
    input: Linear,
    depthwise: Vec<f32>,
    mean: Vec<f32>,
    output: Linear,
    kernel: usize,
}

/// The convolution module's input scale.
const CONV_INPUT_SCALE: f32 = 3.0;

impl ConvModule {
    fn load(w: &Weights, name: String, c: &StackConfig) -> Result<Self> {
        let n = |s: &str| format!("{name}.{s}");
        Ok(Self {
            input: w.linear(&n("in_proj"), c.dim, 2 * c.dim)?,
            depthwise: w.tensor(&n("depthwise_conv.weight"), &[c.dim, 1, c.kernel])?,
            mean: w.tensor(&n("weighted_mean.weights"), &[c.dim])?,
            output: w.linear(&n("out_proj"), c.dim, c.dim)?,
            kernel: c.kernel,
            name,
        })
    }

    fn forward(&self, x: &[f32], trace: &mut Trace) -> Vec<f32> {
        let dim = self.mean.len();
        let mut scaled = x.to_vec();
        map(&mut scaled, |v| CONV_INPUT_SCALE * v);
        let [a, gates] = split_columns(&self.input.apply(&scaled), [dim; 2]);
        let mut y = causal_depthwise(&a, &self.depthwise, dim, self.kernel);
        add_cumulative_mean(&mut y, &a, &self.mean);
        gate(&mut y, &gates);
        silu_slice(&mut y);
        let y = self.output.apply(&y);
        trace(&self.name, &y);
        y
    }
}

/// The layer norm of a stream: the RMS over the channels and all frames so far, with
/// `100·|ballast_frames|` virtual frames of RMS `ballast_rms`; `x·(scale / RMS + offset)`.
#[derive(Debug, Clone)]
struct SequenceNorm {
    name: String,
    scale: f64,
    offset: f64,
    ballast: f64,
    ballast_square: f64,
}

impl SequenceNorm {
    fn load(w: &Weights, name: String) -> Result<Self> {
        let s = |k: &str| w.scalar(&format!("{name}.{k}")).map(f64::from);
        Ok(Self { scale: s("scale")?, offset: s("offset")?, ballast: 100.0 * s("ballast_frames")?.abs(), ballast_square: s("ballast_rms")?.powi(2), name })
    }

    fn apply(&self, x: &mut [f32], width: usize, trace: &mut Trace) {
        let mut sum = self.ballast * self.ballast_square;
        for (t, row) in x.chunks_exact_mut(width).enumerate() {
            sum += mean_square(row);
            // a stream of exact zeros stays zero
            let inverse = if sum > 0.0 { ((self.ballast + (t + 1) as f64) / sum).sqrt() } else { 0.0 };
            let g = (self.scale * inverse + self.offset) as f32;
            row.iter_mut().for_each(|v| *v *= g);
        }
        trace(&self.name, x);
    }
}

#[derive(Debug, Clone)]
struct Layer {
    name: String,
    ff1: FeedForward,
    attention: Attention,
    conv: Option<(ConvModule, FeedForward)>,
    norm: SequenceNorm,
    dim: usize,
}

/// The part of a layer's change that is added to its input.
const LAYER_RESIDUAL: f32 = 0.25;
/// Layer outputs are clamped to ± this.
const LAYER_LIMIT: f32 = 5.0;

impl Layer {
    fn load(w: &Weights, name: String, c: &StackConfig) -> Result<Self> {
        let n = |s: &str| format!("{name}.{s}");
        let conv = if c.kernel == 0 { None } else { Some((ConvModule::load(w, n("conv_module"), c)?, FeedForward::load(w, n("feed_forward2"), c.dim)?)) };
        Ok(Self {
            ff1: FeedForward::load(w, n("feed_forward1"), c.dim)?,
            attention: Attention::load(w, n("self_attn"), c)?,
            conv,
            norm: SequenceNorm::load(w, n("norm"))?,
            dim: c.dim,
            name,
        })
    }

    fn forward(&self, x: &[f32], basis: &[f32], trace: &mut Trace) -> Vec<f32> {
        let mut h = self.ff1.forward(x, trace);
        add(&mut h, x);
        let y = self.attention.forward(x, &h, basis, trace);
        add(&mut h, &y);
        if let Some((conv, ff2)) = &self.conv {
            let y = conv.forward(&h, trace);
            add(&mut h, &y);
            let y = ff2.forward(&h, trace);
            add(&mut h, &y);
        }
        zip(&mut h, x, |h, x| x + LAYER_RESIDUAL * (h - x));
        self.norm.apply(&mut h, self.dim, trace);
        map(&mut h, |v| v.clamp(-LAYER_LIMIT, LAYER_LIMIT));
        trace(&self.name, &h);
        h
    }
}

#[derive(Debug, Clone)]
struct Stack {
    config: StackConfig,
    /// The projection into the stack, `[stream·downsampling, dim]`, and its transpose back.
    down: Vec<f32>,
    up: Vec<f32>,
    input_scale: f32,
    /// Weights of the projected input and of every layer's output in what the stack adds.
    residual: Vec<f32>,
    layers: Vec<Layer>,
}

impl Stack {
    fn load(w: &Weights, index: usize, c: &StackConfig, stream: usize) -> Result<Self> {
        let name = format!("encoder.encoders.{index}");
        let wide = stream * c.downsampling;
        let factor = 1.0 / ((wide as f64).sqrt() * 0.3);
        let up: Vec<f32> = w.tensor(&format!("{name}.proj.weight"), &[c.dim, wide])?.iter().map(|&v| (f64::from(v) * factor) as f32).collect();
        Ok(Self {
            down: (0..wide).flat_map(|i| (0..c.dim).map(move |o| o * wide + i)).map(|at| up[at]).collect(),
            up,
            input_scale: w.scalar(&format!("{name}.input_scale"))?,
            residual: w.tensor(&format!("{name}.residual_scales"), &[c.layers + 1])?,
            layers: (0..c.layers).map(|l| Layer::load(w, format!("{name}.layers.{l}"), c)).collect::<Result<_>>()?,
            config: c.clone(),
        })
    }

    /// Adds the stack's contribution to the stream `x`.
    fn forward(&self, x: &mut [f32], trace: &mut Trace) {
        let dim = self.config.dim;
        let wide = self.down.len() / dim;
        let frames = x.len() / wide;
        let mut input = vec![0.0f32; frames * dim];
        gemm(x, &self.down, &mut input, wide, dim);
        let mut sum: Vec<f32> = input.iter().map(|v| self.residual[0] * v).collect();
        let mut h = input;
        h.iter_mut().for_each(|v| *v *= self.input_scale);
        let basis = position_basis(frames);
        for (layer, &r) in self.layers.iter().zip(&self.residual[1..]) {
            h = layer.forward(&h, &basis, trace);
            zip(&mut sum, &h, |s, v| s + r * v);
        }
        gemm(&sum, &self.up, x, dim, wide);
    }
}

/// The encoder.
#[derive(Debug, Clone)]
pub struct Encoder {
    stream: usize,
    /// `[languages, stream]`
    languages: Vec<f32>,
    stacks: Vec<Stack>,
    norm: (f32, f32),
}

impl Encoder {
    /// Reads the encoder; the stream is as wide as the first stack.
    ///
    /// # Errors
    /// As [`Weights::tensor`]; [`Error::Config`] for sizes of 0, an even kernel or no stacks.
    pub fn load(w: &Weights, stacks: &[StackConfig]) -> Result<Self> {
        for c in stacks {
            if [c.dim, c.layers, c.downsampling, c.heads, c.query, c.value, c.position].contains(&0) {
                return Err(Error::Config(format!("a size of 0 in {c:?}")));
            }
        }
        let stream = stacks.first().ok_or_else(|| Error::Config("an encoder without stacks".into()))?.dim;
        let rows = *w.shape("lang_embed.weight")?.first().unwrap_or(&0);
        Ok(Self {
            stream,
            languages: w.tensor("lang_embed.weight", &[rows, stream])?,
            stacks: stacks.iter().enumerate().map(|(i, c)| Stack::load(w, i, c, stream)).collect::<Result<_>>()?,
            norm: (w.scalar("encoder.out_norm.scale")?, w.scalar("encoder.out_norm.eps")?),
        })
    }

    /// Values per output row: two stream frames.
    pub fn output_width(&self) -> usize {
        2 * self.stream
    }

    /// Values per input row.
    pub fn input_width(&self) -> usize {
        self.stream
    }

    /// `x` (`T × input_width`, 50 Hz) → `⌈T/2⌉ × output_width` (25 Hz).
    ///
    /// # Errors
    /// [`Error::Config`] if `x` is empty or not whole rows, or for an unknown language.
    pub fn forward(&self, x: &[f32], language: usize, trace: &mut Trace) -> Result<Vec<f32>> {
        let frames = x.len() / self.stream;
        if frames == 0 || !x.len().is_multiple_of(self.stream) {
            return Err(Error::Config(format!("{} values are not rows of {}", x.len(), self.stream)));
        }
        let lang = self.languages.chunks_exact(self.stream).nth(language).ok_or_else(|| Error::Config(format!("no language {language} in the model")))?;
        let mut x = x.to_vec();
        x.chunks_exact_mut(self.stream).for_each(|r| add(r, lang));
        // whole frames for every stack: the last frame is repeated
        let block = self.stacks.iter().map(|s| s.config.downsampling).fold(2, lcm);
        let last = x[x.len() - self.stream..].to_vec();
        for _ in frames..frames.next_multiple_of(block) {
            x.extend_from_slice(&last);
        }
        for (i, stack) in self.stacks.iter().enumerate() {
            stack.forward(&mut x, trace);
            trace(&format!("stack.{i}"), &x);
        }
        let width = self.output_width();
        x.truncate(frames.div_ceil(2) * width);
        let y = rms_norm(&x, width, self.norm.0, self.norm.1);
        trace("encoder", &y);
        Ok(y)
    }
}

fn lcm(a: usize, b: usize) -> usize {
    let (mut x, mut y) = (a, b);
    while y != 0 {
        (x, y) = (y, x % y);
    }
    a / x * b
}
