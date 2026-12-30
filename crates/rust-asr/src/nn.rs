//! Small `f32` building blocks on row-major slices (`rows × width`). Running sums and means are
//! accumulated in `f64`.

use rust_math::vmath::exp_slice;
use rust_math::quant::{Q8Matrix, quantize_q8};
use rust_math::{blas, parallel};

use crate::{Error, Result};

/// `σ(x) = 1 / (1 + e^{−x})`.
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `x[i] = f(x[i], e^{a(x[i])})`, with the vectorised exponential.
fn with_exp(x: &mut [f32], a: impl Fn(f32) -> f32, f: impl Fn(f32, f32) -> f32) {
    let mut e = [0.0f32; 256];
    for x in x.chunks_mut(e.len()) {
        let e = &mut e[..x.len()];
        e.iter_mut().zip(&*x).for_each(|(e, &v)| *e = a(v));
        exp_slice(e);
        x.iter_mut().zip(&*e).for_each(|(v, &e)| *v = f(*v, e));
    }
}

/// `x · σ(x)` of every value, across threads.
pub fn silu_slice(x: &mut [f32]) {
    parallel::for_each_chunk(x, CHUNK, |_, x| with_exp(x, |v| -v, |v, e| v * (1.0 / (1.0 + e))));
}

/// `x[i] *= σ(g[i])` across threads.
pub fn gate(x: &mut [f32], g: &[f32]) {
    assert_eq!(x.len(), g.len(), "one gate per value");
    parallel::for_each_chunk(x, CHUNK, |i, x| {
        let mut e = [0.0f32; 256];
        for (x, g) in x.chunks_mut(e.len()).zip(g[i * CHUNK..].chunks(e.len())) {
            let e = &mut e[..x.len()];
            e.iter_mut().zip(g).for_each(|(e, g)| *e = -g);
            exp_slice(e);
            x.iter_mut().zip(&*e).for_each(|(v, e)| *v *= 1.0 / (1.0 + e));
        }
    });
}

/// icefall's SwashR of every value, across threads: `0.25 · ln(1 + e^{4x − 1}) − 0.08x − 0.07831542175`.
pub fn swash_r(x: &mut [f32]) {
    // ln(1 + eᶻ) = max(z, 0) + ln(1 + e), e = e^{−|z|} ≤ 1, and ln(1 + e) = 2·atanh(s), s = e / (2 + e) ≤ 1/3:
    // the series up to s¹³ leaves out less than 1e−8 of it
    let f = |x: f32, e: f32| {
        let z = 4.0 * x - 1.0;
        let s = e / (2.0 + e);
        let q = s * s;
        let p = 1.0 / 13.0;
        let p = p * q + 1.0 / 11.0;
        let p = p * q + 1.0 / 9.0;
        let p = p * q + 1.0 / 7.0;
        let p = p * q + 0.2;
        let p = p * q + 1.0 / 3.0;
        let ln = 2.0 * (s + s * (q * p));
        0.25 * (z.max(0.0) + ln) - 0.08 * x - 0.078_315_42
    };
    parallel::for_each_chunk(x, CHUNK, |_, x| with_exp(x, |x| -(4.0 * x - 1.0).abs(), f));
}

/// `x = softmax(x)`; the sum is an `f64`.
pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    x.iter_mut().for_each(|v| *v -= max);
    exp_slice(x);
    let r = (1.0 / x.iter().map(|&v| f64::from(v)).sum::<f64>()) as f32;
    x.iter_mut().for_each(|v| *v *= r);
}

/// Elements per task of the threaded element-wise loops.
const CHUNK: usize = 1 << 13;

/// `out += a(m×k) · b(k×n)` across threads (the same bits for any number of them); the callers'
/// sizes are checked when the model is loaded.
pub(crate) fn gemm(a: &[f32], b: &[f32], out: &mut [f32], k: usize, n: usize) {
    blas::gemm_acc_parallel(a, b, out, out.len() / n, k, n).expect("sizes follow from the checked weights");
}

/// [`gemm`] on the calling thread, for work that is itself one of several tasks.
pub(crate) fn gemm_serial(a: &[f32], b: &[f32], out: &mut [f32], k: usize, n: usize) {
    blas::gemm_acc(a, b, out, out.len() / n, k, n).expect("sizes follow from the checked weights");
}

/// Columns per panel of a [`Linear`] layer: the width of rust-math's kernel tiles.
const PANEL: usize = 16;
/// Rows per task when a layer is applied to many rows (RESEARCH.md 3.20).
const GROUP: usize = 16;
/// Rows per task of a Q8 layer (RESEARCH.md 3.20).
const Q8_GROUP: usize = 8;
/// Multiply-adds below which a layer stays on the calling thread.
const MIN_PARALLEL_WORK: usize = 1 << 16;

/// A fully connected layer `y = x·Wᵀ + b`.
///
/// The matrix is stored in contiguous blocks of 16 outputs, the form the kernel needs: no product has to pack it,
/// and for a few rows it is read from memory once for all of them.
#[derive(Debug, Clone)]
pub struct Linear {
    weight: Matrix,
    /// `[panel][16]`, filled up likewise.
    bias: Vec<f32>,
    inputs: usize,
    outputs: usize,
}

/// The weights of a [`Linear`] layer.
#[derive(Debug, Clone)]
enum Matrix {
    /// `[panel][inputs][16]`; the last panel is filled up with zeros.
    Panels(Vec<f32>),
    /// `[outputs, inputs]`, 8 bits a value.
    Q8(Q8Matrix),
}

impl Linear {
    /// From a row-major `[outputs, inputs]` matrix, stored in 8 bits (`Q8_0`); the rows it is applied to are
    /// quantised too. The result is an approximation of the layer [`new`](Self::new) makes.
    ///
    /// # Errors
    /// [`Error::Config`] if a length does not match, or `inputs` is not a multiple of [`BLOCK`](rust_math::quant::BLOCK).
    pub fn quantized(weight: &[f32], bias: Option<Vec<f32>>, inputs: usize, outputs: usize) -> Result<Self> {
        if bias.as_ref().is_some_and(|b| b.len() != outputs) {
            return Err(Error::Config(format!("a {outputs}×{inputs} layer with {:?} biases", bias.map(|b| b.len()))));
        }
        let weight = Q8Matrix::quantize(weight, outputs, inputs).map_err(|e| Error::Config(format!("a {outputs}×{inputs} Q8 layer: {e}")))?;
        let mut bias = bias.unwrap_or_default();
        bias.resize(outputs.next_multiple_of(PANEL), 0.0);
        Ok(Self { weight: Matrix::Q8(weight), bias, inputs, outputs })
    }

    /// From a row-major `[outputs, inputs]` matrix.
    ///
    /// # Errors
    /// [`Error::Config`] if a size is 0 or a length does not match.
    pub fn new(weight: &[f32], bias: Option<Vec<f32>>, inputs: usize, outputs: usize) -> Result<Self> {
        if inputs == 0 || outputs == 0 || weight.len() != inputs * outputs || bias.as_ref().is_some_and(|b| b.len() != outputs) {
            return Err(Error::Config(format!("a {outputs}×{inputs} layer with {} weights and {:?} biases", weight.len(), bias.map(|b| b.len()))));
        }
        let wide = outputs.next_multiple_of(PANEL);
        let mut panels = vec![0.0f32; wide * inputs];
        for (o, row) in weight.chunks_exact(inputs).enumerate() {
            let panel = &mut panels[o / PANEL * inputs * PANEL..][..inputs * PANEL];
            panel.iter_mut().skip(o % PANEL).step_by(PANEL).zip(row).for_each(|(p, &w)| *p = w);
        }
        let mut bias = bias.unwrap_or_default();
        bias.resize(wide, 0.0);
        Ok(Self { weight: Matrix::Panels(panels), bias, inputs, outputs })
    }

    /// Values per input row.
    pub fn inputs(&self) -> usize {
        self.inputs
    }

    /// Values per output row.
    pub fn outputs(&self) -> usize {
        self.outputs
    }

    /// The rows `y` of a Q8 layer for the rows `x`; a row's bits do not depend on the others. Rows with a value that
    /// is not finite cannot be quantised: their group becomes NaN.
    fn apply_q8(&self, w: &Q8Matrix, x: &[f32], y: &mut [f32]) {
        let rows = y.len() / self.outputs;
        let (mut quants, mut scales, mut columns) = (Vec::new(), Vec::new(), vec![f32::NAN; y.len()]);
        if quantize_q8(x, &mut quants, &mut scales).is_ok() {
            w.matvec_rows_multi(0, &quants, &scales, &mut columns).expect("the sizes were checked");
        }
        for (o, (column, bias)) in columns.chunks_exact(rows).zip(&self.bias).enumerate() {
            y[o..].iter_mut().step_by(self.outputs).zip(column).for_each(|(y, v)| *y = v + bias);
        }
    }

    /// `tile = [rows][16]` outputs of panel `p` for the rows `x`.
    fn panel(&self, weight: &[f32], p: usize, x: &[f32], tile: &mut [f32]) {
        tile.chunks_exact_mut(PANEL).for_each(|row| row.copy_from_slice(&self.bias[p * PANEL..][..PANEL]));
        let len = self.inputs * PANEL;
        gemm_serial(x, &weight[p * len..][..len], tile, self.inputs, PANEL);
    }

    /// Copies panel `p`'s `tile` into the output rows `y`.
    fn place(&self, p: usize, tile: &[f32], y: &mut [f32]) {
        let columns = p * PANEL..self.outputs.min((p + 1) * PANEL);
        for (y, row) in y.chunks_exact_mut(self.outputs).zip(tile.chunks_exact(PANEL)) {
            y[columns.clone()].copy_from_slice(&row[..columns.len()]);
        }
    }

    /// Applies the layer to every row of `x`. A row's result does not depend on the other rows or the threads.
    ///
    /// # Panics
    /// If `x` is not a whole number of rows.
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        assert!(x.len().is_multiple_of(self.inputs), "{} values are not rows of {}", x.len(), self.inputs);
        let rows = x.len() / self.inputs;
        let panels = self.outputs.div_ceil(PANEL);
        let mut y = vec![0.0f32; rows * self.outputs];
        if rows == 0 {
            return y;
        }
        let weight = match &self.weight {
            Matrix::Panels(weight) => weight,
            Matrix::Q8(w) => {
                parallel::for_each_chunk(&mut y, Q8_GROUP * self.outputs, |i, y| {
                    self.apply_q8(w, &x[i * Q8_GROUP * self.inputs..][..y.len() / self.outputs * self.inputs], y);
                });
                return y;
            }
        };
        let small = x.len() * self.outputs < MIN_PARALLEL_WORK;
        if small || rows >= 2 * GROUP {
            // a group of rows per task
            let group = if small { rows } else { GROUP };
            parallel::for_each_chunk(&mut y, group * self.outputs, |i, y| {
                let x = &x[i * group * self.inputs..][..y.len() / self.outputs * self.inputs];
                let mut tile = vec![0.0f32; y.len() / self.outputs * PANEL];
                for p in 0..panels {
                    self.panel(weight, p, x, &mut tile);
                    self.place(p, &tile, y);
                }
            });
        } else {
            // a few panels per task, all rows
            const TOGETHER: usize = 8;
            let size = rows * PANEL;
            let mut tiles = vec![0.0f32; panels * size];
            parallel::for_each_chunk(&mut tiles, TOGETHER * size, |i, tiles| {
                tiles.chunks_exact_mut(size).enumerate().for_each(|(j, tile)| self.panel(weight, i * TOGETHER + j, x, tile));
            });
            tiles.chunks_exact(size).enumerate().for_each(|(p, tile)| self.place(p, tile, &mut y));
        }
        y
    }
}

/// `x[i] = f(x[i])` across threads.
pub(crate) fn map(x: &mut [f32], f: impl Fn(f32) -> f32 + Sync) {
    parallel::for_each_chunk(x, CHUNK, |_, x| x.iter_mut().for_each(|v| *v = f(*v)));
}

/// `x[i] = f(x[i], y[i])` across threads.
pub(crate) fn zip(x: &mut [f32], y: &[f32], f: impl Fn(f32, f32) -> f32 + Sync) {
    parallel::for_each_chunk(x, CHUNK, |i, x| x.iter_mut().zip(&y[i * CHUNK..]).for_each(|(v, &w)| *v = f(*v, w)));
}

/// `f(t, row)` for every row of `y`, a few rows per task.
pub(crate) fn for_each_row(y: &mut [f32], width: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let rows = CHUNK.div_ceil(width);
    parallel::for_each_chunk(y, rows * width, |i, y| y.chunks_exact_mut(width).enumerate().for_each(|(t, row)| f(i * rows + t, row)));
}

/// RMSNorm: every row `x · scale / sqrt(mean(x²) + eps²)`.
pub fn rms_norm(x: &[f32], width: usize, scale: f32, eps: f32) -> Vec<f32> {
    let mut y = x.to_vec();
    for_each_row(&mut y, width, |_, row| {
        let g = f64::from(scale) / (mean_square(row) + f64::from(eps).powi(2)).sqrt();
        row.iter_mut().for_each(|v| *v *= g as f32);
    });
    y
}

/// The mean of the squares.
pub(crate) fn mean_square(x: &[f32]) -> f64 {
    x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64
}

/// Causal depthwise convolution: `y[t, c] = Σ_k x[t − K + 1 + k, c] · w[c, k]`, zeros before the start.
pub fn causal_depthwise(x: &[f32], weight: &[f32], channels: usize, kernel: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; x.len()];
    // [k][c], so that the inner loop runs over channels
    let taps: Vec<f32> = (0..kernel).flat_map(|k| (0..channels).map(move |c| weight[c * kernel + k])).collect();
    for_each_row(&mut y, channels, |t, out| {
        for k in (kernel - 1).saturating_sub(t)..kernel {
            let s = t + k + 1 - kernel;
            let (row, tap) = (&x[s * channels..(s + 1) * channels], &taps[k * channels..(k + 1) * channels]);
            out.iter_mut().zip(row).zip(tap).for_each(|((o, a), b)| *o += a * b);
        }
    });
    y
}

/// `y[t] += weights · mean(x[0..=t])`, channel by channel.
pub fn add_cumulative_mean(y: &mut [f32], x: &[f32], weights: &[f32]) {
    let mut sum = vec![0.0f64; weights.len()];
    for (t, (out, row)) in y.chunks_exact_mut(weights.len()).zip(x.chunks_exact(weights.len())).enumerate() {
        for (((o, v), s), w) in out.iter_mut().zip(row).zip(&mut sum).zip(weights) {
            *s += f64::from(*v);
            *o += (*s / (t + 1) as f64 * f64::from(*w)) as f32;
        }
    }
}

/// Splits rows of `Σ widths` into one matrix per width.
pub(crate) fn split_columns<const N: usize>(x: &[f32], widths: [usize; N]) -> [Vec<f32>; N] {
    let total: usize = widths.iter().sum();
    let mut start = 0;
    widths.map(|w| {
        let s = start;
        start += w;
        let mut y = vec![0.0f32; x.len() / total * w];
        for_each_row(&mut y, w, |t, row| row.copy_from_slice(&x[t * total + s..][..w]));
        y
    })
}

/// Adds `b` to `a`.
pub(crate) fn add(a: &mut [f32], b: &[f32]) {
    zip(a, b, |x, y| x + y);
}
