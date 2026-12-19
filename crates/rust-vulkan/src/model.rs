//! The Llama model of `rust-gpt` on a Vulkan GPU (stage V3): forward pass, loss and backward
//! pass written out by hand with [`Ops`], as `rust_gpt::Gpt` computes them with autograd
//! (rust-cuda's `GpuModel`, f32 path).
//!
//! The parameters live on the device in `Gpt::parameters()` order and are copied from and
//! back to a CPU [`Gpt`], so checkpoints stay `rust-gpt`'s. Gradients accumulate (`+=`) until
//! [`GpuModel::zero_grad`], which makes gradient accumulation free. Activations of every
//! layer are kept for the backward pass; they are allocated for one `(batch, t)` shape and
//! reallocated when it changes. A training step (forward, loss and backward) is recorded
//! into one batch of dispatches and submitted once.
//!
//! Dense pre-norm Llama models only (no mixture of experts). Dropout uses rust-cuda's
//! counter-based masks ([`Ops::dropout`]) at the same places with the same seeds, so both GPU
//! models drop the same elements; the CPU draws its masks differently: with dropout the CPU
//! and GPU runs differ (each is correct), without it they agree to rounding.

use std::time::Duration;

use crate::error::{Error, Result};
use crate::kernel::Commands;
use crate::ops::{Gemm, Ops, RopeTables, Targets, Tokens};
use crate::{Buffer, Device};
use rust_gpt::dataset::IGNORE;
use rust_gpt::model::{Architecture, Gpt, GptConfig, NormPosition, ROPE_THETA};
use rust_grad::nn::{Module, Rope};
use rust_math::Tensor;

/// RMSNorm epsilon of `rust_grad::nn::RmsNorm`.
const RMS_EPS: f32 = 1e-5;

type Buf = Buffer<f32>;

/// Parameter indices of one block.
#[derive(Debug, Clone, Copy)]
struct LayerParams {
    ln1: usize,
    wq: usize,
    wk: usize,
    wv: usize,
    wo: usize,
    ln2: usize,
    gate: usize,
    up: usize,
    down: usize,
}

/// What one block keeps for its backward pass. `q`, `k`, `v` are in `[b, h, t, hd]` (q and k
/// rotated), `p` holds the attention probabilities `[b, h, t, t]`, `o` is the merged
/// attention output (input of `wo`).
struct LayerActs {
    x: Buf,
    rstd1: Buf,
    xn1: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    p: Buf,
    /// The probabilities after dropout (training with dropout only).
    pd: Option<Buf>,
    o: Buf,
    xm: Buf,
    rstd2: Buf,
    xn2: Buf,
    g: Buf,
    u: Buf,
    h: Buf,
}

/// Activations and scratch for one `(batch, t)` shape.
struct Acts {
    b: usize,
    t: usize,
    dropout: bool,
    layers: Vec<LayerActs>,
    x_out: Buf,
    rstd_f: Buf,
    xf: Buf,
    logits: Buf,
    losses: Buf,
    tmp: Buf,
    tmp2: Buf,
    dx: Buf,
    dy: Buf,
    dz: Buf,
    dqh: Buf,
    dkh: Buf,
    dvh: Buf,
    ds: Buf,
    dh: Buf,
    dg: Buf,
    du: Buf,
}

/// A dense pre-norm Llama `Gpt` (RoPE, RMSNorm, SwiGLU, no biases) on a Vulkan device.
pub struct GpuModel {
    ops: Ops,
    config: GptConfig,
    ffn: usize,
    shapes: Vec<Vec<usize>>,
    params: Vec<Buf>,
    grads: Vec<Buf>,
    layers: Vec<LayerParams>,
    rope: RopeTables,
    acts: Option<Acts>,
    training: bool,
    tokens: Option<Tokens>,
    targets: Option<Targets>,
    /// Whether the activations hold a forward pass whose backward pass is pending.
    ready: bool,
    /// Dropout seed of the last forward pass (the backward pass reuses its masks).
    seed: u64,
    /// GPU time of the last submitted batch.
    gpu_time: Duration,
}

/// The mask seed of dropout site `site` in a forward pass with seed `base` (as rust-cuda).
fn site_seed(base: u64, site: usize) -> u64 {
    base.wrapping_add((site as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

/// `Error::Config` from a `rust-math`/`rust-gpt` error.
fn config_error(e: impl std::fmt::Display) -> Error {
    Error::Config(e.to_string())
}

impl GpuModel {
    /// Copies `gpt` (a dense, pre-norm Llama) to `device` and compiles the kernels.
    ///
    /// # Errors
    /// [`Error::Config`] if `gpt` is not a dense pre-norm Llama or its parameters do not have
    /// the expected shapes; the errors of [`Ops::new`], [`Ops::compile_all`] and of uploads.
    pub fn new(device: &Device, gpt: &Gpt<f32>) -> Result<Self> {
        let config = gpt.config().clone();
        if config.arch != Architecture::Llama || config.norm != NormPosition::Pre || config.moe.is_some() {
            return Err(Error::Config("the Vulkan model supports the dense pre-norm Llama architecture only (--arch llama, no experts)".into()));
        }
        let (v, d, f, l) = (config.vocab_size, config.n_embd, config.ffn_hidden(), config.n_layer);
        let mut expected = vec![vec![v, d]];
        let mut layers = Vec::with_capacity(l);
        for _ in 0..l {
            let b = expected.len();
            expected.extend([vec![d], vec![d, d], vec![d, d], vec![d, d], vec![d, d], vec![d], vec![d, f], vec![d, f], vec![f, d]]);
            layers.push(LayerParams { ln1: b, wq: b + 1, wk: b + 2, wv: b + 3, wo: b + 4, ln2: b + 5, gate: b + 6, up: b + 7, down: b + 8 });
        }
        expected.extend([vec![d], vec![d, v]]);
        let cpu = gpt.parameters();
        let shapes: Vec<Vec<usize>> = cpu.iter().map(|p| p.value().layout().dims().to_vec()).collect();
        if shapes != expected {
            return Err(Error::Config(format!("unexpected parameter shapes {shapes:?}")));
        }
        let ops = Ops::new(device)?;
        // training dispatches nearly all of them: compile now, not inside the first step
        ops.compile_all()?;
        let params = cpu.iter().map(|p| device.upload(p.value().as_slice())).collect::<Result<Vec<_>>>()?;
        let grads = expected.iter().map(|s| device.alloc(s.iter().product())).collect::<Result<Vec<_>>>()?;
        let hd = config.head_dim();
        let rope = Rope::<f32>::new(hd, config.block_size, ROPE_THETA).map_err(config_error)?;
        let rope = ops.rope_tables(rope.cos().as_slice(), rope.sin().as_slice(), hd / 2)?;
        Ok(Self { ops, config, ffn: f, shapes: expected, params, grads, layers, rope, acts: None, training: true, tokens: None, targets: None, ready: false, seed: 0, gpu_time: Duration::ZERO })
    }

    /// The model's configuration.
    pub fn config(&self) -> &GptConfig {
        &self.config
    }

    /// The kernels (for the optimiser).
    pub fn ops(&self) -> &Ops {
        &self.ops
    }

    /// Parameters on the device, in `Gpt::parameters()` order.
    pub fn parameters(&self) -> &[Buffer<f32>] {
        &self.params
    }

    /// Accumulated gradients, in parameter order.
    pub fn gradients(&self) -> &[Buffer<f32>] {
        &self.grads
    }

    /// Parameter shapes, in parameter order (as `Gpt::parameters()`).
    pub fn parameter_shapes(&self) -> &[Vec<usize>] {
        &self.shapes
    }

    /// GPU time of the last batch the model submitted (a training step, a loss or logits).
    pub fn last_gpu_time(&self) -> Duration {
        self.gpu_time
    }

    /// Global L2 norm of the accumulated gradients (see [`Ops::sum_squares`]). Waits for the
    /// device.
    ///
    /// # Errors
    /// [`Error::Vulkan`] if the batch fails.
    pub fn gradient_norm(&self) -> Result<f64> {
        Ok(self.ops.sum_squares(&self.grads.iter().collect::<Vec<_>>())?.sqrt())
    }

    /// Multiplies every gradient by `alpha` (in `f32`, as `Tensor::scale`).
    ///
    /// # Errors
    /// [`Error::Vulkan`] if the batch fails.
    pub fn scale_gradients(&mut self, alpha: f32) -> Result<()> {
        let mut cmd = self.ops.device().commands()?;
        for g in &self.grads {
            self.ops.scale(&mut cmd, g, alpha)?;
        }
        self.gpu_time = cmd.submit()?;
        Ok(())
    }

    /// Sets every gradient to zero.
    ///
    /// # Errors
    /// [`Error::Vulkan`] if the device was lost.
    pub fn zero_grad(&mut self) -> Result<()> {
        self.grads.iter_mut().try_for_each(|g| g.zero())
    }

    /// Overwrites parameter `index` with `values`.
    ///
    /// # Errors
    /// [`Error::Config`] if `index` is out of range or the length differs.
    pub fn set_parameter(&mut self, index: usize, values: &[f32]) -> Result<()> {
        let n = self.params.len();
        self.params.get_mut(index).ok_or_else(|| Error::Config(format!("parameter {index} of {n}")))?.copy_from_host(values)
    }

    /// Copies the parameters into `gpt` (same configuration up to the initialisation seed),
    /// e.g. to save a checkpoint.
    ///
    /// # Errors
    /// [`Error::Config`] if `gpt` has another configuration.
    pub fn copy_to(&self, gpt: &Gpt<f32>) -> Result<()> {
        if (GptConfig { seed: self.config.seed, ..gpt.config().clone() }) != self.config {
            return Err(Error::Config("copy_to: the CPU model has another configuration".into()));
        }
        for (p, buf) in gpt.parameters().iter().zip(&self.params) {
            let shape = p.value().shape().clone();
            p.set_value(Tensor::new(shape, buf.download()?).map_err(config_error)?).map_err(config_error)?;
        }
        Ok(())
    }

    /// Switches between training mode (dropout on) and evaluation mode.
    pub fn set_training(&mut self, training: bool) {
        self.training = training;
    }

    /// Whether the model is in training mode.
    pub fn is_training(&self) -> bool {
        self.training
    }

    fn check_batch(&self, len: usize, batch: usize) -> Result<usize> {
        if batch == 0 || len == 0 || !len.is_multiple_of(batch) {
            return Err(Error::Config(format!("{len} ids cannot form {batch} equal sequences")));
        }
        let t = len / batch;
        if t > self.config.block_size {
            return Err(Error::Config(format!("sequence length {t} must be in 1..={}", self.config.block_size)));
        }
        Ok(t)
    }

    fn ensure_acts(&mut self, b: usize, t: usize) -> Result<()> {
        let dropout = self.training && self.config.dropout > 0.0;
        if self.acts.as_ref().is_some_and(|a| a.b == b && a.t == t && a.dropout == dropout) {
            return Ok(());
        }
        self.acts = None; // free the old shape first
        let dev = self.ops.device().clone();
        let (d, f, v, h) = (self.config.n_embd, self.ffn, self.config.vocab_size, self.config.n_head);
        let n = b * t;
        let z = |len: usize| dev.alloc::<f32>(len);
        let layers = (0..self.config.n_layer)
            .map(|_| {
                Ok(LayerActs {
                    x: z(n * d)?,
                    rstd1: z(n)?,
                    xn1: z(n * d)?,
                    q: z(n * d)?,
                    k: z(n * d)?,
                    v: z(n * d)?,
                    p: z(b * h * t * t)?,
                    pd: if dropout { Some(z(b * h * t * t)?) } else { None },
                    o: z(n * d)?,
                    xm: z(n * d)?,
                    rstd2: z(n)?,
                    xn2: z(n * d)?,
                    g: z(n * f)?,
                    u: z(n * f)?,
                    h: z(n * f)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        self.acts = Some(Acts {
            b,
            t,
            dropout,
            layers,
            x_out: z(n * d)?,
            rstd_f: z(n)?,
            xf: z(n * d)?,
            logits: z(n * v)?,
            losses: z(n)?,
            tmp: z(n * d)?,
            tmp2: z(n * d)?,
            dx: z(n * d)?,
            dy: z(n * d)?,
            dz: z(n * d)?,
            dqh: z(n * d)?,
            dkh: z(n * d)?,
            dvh: z(n * d)?,
            ds: z(b * h * t * t)?,
            dh: z(n * f)?,
            dg: z(n * f)?,
            du: z(n * f)?,
        });
        Ok(())
    }

    /// Uploads `ids` into `slot`, reusing its buffers when the count is the same.
    fn fill(ops: &Ops, slot: &mut Option<Tokens>, ids: &[usize], vocab: usize) -> Result<()> {
        match slot {
            Some(t) if t.len() == ids.len() => ops.refill_tokens(t, ids),
            _ => {
                *slot = None;
                *slot = Some(ops.tokens(ids, vocab)?);
                Ok(())
            }
        }
    }

    /// Records the forward pass up to the final norm (`acts.xf`) for `ids`.
    fn record_forward(&mut self, cmd: &mut Commands, ids: &[usize], batch: usize, seed: u64) -> Result<()> {
        let t = self.check_batch(ids.len(), batch)?;
        Self::fill(&self.ops, &mut self.tokens, ids, self.config.vocab_size)?;
        self.ensure_acts(batch, t)?;
        self.ready = false;
        self.seed = seed;
        let Self { ops, config, ffn, params, layers, rope, acts, tokens, .. } = self;
        let a = acts.as_ref().expect("allocated");
        let (b, d, f, h) = (batch, config.n_embd, *ffn, config.n_head);
        let (n, hd) = (b * t, config.head_dim());
        let dims = [b, t, h, hd];
        let bh = b * h;
        let scale = 1.0 / (hd as f32).sqrt();
        let p_drop = config.dropout as f32;

        ops.embedding(cmd, &params[0], tokens.as_ref().expect("filled"), &a.layers[0].x, d)?;
        if a.dropout {
            ops.dropout(cmd, &a.layers[0].x, &a.layers[0].x, p_drop, site_seed(seed, 0))?;
        }
        for (li, lp) in layers.iter().enumerate() {
            let la = &a.layers[li];
            ops.rms_norm(cmd, &la.x, &params[lp.ln1], &la.xn1, &la.rstd1, RMS_EPS)?;
            for (w, dst, rotate) in [(lp.wq, &la.q, true), (lp.wk, &la.k, true), (lp.wv, &la.v, false)] {
                ops.gemm(cmd, &Gemm::new(n, d, d), &la.xn1, &params[w], &a.tmp)?;
                if rotate {
                    ops.rope(cmd, &a.tmp, rope, dims, 0, false)?;
                }
                ops.permute_heads(cmd, &a.tmp, dst, dims, true)?;
            }
            ops.gemm(cmd, &Gemm::new(t, t, hd).trans_b().batched(bh), &la.q, &la.k, &la.p)?;
            ops.causal_softmax(cmd, &la.p, t, scale)?;
            if let Some(pd) = &la.pd {
                ops.dropout(cmd, &la.p, pd, p_drop, site_seed(seed, 1 + 3 * li))?;
            }
            ops.gemm(cmd, &Gemm::new(t, hd, t).batched(bh), la.pd.as_ref().unwrap_or(&la.p), &la.v, &a.tmp)?;
            ops.permute_heads(cmd, &a.tmp, &la.o, dims, false)?;
            ops.gemm(cmd, &Gemm::new(n, d, d), &la.o, &params[lp.wo], &a.tmp)?;
            if a.dropout {
                ops.dropout(cmd, &a.tmp, &a.tmp, p_drop, site_seed(seed, 2 + 3 * li))?;
            }
            ops.add(cmd, &la.x, &a.tmp, &la.xm)?;
            ops.rms_norm(cmd, &la.xm, &params[lp.ln2], &la.xn2, &la.rstd2, RMS_EPS)?;
            ops.gemm(cmd, &Gemm::new(n, f, d), &la.xn2, &params[lp.gate], &la.g)?;
            ops.gemm(cmd, &Gemm::new(n, f, d), &la.xn2, &params[lp.up], &la.u)?;
            ops.silu_mul(cmd, &la.g, &la.u, &la.h)?;
            ops.gemm(cmd, &Gemm::new(n, d, f), &la.h, &params[lp.down], &a.tmp)?;
            if a.dropout {
                ops.dropout(cmd, &a.tmp, &a.tmp, p_drop, site_seed(seed, 3 + 3 * li))?;
            }
            let next = a.layers.get(li + 1).map_or(&a.x_out, |l| &l.x);
            ops.add(cmd, &la.xm, &a.tmp, next)?;
        }
        let last = params.len() - 2;
        ops.rms_norm(cmd, &a.x_out, &params[last], &a.xf, &a.rstd_f, RMS_EPS)
    }

    /// Records the forward pass, the logits and the loss: leaves the losses in `acts.losses`
    /// (0 where the target is [`IGNORE`]) and the gradient of their mean over the other
    /// targets, times `grad_scale`, in `acts.logits`.
    fn record_forward_loss(&mut self, cmd: &mut Commands, ids: &[usize], targets: &[usize], batch: usize, grad_scale: f32, seed: u64) -> Result<()> {
        if targets.len() != ids.len() {
            return Err(Error::Config(format!("{} targets for {} inputs", targets.len(), ids.len())));
        }
        match &mut self.targets {
            Some(t) if t.len() == targets.len() => self.ops.refill_targets(t, targets, IGNORE)?,
            slot => {
                *slot = None;
                *slot = Some(self.ops.targets(targets, self.config.vocab_size, IGNORE)?);
            }
        }
        self.record_forward(cmd, ids, batch, seed)?;
        let a = self.acts.as_ref().expect("allocated");
        let (n, d, v) = (ids.len(), self.config.n_embd, self.config.vocab_size);
        self.ops.gemm(cmd, &Gemm::new(n, v, d), &a.xf, &self.params[self.params.len() - 1], &a.logits)?;
        let targets = self.targets.as_ref().expect("filled");
        self.ops.cross_entropy_ignoring(cmd, &a.logits, targets, &a.losses, grad_scale / targets.kept().max(1) as f32)?;
        self.ready = true;
        Ok(())
    }

    /// Records the backward pass of the forward pass just recorded: adds the gradients to
    /// [`GpuModel::gradients`].
    fn record_backward(&mut self, cmd: &mut Commands) -> Result<()> {
        if !std::mem::take(&mut self.ready) {
            return Err(Error::Config("backward needs a forward pass first".into()));
        }
        let Self { ops, config, ffn, params, grads, layers, rope, acts, tokens, seed, .. } = self;
        let seed = *seed;
        let p_drop = config.dropout as f32;
        let a = acts.as_ref().expect("allocated");
        let (b, t, d, f, h) = (a.b, a.t, config.n_embd, *ffn, config.n_head);
        let (n, hd, v) = (b * t, config.head_dim(), config.vocab_size);
        let dims = [b, t, h, hd];
        let bh = b * h;
        let scale = 1.0 / (hd as f32).sqrt();

        // lm_head and the final norm
        let last = params.len() - 2;
        ops.gemm(cmd, &Gemm::new(d, v, n).trans_a().accumulate(), &a.xf, &a.logits, &grads[last + 1])?;
        ops.gemm(cmd, &Gemm::new(n, d, v).trans_b(), &a.logits, &params[last + 1], &a.dy)?;
        ops.rms_norm_backward(cmd, &a.x_out, &params[last], &a.rstd_f, &a.dy, &a.dx, &grads[last], false)?;

        for (li, lp) in layers.iter().enumerate().rev() {
            let la = &a.layers[li];
            // ---- MLP: x_next = xm + dropout(silu(xn2 · gate) ⊙ (xn2 · up) · down); dx is d(x_next)
            if a.dropout {
                ops.dropout(cmd, &a.dx, &a.dz, p_drop, site_seed(seed, 3 + 3 * li))?;
            }
            let dm = if a.dropout { &a.dz } else { &a.dx };
            ops.gemm(cmd, &Gemm::new(f, d, n).trans_a().accumulate(), &la.h, dm, &grads[lp.down])?;
            ops.gemm(cmd, &Gemm::new(n, f, d).trans_b(), dm, &params[lp.down], &a.dh)?;
            ops.silu_mul_backward(cmd, &la.g, &la.u, &a.dh, &a.dg, &a.du)?;
            ops.gemm(cmd, &Gemm::new(d, f, n).trans_a().accumulate(), &la.xn2, &a.dg, &grads[lp.gate])?;
            ops.gemm(cmd, &Gemm::new(d, f, n).trans_a().accumulate(), &la.xn2, &a.du, &grads[lp.up])?;
            ops.gemm(cmd, &Gemm::new(n, d, f).trans_b(), &a.dg, &params[lp.gate], &a.dy)?;
            ops.gemm(cmd, &Gemm::new(n, d, f).trans_b().accumulate(), &a.du, &params[lp.up], &a.dy)?;
            ops.rms_norm_backward(cmd, &la.xm, &params[lp.ln2], &la.rstd2, &a.dy, &a.dx, &grads[lp.ln2], true)?; // d(xm)

            // ---- attention: xm = x + dropout(o · wo), o from dropout(p) · v
            if a.dropout {
                ops.dropout(cmd, &a.dx, &a.dz, p_drop, site_seed(seed, 2 + 3 * li))?;
            }
            let da = if a.dropout { &a.dz } else { &a.dx };
            ops.gemm(cmd, &Gemm::new(d, d, n).trans_a().accumulate(), &la.o, da, &grads[lp.wo])?;
            ops.gemm(cmd, &Gemm::new(n, d, d).trans_b(), da, &params[lp.wo], &a.dy)?;
            ops.permute_heads(cmd, &a.dy, &a.tmp2, dims, true)?; // d(o) in heads
            ops.gemm(cmd, &Gemm::new(t, t, hd).trans_b().batched(bh), &a.tmp2, &la.v, &a.ds)?;
            if a.dropout {
                ops.dropout(cmd, &a.ds, &a.ds, p_drop, site_seed(seed, 1 + 3 * li))?;
            }
            ops.gemm(cmd, &Gemm::new(t, hd, t).trans_a().batched(bh), la.pd.as_ref().unwrap_or(&la.p), &a.tmp2, &a.dvh)?;
            ops.softmax_backward(cmd, &la.p, &a.ds, t, scale)?;
            ops.gemm(cmd, &Gemm::new(t, hd, t).batched(bh), &a.ds, &la.k, &a.dqh)?;
            ops.gemm(cmd, &Gemm::new(t, hd, t).trans_a().batched(bh), &a.ds, &la.q, &a.dkh)?;
            for (heads, w, rotated) in [(&a.dqh, lp.wq, true), (&a.dkh, lp.wk, true), (&a.dvh, lp.wv, false)] {
                ops.permute_heads(cmd, heads, &a.tmp, dims, false)?;
                if rotated {
                    ops.rope(cmd, &a.tmp, rope, dims, 0, true)?;
                }
                ops.gemm(cmd, &Gemm::new(d, d, n).trans_a().accumulate(), &la.xn1, &a.tmp, &grads[w])?;
                let g = if w == lp.wq { Gemm::new(n, d, d).trans_b() } else { Gemm::new(n, d, d).trans_b().accumulate() };
                ops.gemm(cmd, &g, &a.tmp, &params[w], &a.dy)?;
            }
            ops.rms_norm_backward(cmd, &la.x, &params[lp.ln1], &la.rstd1, &a.dy, &a.dx, &grads[lp.ln1], true)?; // d(x)
        }
        if a.dropout {
            ops.dropout(cmd, &a.dx, &a.dx, p_drop, site_seed(seed, 0))?;
        }
        ops.embedding_backward(cmd, &a.dx, tokens.as_ref().expect("set by the forward pass"), &grads[0], d)
    }

    /// Submits `cmd` and returns the mean of the losses it computed over the targets that are
    /// not skipped (0 if all are).
    fn submit_for_loss(&mut self, cmd: Commands) -> Result<f64> {
        self.gpu_time = cmd.submit()?;
        let losses = self.acts.as_ref().expect("allocated").losses.download()?;
        Ok(losses.iter().map(|&l| l as f64).sum::<f64>() / self.targets.as_ref().map_or(1, |t| t.kept().max(1)) as f64)
    }

    /// One training step's work: the forward pass, the mean cross-entropy of `targets` (one
    /// per id; those equal to [`IGNORE`] are skipped and the mean runs over the others, as in
    /// `Gpt::loss`) and its gradient times `grad_scale`, added to [`GpuModel::gradients`]. `ids`
    /// holds `batch` sequences of equal length; `seed` draws the dropout masks (training mode
    /// only). Returns the mean loss; waits for the device.
    ///
    /// # Errors
    /// [`Error::Config`] if the lengths do not match, the sequences are longer than
    /// `block_size`, or an id (an input, or a target other than [`IGNORE`]) is outside the
    /// vocabulary; [`Error::Vulkan`] if the batch fails.
    pub fn forward_backward(&mut self, ids: &[usize], targets: &[usize], batch: usize, grad_scale: f32, seed: u64) -> Result<f64> {
        let mut cmd = self.ops.device().commands()?;
        self.record_forward_loss(&mut cmd, ids, targets, batch, grad_scale, seed)?;
        self.record_backward(&mut cmd)?;
        self.submit_for_loss(cmd)
    }

    /// Mean cross-entropy without gradients (dropout in training mode, with seed 0).
    ///
    /// # Errors
    /// As [`GpuModel::forward_backward`].
    pub fn loss(&mut self, ids: &[usize], targets: &[usize], batch: usize) -> Result<f64> {
        let mut cmd = self.ops.device().commands()?;
        self.record_forward_loss(&mut cmd, ids, targets, batch, 0.0, 0)?;
        self.ready = false;
        self.submit_for_loss(cmd)
    }

    /// The logits `[ids.len(), vocab]` of `ids` (`batch` sequences of equal length), in
    /// evaluation mode (no dropout).
    ///
    /// # Errors
    /// As [`GpuModel::forward_backward`].
    pub fn logits(&mut self, ids: &[usize], batch: usize) -> Result<Vec<f32>> {
        let mut cmd = self.ops.device().commands()?;
        let was = std::mem::replace(&mut self.training, false);
        let recorded = self.record_forward(&mut cmd, ids, batch, 0);
        self.training = was;
        recorded?;
        let a = self.acts.as_ref().expect("allocated");
        let (n, d, v) = (ids.len(), self.config.n_embd, self.config.vocab_size);
        self.ops.gemm(&mut cmd, &Gemm::new(n, v, d), &a.xf, &self.params[self.params.len() - 1], &a.logits)?;
        self.gpu_time = cmd.submit()?;
        a.logits.download()
    }
}

impl std::fmt::Debug for GpuModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuModel").field("config", &self.config).field("parameters", &self.params.len()).finish()
    }
}
