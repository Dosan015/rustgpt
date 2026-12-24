//! The Llama model of `rust-gpt` on the GPU (stage G3): forward pass, loss and backward
//! pass written out by hand with [`Ops`], as `rust_gpt::Gpt` computes them with autograd.
//!
//! The parameters live on the device in `Gpt::parameters()` order and are copied from and
//! back to a CPU [`Gpt`], so checkpoints stay `rust-gpt`'s. Gradients accumulate (`+=`) until
//! [`GpuModel::zero_grad`], which makes gradient accumulation free. Activations of every
//! layer are kept for the backward pass; they are allocated for one `(batch, t)` shape and
//! reallocated when it changes.
//!
//! Dropout uses the GPU's counter-based masks, not the CPU generator: with dropout the
//! two models differ (each is correct), without it they agree to rounding.
//!
//! With bf16 products and the fused attention (G7, [`GpuModel::uses_bf16_activations`]) the
//! activations that feed matrix products are stored in bf16 and multiplied against bf16
//! copies of the weights (rounded again whenever the parameters change); the residual
//! stream, the parameters, their gradients and the optimiser stay f32.
//!
//! With FP8 (A2.2, [`GpuModel::set_fp8`], on top of the bf16 path) the forward products and
//! the input-gradient products of the blocks run on the FP8 tensor cores ([`Ops::gemm_fp8`]):
//! the activation or gradient operand in e4m3 with one scale per row and 64 columns
//! ([`Ops::fp8_quantize_groups`]), the weight in e4m3 with one scale per matrix (two copies
//! made from the bf16 copies, `Wᵀ` for the forward pass and `W` for the input gradient). The
//! weight gradients, the attention and the `lm_head` stay bf16.

use crate::buffer::DeviceBuffer;
use crate::device::Device;
use crate::driver::Bf16;
use crate::error::{Error, Result};
use crate::fp8::{Fp8Format, GroupScales};
use crate::ops::{Epilogue, Fp8Operand, Fp8Scale, Gemm, MoeRouting, Ops, RmsBackward, RopeTables, Tokens, FP8_SCALE_LEN};
use rust_gpt::dataset::IGNORE;
use rust_gpt::model::{Architecture, Gpt, GptConfig, MoeConfig, NormPosition, ROPE_THETA};
use rust_grad::nn::{Module, Rope};
use rust_math::Tensor;

/// RMSNorm epsilon of `rust_grad::nn::RmsNorm`.
const RMS_EPS: f32 = 1e-5;

type Buf = DeviceBuffer<f32>;

/// Called by the backward pass when a gradient bucket is queued: `(bucket, ops, gradients)`.
pub(crate) type BucketDone<'a> = dyn FnMut(usize, &Ops, &mut [Buf]) -> Result<()> + 'a;
type B16 = DeviceBuffer<Bf16>;
type U8 = DeviceBuffer<u8>;

/// The FP8 format of every FP8 operand (activations, gradients and weights alike: the
/// fine-grained scales give gradients the range e5m2 would).
const FP8: Fp8Format = Fp8Format::E4M3;

/// The FP8 copies of a weight matrix `W` (`[in, out]`), with one scale `[q, 1 / q, amax]`.
struct Fp8Weight {
    /// `Wᵀ` (`[out, in]`): B of the forward product `x · W`.
    forward: U8,
    /// `W`: B of the input gradient `dy · Wᵀ`.
    backward: U8,
    scale: Buf,
}

impl Fp8Weight {
    fn forward(&self) -> Fp8Operand<'_> {
        Fp8Operand { data: &self.forward, format: FP8, scale: Fp8Scale::Tensor(&self.scale) }
    }

    fn backward(&self) -> Fp8Operand<'_> {
        Fp8Operand { data: &self.backward, format: FP8, scale: Fp8Scale::Tensor(&self.scale) }
    }
}

/// An activation or gradient quantised in 1 × 64 groups: codes and factors for one width.
struct Fp8Rows {
    codes: U8,
    scales: U8,
    cols: usize,
}

impl Fp8Rows {
    fn new(device: &Device, rows: usize, cols: usize) -> Result<Self> {
        Ok(Self { codes: device.alloc(rows * cols)?, scales: device.alloc(GroupScales { rows, cols }.len())?, cols })
    }

    /// Quantises `x` (rows of `self.cols`) and returns it as the A operand of a product.
    fn quantize<'a>(&'a mut self, ops: &Ops, x: &B16) -> Result<Fp8Operand<'a>> {
        ops.fp8_quantize_groups(x, self.cols, FP8, &mut self.codes, &mut self.scales)?;
        Ok(Fp8Operand { data: &self.codes, format: FP8, scale: Fp8Scale::Groups(&self.scales) })
    }
}

/// Quantisation scratch of the FP8 path, one per operand width (reused by every layer).
struct Fp8Acts {
    d: Fp8Rows,
    ffn: Fp8Rows,
    qkv: Fp8Rows,
}

/// Parameter indices of one block, in `Gpt::parameters()` order. In a mixture of experts
/// `router` is set and `gate`, `up`, `down` are the first expert's (see [`LayerParams::expert`]).
#[derive(Debug, Clone, Copy)]
struct LayerParams {
    ln1: usize,
    wq: usize,
    wk: usize,
    wv: usize,
    wo: usize,
    ln2: usize,
    router: Option<usize>,
    gate: usize,
    up: usize,
    down: usize,
    /// `gate` of the shared expert (`up` and `proj` follow), after the routed experts.
    shared: Option<usize>,
    /// One past the block's last parameter.
    end: usize,
}

impl LayerParams {
    /// `(gate, up, proj)` of expert `e`.
    fn expert(&self, e: usize) -> (usize, usize, usize) {
        (self.gate + 3 * e, self.up + 3 * e, self.down + 3 * e)
    }

    /// One past the routed experts' last parameter.
    fn experts_end(&self) -> usize {
        self.shared.unwrap_or(self.end)
    }
}

/// The shared expert's activations (`[n, shared]`, one row per token) or their gradients.
struct SharedMlp<B> {
    g: B,
    u: B,
    h: B,
}

/// What a mixture-of-experts block keeps besides [`LayerActs`] (whose `g`, `u`, `h` are then
/// `[n·top_k, hidden]`, grouped by expert as `xg`).
struct MoeActs {
    /// The router's probabilities `[n, experts]` (softmax of its logits).
    probs: Buf,
    routing: MoeRouting,
    /// The experts' inputs `[n·top_k, d]`, grouped by expert.
    xg: Buf,
    /// The experts' outputs, likewise.
    yg: Buf,
    /// Gradient of the load-balancing loss for every router probability of expert `e`.
    aux: Buf,
    /// `(first row, rows)` of every expert's block (from the forward pass's routing).
    blocks: Vec<(usize, usize)>,
    /// The shared expert's activations.
    shared: Option<SharedMlp<Buf>>,
}

/// Backward scratch of the mixture-of-experts blocks.
struct MoeScratch {
    dyg: Buf,
    dh: Buf,
    dxg: Buf,
    dw: Buf,
    dlogits: Buf,
    /// The shared expert's `dg`, `du` (and `h` unused).
    shared: Option<SharedMlp<Buf>>,
}

/// What one block keeps for its backward pass. `q`, `k`, `v` are in `[b, h, t, hd]` (q and
/// k rotated); `o` is the merged attention output (input of `wo`). The unfused attention
/// keeps the probabilities `p` (and `pd` after dropout); the fused one keeps only the row
/// log-sum-exp `lse`, and its `q`, `k`, `v` stay in the projections' `[b, t, h, hd]` layout.
struct LayerActs {
    x: Buf,
    rstd1: Buf,
    xn1: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    p: Option<Buf>,
    pd: Option<Buf>,
    lse: Option<Buf>,
    o: Buf,
    xm: Buf,
    rstd2: Buf,
    xn2: Buf,
    g: Buf,
    u: Buf,
    h: Buf,
    moe: Option<MoeActs>,
}

/// Activations and scratch for one `(batch, t)` shape.
struct Acts {
    b: usize,
    t: usize,
    dropout: bool,
    /// Fused attention (bf16 products, head size 64).
    flash: bool,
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
    /// Unfused: gradient of the scores. Fused: `delta` per row (`[b·h·t]`).
    ds: Buf,
    dg: Buf,
    du: Buf,
    moe: Option<MoeScratch>,
}

/// What one block keeps in the bf16 path: the residual stream (`x`, `xm`) stays f32,
/// everything else is bf16. `qkv` is `[b, t, 3·d]` (one product with the q, k and v weights
/// side by side; q and k rotated), `o` is `[b, t, h, hd]`.
struct FastLayer {
    x: Buf,
    rstd1: Buf,
    xn1: B16,
    qkv: B16,
    lse: Buf,
    o: B16,
    xm: Buf,
    rstd2: Buf,
    xn2: B16,
    /// `[rows, width]` of the MLP: one row per token, or per routing slot of a mixture of
    /// experts (grouped by expert, as `FastMoe::xg`).
    g: B16,
    u: B16,
    h: B16,
    moe: Option<FastMoe>,
}

/// What a mixture-of-experts block keeps on the bf16 path. The router runs in f32 on an f32
/// copy of the normalised input (its product is tiny, and its width need not be a multiple
/// of 8); the experts' products are bf16.
struct FastMoe {
    /// The normalised input in f32 (the router's input).
    xn2: Buf,
    /// The router's probabilities `[n, experts]`.
    probs: Buf,
    routing: MoeRouting,
    /// The experts' inputs `[n·top_k, d]`, grouped by expert.
    xg: B16,
    /// The experts' outputs, likewise.
    yg: Buf,
    /// Gradient of the load-balancing loss for every router probability of expert `e`.
    aux: Buf,
    /// The shared expert's activations.
    shared: Option<SharedMlp<B16>>,
}

/// Backward scratch of the mixture-of-experts blocks on the bf16 path.
struct FastMoeScratch {
    dyg: B16,
    dxg: Buf,
    dw: Buf,
    dlogits: Buf,
    /// The shared expert's `dg`, `du` (and `h` unused).
    shared: Option<SharedMlp<B16>>,
}

/// Activations and scratch of the bf16 path for one `(batch, t)` shape.
struct FastActs {
    b: usize,
    t: usize,
    dropout: bool,
    layers: Vec<FastLayer>,
    x_out: Buf,
    rstd_f: Buf,
    xf: B16,
    /// Logits, then (after the loss) their gradient.
    logits: B16,
    losses: Buf,
    dx: Buf,
    dy: Buf,
    /// dropout(dx) as a product operand.
    dz: B16,
    d_o: B16,
    dqkv: B16,
    delta: Buf,
    dg: B16,
    du: B16,
    /// With FP8 products.
    fp8: Option<Fp8Acts>,
    moe: Option<FastMoeScratch>,
}

/// A Llama `Gpt` (pre-norm, RoPE, RMSNorm, SwiGLU, no biases) on the GPU.
pub struct GpuModel {
    ops: Ops,
    config: GptConfig,
    ffn: usize,
    /// The mixture of experts in place of every MLP (`config.moe`).
    moe: Option<MoeConfig>,
    /// Every MoE layer's routing biases (`rust_gpt::transformer::top_k_biased`), on the device
    /// and on the host.
    expert_biases: Vec<Buf>,
    expert_biases_host: Vec<Vec<f32>>,
    /// Every MoE layer's routing slots per expert of the training-mode forward passes since
    /// the last [`GpuModel::take_expert_loads`].
    expert_loads: Vec<DeviceBuffer<i32>>,
    shapes: Vec<Vec<usize>>,
    params: Vec<Buf>,
    grads: Vec<Buf>,
    layers: Vec<LayerParams>,
    rope: RopeTables,
    acts: Option<Acts>,
    /// Activations of the bf16 path ([`GpuModel::uses_bf16_activations`]).
    fast: Option<FastActs>,
    /// bf16 copies of the weight matrices (`None` for the embedding, the norms and `wk`,
    /// `wv`: the copy at `wq` is `[d, 3·d]`, the three matrices side by side).
    weights16: Vec<Option<B16>>,
    /// Whether `weights16` may differ from the parameters.
    weights16_stale: bool,
    /// FP8 copies of the block matrices (made with `weights16`; `wq`'s is packed like it).
    weights8: Vec<Option<Fp8Weight>>,
    training: bool,
    /// Dropout seed of the last forward pass (the backward pass reuses its masks).
    seed: u64,
    tokens: Option<Tokens>,
    targets: Option<Tokens>,
    /// Whether the activations hold a forward pass with gradients pending.
    ready: bool,
    /// Whether `acts.losses` holds the losses of a forward pass not yet read.
    pending_loss: bool,
    /// Products on the bf16 tensor cores.
    bf16: bool,
    /// Fused attention allowed (with bf16 and head size 64).
    fused: bool,
    /// FP8 products requested ([`GpuModel::set_fp8`]).
    fp8: bool,
}

/// The model's products, on the tensor cores when `bf16` is set.
struct Mm<'a> {
    ops: &'a Ops,
    bf16: bool,
}

impl Mm<'_> {
    fn gemm(&self, g: &Gemm, a: &Buf, b: &Buf, c: &mut Buf) -> Result<()> {
        self.ops.gemm(&g.with_bf16(self.bf16), a, b, c)
    }

    fn gemm_with(&self, g: &Gemm, a: &Buf, b: &Buf, c: &mut Buf, ep: Epilogue<'_>) -> Result<()> {
        self.ops.gemm_with(&g.with_bf16(self.bf16), a, b, c, ep)
    }
}

fn site_seed(base: u64, site: usize) -> u64 {
    base.wrapping_add((site as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

impl GpuModel {
    /// Copies `gpt` (a Llama, pre-norm model) to `device` and compiles the kernels.
    ///
    /// # Errors
    /// `Error::Config` if `gpt` is not a pre-norm Llama or its parameters do not have the
    /// expected shapes; the errors of [`Ops::new`] and of uploads.
    pub fn new(device: &Device, gpt: &Gpt<f32>) -> Result<Self> {
        let config = gpt.config().clone();
        if config.arch != Architecture::Llama || config.norm != NormPosition::Pre {
            return Err(Error::Config("the GPU model supports the pre-norm Llama architecture only (--arch llama)".into()));
        }
        let (v, d, f, l) = (config.vocab_size, config.n_embd, config.ffn_hidden(), config.n_layer);
        let moe = config.moe;
        let mut expected = vec![vec![v, d]];
        let mut layers = Vec::with_capacity(l);
        for _ in 0..l {
            let b = expected.len();
            expected.extend([vec![d], vec![d, d], vec![d, d], vec![d, d], vec![d, d], vec![d]]);
            let router = moe.map(|m| {
                expected.push(vec![d, m.experts]);
                b + 6
            });
            let first = expected.len();
            match moe {
                None => expected.extend([vec![d, f], vec![d, f], vec![f, d]]),
                Some(m) => (0..m.experts).for_each(|_| expected.extend([vec![d, m.hidden], vec![d, m.hidden], vec![m.hidden, d]])),
            }
            let shared = moe.filter(|m| m.shared > 0).map(|m| {
                expected.extend([vec![d, m.shared], vec![d, m.shared], vec![m.shared, d]]);
                expected.len() - 3
            });
            layers.push(LayerParams { ln1: b, wq: b + 1, wk: b + 2, wv: b + 3, wo: b + 4, ln2: b + 5, router, gate: first, up: first + 1, down: first + 2, shared, end: expected.len() });
        }
        expected.extend([vec![d], vec![d, v]]);
        let cpu = gpt.parameters();
        let shapes: Vec<Vec<usize>> = cpu.iter().map(|p| p.value().layout().dims().to_vec()).collect();
        if shapes != expected {
            return Err(Error::Config(format!("unexpected parameter shapes {shapes:?}")));
        }
        let ops = Ops::new(device)?;
        let params = cpu.iter().map(|p| device.upload(p.value().as_slice())).collect::<Result<Vec<_>>>()?;
        let grads = expected.iter().map(|s| device.alloc(s.iter().product())).collect::<Result<Vec<_>>>()?;
        let hd = config.head_dim();
        let rope = Rope::<f32>::new(hd, config.block_size, ROPE_THETA).map_err(|e| Error::Config(e.to_string()))?;
        let rope = ops.rope_tables(rope.cos().as_slice(), rope.sin().as_slice(), hd / 2)?;
        let expert_biases_host = gpt.expert_biases();
        let expert_biases = expert_biases_host.iter().map(|b| device.upload(b)).collect::<Result<Vec<_>>>()?;
        let expert_loads = expert_biases_host.iter().map(|b| device.alloc::<i32>(b.len())).collect::<Result<Vec<_>>>()?;
        Ok(Self { ops, config, ffn: f, moe, expert_biases, expert_biases_host, expert_loads, shapes: expected, params, grads, layers, rope, acts: None, fast: None, weights16: Vec::new(), weights16_stale: true, weights8: Vec::new(), training: true, seed: 0, tokens: None, targets: None, ready: false, pending_loss: false, bf16: false, fused: true, fp8: false })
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
    pub fn parameters(&self) -> &[Buf] {
        &self.params
    }

    /// The kernels, the parameters (mutably) and their gradients, for the optimiser.
    pub fn parameters_and_gradients(&mut self) -> (&Ops, &mut [Buf], &[Buf]) {
        self.weights16_stale = true;
        (&self.ops, &mut self.params, &self.grads)
    }

    pub(crate) fn ops_and_gradients(&mut self) -> (&Ops, &mut [Buf]) {
        (&self.ops, &mut self.grads)
    }

    /// Parameter shapes, in parameter order (as `Gpt::parameters()`).
    pub fn parameter_shapes(&self) -> &[Vec<usize>] {
        &self.shapes
    }

    /// Global L2 norm of the accumulated gradients (sums in `f64`, as
    /// `rust_grad::optim::clip_grad_norm`). Waits for the device.
    ///
    /// # Errors
    /// `Error::Driver` if a launch or the copy fails.
    pub fn gradient_norm(&self) -> Result<f64> {
        Ok(self.ops.sum_squares(&self.grads.iter().collect::<Vec<_>>())?.sqrt())
    }

    /// Multiplies every gradient by `alpha` (in `f32`, as `Tensor::scale`).
    ///
    /// # Errors
    /// `Error::Driver` if a launch fails.
    pub fn scale_gradients(&mut self, alpha: f32) -> Result<()> {
        let Self { ops, grads, .. } = self;
        grads.iter_mut().try_for_each(|g| ops.scale(g, alpha))
    }

    /// Accumulated gradients, in parameter order.
    pub fn gradients(&self) -> &[Buf] {
        &self.grads
    }

    /// Overwrites parameter `index` with `values`.
    ///
    /// # Errors
    /// `Error::Config` if `index` is out of range or the length differs; `Error::Driver` if
    /// the copy fails.
    pub fn set_parameter(&mut self, index: usize, values: &[f32]) -> Result<()> {
        let n = self.params.len();
        self.weights16_stale = true;
        self.params.get_mut(index).ok_or_else(|| Error::Config(format!("parameter {index} of {n}")))?.copy_from_host(values)
    }

    /// Copies the parameters into `gpt` (same configuration up to the initialisation
    /// seed), e.g. to save a checkpoint.
    ///
    /// # Errors
    /// `Error::Config` if `gpt` has another configuration; `Error::Driver` if a copy fails.
    pub fn copy_to(&self, gpt: &Gpt<f32>) -> Result<()> {
        if (GptConfig { seed: self.config.seed, ..gpt.config().clone() }) != self.config {
            return Err(Error::Config("copy_to: the CPU model has another configuration".into()));
        }
        for (p, buf) in gpt.parameters().iter().zip(&self.params) {
            let shape = p.value().shape().clone();
            p.set_value(Tensor::new(shape, buf.download()?).map_err(|e| Error::Config(e.to_string()))?).map_err(|e| Error::Config(e.to_string()))?;
        }
        gpt.set_expert_biases(&self.expert_biases_host).map_err(|e| Error::Config(e.to_string()))
    }

    /// Every MoE layer's routing biases (empty for a dense model).
    pub fn expert_biases(&self) -> &[Vec<f32>] {
        &self.expert_biases_host
    }

    /// Sets every MoE layer's routing biases (`rust_gpt::model::Gpt::set_expert_biases`).
    ///
    /// # Errors
    /// `Error::Config` unless there is one list of finite biases per layer and expert;
    /// `Error::Driver` if a copy fails.
    pub fn set_expert_biases(&mut self, biases: &[Vec<f32>]) -> Result<()> {
        let experts = self.moe.map_or(0, |m| m.experts);
        if biases.len() != self.expert_biases.len() || !biases.iter().all(|b| b.len() == experts && b.iter().all(|v| v.is_finite())) {
            return Err(Error::Config(format!("{} layers of {experts} finite routing biases expected", self.expert_biases.len())));
        }
        for (dev, b) in self.expert_biases.iter_mut().zip(biases) {
            dev.copy_from_host(b)?;
        }
        self.expert_biases_host = biases.to_vec();
        Ok(())
    }

    /// Every MoE layer's routing slots per expert of the training-mode forward passes since
    /// the last call, which are reset (a training step's load, as
    /// `rust_gpt::transformer::MixtureOfExperts::take_step_load`). Waits for the device.
    ///
    /// # Errors
    /// `Error::Driver` if a copy fails.
    pub fn take_expert_loads(&mut self) -> Result<Vec<Vec<usize>>> {
        let mut loads = Vec::with_capacity(self.expert_loads.len());
        for l in &mut self.expert_loads {
            loads.push(l.download()?.iter().map(|&c| c.max(0) as usize).collect());
            l.copy_from_host(&vec![0; l.len()])?;
        }
        Ok(loads)
    }

    /// Runs every matrix product on the tensor cores with bf16 inputs and f32 sums
    /// (mixed precision; weights, activations and gradients stay f32). Off by default: the
    /// f32 products match the CPU model to rounding.
    ///
    /// # Errors
    /// `Error::Config` if the device is older than compute capability 8.0.
    pub fn set_bf16(&mut self, on: bool) -> Result<()> {
        if on {
            self.ops.device().info().require("the bf16 path", (8, 0))?;
        }
        self.bf16 = on;
        Ok(())
    }

    /// Whether attention runs fused ([`Ops::flash_attention`]): with bf16 products and a
    /// head size of [`FLASH_HEAD_DIM`](crate::FLASH_HEAD_DIM).
    pub fn uses_flash(&self) -> bool {
        self.bf16 && self.fused && self.config.head_dim() == crate::FLASH_HEAD_DIM && self.ops.has_flash_attention()
    }

    /// Whether the bf16 path runs: [`GpuModel::uses_flash`], and the vocabulary and the MLP
    /// width are multiples of 8. Every matrix-product operand (normalised activations, q, k,
    /// v, attention output, SwiGLU output, logits and the gradients that meet the weights) is
    /// then stored in bf16 and multiplied by [`Ops::gemm_bf16`] against bf16 copies of the
    /// weights; the residual stream, the parameters, their gradients and the optimiser stay
    /// f32. In a mixture of experts the MLP width is the experts' (`hidden`) and the router
    /// stays f32; a shared expert's width must be a multiple of 8 too.
    pub fn uses_bf16_activations(&self) -> bool {
        self.uses_flash() && self.config.vocab_size.is_multiple_of(8) && self.mlp_width().is_multiple_of(8) && self.moe.is_none_or(|m| m.shared.is_multiple_of(8))
    }

    /// Runs the blocks' forward and input-gradient products in FP8 (see the module
    /// documentation), on the bf16 path: this also turns bf16 products on. Off by default.
    /// FP8 is used only while [`GpuModel::uses_bf16_activations`] holds ([`GpuModel::uses_fp8`]).
    ///
    /// # Errors
    /// `Error::Config` if the device is older than compute capability 8.9.
    pub fn set_fp8(&mut self, on: bool) -> Result<()> {
        if on {
            self.ops.device().info().require("the FP8 path", (8, 9))?;
            self.set_bf16(true)?;
        }
        self.fp8 = on;
        self.weights16_stale = true;
        Ok(())
    }

    /// Whether the FP8 products run: [`GpuModel::set_fp8`] and the bf16 path of a dense
    /// model, with the model width a multiple of 16 (the FP8 product's K).
    pub fn uses_fp8(&self) -> bool {
        self.fp8 && self.moe.is_none() && self.uses_bf16_activations() && self.config.n_embd.is_multiple_of(16) && self.ffn.is_multiple_of(16)
    }

    /// The MLP's hidden width: the dense MLP's, or every expert's.
    fn mlp_width(&self) -> usize {
        self.moe.map_or(self.ffn, |m| m.hidden)
    }

    /// Allows (default) or forbids the fused attention; without it, bf16 attention runs
    /// as separate products, softmax and dropout kernels.
    pub fn set_fused_attention(&mut self, on: bool) {
        self.fused = on;
    }

    /// Whether products use bf16 tensor cores.
    pub fn bf16(&self) -> bool {
        self.bf16
    }

    /// The kernel file that runs the blocks' matrix products, for the log: `gemm.cu` (f32 on
    /// a GPU without cp.async, e.g. sm_75), `gemm_pipe.cu` (f32, sm_80+), `gemm_bf16.cu`
    /// (bf16 products staged from f32 activations), `gemm_bf16_cp.cu` (bf16 activations) or
    /// `gemm_fp8.cu`.
    pub fn gemm_kernel(&self) -> &'static str {
        if self.uses_fp8() {
            "gemm_fp8.cu"
        } else if self.uses_bf16_activations() {
            "gemm_bf16_cp.cu"
        } else if self.bf16 {
            "gemm_bf16.cu"
        } else if self.ops.has_f32_pipeline() {
            "gemm_pipe.cu"
        } else {
            "gemm.cu"
        }
    }

    /// The attention kernels, for the log: `attention.cu` (fused, [`GpuModel::uses_flash`]) or
    /// the unfused products with `causal_softmax`.
    pub fn attention_kernel(&self) -> &'static str {
        if self.uses_flash() { "attention.cu (fused)" } else { "unfused (gemm + causal_softmax)" }
    }

    /// Training mode (dropout on) or evaluation mode.
    pub fn set_training(&mut self, training: bool) {
        self.training = training;
    }

    /// Whether dropout is active.
    pub fn is_training(&self) -> bool {
        self.training
    }

    /// Sets every gradient to zero.
    ///
    /// # Errors
    /// `Error::Driver` if a memset fails.
    pub fn zero_grad(&mut self) -> Result<()> {
        self.grads.iter_mut().try_for_each(|g| g.zero())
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
        let flash = self.uses_flash();
        if self.acts.as_ref().is_some_and(|a| a.b == b && a.t == t && a.dropout == dropout && a.flash == flash) {
            return Ok(());
        }
        self.acts = None; // free the old shape first
        self.fast = None;
        let dev = self.ops.device().clone();
        let (d, f, v, h) = (self.config.n_embd, self.ffn, self.config.vocab_size, self.config.n_head);
        let n = b * t;
        let z = |len: usize| dev.alloc::<f32>(len);
        // the MLP's hidden rows: one per token, or one per routing slot of a mixture of experts
        let (hidden_rows, f) = match self.moe {
            None => (n, f),
            Some(m) => (n * m.top_k, m.hidden),
        };
        let ops = &self.ops;
        let moe = self.moe;
        let layers = (0..self.config.n_layer)
            .map(|_| {
                Ok(LayerActs {
                    x: z(n * d)?,
                    rstd1: z(n)?,
                    xn1: z(n * d)?,
                    q: z(n * d)?,
                    k: z(n * d)?,
                    v: z(n * d)?,
                    p: if flash { None } else { Some(z(b * h * t * t)?) },
                    pd: if dropout && !flash { Some(z(b * h * t * t)?) } else { None },
                    lse: if flash { Some(z(b * h * t)?) } else { None },
                    o: z(n * d)?,
                    xm: z(n * d)?,
                    rstd2: z(n)?,
                    xn2: z(n * d)?,
                    g: z(hidden_rows * f)?,
                    u: z(hidden_rows * f)?,
                    h: z(hidden_rows * f)?,
                    moe: match moe {
                        None => None,
                        Some(m) => Some(MoeActs {
                            probs: z(n * m.experts)?,
                            routing: ops.moe_routing(n, m.experts, m.top_k)?,
                            xg: z(hidden_rows * d)?,
                            yg: z(hidden_rows * d)?,
                            aux: z(m.experts)?,
                            blocks: Vec::new(),
                            shared: if m.shared > 0 { Some(SharedMlp { g: z(n * m.shared)?, u: z(n * m.shared)?, h: z(n * m.shared)? }) } else { None },
                        }),
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        self.acts = Some(Acts {
            b,
            t,
            dropout,
            flash,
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
            ds: z(if flash { b * h * t } else { b * h * t * t })?,
            dg: z(hidden_rows * f)?,
            du: z(hidden_rows * f)?,
            moe: match moe {
                None => None,
                Some(m) => Some(MoeScratch {
                    dyg: z(hidden_rows * d)?,
                    dh: z(hidden_rows * f)?,
                    dxg: z(hidden_rows * d)?,
                    dw: z(hidden_rows)?,
                    dlogits: z(n * m.experts)?,
                    shared: if m.shared > 0 { Some(SharedMlp { g: z(n * m.shared)?, u: z(n * m.shared)?, h: z(1)? }) } else { None },
                }),
            },
        });
        Ok(())
    }

    /// Queues the forward pass and the loss; leaves the gradient of the logits (scaled by
    /// `grad_scale`) in `acts.logits` and the losses in `acts.losses` (read them with
    /// [`GpuModel::take_loss`]). A mixture of experts' load-balancing gradient is scaled by
    /// `aux_scale` (per token).
    fn forward_loss(&mut self, ids: &[usize], targets: &[usize], batch: usize, grad_scale: f32, aux_scale: f32, seed: u64) -> Result<()> {
        if targets.len() != ids.len() {
            return Err(Error::Config(format!("{} targets for {} inputs", targets.len(), ids.len())));
        }
        let t = self.check_batch(ids.len(), batch)?;
        let v = self.config.vocab_size;
        let refill = |ops: &Ops, old: Option<Tokens>, ids: &[usize]| match old {
            Some(mut t) if t.len() == ids.len() && t.vocab() == v => ops.refill_tokens(&mut t, ids).map(|()| t),
            _ => ops.tokens(ids, v),
        };
        let tokens = refill(&self.ops, self.tokens.take(), ids)?;
        // targets equal to IGNORE (fine-tuning masks) are skipped by the loss
        let target_tokens = match self.targets.take() {
            Some(mut t) if t.len() == targets.len() && t.vocab() == v => self.ops.refill_targets(&mut t, targets, IGNORE).map(|()| t)?,
            _ => self.ops.targets(targets, v, IGNORE)?,
        };
        if self.uses_bf16_activations() {
            let result = self.forward_fast(&tokens, &target_tokens, batch, t, grad_scale, aux_scale, seed);
            self.tokens = Some(tokens);
            self.targets = Some(target_tokens);
            result?;
            self.ready = true;
            self.pending_loss = true;
            return Ok(());
        }
        self.ensure_acts(batch, t)?;
        self.ready = false;
        self.seed = seed;
        let Self { ops, config, ffn, params, layers, rope, acts, bf16, training, expert_biases, expert_loads, .. } = self;
        let mm = Mm { ops, bf16: *bf16 };
        let a = acts.as_mut().expect("allocated");
        let (b, d, f, h) = (batch, config.n_embd, *ffn, config.n_head);
        let (n, hd) = (b * t, config.head_dim());
        let dims = [b, t, h, hd];
        let bh = b * h;
        let p_drop = config.dropout as f32;
        let scale = 1.0 / (hd as f32).sqrt();

        ops.embedding(&params[0], &tokens, &mut a.layers[0].x, d)?;
        if a.dropout {
            ops.dropout_in_place(&mut a.layers[0].x, p_drop, site_seed(seed, 0))?;
        }
        for (li, lp) in layers.iter().enumerate() {
            let (cur, rest) = a.layers[li..].split_first_mut().expect("layer exists");
            let la = cur;
            ops.rms_norm(&la.x, &params[lp.ln1], &mut la.xn1, &mut la.rstd1, RMS_EPS)?;
            for (w, which) in [(lp.wq, 0), (lp.wk, 1), (lp.wv, 2)] {
                if a.flash {
                    // the fused attention reads the projections' layout: no permutation
                    let dst = match which {
                        0 => &mut la.q,
                        1 => &mut la.k,
                        _ => &mut la.v,
                    };
                    let g = Gemm::new(n, d, d);
                    if which < 2 {
                        mm.gemm_with(&g, &la.xn1, &params[w], dst, Epilogue::Rope { tables: rope, t, columns: d })?;
                    } else {
                        mm.gemm(&g, &la.xn1, &params[w], dst)?;
                    }
                    continue;
                }
                mm.gemm(&Gemm::new(n, d, d), &la.xn1, &params[w], &mut a.tmp)?;
                if which < 2 {
                    ops.rope(&mut a.tmp, rope, dims, 0, false)?;
                }
                let dst = match which {
                    0 => &mut la.q,
                    1 => &mut la.k,
                    _ => &mut la.v,
                };
                ops.permute_heads(&a.tmp, dst, dims, true)?;
            }
            if let Some(lse) = la.lse.as_mut() {
                let p_attn = if a.dropout { p_drop } else { 0.0 };
                ops.flash_attention(&la.q, &la.k, &la.v, &mut la.o, lse, [b, t, h], scale, p_attn, site_seed(seed, 1 + 3 * li))?;
            } else {
                let p = la.p.as_mut().expect("unfused attention keeps the probabilities");
                mm.gemm(&Gemm::new(t, t, hd).trans_b().batched(bh), &la.q, &la.k, p)?;
                ops.causal_softmax(p, t, scale)?;
                if let Some(pd) = la.pd.as_mut() {
                    ops.dropout(p, pd, p_drop, site_seed(seed, 1 + 3 * li))?;
                }
                let probs = la.pd.as_ref().unwrap_or(p);
                mm.gemm(&Gemm::new(t, hd, t).batched(bh), probs, &la.v, &mut a.tmp)?;
                ops.permute_heads(&a.tmp, &mut la.o, dims, false)?;
            }
            // xm = x + dropout(o · wo) and the MLP's residual sum are fused into the products
            let p_res = if a.dropout { p_drop } else { 0.0 };
            mm.gemm_with(&Gemm::new(n, d, d), &la.o, &params[lp.wo], &mut la.xm, Epilogue::Residual { x: &la.x, p: p_res, seed: site_seed(seed, 2 + 3 * li) })?;
            ops.rms_norm(&la.xm, &params[lp.ln2], &mut la.xn2, &mut la.rstd2, RMS_EPS)?;
            if let (Some(m), Some(router), Some(cfg)) = (la.moe.as_mut(), lp.router, config.moe) {
                // xm + dropout(Σ w·expert(xn2)); the load-balancing loss's gradient is kept for
                // the backward pass (training mode only, as the CPU model records it)
                let (experts, hidden) = (cfg.experts, cfg.hidden);
                mm.gemm(&Gemm::new(n, experts, d), &la.xn2, &params[router], &mut m.probs)?;
                ops.moe_route_biased(&mut m.probs, Some(&expert_biases[li]), &mut m.routing)?;
                if *training {
                    ops.moe_add_load(&m.routing, &mut expert_loads[li])?;
                }
                let coef = if *training && cfg.aux_weight > 0.0 { f64::from(aux_scale) * cfg.aux_weight * experts as f64 } else { 0.0 };
                ops.moe_aux(&m.routing, coef, &mut m.aux)?;
                ops.moe_gather(&la.xn2, d, &m.routing, &mut m.xg)?;
                // (the f32 path launches a product per expert: it needs the counts on the host)
                m.blocks = m.routing.blocks()?;
                let blocks = &m.blocks;
                for (e, &(o, c)) in blocks.iter().enumerate().filter(|(_, b)| b.1 > 0) {
                    let (wg, wu, _) = lp.expert(e);
                    let g = Gemm::new(c, hidden, d).offsets(o * d, 0, o * hidden);
                    mm.gemm(&g, &m.xg, &params[wg], &mut la.g)?;
                    mm.gemm(&g, &m.xg, &params[wu], &mut la.u)?;
                }
                ops.silu_mul(&la.g, &la.u, &mut la.h)?;
                for (e, &(o, c)) in blocks.iter().enumerate().filter(|(_, b)| b.1 > 0) {
                    mm.gemm(&Gemm::new(c, d, hidden).offsets(o * hidden, 0, o * d), &la.h, &params[lp.expert(e).2], &mut m.yg)?;
                }
                ops.moe_combine(&m.yg, d, &m.routing, &mut a.tmp)?;
                if let (Some(sa), Some(si)) = (m.shared.as_mut(), lp.shared) {
                    // + the shared expert, which every token passes through
                    let s = cfg.shared;
                    mm.gemm(&Gemm::new(n, s, d), &la.xn2, &params[si], &mut sa.g)?;
                    mm.gemm_with(&Gemm::new(n, s, d), &la.xn2, &params[si + 1], &mut sa.u, Epilogue::SwiGlu { gate: (&sa.g).into(), h: (&mut sa.h).into() })?;
                    mm.gemm(&Gemm::new(n, d, s).accumulate(), &sa.h, &params[si + 2], &mut a.tmp)?;
                }
                let next = match rest.first_mut() {
                    Some(next) => &mut next.x,
                    None => &mut a.x_out,
                };
                if a.dropout {
                    ops.dropout(&a.tmp, &mut a.tmp2, p_drop, site_seed(seed, 3 + 3 * li))?;
                    ops.add(&la.xm, &a.tmp2, next)?;
                } else {
                    ops.add(&la.xm, &a.tmp, next)?;
                }
                continue;
            }
            mm.gemm(&Gemm::new(n, f, d), &la.xn2, &params[lp.gate], &mut la.g)?;
            mm.gemm_with(&Gemm::new(n, f, d), &la.xn2, &params[lp.up], &mut la.u, Epilogue::SwiGlu { gate: (&la.g).into(), h: (&mut la.h).into() })?;
            let next = match rest.first_mut() {
                Some(next) => &mut next.x,
                None => &mut a.x_out,
            };
            mm.gemm_with(&Gemm::new(n, d, f), &la.h, &params[lp.down], next, Epilogue::Residual { x: &la.xm, p: p_res, seed: site_seed(seed, 3 + 3 * li) })?;
        }
        let last = params.len() - 2;
        ops.rms_norm(&a.x_out, &params[last], &mut a.xf, &mut a.rstd_f, RMS_EPS)?;
        mm.gemm(&Gemm::new(n, config.vocab_size, d), &a.xf, &params[last + 1], &mut a.logits)?;
        ops.cross_entropy(&mut a.logits, &target_tokens, &mut a.losses, grad_scale)?;
        self.tokens = Some(tokens);
        self.targets = Some(target_tokens);
        self.ready = true;
        self.pending_loss = true;
        Ok(())
    }

    /// The mean loss of the last forward pass over its targets other than [`IGNORE`] (0 if
    /// there are none), read once (waits for the device).
    pub(crate) fn take_loss(&mut self) -> Result<f64> {
        if !std::mem::take(&mut self.pending_loss) {
            return Err(Error::Config("no forward pass has a loss to read".into()));
        }
        let losses = match &self.fast {
            Some(f) => f.losses.download()?,
            None => self.acts.as_ref().expect("allocated").losses.download()?,
        };
        let kept = self.targets.as_ref().map_or(losses.len(), Tokens::kept);
        Ok(losses.iter().map(|&l| l as f64).sum::<f64>() / kept.max(1) as f64)
    }

    /// Groups of parameter indices in the order the backward pass finishes their gradients:
    /// the final norm and `lm_head`, every block from the last to the first, the embedding.
    pub(crate) fn gradient_buckets(&self) -> Vec<std::ops::Range<usize>> {
        let n = self.params.len();
        let mut buckets = Vec::with_capacity(self.layers.len() + 2);
        buckets.push(n - 2..n);
        buckets.extend(self.layers.iter().rev().map(|lp| lp.ln1..lp.end));
        buckets.push(0..1);
        buckets
    }

    /// The backward pass of the last forward pass: adds the gradients to `gradients()`.
    /// `done(i, ops, gradients)` is called once the work for bucket `i` of
    /// [`GpuModel::gradient_buckets`] has been queued.
    fn backward(&mut self, done: &mut BucketDone<'_>) -> Result<()> {
        if !self.ready {
            return Err(Error::Config("backward needs a forward pass first".into()));
        }
        self.ready = false;
        if self.fast.is_some() {
            return self.backward_fast(done);
        }
        let Self { ops, config, ffn, params, grads, layers, rope, acts, seed, tokens, bf16, .. } = self;
        let mm = Mm { ops, bf16: *bf16 };
        let a = acts.as_mut().expect("allocated");
        let (b, t, d, f, h) = (a.b, a.t, config.n_embd, *ffn, config.n_head);
        let (n, hd, v) = (b * t, config.head_dim(), config.vocab_size);
        let dims = [b, t, h, hd];
        let bh = b * h;
        let p_drop = config.dropout as f32;
        let scale = 1.0 / (hd as f32).sqrt();
        let seed = *seed;

        // lm_head and the final norm
        let last = params.len() - 2;
        mm.gemm(&Gemm::new(d, v, n).trans_a().accumulate(), &a.xf, &a.logits, &mut grads[last + 1])?;
        mm.gemm(&Gemm::new(n, d, v).trans_b(), &a.logits, &params[last + 1], &mut a.dy)?;
        ops.rms_norm_backward(&a.x_out, &params[last], &a.rstd_f, &a.dy, &mut a.dx, &mut grads[last])?;
        done(0, ops, grads)?;

        for (bucket, (li, lp)) in (1..).zip(layers.iter().enumerate().rev()) {
            let la = &a.layers[li];
            // ---- MLP: x_next = xm + dropout(h · down)
            if a.dropout {
                ops.dropout(&a.dx, &mut a.dz, p_drop, site_seed(seed, 3 + 3 * li))?;
            }
            let dm = if a.dropout { &a.dz } else { &a.dx };
            if let (Some(m), Some(s), Some(router), Some(cfg)) = (la.moe.as_ref(), a.moe.as_mut(), lp.router, config.moe) {
                let (experts, hidden) = (cfg.experts, cfg.hidden);
                ops.moe_combine_backward(dm, &m.yg, d, &m.routing, &mut s.dyg, &mut s.dw)?;
                let blocks = &m.blocks;
                for (e, &(o, c)) in blocks.iter().enumerate().filter(|(_, b)| b.1 > 0) {
                    let wp = lp.expert(e).2;
                    mm.gemm(&Gemm::new(hidden, d, c).trans_a().accumulate().offsets(o * hidden, o * d, 0), &la.h, &s.dyg, &mut grads[wp])?;
                    mm.gemm(&Gemm::new(c, hidden, d).trans_b().offsets(o * d, 0, o * hidden), &s.dyg, &params[wp], &mut s.dh)?;
                }
                ops.silu_mul_backward(&la.g, &la.u, &s.dh, &mut a.dg, &mut a.du)?;
                for (e, &(o, c)) in blocks.iter().enumerate().filter(|(_, b)| b.1 > 0) {
                    let (wg, wu, _) = lp.expert(e);
                    for (dgu, w) in [(&a.dg, wg), (&a.du, wu)] {
                        mm.gemm(&Gemm::new(d, hidden, c).trans_a().accumulate().offsets(o * d, o * hidden, 0), &m.xg, dgu, &mut grads[w])?;
                    }
                    mm.gemm(&Gemm::new(c, d, hidden).trans_b().offsets(o * hidden, 0, o * d), &a.dg, &params[wg], &mut s.dxg)?;
                    mm.gemm(&Gemm::new(c, d, hidden).trans_b().accumulate().offsets(o * hidden, 0, o * d), &a.du, &params[wu], &mut s.dxg)?;
                }
                ops.moe_router_backward(&m.probs, &m.routing, &s.dw, &m.aux, &mut s.dlogits)?;
                mm.gemm(&Gemm::new(d, experts, n).trans_a().accumulate(), &la.xn2, &s.dlogits, &mut grads[router])?;
                mm.gemm(&Gemm::new(n, d, experts).trans_b(), &s.dlogits, &params[router], &mut a.dy)?;
                ops.moe_scatter(&s.dxg, d, &m.routing, &mut a.dy, true)?;
                if let (Some(sa), Some(ss), Some(si)) = (m.shared.as_ref(), s.shared.as_mut(), lp.shared) {
                    let sw = cfg.shared;
                    mm.gemm(&Gemm::new(sw, d, n).trans_a().accumulate(), &sa.h, dm, &mut grads[si + 2])?;
                    let swiglu = Epilogue::SwiGluBackward { gate: (&sa.g).into(), up: (&sa.u).into(), d_up: (&mut ss.u).into() };
                    mm.gemm_with(&Gemm::new(n, sw, d).trans_b(), dm, &params[si + 2], &mut ss.g, swiglu)?;
                    mm.gemm(&Gemm::new(d, sw, n).trans_a().accumulate(), &la.xn2, &ss.g, &mut grads[si])?;
                    mm.gemm(&Gemm::new(d, sw, n).trans_a().accumulate(), &la.xn2, &ss.u, &mut grads[si + 1])?;
                    mm.gemm(&Gemm::new(n, d, sw).trans_b().accumulate(), &ss.g, &params[si], &mut a.dy)?;
                    mm.gemm(&Gemm::new(n, d, sw).trans_b().accumulate(), &ss.u, &params[si + 1], &mut a.dy)?;
                }
            } else {
                mm.gemm(&Gemm::new(f, d, n).trans_a().accumulate(), &la.h, dm, &mut grads[lp.down])?;
                let swiglu = Epilogue::SwiGluBackward { gate: (&la.g).into(), up: (&la.u).into(), d_up: (&mut a.du).into() };
                mm.gemm_with(&Gemm::new(n, f, d).trans_b(), dm, &params[lp.down], &mut a.dg, swiglu)?;
                mm.gemm(&Gemm::new(d, f, n).trans_a().accumulate(), &la.xn2, &a.dg, &mut grads[lp.gate])?;
                mm.gemm(&Gemm::new(d, f, n).trans_a().accumulate(), &la.xn2, &a.du, &mut grads[lp.up])?;
                mm.gemm(&Gemm::new(n, d, f).trans_b(), &a.dg, &params[lp.gate], &mut a.dy)?;
                mm.gemm(&Gemm::new(n, d, f).trans_b().accumulate(), &a.du, &params[lp.up], &mut a.dy)?;
            }
            ops.rms_norm_backward_add(&la.xm, &params[lp.ln2], &la.rstd2, &a.dy, &mut a.dx, &mut grads[lp.ln2])?; // gradient of xm

            // ---- attention: xm = x + dropout(o · wo)
            if a.dropout {
                ops.dropout(&a.dx, &mut a.dz, p_drop, site_seed(seed, 2 + 3 * li))?;
            }
            let da = if a.dropout { &a.dz } else { &a.dx };
            mm.gemm(&Gemm::new(d, d, n).trans_a().accumulate(), &la.o, da, &mut grads[lp.wo])?;
            mm.gemm(&Gemm::new(n, d, d).trans_b(), da, &params[lp.wo], &mut a.dy)?;
            if let Some(lse) = la.lse.as_ref() {
                // dq, dk, dv in the projections' layout; dq and dk rotated back as they are written
                let p_attn = if a.dropout { p_drop } else { 0.0 };
                let grads_qkv = [&mut a.dqh, &mut a.dkh, &mut a.dvh];
                ops.flash_attention_backward(&la.q, &la.k, &la.v, &la.o, &a.dy, lse, &mut a.ds, grads_qkv, [b, t, h], scale, p_attn, site_seed(seed, 1 + 3 * li), Some(rope))?;
            } else {
                ops.permute_heads(&a.dy, &mut a.tmp2, dims, true)?; // d(o) in heads
                let p = la.p.as_ref().expect("unfused attention keeps the probabilities");
                mm.gemm(&Gemm::new(t, t, hd).trans_b().batched(bh), &a.tmp2, &la.v, &mut a.ds)?;
                if a.dropout {
                    ops.dropout_in_place(&mut a.ds, p_drop, site_seed(seed, 1 + 3 * li))?;
                }
                let probs = la.pd.as_ref().unwrap_or(p);
                mm.gemm(&Gemm::new(t, hd, t).trans_a().batched(bh), probs, &a.tmp2, &mut a.dvh)?;
                ops.softmax_backward(p, &mut a.ds, t, scale)?;
                mm.gemm(&Gemm::new(t, hd, t).batched(bh), &a.ds, &la.k, &mut a.dqh)?;
                mm.gemm(&Gemm::new(t, hd, t).trans_a().batched(bh), &a.ds, &la.q, &mut a.dkh)?;
            }
            for (heads, w, rotated) in [(&a.dqh, lp.wq, true), (&a.dkh, lp.wk, true), (&a.dvh, lp.wv, false)] {
                let src = if a.flash {
                    heads
                } else {
                    ops.permute_heads(heads, &mut a.tmp, dims, false)?;
                    if rotated {
                        ops.rope(&mut a.tmp, rope, dims, 0, true)?;
                    }
                    &a.tmp
                };
                mm.gemm(&Gemm::new(d, d, n).trans_a().accumulate(), &la.xn1, src, &mut grads[w])?;
                let g = if w == lp.wq { Gemm::new(n, d, d).trans_b() } else { Gemm::new(n, d, d).trans_b().accumulate() };
                mm.gemm(&g, src, &params[w], &mut a.dy)?;
            }
            ops.rms_norm_backward_add(&la.x, &params[lp.ln1], &la.rstd1, &a.dy, &mut a.dx, &mut grads[lp.ln1])?; // gradient of x
            done(bucket, ops, grads)?;
        }
        if a.dropout {
            ops.dropout_in_place(&mut a.dx, p_drop, site_seed(seed, 0))?;
        }
        let tokens = tokens.as_ref().expect("set by the forward pass");
        ops.embedding_backward(&a.dx, tokens, &mut grads[0], d)?;
        done(layers.len() + 1, ops, grads)
    }

    /// Allocates the bf16 path's activations for `(b, t)` (and frees the other path's).
    fn ensure_fast(&mut self, b: usize, t: usize) -> Result<()> {
        let dropout = self.training && self.config.dropout > 0.0;
        let fp8 = self.uses_fp8();
        if self.fast.as_ref().is_some_and(|a| a.b == b && a.t == t && a.dropout == dropout && a.fp8.is_some() == fp8) {
            return Ok(());
        }
        self.fast = None;
        self.acts = None;
        let dev = self.ops.device().clone();
        let (d, v, h) = (self.config.n_embd, self.config.vocab_size, self.config.n_head);
        let n = b * t;
        let z = |len: usize| dev.alloc::<f32>(len);
        let z16 = |len: usize| dev.alloc::<Bf16>(len);
        // the MLP's rows and width (one row per routing slot in a mixture of experts)
        let (rows, f) = match self.moe {
            None => (n, self.ffn),
            Some(m) => (n * m.top_k, m.hidden),
        };
        let (ops, moe) = (&self.ops, self.moe);
        let layers = (0..self.config.n_layer)
            .map(|_| {
                Ok(FastLayer {
                    x: z(n * d)?,
                    rstd1: z(n)?,
                    xn1: z16(n * d)?,
                    qkv: z16(3 * n * d)?,
                    lse: z(b * h * t)?,
                    o: z16(n * d)?,
                    xm: z(n * d)?,
                    rstd2: z(n)?,
                    xn2: z16(n * d)?,
                    g: z16(rows * f)?,
                    u: z16(rows * f)?,
                    h: z16(rows * f)?,
                    moe: match moe {
                        None => None,
                        Some(m) => Some(FastMoe {
                            xn2: z(n * d)?,
                            probs: z(n * m.experts)?,
                            routing: ops.moe_routing(n, m.experts, m.top_k)?,
                            xg: z16(rows * d)?,
                            yg: z(rows * d)?,
                            aux: z(m.experts)?,
                            shared: if m.shared > 0 { Some(SharedMlp { g: z16(n * m.shared)?, u: z16(n * m.shared)?, h: z16(n * m.shared)? }) } else { None },
                        }),
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;
        self.fast = Some(FastActs {
            b,
            t,
            dropout,
            layers,
            x_out: z(n * d)?,
            rstd_f: z(n)?,
            xf: z16(n * d)?,
            logits: z16(n * v)?,
            losses: z(n)?,
            dx: z(n * d)?,
            dy: z(n * d)?,
            dz: z16(n * d)?,
            d_o: z16(n * d)?,
            dqkv: z16(3 * n * d)?,
            delta: z(b * h * t)?,
            dg: z16(rows * f)?,
            du: z16(rows * f)?,
            moe: match moe {
                None => None,
                Some(m) => Some(FastMoeScratch {
                    dyg: z16(rows * d)?,
                    dxg: z(rows * d)?,
                    dw: z(rows)?,
                    dlogits: z(n * m.experts)?,
                    shared: if m.shared > 0 { Some(SharedMlp { g: z16(n * m.shared)?, u: z16(n * m.shared)?, h: z16(8)? }) } else { None },
                }),
            },
            fp8: if fp8 { Some(Fp8Acts { d: Fp8Rows::new(&dev, n, d)?, ffn: Fp8Rows::new(&dev, n, f)?, qkv: Fp8Rows::new(&dev, n, 3 * d)? }) } else { None },
        });
        Ok(())
    }

    /// Rounds the weight matrices to their bf16 copies if the parameters changed.
    fn refresh_weights16(&mut self) -> Result<()> {
        let d = self.config.n_embd;
        if self.weights16.is_empty() {
            let dev = self.ops.device().clone();
            let mut packed: Vec<usize> = self.layers.iter().flat_map(|l| [l.wk, l.wv]).collect();
            let qs: Vec<usize> = self.layers.iter().map(|l| l.wq).collect();
            // a mixture of experts: expert 0's entry of each kind holds every expert's matrix
            let experts = self.moe.map_or(1, |m| m.experts);
            let firsts: Vec<usize> = self.layers.iter().filter(|_| self.moe.is_some()).flat_map(|l| [l.gate, l.up, l.down]).collect();
            packed.extend(self.layers.iter().filter(|_| self.moe.is_some()).flat_map(|l| l.gate + 3..l.experts_end()));
            self.weights16 = (self.shapes.iter().enumerate())
                .map(|(i, s)| match () {
                    _ if qs.contains(&i) => dev.alloc::<Bf16>(3 * d * d).map(Some),
                    _ if firsts.contains(&i) => dev.alloc::<Bf16>(experts * s.iter().product::<usize>()).map(Some),
                    _ if i == 0 || s.len() != 2 || packed.contains(&i) => Ok(None),
                    _ => dev.alloc::<Bf16>(s.iter().product()).map(Some),
                })
                .collect::<Result<_>>()?;
            self.weights16_stale = true;
        }
        if std::mem::take(&mut self.weights16_stale) {
            let Self { ops, params, weights16, layers, moe, .. } = self;
            let experts = moe.map(|m| m.experts);
            for (i, (p, w)) in params.iter().zip(weights16.iter_mut()).enumerate() {
                if let Some(w) = w
                    && !layers.iter().any(|l| l.wq == i || (experts.is_some() && [l.gate, l.up, l.down].contains(&i)))
                {
                    ops.to_bf16(p, w)?;
                }
            }
            if let Some(experts) = experts {
                for l in layers.iter() {
                    for first in [l.gate, l.up, l.down] {
                        let w = weights16[first].as_mut().expect("packed expert copies");
                        let size = params[first].len();
                        for e in 0..experts {
                            let src = &params[first + 3 * e];
                            ops.to_bf16_block(src, size, w, size, e * size)?; // one contiguous row
                        }
                    }
                }
            }
            for l in layers.iter() {
                let w = weights16[l.wq].as_mut().expect("packed q/k/v copy");
                for (j, src) in [l.wq, l.wk, l.wv].into_iter().enumerate() {
                    ops.to_bf16_block(&params[src], d, w, 3 * d, j * d)?;
                }
            }
            if self.uses_fp8() {
                self.refresh_weights8()?;
            }
        }
        Ok(())
    }

    /// Makes the FP8 copies of the block matrices from their bf16 copies (one scale per
    /// matrix, from its amax).
    fn refresh_weights8(&mut self) -> Result<()> {
        let d = self.config.n_embd;
        if self.weights8.is_empty() {
            let dev = self.ops.device().clone();
            let blocks: Vec<usize> = self.layers.iter().flat_map(|l| [l.wq, l.wo, l.gate, l.up, l.down]).collect();
            self.weights8 = (0..self.shapes.len())
                .map(|i| {
                    if !blocks.contains(&i) {
                        return Ok(None);
                    }
                    let len = if self.layers.iter().any(|l| l.wq == i) { 3 * d * d } else { self.shapes[i].iter().product() };
                    Ok(Some(Fp8Weight { forward: dev.alloc(len)?, backward: dev.alloc(len)?, scale: dev.alloc(FP8_SCALE_LEN)? }))
                })
                .collect::<Result<_>>()?;
        }
        let Self { ops, weights16, weights8, layers, shapes, .. } = self;
        for (i, w8) in weights8.iter_mut().enumerate() {
            if let Some(w8) = w8 {
                let w = weights16[i].as_ref().expect("a weight matrix");
                let cols = if layers.iter().any(|l| l.wq == i) { 3 * d } else { shapes[i][1] };
                ops.fp8_scale(w, FP8, &mut w8.scale)?;
                ops.fp8_cast(w, cols, &w8.scale, FP8, &mut w8.forward, true)?;
                ops.fp8_cast(w, cols, &w8.scale, FP8, &mut w8.backward, false)?;
            }
        }
        Ok(())
    }

    /// The forward pass and the loss of the bf16 path (see [`GpuModel::forward_loss`]).
    #[allow(clippy::too_many_arguments)]
    fn forward_fast(&mut self, tokens: &Tokens, targets: &Tokens, batch: usize, t: usize, grad_scale: f32, aux_scale: f32, seed: u64) -> Result<()> {
        self.ensure_fast(batch, t)?;
        self.refresh_weights16()?;
        self.ready = false;
        self.seed = seed;
        let Self { ops, config, ffn, params, layers, rope, fast, weights16, weights8, training, expert_biases, expert_loads, .. } = self;
        let a = fast.as_mut().expect("allocated");
        let w = |i: usize| weights16[i].as_ref().expect("a weight matrix");
        let w8 = |i: usize| weights8[i].as_ref().expect("an FP8 weight matrix");
        let (b, d, f, h) = (batch, config.n_embd, *ffn, config.n_head);
        let n = b * t;
        let p_drop = config.dropout as f32;
        let p = if a.dropout { p_drop } else { 0.0 };
        let scale = 1.0 / (config.head_dim() as f32).sqrt();

        ops.embedding(&params[0], tokens, &mut a.layers[0].x, d)?;
        if a.dropout {
            ops.dropout_in_place(&mut a.layers[0].x, p_drop, site_seed(seed, 0))?;
        }
        for (li, lp) in layers.iter().enumerate() {
            let (la, rest) = a.layers[li..].split_first_mut().expect("layer exists");
            ops.rms_norm(&la.x, &params[lp.ln1], &mut la.xn1, &mut la.rstd1, RMS_EPS)?;
            // q, k, v in one product (q and k rotated)
            let rope_qk = Epilogue::Rope { tables: rope, t, columns: 2 * d };
            match a.fp8.as_mut() {
                Some(q) => ops.gemm_fp8(&Gemm::new(n, 3 * d, d).trans_b(), q.d.quantize(ops, &la.xn1)?, w8(lp.wq).forward(), (&mut la.qkv).into(), rope_qk)?,
                None => ops.gemm_bf16(&Gemm::new(n, 3 * d, d), &la.xn1, w(lp.wq), (&mut la.qkv).into(), rope_qk)?,
            }
            ops.flash_attention_packed(&la.qkv, &mut la.o, &mut la.lse, [b, t, h], scale, p, site_seed(seed, 1 + 3 * li))?;
            let residual = Epilogue::Residual { x: &la.x, p, seed: site_seed(seed, 2 + 3 * li) };
            match a.fp8.as_mut() {
                Some(q) => ops.gemm_fp8(&Gemm::new(n, d, d).trans_b(), q.d.quantize(ops, &la.o)?, w8(lp.wo).forward(), (&mut la.xm).into(), residual)?,
                None => ops.gemm_bf16(&Gemm::new(n, d, d), &la.o, w(lp.wo), (&mut la.xm).into(), residual)?,
            }
            ops.rms_norm(&la.xm, &params[lp.ln2], &mut la.xn2, &mut la.rstd2, RMS_EPS)?;
            if let (Some(m), Some(router), Some(cfg)) = (la.moe.as_mut(), lp.router, config.moe) {
                // xm + dropout(Σ w·expert(xn2)), as the f32 path: the router in f32 on an f32
                // copy of xn2, the experts' products in bf16 on their blocks of rows
                let (experts, hidden) = (cfg.experts, cfg.hidden);
                ops.rms_norm(&la.xm, &params[lp.ln2], &mut m.xn2, &mut la.rstd2, RMS_EPS)?;
                ops.moe_router_logits(&m.xn2, &params[router], d, &mut m.probs)?;
                ops.moe_route_biased(&mut m.probs, Some(&expert_biases[li]), &mut m.routing)?;
                if *training {
                    ops.moe_add_load(&m.routing, &mut expert_loads[li])?;
                }
                let coef = if *training && cfg.aux_weight > 0.0 { f64::from(aux_scale) * cfg.aux_weight * experts as f64 } else { 0.0 };
                ops.moe_aux(&m.routing, coef, &mut m.aux)?;
                ops.moe_gather(&la.xn2, d, &m.routing, &mut m.xg)?;
                // every expert's rows times its matrices, one launch per product (expert 0's
                // copies hold every expert's matrix)
                let (wg, wu, wp) = lp.expert(0);
                let nk = n * cfg.top_k;
                let up = Gemm::new(nk, hidden, d).strides(0, d * hidden, 0);
                ops.gemm_bf16_experts(&up, &m.routing, &m.xg, w(wg), (&mut la.g).into(), Epilogue::Plain)?;
                ops.gemm_bf16_experts(&up, &m.routing, &m.xg, w(wu), (&mut la.u).into(), Epilogue::SwiGlu { gate: (&la.g).into(), h: (&mut la.h).into() })?;
                ops.gemm_bf16_experts(&Gemm::new(nk, d, hidden).strides(0, hidden * d, 0), &m.routing, &la.h, w(wp), (&mut m.yg).into(), Epilogue::Plain)?;
                // a.dy and a.dx are free until the backward pass
                ops.moe_combine(&m.yg, d, &m.routing, &mut a.dy)?;
                if let (Some(sa), Some(si)) = (m.shared.as_mut(), lp.shared) {
                    // + the shared expert, which every token passes through
                    let s = cfg.shared;
                    ops.gemm_bf16(&Gemm::new(n, s, d), &la.xn2, w(si), (&mut sa.g).into(), Epilogue::Plain)?;
                    ops.gemm_bf16(&Gemm::new(n, s, d), &la.xn2, w(si + 1), (&mut sa.u).into(), Epilogue::SwiGlu { gate: (&sa.g).into(), h: (&mut sa.h).into() })?;
                    ops.gemm_bf16(&Gemm::new(n, d, s).accumulate(), &sa.h, w(si + 2), (&mut a.dy).into(), Epilogue::Plain)?;
                }
                let next = match rest.first_mut() {
                    Some(next) => &mut next.x,
                    None => &mut a.x_out,
                };
                if a.dropout {
                    ops.dropout(&a.dy, &mut a.dx, p_drop, site_seed(seed, 3 + 3 * li))?;
                    ops.add(&la.xm, &a.dx, next)?;
                } else {
                    ops.add(&la.xm, &a.dy, next)?;
                }
                continue;
            }
            match a.fp8.as_mut() {
                Some(q) => {
                    let up = Gemm::new(n, f, d).trans_b();
                    let xn2 = q.d.quantize(ops, &la.xn2)?;
                    ops.gemm_fp8(&up, xn2, w8(lp.gate).forward(), (&mut la.g).into(), Epilogue::Plain)?;
                    ops.gemm_fp8(&up, xn2, w8(lp.up).forward(), (&mut la.u).into(), Epilogue::SwiGlu { gate: (&la.g).into(), h: (&mut la.h).into() })?;
                }
                None => {
                    let up = Gemm::new(n, f, d);
                    ops.gemm_bf16(&up, &la.xn2, w(lp.gate), (&mut la.g).into(), Epilogue::Plain)?;
                    ops.gemm_bf16(&up, &la.xn2, w(lp.up), (&mut la.u).into(), Epilogue::SwiGlu { gate: (&la.g).into(), h: (&mut la.h).into() })?;
                }
            }
            let next = match rest.first_mut() {
                Some(next) => &mut next.x,
                None => &mut a.x_out,
            };
            let residual = Epilogue::Residual { x: &la.xm, p, seed: site_seed(seed, 3 + 3 * li) };
            match a.fp8.as_mut() {
                Some(q) => ops.gemm_fp8(&Gemm::new(n, d, f).trans_b(), q.ffn.quantize(ops, &la.h)?, w8(lp.down).forward(), next.into(), residual)?,
                None => ops.gemm_bf16(&Gemm::new(n, d, f), &la.h, w(lp.down), next.into(), residual)?,
            }
        }
        let last = params.len() - 2;
        ops.rms_norm(&a.x_out, &params[last], &mut a.xf, &mut a.rstd_f, RMS_EPS)?;
        ops.gemm_bf16(&Gemm::new(n, config.vocab_size, d), &a.xf, w(last + 1), (&mut a.logits).into(), Epilogue::Plain)?;
        ops.cross_entropy(&mut a.logits, targets, &mut a.losses, grad_scale)
    }

    /// The backward pass of the bf16 path (see [`GpuModel::backward`]).
    fn backward_fast(&mut self, done: &mut BucketDone<'_>) -> Result<()> {
        let Self { ops, config, ffn, params, grads, layers, rope, fast, weights16, weights8, seed, tokens, .. } = self;
        let a = fast.as_mut().expect("allocated");
        let w = |i: usize| weights16[i].as_ref().expect("a weight matrix");
        let w8 = |i: usize| weights8[i].as_ref().expect("an FP8 weight matrix");
        let (b, t, d, f, h) = (a.b, a.t, config.n_embd, *ffn, config.n_head);
        let (n, v) = (b * t, config.vocab_size);
        let p_drop = config.dropout as f32;
        let p = if a.dropout { p_drop } else { 0.0 };
        let scale = 1.0 / (config.head_dim() as f32).sqrt();
        let seed = *seed;

        // lm_head and the final norm
        let last = params.len() - 2;
        ops.gemm_bf16(&Gemm::new(d, v, n).trans_a().accumulate(), &a.xf, &a.logits, (&mut grads[last + 1]).into(), Epilogue::Plain)?;
        // d(xf) = d(logits) · W, and the final norm's backward pass (fused when split over K)
        // Each norm's backward pass also writes dz = dropout(dx), the input of the residual
        // branch below it: here the last layer's MLP.
        let dropout = Some(((&mut a.dz).into(), p, site_seed(seed, 3 + 3 * (layers.len() - 1))));
        let norm = RmsBackward { x: &a.x_out, w: &params[last], rstd: &a.rstd_f, dx: &mut a.dx, dw: &mut grads[last], add: false, dropout };
        ops.gemm_bf16_rms_backward(&Gemm::new(n, d, v).trans_b(), &a.logits, w(last + 1), &mut a.dy, norm)?;
        done(0, ops, grads)?;

        for (bucket, (li, lp)) in (1..).zip(layers.iter().enumerate().rev()) {
            let la = &a.layers[li];
            if let (Some(m), Some(sc), Some(router), Some(cfg)) = (la.moe.as_ref(), a.moe.as_mut(), lp.router, config.moe) {
                // ---- mixture of experts: x_next = xm + dropout(Σ w·expert(xn2)); dz is ready
                let (experts, hidden) = (cfg.experts, cfg.hidden);
                ops.moe_combine_backward(&a.dz, &m.yg, d, &m.routing, &mut sc.dyg, &mut sc.dw)?;
                // the grouped products (expert 0's bf16 copies hold every expert's matrix; the
                // weight gradients go to each expert's own buffer)
                let (wg, wu, wp) = lp.expert(0);
                let nk = n * cfg.top_k;
                let size = d * hidden;
                fn expert_grads(grads: &mut [Buf], first: usize, experts: usize) -> Vec<&mut Buf> {
                    grads[first..].iter_mut().step_by(3).take(experts).collect()
                }
                ops.gemm_bf16_expert_grads(&Gemm::new(hidden, d, nk).trans_a().accumulate(), &m.routing, &la.h, &sc.dyg, &mut expert_grads(grads, wp, experts))?;
                let swiglu = Epilogue::SwiGluBackward { gate: (&la.g).into(), up: (&la.u).into(), d_up: (&mut a.du).into() };
                ops.gemm_bf16_experts(&Gemm::new(nk, hidden, d).trans_b().strides(0, size, 0), &m.routing, &sc.dyg, w(wp), (&mut a.dg).into(), swiglu)?;
                for (dgu, wi) in [(&a.dg, wg), (&a.du, wu)] {
                    ops.gemm_bf16_expert_grads(&Gemm::new(d, hidden, nk).trans_a().accumulate(), &m.routing, &m.xg, dgu, &mut expert_grads(grads, wi, experts))?;
                }
                let dx = Gemm::new(nk, d, hidden).trans_b().strides(0, size, 0);
                ops.gemm_bf16_experts(&dx, &m.routing, &a.dg, w(wg), (&mut sc.dxg).into(), Epilogue::Plain)?;
                ops.gemm_bf16_experts(&dx.accumulate(), &m.routing, &a.du, w(wu), (&mut sc.dxg).into(), Epilogue::Plain)?;
                ops.moe_router_backward(&m.probs, &m.routing, &sc.dw, &m.aux, &mut sc.dlogits)?;
                ops.moe_router_weight_grad(&m.xn2, &sc.dlogits, d, &mut grads[router])?;
                ops.moe_scatter_router(&sc.dxg, d, &m.routing, &sc.dlogits, &params[router], &mut a.dy)?;
                if let (Some(sa), Some(ss), Some(si)) = (m.shared.as_ref(), sc.shared.as_mut(), lp.shared) {
                    let sw = cfg.shared;
                    ops.gemm_bf16(&Gemm::new(sw, d, n).trans_a().accumulate(), &sa.h, &a.dz, (&mut grads[si + 2]).into(), Epilogue::Plain)?;
                    let swiglu = Epilogue::SwiGluBackward { gate: (&sa.g).into(), up: (&sa.u).into(), d_up: (&mut ss.u).into() };
                    ops.gemm_bf16(&Gemm::new(n, sw, d).trans_b(), &a.dz, w(si + 2), (&mut ss.g).into(), swiglu)?;
                    ops.gemm_bf16(&Gemm::new(d, sw, n).trans_a().accumulate(), &la.xn2, &ss.g, (&mut grads[si]).into(), Epilogue::Plain)?;
                    ops.gemm_bf16(&Gemm::new(d, sw, n).trans_a().accumulate(), &la.xn2, &ss.u, (&mut grads[si + 1]).into(), Epilogue::Plain)?;
                    ops.gemm_bf16(&Gemm::new(n, d, sw).trans_b().accumulate(), &ss.g, w(si), (&mut a.dy).into(), Epilogue::Plain)?;
                    ops.gemm_bf16(&Gemm::new(n, d, sw).trans_b().accumulate(), &ss.u, w(si + 1), (&mut a.dy).into(), Epilogue::Plain)?;
                }
                let dropout = Some(((&mut a.dz).into(), p, site_seed(seed, 2 + 3 * li))); // for the attention below
                let norm = RmsBackward { x: &la.xm, w: &params[lp.ln2], rstd: &la.rstd2, dx: &mut a.dx, dw: &mut grads[lp.ln2], add: true, dropout }; // gradient of xm
                ops.rms_backward(&a.dy, norm)?;
            } else {
                // ---- MLP: x_next = xm + dropout(h · down); dz = dropout(dx) is ready
                ops.gemm_bf16(&Gemm::new(f, d, n).trans_a().accumulate(), &la.h, &a.dz, (&mut grads[lp.down]).into(), Epilogue::Plain)?;
                let swiglu = Epilogue::SwiGluBackward { gate: (&la.g).into(), up: (&la.u).into(), d_up: (&mut a.du).into() };
                match a.fp8.as_mut() {
                    Some(q) => ops.gemm_fp8(&Gemm::new(n, f, d).trans_b(), q.d.quantize(ops, &a.dz)?, w8(lp.down).backward(), (&mut a.dg).into(), swiglu)?,
                    None => ops.gemm_bf16(&Gemm::new(n, f, d).trans_b(), &a.dz, w(lp.down), (&mut a.dg).into(), swiglu)?,
                }
                ops.gemm_bf16(&Gemm::new(d, f, n).trans_a().accumulate(), &la.xn2, &a.dg, (&mut grads[lp.gate]).into(), Epilogue::Plain)?;
                ops.gemm_bf16(&Gemm::new(d, f, n).trans_a().accumulate(), &la.xn2, &a.du, (&mut grads[lp.up]).into(), Epilogue::Plain)?;
                let dx_gate = Gemm::new(n, d, f).trans_b();
                match a.fp8.as_mut() {
                    Some(q) => ops.gemm_fp8(&dx_gate, q.ffn.quantize(ops, &a.dg)?, w8(lp.gate).backward(), (&mut a.dy).into(), Epilogue::Plain)?,
                    None => ops.gemm_bf16(&dx_gate, &a.dg, w(lp.gate), (&mut a.dy).into(), Epilogue::Plain)?,
                }
                let dropout = Some(((&mut a.dz).into(), p, site_seed(seed, 2 + 3 * li))); // for the attention below
                let norm = RmsBackward { x: &la.xm, w: &params[lp.ln2], rstd: &la.rstd2, dx: &mut a.dx, dw: &mut grads[lp.ln2], add: true, dropout }; // gradient of xm
                let dx_up = Gemm::new(n, d, f).trans_b().accumulate();
                match a.fp8.as_mut() {
                    Some(q) => ops.gemm_fp8_rms_backward(&dx_up, q.ffn.quantize(ops, &a.du)?, w8(lp.up).backward(), &mut a.dy, norm)?,
                    None => ops.gemm_bf16_rms_backward(&dx_up, &a.du, w(lp.up), &mut a.dy, norm)?,
                }
            }

            // ---- attention: xm = x + dropout(o · wo); dz = dropout(dx) is ready
            ops.gemm_bf16(&Gemm::new(d, d, n).trans_a().accumulate(), &la.o, &a.dz, (&mut grads[lp.wo]).into(), Epilogue::Plain)?;
            match a.fp8.as_mut() {
                Some(q) => ops.gemm_fp8(&Gemm::new(n, d, d).trans_b(), q.d.quantize(ops, &a.dz)?, w8(lp.wo).backward(), (&mut a.d_o).into(), Epilogue::Plain)?,
                None => ops.gemm_bf16(&Gemm::new(n, d, d).trans_b(), &a.dz, w(lp.wo), (&mut a.d_o).into(), Epilogue::Plain)?,
            }
            // dq, dk, dv packed as qkv; dq and dk rotated back as they are written
            ops.flash_attention_backward_packed(&la.qkv, &la.o, &a.d_o, &la.lse, &mut a.delta, &mut a.dqkv, [b, t, h], scale, p, site_seed(seed, 1 + 3 * li), Some(rope))?;
            for (j, wi) in [lp.wq, lp.wk, lp.wv].into_iter().enumerate() {
                let g = Gemm::new(d, d, n).trans_a().accumulate().leading(d, 3 * d, d).offsets(0, j * d, 0);
                ops.gemm_bf16(&g, &la.xn1, &a.dqkv, (&mut grads[wi]).into(), Epilogue::Plain)?;
            }
            // d(xn1) = dq·Wqᵀ + dk·Wkᵀ + dv·Wvᵀ: one product with the packed weights
            // the next (lower) layer's MLP dropout; the embedding's dropout below is in place
            let dropout = (li > 0).then(|| ((&mut a.dz).into(), p, site_seed(seed, 3 + 3 * (li - 1))));
            let norm = RmsBackward { x: &la.x, w: &params[lp.ln1], rstd: &la.rstd1, dx: &mut a.dx, dw: &mut grads[lp.ln1], add: true, dropout }; // gradient of x
            let dx_qkv = Gemm::new(n, d, 3 * d).trans_b();
            match a.fp8.as_mut() {
                Some(q) => ops.gemm_fp8_rms_backward(&dx_qkv, q.qkv.quantize(ops, &a.dqkv)?, w8(lp.wq).backward(), &mut a.dy, norm)?,
                None => ops.gemm_bf16_rms_backward(&dx_qkv, &a.dqkv, w(lp.wq), &mut a.dy, norm)?,
            }
            done(bucket, ops, grads)?;
        }
        if a.dropout {
            ops.dropout_in_place(&mut a.dx, p_drop, site_seed(seed, 0))?;
        }
        let tokens = tokens.as_ref().expect("set by the forward pass");
        ops.embedding_backward(&a.dx, tokens, &mut grads[0], d)?;
        done(layers.len() + 1, ops, grads)
    }

    /// Mean cross-entropy of `targets` given `ids` (`batch` sequences), and its gradient
    /// times `grad_scale` (1 for a plain step, `1 / accumulation` for accumulated ones)
    /// added to `gradients()`. `seed` picks the dropout masks (training mode only). Targets
    /// equal to [`IGNORE`] are skipped: the mean runs over the others (as `Gpt::loss`), and
    /// is 0 if there are none.
    ///
    /// # Errors
    /// `Error::Config` if the lengths do not form `batch` sequences of at most
    /// `block_size`, or an id is outside the vocabulary; `Error::Driver` if a kernel fails.
    pub fn forward_backward(&mut self, ids: &[usize], targets: &[usize], batch: usize, grad_scale: f32, seed: u64) -> Result<f64> {
        self.queue_forward_backward(ids, targets, batch, grad_scale, grad_scale, seed, &mut |_, _, _| Ok(()))?;
        self.take_loss()
    }

    /// [`GpuModel::forward_backward`] without waiting: read the loss with
    /// [`GpuModel::take_loss`]. `done` is called as in [`GpuModel::backward`]. A mixture of
    /// experts' load-balancing loss (a mean over all tokens, trained ones or not) is weighted
    /// by `aux_scale` (as the CPU trainer, `1 / grad_accum` whatever the mask), the
    /// cross-entropy by `grad_scale`; without a mask the trainer passes equal values.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn queue_forward_backward(
        &mut self,
        ids: &[usize],
        targets: &[usize],
        batch: usize,
        grad_scale: f32,
        aux_scale: f32,
        seed: u64,
        done: &mut BucketDone<'_>,
    ) -> Result<()> {
        // the mean over the trained targets (all of them without a mask: the old 1 / len)
        let kept = targets.iter().filter(|&&t| t != IGNORE).count().max(1) as f32;
        let n = ids.len().max(1) as f32;
        self.forward_loss(ids, targets, batch, grad_scale / kept, aux_scale / n, seed)?;
        self.backward(done)
    }

    /// Mean cross-entropy without gradients (dropout only in training mode, seed 0).
    ///
    /// # Errors
    /// As [`GpuModel::forward_backward`].
    pub fn loss(&mut self, ids: &[usize], targets: &[usize], batch: usize) -> Result<f64> {
        self.forward_loss(ids, targets, batch, 0.0, 0.0, 0)?;
        self.ready = false;
        self.take_loss()
    }

    /// The logits `[ids.len(), vocab]` of the last forward pass input, recomputed without
    /// a loss (for tests and generation).
    ///
    /// # Errors
    /// As [`GpuModel::forward_backward`].
    pub fn logits(&mut self, ids: &[usize], batch: usize) -> Result<Vec<f32>> {
        // the loss kernel overwrites the logits with gradients; a zero target and scale 0
        // would destroy them, so run the forward pass up to the logits by hand
        let targets = vec![0; ids.len()];
        let was = self.training;
        self.training = false;
        let result = self.forward_loss(ids, &targets, batch, 0.0, 0.0, 0);
        self.training = was;
        result?;
        self.ready = false;
        self.pending_loss = false;
        let last = self.params.len() - 1;
        let n = ids.len();
        let mut logits = self.ops.device().alloc::<f32>(n * self.config.vocab_size)?;
        if let Some(f) = &self.fast {
            let w = self.weights16[last].as_ref().expect("converted by the forward pass");
            self.ops.gemm_bf16(&Gemm::new(n, self.config.vocab_size, self.config.n_embd), &f.xf, w, (&mut logits).into(), Epilogue::Plain)?;
            return logits.download();
        }
        let a = self.acts.as_ref().expect("allocated");
        self.ops.gemm(&Gemm::new(n, self.config.vocab_size, self.config.n_embd).with_bf16(self.bf16), &a.xf, &self.params[last], &mut logits)?;
        logits.download()
    }
}

impl std::fmt::Debug for GpuModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuModel").field("config", &self.config).field("parameters", &self.params.len()).finish()
    }
}
