//! Training on the GPU (stage G4): [`train_resumable`] is
//! `rust_gpt::trainer::train_resumable` with the model, gradients and AdamW moments on the
//! device. Batches come from the same [`Rng`] in the same order, the learning-rate schedule,
//! clipping and AdamW arithmetic are the CPU's, and the saved [`TrainState`] has the same
//! layout, so a run can be continued by either binary (bit for bit only by the one that
//! saved it: GPU and CPU products round differently, and dropout masks are drawn
//! differently).
//!
//! [`train_data_parallel`] (stage G6) runs the same loop on several GPUs: the
//! `grad_accum` micro-batches of a step are shared by the replicas of a [`DataParallel`].
//!
//! The optimiser is `TrainConfig::optimizer`: [`GpuAdamW`], or [`GpuMuon`] (Muon for the
//! block matrices, `rust_grad::optim::Muon` with f32 GEMMs, equal to rounding).

use rust_gpt::dataset::{TokenDataset, IGNORE};
use rust_gpt::model::GptConfig;
use rust_gpt::trainer::{max_imbalance, non_finite_error, orthogonal_parameters, OptimizerKind, StepLog, TrainConfig, TrainState, MAX_NON_FINITE_STEPS};
use rust_gpt::transformer::update_bias;
use rust_grad::optim::{muon_scale, AdamWState, MuonState, OptimizerState, NS_COEFFICIENTS, NS_EPS, NS_STEPS};
use rust_math::{MathError, Rng, RngState, Tensor};

use crate::parallel::{self, AllReduce};
use crate::{AdamWStep, DataParallel, DeviceBuffer, Error, Gemm, GpuModel, MicroBatch, Ops, Result};

/// Seeds the dropout-mask generator of a fresh run from the model seed.
const DROPOUT_STREAM: u64 = 0x6a09_e667_f3bc_c908;

fn math(e: MathError) -> Error {
    Error::Gpt(e.into())
}

/// AdamW (decoupled weight decay, β = 0.9, 0.999, ε = 1e-8, as `rust_grad::optim::AdamW`)
/// with its moments on the device.
pub struct GpuAdamW {
    m: Vec<DeviceBuffer<f32>>,
    v: Vec<DeviceBuffer<f32>>,
    steps: i32,
}

impl GpuAdamW {
    /// Zero moments for every parameter of `model`.
    ///
    /// # Errors
    /// `Error::Driver` if an allocation fails.
    pub fn new(model: &GpuModel) -> Result<Self> {
        let dev = model.ops().device();
        let zeros = || model.parameters().iter().map(|p| dev.alloc(p.len())).collect::<Result<Vec<_>>>();
        Ok(Self { m: zeros()?, v: zeros()?, steps: 0 })
    }

    /// Restores a CPU optimiser state (`None` moments start at zero, as on the CPU).
    ///
    /// # Errors
    /// `Error::Config` if the step count is negative or the moments do not fit the model's
    /// parameters; `Error::Driver` if a copy fails.
    pub fn from_state(model: &GpuModel, state: &AdamWState<f32>) -> Result<Self> {
        let shapes = model.parameter_shapes();
        if state.steps < 0 || state.moments.len() != shapes.len() {
            return Err(Error::Config("the optimiser state does not fit the model".into()));
        }
        let mut opt = Self::new(model)?;
        for (i, moments) in state.moments.iter().enumerate() {
            let Some((m, v)) = moments else { continue };
            if m.shape().dims() != shapes[i] || v.shape().dims() != shapes[i] {
                return Err(Error::Config(format!("optimiser moment {i} does not have its parameter's shape")));
            }
            opt.m[i].copy_from_host(m.as_slice())?;
            opt.v[i].copy_from_host(v.as_slice())?;
        }
        opt.steps = state.steps;
        Ok(opt)
    }

    /// Steps taken so far.
    pub fn steps(&self) -> i32 {
        self.steps
    }

    /// Downloads the step count and moments in `rust_grad`'s layout.
    ///
    /// # Errors
    /// `Error::Driver` if a copy fails.
    pub fn state(&self, model: &GpuModel) -> Result<AdamWState<f32>> {
        let moments = model
            .parameter_shapes()
            .iter()
            .zip(self.m.iter().zip(&self.v))
            .map(|(shape, (m, v))| {
                let m = Tensor::new(shape.clone(), m.download()?).map_err(math)?;
                let v = Tensor::new(shape.clone(), v.download()?).map_err(math)?;
                Ok(Some((m, v)))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(AdamWState { steps: self.steps, moments })
    }

    /// One update of every parameter of `model` from its accumulated gradient.
    ///
    /// # Errors
    /// `Error::Config` if `model` is not the one this optimiser was made for;
    /// `Error::Driver` if a launch fails.
    pub fn step(&mut self, model: &mut GpuModel, lr: f32, weight_decay: f32) -> Result<()> {
        if model.parameters().len() != self.m.len() {
            return Err(Error::Config("the optimiser belongs to another model".into()));
        }
        let step = AdamWStep::new(lr, weight_decay, self.steps + 1);
        let (ops, params, grads) = model.parameters_and_gradients();
        for (((p, g), m), v) in params.iter_mut().zip(grads).zip(&mut self.m).zip(&mut self.v) {
            ops.adamw(p, g, m, v, step)?;
        }
        self.steps += 1;
        Ok(())
    }
}

/// Work buffers of the Newton–Schulz iteration for one matrix shape `rows × cols`.
struct NsScratch {
    rows: usize,
    cols: usize,
    /// The iterate and the next one (`rows × cols`).
    x: DeviceBuffer<f32>,
    y: DeviceBuffer<f32>,
    /// `X·Xᵀ` (or `Xᵀ·X` for a tall matrix) and `b·A + c·A²`, both `s × s` with
    /// `s = min(rows, cols)`.
    gram: DeviceBuffer<f32>,
    poly: DeviceBuffer<f32>,
}

impl NsScratch {
    /// Runs `steps` iterations on `self.x` (already normalised), as
    /// `rust_grad::optim::newton_schulz`: `A = X·Xᵀ`, `X ← a·X + (b·A + c·A²)·X` for a wide
    /// matrix, `A = Xᵀ·X`, `X ← a·X + X·(b·A + c·A²)` for a tall one. The result is in `self.x`.
    fn iterate(&mut self, ops: &Ops, steps: usize) -> Result<()> {
        let (r, c) = (self.rows, self.cols);
        let tall = r > c;
        let s = r.min(c);
        let (a, b, cc) = NS_COEFFICIENTS;
        let (a, b, cc) = (a as f32, b as f32, cc as f32);
        for _ in 0..steps {
            let gram = if tall { Gemm::new(c, c, r).trans_a() } else { Gemm::new(r, r, c).trans_b() };
            ops.gemm(&gram, &self.x, &self.x, &mut self.gram)?;
            ops.gemm(&Gemm::new(s, s, s).scale(cc, 0.0), &self.gram, &self.gram, &mut self.poly)?;
            ops.axpy(&mut self.poly, b, &self.gram)?;
            // y = poly·x + a·x (or x·poly + a·x), then swap
            self.y.copy_from(&self.x)?;
            if tall {
                ops.gemm(&Gemm::new(r, c, c).scale(1.0, a), &self.x, &self.poly, &mut self.y)?;
            } else {
                ops.gemm(&Gemm::new(r, c, r).scale(1.0, a), &self.poly, &self.x, &mut self.y)?;
            }
            std::mem::swap(&mut self.x, &mut self.y);
        }
        Ok(())
    }
}

/// Muon on the device, as `rust_grad::optim::Muon` in `f32` (Nesterov, [`NS_STEPS`]
/// Newton–Schulz iterations as f32 GEMMs, AdamW with β = 0.9, 0.999, ε = 1e-8 for the
/// parameters that [`orthogonal_parameters`] leaves out). Equal to the CPU to rounding; a
/// run on one device is deterministic. All buffers are allocated up front (one set of
/// Newton–Schulz buffers per matrix shape).
pub struct GpuMuon {
    orthogonal: Vec<bool>,
    momentum: f32,
    /// Momentum buffers of the Muon parameters.
    buffers: Vec<Option<DeviceBuffer<f32>>>,
    /// AdamW moments of the other parameters.
    moments: Vec<Option<(DeviceBuffer<f32>, DeviceBuffer<f32>)>>,
    scratch: Vec<NsScratch>,
    /// Index into `scratch` of each Muon parameter.
    scratch_of: Vec<usize>,
    steps: i32,
}

impl GpuMuon {
    /// Zero buffers for `model` with momentum `μ` in `[0, 1)`.
    ///
    /// # Errors
    /// `Error::Config` for a momentum outside `[0, 1)`; `Error::Driver` if an allocation fails.
    pub fn new(model: &GpuModel, momentum: f64) -> Result<Self> {
        if !(0.0..1.0).contains(&momentum) {
            return Err(Error::Config(format!("the Muon momentum must be in [0, 1), got {momentum}")));
        }
        let dev = model.ops().device();
        let shapes = model.parameter_shapes();
        let orthogonal = orthogonal_parameters(model.config(), shapes);
        let (mut buffers, mut moments) = (Vec::new(), Vec::new());
        let (mut scratch, mut scratch_of): (Vec<NsScratch>, Vec<usize>) = (Vec::new(), Vec::new());
        for (shape, &muon) in shapes.iter().zip(&orthogonal) {
            let n = shape.iter().product();
            if muon {
                let (rows, cols) = (shape[0], shape[1]);
                let at = match scratch.iter().position(|s| (s.rows, s.cols) == (rows, cols)) {
                    Some(at) => at,
                    None => {
                        let s = rows.min(cols);
                        scratch.push(NsScratch { rows, cols, x: dev.alloc(n)?, y: dev.alloc(n)?, gram: dev.alloc(s * s)?, poly: dev.alloc(s * s)? });
                        scratch.len() - 1
                    }
                };
                buffers.push(Some(dev.alloc(n)?));
                moments.push(None);
                scratch_of.push(at);
            } else {
                buffers.push(None);
                moments.push(Some((dev.alloc(n)?, dev.alloc(n)?)));
                scratch_of.push(usize::MAX);
            }
        }
        Ok(Self { orthogonal, momentum: momentum as f32, buffers, moments, scratch, scratch_of, steps: 0 })
    }

    /// Restores a CPU optimiser state (`None` buffers start at zero, as on the CPU).
    ///
    /// # Errors
    /// `Error::Config` for a bad momentum, a negative step count, or buffers that do not fit
    /// the model's parameters (also a buffer of the other optimiser); `Error::Driver` if a
    /// copy fails.
    pub fn from_state(model: &GpuModel, momentum: f64, state: &MuonState<f32>) -> Result<Self> {
        let shapes = model.parameter_shapes();
        if state.steps < 0 || state.momentum.len() != shapes.len() || state.moments.len() != shapes.len() {
            return Err(Error::Config("the optimiser state does not fit the model".into()));
        }
        let mut opt = Self::new(model, momentum)?;
        for (i, shape) in shapes.iter().enumerate() {
            let fits = |t: &rust_math::Tensor<f32>| t.shape().dims() == *shape;
            match (&mut opt.buffers[i], &state.momentum[i], &mut opt.moments[i], &state.moments[i]) {
                (_, None, _, None) => {}
                (Some(buf), Some(b), _, None) if fits(b) => buf.copy_from_host(b.as_slice())?,
                (_, None, Some((m, v)), Some((sm, sv))) if fits(sm) && fits(sv) => {
                    m.copy_from_host(sm.as_slice())?;
                    v.copy_from_host(sv.as_slice())?;
                }
                _ => return Err(Error::Config(format!("optimiser state {i} does not fit its parameter"))),
            }
        }
        opt.steps = state.steps;
        Ok(opt)
    }

    /// Which parameters take the Muon update.
    pub fn orthogonal(&self) -> &[bool] {
        &self.orthogonal
    }

    /// Steps taken so far.
    pub fn steps(&self) -> i32 {
        self.steps
    }

    /// Downloads the step count and buffers in `rust_grad`'s layout.
    ///
    /// # Errors
    /// `Error::Driver` if a copy fails.
    pub fn state(&self, model: &GpuModel) -> Result<MuonState<f32>> {
        let shapes = model.parameter_shapes();
        let tensor = |shape: &Vec<usize>, b: &DeviceBuffer<f32>| Tensor::new(shape.clone(), b.download()?).map_err(math);
        let momentum = shapes.iter().zip(&self.buffers).map(|(s, b)| b.as_ref().map(|b| tensor(s, b)).transpose()).collect::<Result<Vec<_>>>()?;
        let moments = shapes
            .iter()
            .zip(&self.moments)
            .map(|(s, mv)| mv.as_ref().map(|(m, v)| Ok((tensor(s, m)?, tensor(s, v)?))).transpose())
            .collect::<Result<Vec<_>>>()?;
        Ok(MuonState { steps: self.steps, momentum, moments })
    }

    /// One update of every parameter of `model` from its accumulated gradient. Waits for
    /// the device once per Muon matrix (its Frobenius norm).
    ///
    /// # Errors
    /// `Error::Config` if `model` is not the one this optimiser was made for;
    /// `Error::Driver` if a launch fails.
    pub fn step(&mut self, model: &mut GpuModel, lr: f32, weight_decay: f32) -> Result<()> {
        if model.parameter_shapes().len() != self.orthogonal.len() {
            return Err(Error::Config("the optimiser belongs to another model".into()));
        }
        let adam = AdamWStep::new(lr, weight_decay, self.steps + 1);
        let shapes = model.parameter_shapes().to_vec();
        let (ops, params, grads) = model.parameters_and_gradients();
        let mu = self.momentum;
        for (i, (p, g)) in params.iter_mut().zip(grads).enumerate() {
            if let Some((m, v)) = &mut self.moments[i] {
                ops.adamw(p, g, m, v, adam)?;
                continue;
            }
            let buf = self.buffers[i].as_mut().expect("a Muon parameter has a buffer");
            let s = &mut self.scratch[self.scratch_of[i]];
            // M ← μ·M + G (M starts at zero), U = G + μ·M
            ops.scale(buf, mu)?;
            ops.add_assign(buf, g)?;
            s.x.copy_from(g)?;
            ops.axpy(&mut s.x, mu, buf)?;
            let norm = ops.sum_squares(&[&s.x])?.sqrt();
            ops.scale(&mut s.x, (1.0 / (norm + NS_EPS)) as f32)?;
            s.iterate(ops, NS_STEPS)?;
            let rate = lr * muon_scale(shapes[i][0], shapes[i][1]) as f32;
            ops.scale(p, 1.0 - lr * weight_decay)?;
            ops.axpy(p, -rate, &s.x)?;
        }
        self.steps += 1;
        Ok(())
    }
}

/// The optimiser of one replica.
enum GpuOptimizer {
    AdamW(GpuAdamW),
    Muon(GpuMuon),
}

impl GpuOptimizer {
    fn new(model: &GpuModel, kind: OptimizerKind) -> Result<Self> {
        Ok(match kind {
            OptimizerKind::AdamW => Self::AdamW(GpuAdamW::new(model)?),
            OptimizerKind::Muon { momentum } => Self::Muon(GpuMuon::new(model, momentum)?),
        })
    }

    fn from_state(model: &GpuModel, kind: OptimizerKind, state: &OptimizerState<f32>) -> Result<Self> {
        match (kind, state) {
            (OptimizerKind::AdamW, OptimizerState::AdamW(s)) => Ok(Self::AdamW(GpuAdamW::from_state(model, s)?)),
            (OptimizerKind::Muon { momentum }, OptimizerState::Muon(s)) => Ok(Self::Muon(GpuMuon::from_state(model, momentum, s)?)),
            _ => Err(Error::Config("the saved optimiser state belongs to another optimiser".into())),
        }
    }

    fn state(&self, model: &GpuModel) -> Result<OptimizerState<f32>> {
        Ok(match self {
            Self::AdamW(o) => OptimizerState::AdamW(o.state(model)?),
            Self::Muon(o) => OptimizerState::Muon(o.state(model)?),
        })
    }

    fn step(&mut self, model: &mut GpuModel, lr: f32, weight_decay: f32) -> Result<()> {
        match self {
            Self::AdamW(o) => o.step(model, lr, weight_decay),
            Self::Muon(o) => o.step(model, lr, weight_decay),
        }
    }
}

/// Number of dropout generators in a `TrainState` of `config`'s model (`Gpt::dropouts`:
/// the embedding's, then attention, residual and MLP per layer).
pub fn dropout_count(config: &GptConfig) -> usize {
    1 + 3 * config.n_layer
}

/// The GPU draws one mask seed per batch from a single generator, saved as the state's
/// first dropout generator. The others are filled with independent streams, so that the CPU
/// trainer can continue the run too.
fn dropout_states(generator: &Rng, count: usize) -> Vec<RngState> {
    let first = generator.state();
    let base = first.words[0];
    std::iter::once(first)
        .chain((1..count).map(|i| Rng::new(base ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)).state()))
        .collect()
}

/// Mean loss over `batches` random batches of `data` in evaluation mode (as
/// `rust_gpt::trainer::evaluate`). The model's previous mode is restored.
///
/// # Errors
/// Dataset errors (too short) and model errors.
pub fn evaluate(model: &mut GpuModel, data: &TokenDataset, batch_size: usize, batches: usize, rng: &mut Rng) -> Result<f64> {
    let was_training = model.is_training();
    model.set_training(false);
    let block = model.config().block_size;
    let mut eval = || -> Result<f64> {
        let mut total = 0.0;
        for _ in 0..batches {
            let b = data.random_batch(batch_size, block, rng)?;
            total += model.loss(&b.inputs, &b.targets, b.batch_size)?;
        }
        Ok(total / batches as f64)
    };
    let result = eval();
    model.set_training(was_training);
    result
}

/// Trains `model` as `rust_gpt::trainer::train_resumable` trains a `Gpt`: AdamW or Muon
/// (`config.optimizer`) on random
/// batches of `train`, warm-up and cosine schedule, gradient accumulation and clipping,
/// validation every `eval_interval` steps. Every `config.save_interval` steps (except
/// after the last) `on_save` receives the model and the current [`TrainState`]; passing
/// that state back as `resume`, with a model holding the saved weights, continues
/// **bit-identically** on the GPU. Returns the logs of the steps run by this call.
///
/// With `grad_accum > 1` every trained target weighs `1 / total` (`total` = the step's targets
/// other than `IGNORE` over all micro-batches), as in one batch of them all, and the logged
/// loss is the per-target mean; with equal counts (always without a fine-tuning mask) this is
/// plain averaging, bit for bit.
///
/// A step whose loss or gradient norm is NaN or ±∞, or that has no trained target, is skipped
/// (`StepLog::skipped`): no clipping, no optimiser step, the gradients are cleared, the expert
/// biases stay. The schedule and `TrainState::step` still move on (on purpose, as on the CPU).
/// Only a finite step resets the count of non-finite steps in a row.
///
/// # Errors
/// * `Error::Gpt` for an invalid configuration and dataset errors, and (`Data`) after
///   `MAX_NON_FINITE_STEPS` non-finite steps in a row; `on_save` is not called for that end.
/// * `Error::Config` for a `resume` state that is complete or does not fit the model.
/// * Model errors, and any error returned by `on_save`.
pub fn train_resumable(
    model: &mut GpuModel,
    train: &TokenDataset,
    val: Option<&TokenDataset>,
    config: &TrainConfig,
    resume: Option<TrainState<f32>>,
    on_step: impl FnMut(&StepLog),
    on_save: impl FnMut(&GpuModel, &TrainState<f32>) -> Result<()>,
) -> Result<Vec<StepLog>> {
    train_replicas(std::slice::from_mut(model), None, train, val, config, resume, on_step, on_save, || false)
}

/// [`train_resumable`] that also asks `stop` after every step but the last: when it returns
/// `true`, `on_save` receives the state after that step (as at a save interval) and training
/// ends early. The returned logs then end before `config.steps`; resuming from the saved
/// state continues bit-identically.
///
/// # Errors
/// As [`train_resumable`].
#[allow(clippy::too_many_arguments)]
pub fn train_resumable_until(
    model: &mut GpuModel,
    train: &TokenDataset,
    val: Option<&TokenDataset>,
    config: &TrainConfig,
    resume: Option<TrainState<f32>>,
    on_step: impl FnMut(&StepLog),
    on_save: impl FnMut(&GpuModel, &TrainState<f32>) -> Result<()>,
    stop: impl FnMut() -> bool,
) -> Result<Vec<StepLog>> {
    train_replicas(std::slice::from_mut(model), None, train, val, config, resume, on_step, on_save, stop)
}

/// [`train_resumable`] on every replica of `model`. The step's `config.grad_accum`
/// micro-batches are drawn as on one GPU (the same batches and dropout seeds) and shared
/// round-robin by the replicas, so `grad_accum` must be a multiple of `model.len()`. The
/// summed gradient is clipped and applied on every replica alike; validation and checkpoints
/// use the first replica. The saved [`TrainState`] is the one-GPU layout: a run can go on
/// with another number of GPUs (or on the CPU), equal to rounding, and continues bit for
/// bit on the same devices.
///
/// # Errors
/// As [`train_resumable`]; `Error::Config` if `grad_accum` is not a multiple of the number
/// of replicas.
pub fn train_data_parallel(
    model: &mut DataParallel,
    train: &TokenDataset,
    val: Option<&TokenDataset>,
    config: &TrainConfig,
    resume: Option<TrainState<f32>>,
    on_step: impl FnMut(&StepLog),
    on_save: impl FnMut(&GpuModel, &TrainState<f32>) -> Result<()>,
) -> Result<Vec<StepLog>> {
    train_data_parallel_until(model, train, val, config, resume, on_step, on_save, || false)
}

/// [`train_data_parallel`] with an early stop, as [`train_resumable_until`].
///
/// # Errors
/// As [`train_data_parallel`].
#[allow(clippy::too_many_arguments)]
pub fn train_data_parallel_until(
    model: &mut DataParallel,
    train: &TokenDataset,
    val: Option<&TokenDataset>,
    config: &TrainConfig,
    resume: Option<TrainState<f32>>,
    on_step: impl FnMut(&StepLog),
    on_save: impl FnMut(&GpuModel, &TrainState<f32>) -> Result<()>,
    stop: impl FnMut() -> bool,
) -> Result<Vec<StepLog>> {
    let (replicas, comm) = model.parts();
    train_replicas(replicas, comm, train, val, config, resume, on_step, on_save, stop)
}

#[allow(clippy::too_many_arguments)]
fn train_replicas(
    replicas: &mut [GpuModel],
    mut comm: Option<&mut AllReduce>,
    train: &TokenDataset,
    val: Option<&TokenDataset>,
    config: &TrainConfig,
    resume: Option<TrainState<f32>>,
    mut on_step: impl FnMut(&StepLog),
    mut on_save: impl FnMut(&GpuModel, &TrainState<f32>) -> Result<()>,
    mut stop: impl FnMut() -> bool,
) -> Result<Vec<StepLog>> {
    config.validate()?;
    let n = replicas.len();
    if !config.grad_accum.is_multiple_of(n) {
        return Err(Error::Config(format!(
            "gradient accumulation ({}) must be a multiple of the number of GPUs ({n}): each step's micro-batches are shared by them",
            config.grad_accum
        )));
    }
    let count = dropout_count(replicas[0].config());
    let mut rng = Rng::new(config.seed);
    let mut masks = Rng::new(replicas[0].config().seed ^ DROPOUT_STREAM);
    let mut first = 0;
    let mut opts = match resume {
        None => replicas.iter().map(|r| GpuOptimizer::new(r, config.optimizer)).collect::<Result<Vec<_>>>()?,
        Some(state) => {
            if state.step >= config.steps {
                return Err(Error::Config(format!("training is already complete ({} of {} steps)", state.step, config.steps)));
            }
            if state.dropout.len() != count {
                return Err(Error::Config("the training state does not fit the model".into()));
            }
            first = state.step;
            rng = Rng::from_state(state.rng).map_err(math)?;
            masks = Rng::from_state(state.dropout[0]).map_err(math)?;
            replicas.iter().map(|r| GpuOptimizer::from_state(r, config.optimizer, &state.optimizer)).collect::<Result<Vec<_>>>()?
        }
    };
    let block = replicas[0].config().block_size;
    let mut logs = Vec::with_capacity(config.steps - first);
    // non-finite steps in a row (not saved: a resumed run starts again from 0)
    let mut non_finite = 0;
    for r in replicas.iter_mut() {
        r.set_training(true);
        r.zero_grad()?;
    }
    for step in first..config.steps {
        let lr = config.learning_rate_at(step);
        let mut batches = Vec::with_capacity(config.grad_accum);
        for _ in 0..config.grad_accum {
            batches.push((train.random_batch(config.batch_size, block, &mut rng)?, masks.next_u64()));
        }
        // as the CPU trainer: every trained target (not IGNORE) weighs 1 / total_valid, as in
        // one batch of all micro-batches; the model divides a micro-batch's scale by its own
        // count. With equal counts v / total_valid is exactly the old 1 / grad_accum (one
        // correctly rounded division of the same value), so unmasked runs keep their bits
        let valid: Vec<usize> = batches.iter().map(|(b, _)| b.targets.iter().filter(|&&t| t != IGNORE).count()).collect();
        let total_valid: usize = valid.iter().sum();
        let equal = valid.iter().all(|&v| v == valid[0]);
        let train_loss = if total_valid == 0 {
            0.0
        } else {
            let micro: Vec<MicroBatch<'_>> =
                batches.iter().map(|(b, seed)| MicroBatch { ids: &b.inputs, targets: &b.targets, batch: b.batch_size, seed: *seed }).collect();
            let scales: Vec<f32> = valid.iter().map(|&v| (v as f64 / total_valid as f64) as f32).collect();
            // as the CPU: the load-balancing loss weighs T::from_f64(1 / grad_accum), mask or not
            let aux_scale = if config.grad_accum == 1 { 1.0 } else { (1.0 / config.grad_accum as f64) as f32 };
            let losses = parallel::step(replicas, comm.as_deref_mut(), &micro, &scales, aux_scale)?;
            if equal {
                // the old mean of micro-batch means
                losses.iter().fold(0.0, |acc, l| acc + l) / config.grad_accum as f64
            } else {
                losses.iter().zip(&valid).fold(0.0, |acc, (l, &v)| acc + l * v as f64) / total_valid as f64
            }
        };
        // every replica holds the same sum: one norm decides for all. It is reduced on the
        // device (`sum_squares`); a NaN/±∞ gradient makes it non-finite (0 without a trained
        // target: nothing was accumulated since the last `zero_grad`)
        let total = if total_valid == 0 { 0.0 } else { replicas[0].gradient_norm()? };
        // as the CPU trainer: a non-finite loss or norm, or a step without trained targets,
        // is skipped (no clipping, no optimiser step, gradients cleared); MAX_NON_FINITE_STEPS
        // non-finite steps in a row end training
        let finite = train_loss.is_finite() && total.is_finite();
        let skipped = !finite || total_valid == 0;
        let grad_norm = match config.grad_clip {
            // clip_grad_norm with max_norm = T::from_f64(c): the threshold, the factor and the
            // returned norm are rounded to f32
            Some(c) if !skipped => {
                let max = f64::from(c as f32);
                if total > max {
                    let alpha = (max / (total + 1e-12)) as f32;
                    replicas.iter_mut().try_for_each(|r| r.scale_gradients(alpha))?;
                }
                f64::from(total as f32)
            }
            _ => total,
        };
        // only a finite step (also a skipped one without trained targets) ends a non-finite run
        non_finite = if finite { 0 } else { non_finite + 1 };
        for (r, opt) in replicas.iter_mut().zip(&mut opts) {
            if !skipped {
                opt.step(r, lr as f32, config.weight_decay as f32)?;
            }
            r.zero_grad()?;
        }
        // a mixture of experts: the step's load over all replicas, and (as the CPU trainer,
        // Gpt::balance_experts) the same bias update on every replica
        let mut loads = replicas[0].take_expert_loads()?;
        for r in replicas.iter_mut().skip(1) {
            for (sum, l) in loads.iter_mut().zip(r.take_expert_loads()?) {
                sum.iter_mut().zip(l).for_each(|(a, b)| *a += b);
            }
        }
        let rate = replicas[0].config().moe.map_or(0.0, |m| m.bias_rate);
        // a skipped step's loads must not move the routing biases (as the CPU trainer)
        if rate > 0.0 && !skipped {
            let mut biases = replicas[0].expert_biases().to_vec();
            for (b, l) in biases.iter_mut().zip(&loads) {
                update_bias(b, l, rate);
            }
            replicas.iter_mut().try_for_each(|r| r.set_expert_biases(&biases))?;
        }
        let expert_imbalance = if skipped { None } else { max_imbalance(&loads) };
        let last = step + 1 == config.steps;
        let val_loss = match val {
            Some(v) if (step + 1) % config.eval_interval == 0 || last => {
                Some(evaluate(&mut replicas[0], v, config.batch_size, config.eval_batches, &mut rng)?)
            }
            _ => None,
        };
        let log = StepLog { step, train_loss, val_loss, learning_rate: lr, grad_norm, expert_imbalance, skipped };
        on_step(&log);
        logs.push(log);
        if non_finite >= MAX_NON_FINITE_STEPS {
            return Err(Error::Gpt(non_finite_error(step, train_loss, grad_norm)));
        }
        let stopping = !last && stop();
        if !last && (stopping || config.save_interval.is_some_and(|n| (step + 1) % n == 0)) {
            let state = TrainState { step: step + 1, rng: rng.state(), optimizer: opts[0].state(&replicas[0])?, dropout: dropout_states(&masks, count) };
            on_save(&replicas[0], &state)?;
        }
        if stopping {
            break;
        }
    }
    Ok(logs)
}
