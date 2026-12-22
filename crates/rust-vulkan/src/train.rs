//! Training on a Vulkan GPU (stage V4): [`train_resumable`] is
//! `rust_gpt::trainer::train_resumable` with the model, gradients and AdamW moments on the
//! device, as rust-cuda's trainer. Batches come from the same [`Rng`] in the same order, the
//! learning-rate schedule, clipping and AdamW arithmetic are the CPU's, and the saved
//! [`TrainState`] has the same layout, so a run can be continued by `rustgpt`, `rustgpt-gpu`
//! or `rustgpt-vk` (bit for bit only by the one that saved it on the same device: products
//! round differently, and the CPU draws dropout masks differently).
//!
//! The dropout masks are drawn as rust-cuda draws them (one seed per micro-batch from one
//! generator, the same counter-based masks), so with the same weights and state the two GPU
//! trainers drop the same elements.

use rust_gpt::dataset::{TokenDataset, IGNORE};
use rust_gpt::model::GptConfig;
use rust_gpt::trainer::{non_finite_error, OptimizerKind, StepLog, TrainConfig, TrainState, MAX_NON_FINITE_STEPS};
use rust_grad::optim::{AdamWState, OptimizerState};
use rust_math::{Rng, RngState, Tensor};

use crate::{AdamWStep, Buffer, Error, GpuModel, Result};

/// Seeds the dropout-mask generator of a fresh run from the model seed (as rust-cuda).
const DROPOUT_STREAM: u64 = 0x6a09_e667_f3bc_c908;

/// AdamW (decoupled weight decay, β = 0.9, 0.999, ε = 1e-8, as `rust_grad::optim::AdamW`)
/// with its moments on the device. The moments get the CPU's bits; the parameters differ by
/// the GPU's division and square root (see [`crate::Ops::adamw`]).
pub struct GpuAdamW {
    m: Vec<Buffer<f32>>,
    v: Vec<Buffer<f32>>,
    steps: i32,
}

impl GpuAdamW {
    /// Zero moments for every parameter of `model`.
    ///
    /// # Errors
    /// [`Error::Vulkan`] if an allocation fails.
    pub fn new(model: &GpuModel) -> Result<Self> {
        let dev = model.ops().device();
        let zeros = || model.parameters().iter().map(|p| dev.alloc(p.len())).collect::<Result<Vec<_>>>();
        Ok(Self { m: zeros()?, v: zeros()?, steps: 0 })
    }

    /// Restores a CPU optimiser state (`None` moments start at zero, as on the CPU).
    ///
    /// # Errors
    /// [`Error::Config`] if the step count is negative or the moments do not fit the model's
    /// parameters; [`Error::Vulkan`] if an allocation fails.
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
    /// [`Error::Vulkan`] if the device was lost.
    pub fn state(&self, model: &GpuModel) -> Result<AdamWState<f32>> {
        let moments = model
            .parameter_shapes()
            .iter()
            .zip(self.m.iter().zip(&self.v))
            .map(|(shape, (m, v))| Ok(Some((Tensor::new(shape.clone(), m.download()?)?, Tensor::new(shape.clone(), v.download()?)?))))
            .collect::<Result<Vec<_>>>()?;
        Ok(AdamWState { steps: self.steps, moments })
    }

    /// One update of every parameter of `model` from its accumulated gradient (one batch of
    /// dispatches; waits for it).
    ///
    /// # Errors
    /// [`Error::Config`] if `model` is not the one this optimiser was made for;
    /// [`Error::Vulkan`] if the batch fails.
    pub fn step(&mut self, model: &GpuModel, lr: f32, weight_decay: f32) -> Result<()> {
        if model.parameters().len() != self.m.len() || model.parameters().iter().zip(&self.m).any(|(p, m)| p.len() != m.len()) {
            return Err(Error::Config("the optimiser belongs to another model".into()));
        }
        let step = AdamWStep::new(lr, weight_decay, self.steps + 1);
        let ops = model.ops();
        let mut cmd = ops.device().commands()?;
        for (((p, g), m), v) in model.parameters().iter().zip(model.gradients()).zip(&self.m).zip(&self.v) {
            ops.adamw(&mut cmd, p, g, m, v, step)?;
        }
        cmd.submit()?;
        self.steps += 1;
        Ok(())
    }
}

/// Number of dropout generators in a `TrainState` of `config`'s model (`Gpt::dropouts`:
/// the embedding's, then attention, residual and MLP per layer).
pub fn dropout_count(config: &GptConfig) -> usize {
    1 + 3 * config.n_layer
}

/// The GPU draws one mask seed per micro-batch from a single generator, saved as the
/// state's first dropout generator. The others are filled with independent streams, so that
/// the CPU trainer can continue the run too (as rust-cuda).
fn dropout_states(generator: &Rng, count: usize) -> Vec<RngState> {
    let first = generator.state();
    let base = first.words[0];
    std::iter::once(first).chain((1..count).map(|i| Rng::new(base ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)).state())).collect()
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

/// Trains `model` as `rust_gpt::trainer::train_resumable` trains a `Gpt`: AdamW on random
/// batches of `train`, warm-up and cosine schedule, gradient accumulation and clipping,
/// validation every `eval_interval` steps. Every `config.save_interval` steps (except after
/// the last) `on_save` receives the model and the current [`TrainState`]; passing that state
/// back as `resume`, with a model holding the saved weights, continues **bit-identically**
/// on the same device. Returns the logs of the steps run by this call.
///
/// With `grad_accum > 1` every trained target weighs `1 / total` (`total` = the step's targets
/// other than `IGNORE` over all micro-batches), as in one batch of them all, and the logged
/// loss is the per-target mean; with equal counts this is plain averaging, bit for bit.
///
/// A step whose loss or gradient norm is NaN or ±∞, or that has no trained target, is skipped
/// (`StepLog::skipped`): no clipping, no AdamW step, the gradients are cleared. The schedule
/// and `TrainState::step` still move on (on purpose, as on the CPU). Only a finite step resets
/// the count of non-finite steps in a row.
///
/// # Errors
/// * [`Error::Gpt`] for an invalid configuration and dataset errors, and (`Data`) after
///   `MAX_NON_FINITE_STEPS` non-finite steps in a row; `on_save` is not called for that end.
/// * [`Error::Config`] for Muon (not on Vulkan yet), or a `resume` state that is complete or
///   does not fit the model.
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
    train_resumable_until(model, train, val, config, resume, on_step, on_save, || false)
}

/// [`train_resumable`] that also asks `stop` after every step but the last: when it returns
/// `true`, `on_save` receives the state after that step (as at a save interval) and training
/// ends early. Resuming from the saved state continues bit-identically.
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
    mut on_step: impl FnMut(&StepLog),
    mut on_save: impl FnMut(&GpuModel, &TrainState<f32>) -> Result<()>,
    mut stop: impl FnMut() -> bool,
) -> Result<Vec<StepLog>> {
    config.validate()?;
    if config.optimizer != OptimizerKind::AdamW {
        return Err(Error::Config("the Vulkan trainer has AdamW only (Muon runs on the CPU and with rustgpt-gpu)".into()));
    }
    let count = dropout_count(model.config());
    let mut rng = Rng::new(config.seed);
    let mut masks = Rng::new(model.config().seed ^ DROPOUT_STREAM);
    let mut first = 0;
    let mut opt = match resume {
        None => GpuAdamW::new(model)?,
        Some(state) => {
            if state.step >= config.steps {
                return Err(Error::Config(format!("training is already complete ({} of {} steps)", state.step, config.steps)));
            }
            if state.dropout.len() != count {
                return Err(Error::Config("the training state does not fit the model".into()));
            }
            let OptimizerState::AdamW(adamw) = &state.optimizer else {
                return Err(Error::Config("the saved optimiser state belongs to another optimiser".into()));
            };
            first = state.step;
            rng = Rng::from_state(state.rng)?;
            masks = Rng::from_state(state.dropout[0])?;
            GpuAdamW::from_state(model, adamw)?
        }
    };
    let block = model.config().block_size;
    let mut logs = Vec::with_capacity(config.steps - first);
    // non-finite steps in a row (not saved: a resumed run starts again from 0)
    let mut non_finite = 0;
    model.set_training(true);
    model.zero_grad()?;
    for step in first..config.steps {
        let lr = config.learning_rate_at(step);
        // as the CPU trainer: all micro-batches first (the batch generator is used in the same
        // order), so every trained target weighs 1 / total_valid, as in one large batch
        let batches = (0..config.grad_accum).map(|_| train.random_batch(config.batch_size, block, &mut rng)).collect::<rust_gpt::Result<Vec<_>>>()?;
        let valid: Vec<usize> = batches.iter().map(|b| b.targets.iter().filter(|&&t| t != IGNORE).count()).collect();
        let total_valid: usize = valid.iter().sum();
        let equal = valid.iter().all(|&v| v == valid[0]);
        let (mut train_loss, mut weighted_loss) = (0.0, 0.0);
        if total_valid > 0 {
            for (b, &v) in batches.iter().zip(&valid) {
                // the model divides grad_scale by the batch's kept targets: each target gets
                // 1 / total_valid. With equal counts v / total_valid is exactly 1 / grad_accum
                // (one correctly rounded division of the same value), the old scale bit for bit
                let grad_scale = (v as f64 / total_valid as f64) as f32;
                let l = model.forward_backward(&b.inputs, &b.targets, b.batch_size, grad_scale, masks.next_u64())?;
                train_loss += l;
                weighted_loss += l * v as f64;
            }
        }
        // the per-target mean of the step; with equal counts the old mean of micro-batch means
        let train_loss = match (total_valid, equal) {
            (0, _) => 0.0,
            (_, true) => train_loss / config.grad_accum as f64,
            (_, false) => weighted_loss / total_valid as f64,
        };
        // the norm is reduced on the device (`sum_squares`); a NaN/±∞ gradient makes it non-finite
        // (0 without a trained target: nothing was accumulated since the last `zero_grad`)
        let total = if total_valid == 0 { 0.0 } else { model.gradient_norm()? };
        // as the CPU trainer: a non-finite loss or norm, or a step without trained targets, is
        // skipped (no clipping, no AdamW step, gradients cleared); MAX_NON_FINITE_STEPS
        // non-finite steps in a row end training
        let finite = train_loss.is_finite() && total.is_finite();
        let skipped = !finite || total_valid == 0;
        let grad_norm = match config.grad_clip {
            // clip_grad_norm with max_norm = T::from_f64(c): the threshold, the factor and the
            // returned norm are rounded to f32
            Some(c) if !skipped => {
                let max = f64::from(c as f32);
                if total > max {
                    model.scale_gradients((max / (total + 1e-12)) as f32)?;
                }
                f64::from(total as f32)
            }
            _ => total,
        };
        // only a finite step (also a skipped one without trained targets) ends a non-finite run
        non_finite = if finite { 0 } else { non_finite + 1 };
        if !skipped {
            opt.step(model, lr as f32, config.weight_decay as f32)?;
        }
        model.zero_grad()?;
        let last = step + 1 == config.steps;
        let val_loss = match val {
            Some(v) if (step + 1) % config.eval_interval == 0 || last => Some(evaluate(model, v, config.batch_size, config.eval_batches, &mut rng)?),
            _ => None,
        };
        let log = StepLog { step, train_loss, val_loss, learning_rate: lr, grad_norm, expert_imbalance: None, skipped };
        on_step(&log);
        logs.push(log);
        if non_finite >= MAX_NON_FINITE_STEPS {
            return Err(Error::Gpt(non_finite_error(step, train_loss, grad_norm)));
        }
        let stopping = !last && stop();
        if !last && (stopping || config.save_interval.is_some_and(|n| (step + 1) % n == 0)) {
            let state = TrainState { step: step + 1, rng: rng.state(), optimizer: OptimizerState::AdamW(opt.state(model)?), dropout: dropout_states(&masks, count) };
            on_save(model, &state)?;
        }
        if stopping {
            break;
        }
    }
    Ok(logs)
}
