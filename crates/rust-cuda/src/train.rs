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

use rust_gpt::dataset::TokenDataset;
use rust_gpt::model::GptConfig;
use rust_gpt::trainer::{StepLog, TrainConfig, TrainState};
use rust_grad::optim::AdamWState;
use rust_math::{MathError, Rng, RngState, Tensor};

use crate::parallel::{self, AllReduce};
use crate::{AdamWStep, DataParallel, DeviceBuffer, Error, GpuModel, MicroBatch, Result};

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

/// Trains `model` as `rust_gpt::trainer::train_resumable` trains a `Gpt`: AdamW on random
/// batches of `train`, warm-up and cosine schedule, gradient accumulation and clipping,
/// validation every `eval_interval` steps. Every `config.save_interval` steps (except
/// after the last) `on_save` receives the model and the current [`TrainState`]; passing
/// that state back as `resume`, with a model holding the saved weights, continues
/// **bit-identically** on the GPU. Returns the logs of the steps run by this call.
///
/// # Errors
/// * `Error::Gpt` for an invalid configuration and dataset errors.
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
    train_replicas(std::slice::from_mut(model), None, train, val, config, resume, on_step, on_save)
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
    let (replicas, comm) = model.parts();
    train_replicas(replicas, comm, train, val, config, resume, on_step, on_save)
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
        None => replicas.iter().map(GpuAdamW::new).collect::<Result<Vec<_>>>()?,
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
            replicas.iter().map(|r| GpuAdamW::from_state(r, &state.optimizer)).collect::<Result<Vec<_>>>()?
        }
    };
    let block = replicas[0].config().block_size;
    // as the CPU: the loss gradient is scaled by T::from_f64(1 / grad_accum)
    let grad_scale = if config.grad_accum == 1 { 1.0 } else { (1.0 / config.grad_accum as f64) as f32 };
    let mut logs = Vec::with_capacity(config.steps - first);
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
        let micro: Vec<MicroBatch<'_>> =
            batches.iter().map(|(b, seed)| MicroBatch { ids: &b.inputs, targets: &b.targets, batch: b.batch_size, seed: *seed }).collect();
        let losses = parallel::step(replicas, comm.as_deref_mut(), &micro, grad_scale)?;
        let train_loss = losses.iter().fold(0.0, |acc, l| acc + l) / config.grad_accum as f64;
        // every replica holds the same sum: one norm decides for all
        let total = replicas[0].gradient_norm()?;
        let grad_norm = match config.grad_clip {
            // clip_grad_norm with max_norm = T::from_f64(c): the threshold, the factor and the
            // returned norm are rounded to f32
            Some(c) => {
                let max = f64::from(c as f32);
                if total > max {
                    let alpha = (max / (total + 1e-12)) as f32;
                    replicas.iter_mut().try_for_each(|r| r.scale_gradients(alpha))?;
                }
                f64::from(total as f32)
            }
            None => total,
        };
        for (r, opt) in replicas.iter_mut().zip(&mut opts) {
            opt.step(r, lr as f32, config.weight_decay as f32)?;
            r.zero_grad()?;
        }
        let last = step + 1 == config.steps;
        let val_loss = match val {
            Some(v) if (step + 1) % config.eval_interval == 0 || last => {
                Some(evaluate(&mut replicas[0], v, config.batch_size, config.eval_batches, &mut rng)?)
            }
            _ => None,
        };
        let log = StepLog { step, train_loss, val_loss, learning_rate: lr, grad_norm };
        on_step(&log);
        logs.push(log);
        if !last && config.save_interval.is_some_and(|n| (step + 1) % n == 0) {
            let state = TrainState { step: step + 1, rng: rng.state(), optimizer: opts[0].state(&replicas[0])?, dropout: dropout_states(&masks, count) };
            on_save(&replicas[0], &state)?;
        }
    }
    Ok(logs)
}
