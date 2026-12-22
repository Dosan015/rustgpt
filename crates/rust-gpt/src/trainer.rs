//! The training loop (stage 16).

use rust_grad::nn::Module;
use rust_grad::optim::{clip_grad_norm, AdamW, Muon, Optimizer, OptimizerState};
use rust_math::{Float, MathError, Rng, RngState, Tensor};

use crate::dataset::{TokenDataset, IGNORE};
use crate::model::{Architecture, Gpt, GptConfig};
use crate::transformer::imbalance;
use crate::{Error, Result};

/// The optimiser of a training run.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum OptimizerKind {
    /// AdamW for every parameter.
    #[default]
    AdamW,
    /// [`Muon`] (Nesterov, five Newton–Schulz steps) with this momentum for the matrices
    /// chosen by [`orthogonal_parameters`], AdamW for the rest; both with the run's learning
    /// rate and weight decay (Muon's update is scaled to AdamW's RMS).
    Muon {
        /// Momentum `μ` in `[0, 1)` (0.95 is usual).
        momentum: f64,
    },
}

impl OptimizerKind {
    /// The name used on the command line (`adamw`, `muon`).
    pub fn name(self) -> &'static str {
        match self {
            Self::AdamW => "adamw",
            Self::Muon { .. } => "muon",
        }
    }
}

/// Which parameters of a model with `config`, given their shapes in `Gpt::parameters()`
/// order, [`OptimizerKind::Muon`] orthogonalises: the matrices of the transformer blocks.
/// The embedding tables (the token table, and GPT-2's position table) and `lm_head` (the
/// last matrix) stay with AdamW, as do vectors (norms, biases).
pub fn orthogonal_parameters(config: &GptConfig, shapes: &[Vec<usize>]) -> Vec<bool> {
    let embeddings = match config.arch {
        Architecture::Gpt2 => 2,
        Architecture::Llama => 1,
    };
    let last_matrix = shapes.iter().rposition(|s| s.len() == 2);
    shapes.iter().enumerate().map(|(i, s)| s.len() == 2 && i >= embeddings && Some(i) != last_matrix).collect()
}

/// The CPU optimiser of [`train_resumable`].
enum AnyOptimizer<T: Float> {
    AdamW(AdamW<T>),
    Muon(Muon<T>),
}

impl<T: Float> AnyOptimizer<T> {
    fn new(gpt: &Gpt<T>, config: &TrainConfig) -> Result<Self> {
        let params = gpt.parameters();
        let (lr, wd) = (T::from_f64(config.learning_rate), T::from_f64(config.weight_decay));
        Ok(match config.optimizer {
            OptimizerKind::AdamW => Self::AdamW(AdamW::new(params, lr)?.with_weight_decay(wd)?),
            OptimizerKind::Muon { momentum } => {
                let shapes: Vec<Vec<usize>> = params.iter().map(|p| p.shape().dims()).collect();
                let orthogonal = orthogonal_parameters(gpt.config(), &shapes);
                Self::Muon(Muon::new(params, orthogonal, lr)?.with_weight_decay(wd)?.with_momentum(T::from_f64(momentum))?)
            }
        })
    }

    fn optimizer(&mut self) -> &mut dyn Optimizer<T> {
        match self {
            Self::AdamW(o) => o,
            Self::Muon(o) => o,
        }
    }

    fn state(&self) -> OptimizerState<T> {
        match self {
            Self::AdamW(o) => OptimizerState::AdamW(o.state()),
            Self::Muon(o) => OptimizerState::Muon(o.state()),
        }
    }

    fn load_state(&mut self, state: OptimizerState<T>) -> Result<()> {
        match (self, state) {
            (Self::AdamW(o), OptimizerState::AdamW(s)) => Ok(o.load_state(s)?),
            (Self::Muon(o), OptimizerState::Muon(s)) => Ok(o.load_state(s)?),
            _ => Err(Error::Config("the saved optimiser state belongs to another optimiser".into())),
        }
    }
}

/// Training hyper-parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainConfig {
    /// Number of optimisation steps.
    pub steps: usize,
    /// Sequences per batch.
    pub batch_size: usize,
    /// Batches whose gradients are summed (each target weighted by `1 / trained targets of
    /// the step`; see [`train_resumable`]) before one
    /// optimiser step: a step sees `batch_size × grad_accum` sequences, while memory holds the
    /// graph of one batch at a time. `1` is plain training.
    pub grad_accum: usize,
    /// Peak learning rate (reached after warm-up).
    pub learning_rate: f64,
    /// Final learning rate of the cosine decay.
    pub min_learning_rate: f64,
    /// Steps of linear warm-up from 0 to `learning_rate`.
    pub warmup_steps: usize,
    /// Decoupled weight decay (of every parameter).
    pub weight_decay: f64,
    /// AdamW, or Muon for the hidden matrices.
    pub optimizer: OptimizerKind,
    /// Clip the global gradient norm to this value.
    pub grad_clip: Option<f64>,
    /// Evaluate on the validation set every this many steps (and after the last step).
    pub eval_interval: usize,
    /// Batches averaged per evaluation.
    pub eval_batches: usize,
    /// Seed for batch sampling.
    pub seed: u64,
    /// Hand out a [`TrainState`] every this many steps (see [`train_resumable`]).
    pub save_interval: Option<usize>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            steps: 1000,
            batch_size: 16,
            grad_accum: 1,
            learning_rate: 3e-3,
            min_learning_rate: 3e-4,
            warmup_steps: 100,
            weight_decay: 0.01,
            optimizer: OptimizerKind::AdamW,
            grad_clip: Some(1.0),
            eval_interval: 100,
            eval_batches: 8,
            seed: 0,
            save_interval: None,
        }
    }
}

impl TrainConfig {
    /// Checks the hyper-parameters.
    ///
    /// # Errors
    /// [`Error::Config`] for zero sizes, negative/non-finite rates, or a Muon momentum
    /// outside `[0, 1)`.
    pub fn validate(&self) -> Result<()> {
        if [self.steps, self.batch_size, self.grad_accum, self.eval_interval, self.eval_batches].contains(&0) {
            return Err(Error::Config("steps, batch_size, grad_accum, eval_interval and eval_batches must be > 0".into()));
        }
        if self.save_interval == Some(0) {
            return Err(Error::Config("save_interval must be > 0".into()));
        }
        let rates = [self.learning_rate, self.min_learning_rate, self.weight_decay];
        if rates.iter().any(|r| !(r.is_finite() && *r >= 0.0)) || self.min_learning_rate > self.learning_rate {
            return Err(Error::Config("need finite 0 <= min_learning_rate <= learning_rate and weight_decay >= 0".into()));
        }
        if self.grad_clip.is_some_and(|c| !(c.is_finite() && c > 0.0)) {
            return Err(Error::Config("grad_clip must be > 0".into()));
        }
        if let OptimizerKind::Muon { momentum } = self.optimizer {
            if !(0.0..1.0).contains(&momentum) {
                return Err(Error::Config(format!("the Muon momentum must be in [0, 1), got {momentum}")));
            }
        }
        Ok(())
    }

    /// Learning rate at `step` (0-based): linear warm-up to `learning_rate`, then
    /// cosine decay to `min_learning_rate` at the last step.
    pub fn learning_rate_at(&self, step: usize) -> f64 {
        if step < self.warmup_steps {
            return self.learning_rate * (step + 1) as f64 / self.warmup_steps as f64;
        }
        let decay_steps = self.steps.saturating_sub(self.warmup_steps).max(1);
        let progress = ((step - self.warmup_steps) as f64 / decay_steps as f64).min(1.0);
        let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
        self.min_learning_rate + (self.learning_rate - self.min_learning_rate) * cosine
    }
}

/// Everything besides the weights, [`TrainConfig`] and data that the rest of a training
/// run depends on.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainState<T: Float> {
    /// Completed steps (the index of the next step).
    pub step: usize,
    /// Generator for batch sampling.
    pub rng: RngState,
    /// Optimiser step count and buffers (of [`TrainConfig::optimizer`]'s kind).
    pub optimizer: OptimizerState<T>,
    /// Generators of the model's dropout layers.
    pub dropout: Vec<RngState>,
}

/// What happened in one training step.
#[derive(Debug, Clone, PartialEq)]
pub struct StepLog {
    /// Step index (0-based).
    pub step: usize,
    /// Training loss of this step's batches (their mean with gradient accumulation).
    pub train_loss: f64,
    /// Validation loss, on evaluation steps.
    pub val_loss: Option<f64>,
    /// Learning rate used.
    pub learning_rate: f64,
    /// Global gradient norm before clipping.
    pub grad_norm: f64,
    /// A mixture of experts' load of this step: the largest [`imbalance`] over its layers
    /// (1 = every expert got the same number of routing slots); `None` for a dense model.
    pub expert_imbalance: Option<f64>,
    /// The step was skipped: its loss or gradient norm was not finite (NaN or ±∞; see
    /// [`MAX_NON_FINITE_STEPS`]), or none of its targets is trained (all [`IGNORE`]; loss and
    /// norm are then 0). No optimiser update, gradients cleared.
    pub skipped: bool,
}

/// [`train_resumable`] stops with an error after this many non-finite steps in a row (steps
/// whose loss or gradient norm is NaN or ±∞; a skipped step without trained targets breaks
/// the run), without handing out a [`TrainState`] for the step that caused the stop.
pub const MAX_NON_FINITE_STEPS: usize = 10;

/// The error that ends training after [`MAX_NON_FINITE_STEPS`] non-finite steps in a row at
/// `step` (shared by the CPU, CUDA and Vulkan trainers).
pub fn non_finite_error(step: usize, train_loss: f64, grad_norm: f64) -> Error {
    Error::Data(format!(
        "training stopped at step {step}: {MAX_NON_FINITE_STEPS} steps in a row had a non-finite loss or gradient norm \
         (last: loss {train_loss}, gradient norm {grad_norm}); the state of the step that caused the stop was not saved"
    ))
}

/// Mean loss over `batches` random batches in evaluation mode (no dropout, no gradients
/// kept). The model's previous mode is restored.
///
/// # Errors
/// Dataset errors (too short) and model errors.
pub fn evaluate<T: Float>(gpt: &Gpt<T>, data: &TokenDataset, batch_size: usize, batches: usize, rng: &mut Rng) -> Result<f64> {
    let was_training = gpt.is_training();
    gpt.set_training(false);
    let block = gpt.config().block_size;
    let result = (0..batches)
        .map(|_| {
            let b = data.random_batch(batch_size, block, rng)?;
            Ok(gpt.loss(&b.inputs, &b.targets, b.batch_size)?.item()?.to_f64())
        })
        .sum::<Result<f64>>()
        .map(|total| total / batches as f64);
    gpt.set_training(was_training);
    result
}

/// Trains `gpt` with [`TrainConfig::optimizer`] on random batches of `train`, calling `on_step` after every
/// step. Returns all step logs.
///
/// # Errors
/// [`Error::Config`] for an invalid configuration; dataset and model errors.
pub fn train<T: Float>(
    gpt: &Gpt<T>,
    train: &TokenDataset,
    val: Option<&TokenDataset>,
    config: &TrainConfig,
    on_step: impl FnMut(&StepLog),
) -> Result<Vec<StepLog>> {
    train_resumable(gpt, train, val, config, None, on_step, |_| Ok(()))
}

/// Like [`train`], but can stop and continue: every `config.save_interval` steps (except
/// after the last one) `on_save` receives the current [`TrainState`], to be stored together
/// with the weights. Passing it back as `resume`, with a model holding those weights and
/// the same configuration and data, continues **bit-identically** to an uninterrupted run.
/// Returns the logs of the steps run by this call.
///
/// # Errors
/// * [`Error::Config`] for an invalid configuration, or a `resume` state that is already
///   complete or does not fit the model.
/// * [`Error::Data`] after [`MAX_NON_FINITE_STEPS`] non-finite steps in a row (NaN or ±∞ loss
///   or gradient norm); `on_save` is not called for that run's end.
/// * Dataset and model errors, and any error returned by `on_save`.
///
/// With `grad_accum > 1` every trained target weighs `1 / total` (`total` = the step's
/// targets other than [`IGNORE`] over all micro-batches), as in one batch of them all; the
/// mixture-of-experts balancing loss keeps the weight `1 / grad_accum`. With the same number
/// of trained targets in every micro-batch this is plain averaging, bit for bit.
///
/// A step without trained targets, or whose loss or gradient norm is not finite, is skipped: the optimiser does not step
/// (parameters and its state stay unchanged), the gradients are cleared, and the log has
/// `skipped` set. The learning-rate schedule and [`TrainState::step`] still move on past a
/// skipped step, on purpose: a run keeps its planned length and its schedule, and resuming
/// does not repeat the skipped batches. Only a finite step (a step without trained targets
/// included) resets the count of non-finite steps in a row; that count is not saved in
/// [`TrainState`].
pub fn train_resumable<T: Float>(
    gpt: &Gpt<T>,
    train: &TokenDataset,
    val: Option<&TokenDataset>,
    config: &TrainConfig,
    resume: Option<TrainState<T>>,
    mut on_step: impl FnMut(&StepLog),
    mut on_save: impl FnMut(&TrainState<T>) -> Result<()>,
) -> Result<Vec<StepLog>> {
    config.validate()?;
    let params = gpt.parameters();
    let mut any = AnyOptimizer::new(gpt, config)?;
    let mut rng = Rng::new(config.seed);
    let mut first = 0;
    if let Some(state) = resume {
        if state.step >= config.steps {
            return Err(Error::Config(format!("training is already complete ({} of {} steps)", state.step, config.steps)));
        }
        let dropouts = gpt.dropouts();
        if state.dropout.len() != dropouts.len() {
            return Err(Error::Config("the training state does not fit the model".into()));
        }
        first = state.step;
        rng = Rng::from_state(state.rng)?;
        any.load_state(state.optimizer)?;
        for (d, s) in dropouts.into_iter().zip(state.dropout) {
            d.set_rng_state(s)?;
        }
    }
    let block = gpt.config().block_size;
    let mut logs = Vec::with_capacity(config.steps - first);
    // non-finite steps in a row; not part of `TrainState`, so a resumed run starts again from 0
    let mut non_finite = 0;
    gpt.set_training(true);
    for step in first..config.steps {
        let lr = config.learning_rate_at(step);
        any.optimizer().set_learning_rate(T::from_f64(lr))?;
        // All micro-batches are drawn first (the batch generator is used in the same order as
        // before), so the number of trained targets of the whole step is known before any
        // backward pass: every target then weighs 1 / total_valid, as in one large batch.
        let batches = (0..config.grad_accum).map(|_| train.random_batch(config.batch_size, block, &mut rng)).collect::<Result<Vec<_>>>()?;
        let valid: Vec<usize> = batches.iter().map(|b| b.targets.iter().filter(|&&t| t != IGNORE).count()).collect();
        let total_valid: usize = valid.iter().sum();
        let equal = valid.iter().all(|&v| v == valid[0]);
        let mut train_loss = 0.0;
        let mut weighted_loss = 0.0;
        if total_valid > 0 {
            for (batch, &v) in batches.iter().zip(&valid) {
                let loss = gpt.loss(&batch.inputs, &batch.targets, batch.batch_size)?;
                // micro-batch weight v / total_valid = (1 / grad_accum) · ratio; with equal counts
                // ratio is exactly 1 and the graph (and so every bit) is the one of plain averaging
                let ratio = (v * config.grad_accum) as f64 / total_valid as f64;
                let weighted = if ratio == 1.0 { loss.clone() } else { loss.scale(T::from_f64(ratio)) };
                // a mixture of experts' load-balancing loss is trained (weight 1 / grad_accum), not reported
                let total = match gpt.aux_loss()? {
                    Some(aux) => weighted.add(&aux)?,
                    None => weighted,
                };
                if config.grad_accum == 1 {
                    total.backward()?;
                } else {
                    total.backward_with(Tensor::filled(total.shape(), T::from_f64(1.0 / config.grad_accum as f64))?)?;
                }
                let l = loss.item()?.to_f64();
                train_loss += l;
                weighted_loss += l * v as f64;
                // `loss` and its graph are dropped here, before the next batch is built
            }
        }
        // the per-target mean of the step; with equal counts the old mean of micro-batch means
        let train_loss = match (total_valid, equal) {
            (0, _) => 0.0,
            (_, true) => train_loss / config.grad_accum as f64,
            (_, false) => weighted_loss / total_valid as f64,
        };
        // A NaN/±∞ loss or gradient is never handed to the optimiser: the step is skipped.
        let grad_norm = match config.grad_clip {
            Some(c) if train_loss.is_finite() => match clip_grad_norm(&params, T::from_f64(c)) {
                Ok(norm) => norm.to_f64(),
                // `c` is valid (checked by `validate`): the norm is not finite
                Err(MathError::InvalidArgument { .. }) => global_norm(&params),
                Err(e) => return Err(e.into()),
            },
            _ => global_norm(&params),
        };
        let finite = train_loss.is_finite() && grad_norm.is_finite();
        // a step without a single trained target has nothing to learn from: skipped too
        let skipped = !finite || total_valid == 0;
        let opt = any.optimizer();
        // only a finite step (also a skipped one without trained targets) ends a non-finite run
        non_finite = if finite { 0 } else { non_finite + 1 };
        let expert_imbalance = if skipped {
            opt.zero_grad();
            // this step's expert loads must not move the routing biases
            for m in gpt.moe_layers() {
                m.take_step_load();
            }
            None
        } else {
            opt.step()?;
            opt.zero_grad();
            max_imbalance(&gpt.balance_experts())
        };
        let last = step + 1 == config.steps;
        let val_loss = match val {
            Some(v) if (step + 1) % config.eval_interval == 0 || last => {
                Some(evaluate(gpt, v, config.batch_size, config.eval_batches, &mut rng)?)
            }
            _ => None,
        };
        let log = StepLog { step, train_loss, val_loss, learning_rate: lr, grad_norm, expert_imbalance, skipped };
        on_step(&log);
        logs.push(log);
        if non_finite >= MAX_NON_FINITE_STEPS {
            return Err(non_finite_error(step, train_loss, grad_norm));
        }
        if !last && config.save_interval.is_some_and(|n| (step + 1) % n == 0) {
            on_save(&TrainState {
                step: step + 1,
                rng: rng.state(),
                optimizer: any.state(),
                dropout: gpt.dropouts().into_iter().map(|d| d.rng_state()).collect(),
            })?;
        }
    }
    Ok(logs)
}

/// The largest [`imbalance`] of the layers' loads (`None` without layers).
pub fn max_imbalance(loads: &[Vec<usize>]) -> Option<f64> {
    loads.iter().map(|l| imbalance(l)).reduce(f64::max)
}

/// Global L2 norm of all gradients (without clipping).
fn global_norm<T: Float>(params: &[rust_grad::Var<T>]) -> f64 {
    params
        .iter()
        .filter_map(rust_grad::Var::grad)
        .map(|g| g.iter().map(|&x| x.to_f64() * x.to_f64()).sum::<f64>())
        .sum::<f64>()
        .sqrt()
}
