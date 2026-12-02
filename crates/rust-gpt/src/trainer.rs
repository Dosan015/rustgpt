//! The training loop (stage 16).

use rust_grad::nn::Module;
use rust_grad::optim::{clip_grad_norm, AdamW, Optimizer};
use rust_math::{Float, Rng};

use crate::dataset::TokenDataset;
use crate::model::Gpt;
use crate::{Error, Result};

/// Training hyper-parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainConfig {
    /// Number of optimisation steps.
    pub steps: usize,
    /// Sequences per batch.
    pub batch_size: usize,
    /// Peak learning rate (reached after warm-up).
    pub learning_rate: f64,
    /// Final learning rate of the cosine decay.
    pub min_learning_rate: f64,
    /// Steps of linear warm-up from 0 to `learning_rate`.
    pub warmup_steps: usize,
    /// AdamW decoupled weight decay.
    pub weight_decay: f64,
    /// Clip the global gradient norm to this value.
    pub grad_clip: Option<f64>,
    /// Evaluate on the validation set every this many steps (and after the last step).
    pub eval_interval: usize,
    /// Batches averaged per evaluation.
    pub eval_batches: usize,
    /// Seed for batch sampling.
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            steps: 1000,
            batch_size: 16,
            learning_rate: 3e-3,
            min_learning_rate: 3e-4,
            warmup_steps: 100,
            weight_decay: 0.01,
            grad_clip: Some(1.0),
            eval_interval: 100,
            eval_batches: 8,
            seed: 0,
        }
    }
}

impl TrainConfig {
    /// Checks the hyper-parameters.
    ///
    /// # Errors
    /// [`Error::Config`] for zero sizes, or negative/non-finite rates.
    pub fn validate(&self) -> Result<()> {
        if self.steps == 0 || self.batch_size == 0 || self.eval_interval == 0 || self.eval_batches == 0 {
            return Err(Error::Config("steps, batch_size, eval_interval and eval_batches must be > 0".into()));
        }
        let rates = [self.learning_rate, self.min_learning_rate, self.weight_decay];
        if rates.iter().any(|r| !(r.is_finite() && *r >= 0.0)) || self.min_learning_rate > self.learning_rate {
            return Err(Error::Config("need finite 0 <= min_learning_rate <= learning_rate and weight_decay >= 0".into()));
        }
        if self.grad_clip.is_some_and(|c| !(c.is_finite() && c > 0.0)) {
            return Err(Error::Config("grad_clip must be > 0".into()));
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

/// What happened in one training step.
#[derive(Debug, Clone, PartialEq)]
pub struct StepLog {
    /// Step index (0-based).
    pub step: usize,
    /// Training loss of this step's batch.
    pub train_loss: f64,
    /// Validation loss, on evaluation steps.
    pub val_loss: Option<f64>,
    /// Learning rate used.
    pub learning_rate: f64,
    /// Global gradient norm before clipping.
    pub grad_norm: f64,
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

/// Trains `gpt` with AdamW on random batches of `train`, calling `on_step` after every
/// step. Returns all step logs.
///
/// # Errors
/// [`Error::Config`] for an invalid configuration; dataset and model errors.
pub fn train<T: Float>(
    gpt: &Gpt<T>,
    train: &TokenDataset,
    val: Option<&TokenDataset>,
    config: &TrainConfig,
    mut on_step: impl FnMut(&StepLog),
) -> Result<Vec<StepLog>> {
    config.validate()?;
    let params = gpt.parameters();
    let mut opt = AdamW::new(params.clone(), T::from_f64(config.learning_rate))?
        .with_weight_decay(T::from_f64(config.weight_decay))?;
    let mut rng = Rng::new(config.seed);
    let block = gpt.config().block_size;
    let mut logs = Vec::with_capacity(config.steps);
    gpt.set_training(true);
    for step in 0..config.steps {
        let lr = config.learning_rate_at(step);
        opt.set_learning_rate(T::from_f64(lr))?;
        let batch = train.random_batch(config.batch_size, block, &mut rng)?;
        let loss = gpt.loss(&batch.inputs, &batch.targets, batch.batch_size)?;
        loss.backward()?;
        let grad_norm = match config.grad_clip {
            Some(c) => clip_grad_norm(&params, T::from_f64(c))?.to_f64(),
            None => global_norm(&params),
        };
        opt.step()?;
        opt.zero_grad();
        let last = step + 1 == config.steps;
        let val_loss = match val {
            Some(v) if (step + 1) % config.eval_interval == 0 || last => {
                Some(evaluate(gpt, v, config.batch_size, config.eval_batches, &mut rng)?)
            }
            _ => None,
        };
        let log = StepLog { step, train_loss: loss.item()?.to_f64(), val_loss, learning_rate: lr, grad_norm };
        on_step(&log);
        logs.push(log);
    }
    Ok(logs)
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
