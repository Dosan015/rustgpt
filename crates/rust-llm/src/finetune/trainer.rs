//! The LoRA training loop. It can be interrupted at any time and resumed from the last saved
//! state with exactly the result an uninterrupted run would have had.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use rust_gpt::dataset::json::{self, Json};
use rust_grad::optim::{clip_grad_norm, AdamW, AdamWState, Optimizer};
use rust_grad::{no_grad, Var};
use rust_math::{Rng, Tensor};

use super::adapter::{Adapter, LoraSpec};
use super::data::Example;
use super::model::{Base, LoraModel};
use crate::hash::Fnv;
use crate::qwen3::Qwen3Config;
use crate::rglm::{write_f32, Rglm};
use crate::{Error, Result};

/// Settings of a training run. They are stored with its state and cannot change on resume.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainOptions {
    /// Optimiser steps.
    pub steps: usize,
    /// Examples per step (their gradients are accumulated).
    pub batch: usize,
    /// Most tokens processed together; bounds the memory (≈ 2–5 MB per token).
    pub micro_tokens: usize,
    /// Peak learning rate, after the warm-up; it then falls to a tenth along a cosine.
    pub lr: f64,
    /// Steps of linear warm-up.
    pub warmup: usize,
    /// Weight decay.
    pub weight_decay: f64,
    /// Largest gradient norm.
    pub clip: f64,
    /// Random seed (adapter initialisation, validation split, order of the examples).
    pub seed: u64,
    /// Examples held out for validation.
    pub valid: usize,
    /// Validate every so many steps (and at the end).
    pub eval_interval: usize,
    /// Save the state every so many steps.
    pub save_interval: usize,
}

impl TrainOptions {
    /// Checks the settings.
    ///
    /// # Errors
    /// [`Error::Config`] if a count that must be positive is 0 or a number is out of range.
    pub fn validate(&self) -> Result<()> {
        if [self.steps, self.batch, self.micro_tokens, self.eval_interval, self.save_interval].contains(&0) {
            return Err(Error::Config("steps, batch, micro tokens and intervals must be at least 1".into()));
        }
        let finite = [self.lr, self.weight_decay, self.clip].iter().all(|v| v.is_finite() && *v >= 0.0);
        if !finite || self.lr == 0.0 || self.clip == 0.0 {
            return Err(Error::Config("the learning rate and clip must be positive and the weight decay not negative".into()));
        }
        Ok(())
    }

    /// The learning rate of step `step` (from 0).
    pub fn lr_at(&self, step: usize) -> f64 {
        if step < self.warmup {
            return self.lr * (step + 1) as f64 / self.warmup as f64;
        }
        let progress = (step - self.warmup) as f64 / self.steps.saturating_sub(self.warmup).max(1) as f64;
        self.lr * (0.1 + 0.45 * (1.0 + (std::f64::consts::PI * progress).cos()))
    }

    fn to_json(&self, step: usize, fingerprint: u64, moments: bool) -> String {
        format!(
            r#"{{"step":{step},"fingerprint":"{fingerprint:016x}","moments":{moments},"steps":{},"batch":{},"micro_tokens":{},"lr":{},"warmup":{},"weight_decay":{},"clip":{},"seed":"{:016x}","valid":{},"eval_interval":{},"save_interval":{}}}"#,
            self.steps, self.batch, self.micro_tokens, self.lr, self.warmup, self.weight_decay, self.clip, self.seed, self.valid, self.eval_interval, self.save_interval
        )
    }
}

/// A saved run, as read from its file.
#[derive(Debug, Clone)]
pub struct SavedRun {
    /// The run's settings.
    pub options: TrainOptions,
    /// Shape of the adapter.
    pub spec: LoraSpec,
    step: usize,
    fingerprint: u64,
    moments: bool,
    file: Rglm,
}

impl SavedRun {
    /// Reads the settings of a saved run.
    ///
    /// # Errors
    /// [`Error::Config`] if the file is not a training state, [`Error::Format`] if it is
    /// damaged; otherwise as [`Rglm::open`].
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = Rglm::open(path)?;
        let (Some(train), Some(lora)) = (file.meta("train.json"), file.meta("lora.json")) else {
            return Err(Error::Config(format!("{} is not a training state", file.path().display())));
        };
        let bad = || Error::Format(format!("{}: invalid train.json", file.path().display()));
        let root = json::parse(train).map_err(|_| bad())?;
        let count = |k: &str| root.get(k).and_then(Json::as_usize).ok_or_else(bad);
        let number = |k: &str| root.get(k).and_then(Json::as_f64).ok_or_else(bad);
        let hex = |k: &str| root.get(k).and_then(Json::as_str).and_then(|s| u64::from_str_radix(s, 16).ok()).ok_or_else(bad);
        let options = TrainOptions {
            steps: count("steps")?,
            batch: count("batch")?,
            micro_tokens: count("micro_tokens")?,
            lr: number("lr")?,
            warmup: count("warmup")?,
            weight_decay: number("weight_decay")?,
            clip: number("clip")?,
            seed: hex("seed")?,
            valid: count("valid")?,
            eval_interval: count("eval_interval")?,
            save_interval: count("save_interval")?,
        };
        options.validate().map_err(|_| bad())?;
        let step = count("step")?;
        if step > options.steps {
            return Err(bad());
        }
        let moments = root.get("moments") == Some(&Json::Bool(true));
        let (spec, fingerprint) = (LoraSpec::from_json(lora)?, hex("fingerprint")?);
        Ok(Self { options, spec, step, fingerprint, moments, file })
    }

    /// Steps already taken.
    pub fn step(&self) -> usize {
        self.step
    }
}

/// What the trainer reports.
#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    /// A step was taken.
    Step {
        /// Steps taken so far.
        step: usize,
        /// Mean training loss (nats per target token) of this step, before the update.
        loss: f64,
        /// Norm of the gradient before clipping.
        grad_norm: f64,
        /// Tokens processed.
        tokens: usize,
        /// Time taken.
        took: Duration,
    },
    /// The validation examples were scored.
    Validation {
        /// Steps taken so far.
        step: usize,
        /// Mean loss per target token.
        loss: f64,
    },
    /// The state was saved.
    Saved {
        /// Steps taken so far.
        step: usize,
    },
}

/// Training of one adapter.
pub struct Trainer {
    model: LoraModel<f32>,
    options: TrainOptions,
    names: Vec<String>,
    params: Vec<Var<f32>>,
    optimizer: AdamW<f32>,
    train: Vec<Example>,
    valid: Vec<Example>,
    step: usize,
    fingerprint: u64,
}

/// Identifies what a run depends on besides its settings: the base weights and the data.
fn fingerprint(base: &Rglm, examples: &[Example]) -> u64 {
    let mut h = Fnv::new();
    h.update(base.meta("config.json").unwrap_or_default().as_bytes());
    for t in base.tensors() {
        h.update(t.name.as_bytes());
        h.update(&t.checksum.to_le_bytes());
    }
    for e in examples {
        h.update(&(e.tokens.len() as u64).to_le_bytes());
        h.update(&(e.first_target as u64).to_le_bytes());
        e.tokens.iter().for_each(|t| h.update(&t.to_le_bytes()));
    }
    h.finish()
}

/// Splits examples (by index) into groups of at most `limit` tokens (or one example).
fn groups<'a>(examples: impl Iterator<Item = &'a Example>, limit: usize) -> Vec<Vec<&'a Example>> {
    let mut out: Vec<Vec<&Example>> = Vec::new();
    let mut size = usize::MAX;
    for e in examples {
        let n = e.tokens.len();
        match out.last_mut() {
            Some(group) if size.saturating_add(n) <= limit => {
                group.push(e);
                size += n;
            }
            _ => {
                out.push(vec![e]);
                size = n;
            }
        }
    }
    out
}

impl Trainer {
    /// Starts a run: `base_file` is the file that `base` was loaded from.
    ///
    /// # Errors
    /// [`Error::Config`] for invalid settings, if no training example is left beside the
    /// validation set, or if an example does not suit the model.
    pub fn new(base_file: &Rglm, base: Base<f32>, examples: Vec<Example>, spec: LoraSpec, options: TrainOptions) -> Result<Self> {
        options.validate()?;
        if examples.len() <= options.valid {
            return Err(Error::Config(format!("{} examples are not enough with {} held out for validation", examples.len(), options.valid)));
        }
        if examples.iter().any(|e| e.tokens.len() < 2 || e.first_target >= e.tokens.len()) {
            return Err(Error::Config("every example needs at least two tokens and one target".into()));
        }
        let fingerprint = fingerprint(base_file, &examples);
        let model = LoraModel::new(base, spec, options.seed)?;
        let (names, params): (Vec<_>, Vec<_>) = model.parameters().into_iter().unzip();
        let optimizer = AdamW::new(params.clone(), options.lr as f32)?.with_weight_decay(options.weight_decay as f32)?;
        let mut train = examples;
        Rng::new(options.seed ^ 0x5641_4C49_4400).shuffle(&mut train);
        let valid = train.split_off(train.len() - options.valid);
        Ok(Self { model, options, names, params, optimizer, train, valid, step: 0, fingerprint })
    }

    /// Continues a saved run with the same base weights and examples.
    ///
    /// # Errors
    /// [`Error::Config`] if the base weights or the examples are not those of the run;
    /// otherwise as [`Trainer::new`] and [`Rglm::read_f32`].
    pub fn resume(base_file: &Rglm, base: Base<f32>, examples: Vec<Example>, saved: &SavedRun) -> Result<Self> {
        let mut t = Self::new(base_file, base, examples, saved.spec.clone(), saved.options.clone())?;
        if t.fingerprint != saved.fingerprint {
            return Err(Error::Config("the saved run used another model or other examples".into()));
        }
        t.model.load_adapter(&Adapter::from_file(&saved.file, t.model.config())?)?;
        if saved.moments {
            let read = |prefix: &str, name: &str, p: &Var<f32>| -> Result<Tensor<f32>> { Ok(Tensor::new(p.shape(), saved.file.read_f32(&format!("{prefix}.{name}"))?)?) };
            let moments = t
                .names
                .iter()
                .zip(&t.params)
                .map(|(name, p)| Ok(Some((read("m", name, p)?, read("v", name, p)?))))
                .collect::<Result<Vec<_>>>()?;
            t.optimizer.load_state(AdamWState { steps: saved.step as i32, moments })?;
        }
        t.step = saved.step;
        Ok(t)
    }

    /// Steps taken.
    pub fn step(&self) -> usize {
        self.step
    }

    /// Numbers of training and validation examples.
    pub fn sizes(&self) -> (usize, usize) {
        (self.train.len(), self.valid.len())
    }

    /// The adapter as trained so far.
    pub fn adapter(&self) -> Adapter {
        self.model.adapter()
    }

    /// The model's configuration.
    pub fn config(&self) -> &Qwen3Config {
        self.model.config()
    }

    /// Indices of the examples of step `step`: consecutive ones in an order that is shuffled
    /// anew for every pass over the data. Depends only on the seed and the step.
    fn batch(&self, step: usize) -> Vec<usize> {
        let n = self.train.len();
        let mut order: Vec<usize> = Vec::new();
        let mut pass = usize::MAX;
        (step * self.options.batch..(step + 1) * self.options.batch)
            .map(|at| {
                if at / n != pass {
                    pass = at / n;
                    order = (0..n).collect();
                    Rng::new(self.options.seed ^ (pass as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)).shuffle(&mut order);
                }
                order[at % n]
            })
            .collect()
    }

    /// Takes one step.
    ///
    /// # Errors
    /// [`Error::Config`] if the loss is not finite (the parameters are then unchanged), and
    /// errors of the model.
    pub fn train_step(&mut self) -> Result<Event> {
        let start = Instant::now();
        let mut batch: Vec<&Example> = self.batch(self.step).into_iter().map(|i| &self.train[i]).collect();
        batch.sort_by_key(|e| e.tokens.len()); // similar lengths together fill the groups better
        let targets: usize = batch.iter().map(|e| e.targets()).sum();
        let tokens = batch.iter().map(|e| e.tokens.len()).sum();
        self.optimizer.zero_grad();
        let mut loss = 0.0;
        for group in groups(batch.into_iter(), self.options.micro_tokens) {
            let part = self.model.loss(&group, 1.0 / targets as f64)?;
            loss += f64::from(part.item()?);
            part.backward()?;
        }
        // `clip_grad_norm` refuses a NaN/±∞ norm (`InvalidArgument`; `clip` itself was validated)
        let grad_norm = match clip_grad_norm(&self.params, self.options.clip as f32) {
            Ok(norm) => f64::from(norm),
            Err(rust_math::MathError::InvalidArgument { .. }) => f64::NAN,
            Err(e) => return Err(e.into()),
        };
        if !loss.is_finite() || !grad_norm.is_finite() {
            return Err(Error::Config(format!("training diverged at step {} (loss {loss}, gradient norm {grad_norm})", self.step + 1)));
        }
        self.optimizer.set_learning_rate(self.options.lr_at(self.step) as f32)?;
        self.optimizer.step()?;
        self.step += 1;
        Ok(Event::Step { step: self.step, loss, grad_norm, tokens, took: start.elapsed() })
    }

    /// Mean loss per target token of the validation examples, or `None` without any.
    ///
    /// # Errors
    /// Errors of the model.
    pub fn validate(&self) -> Result<Option<f64>> {
        if self.valid.is_empty() {
            return Ok(None);
        }
        let targets: usize = self.valid.iter().map(Example::targets).sum();
        let mut loss = 0.0;
        for group in groups(self.valid.iter(), self.options.micro_tokens) {
            loss += f64::from(no_grad(|| self.model.loss(&group, 1.0))?.item()?);
        }
        Ok(Some(loss / targets as f64))
    }

    /// Writes the complete state of the run.
    ///
    /// # Errors
    /// [`Error::Io`] if writing fails.
    pub fn save(&self, path: &Path) -> Result<()> {
        let state = self.optimizer.state();
        let mut tensors = self.model.adapter().tensors();
        for (name, pair) in self.names.iter().zip(&state.moments) {
            if let Some((m, v)) = pair {
                tensors.push((format!("m.{name}"), m.shape().dims(), m.as_slice().to_vec()));
                tensors.push((format!("v.{name}"), v.shape().dims(), v.as_slice().to_vec()));
            }
        }
        let moments = state.moments.iter().all(Option::is_some);
        let metadata = [
            ("lora.json".to_string(), self.model.adapter().spec.to_json()),
            ("train.json".to_string(), self.options.to_json(self.step, self.fingerprint, moments)),
        ];
        write_f32(path, &metadata, &tensors)
    }

    /// Trains to the end, saving the state to [`state_path`]`(output)` along the way and the
    /// adapter to `output` whenever the state is saved. The state is removed at the end.
    ///
    /// # Errors
    /// As [`Trainer::train_step`] and [`Trainer::save`], and errors of `on_event`.
    pub fn run(&mut self, output: &Path, on_event: &mut dyn FnMut(Event) -> Result<()>) -> Result<()> {
        let state = state_path(output);
        if self.step == 0 {
            if let Some(loss) = self.validate()? {
                on_event(Event::Validation { step: 0, loss })?;
            }
        }
        while self.step < self.options.steps {
            on_event(self.train_step()?)?;
            let last = self.step == self.options.steps;
            if last || self.step.is_multiple_of(self.options.save_interval) {
                self.adapter().save(output)?;
                self.save(&state)?;
                on_event(Event::Saved { step: self.step })?;
            }
            if last || self.step.is_multiple_of(self.options.eval_interval) {
                if let Some(loss) = self.validate()? {
                    on_event(Event::Validation { step: self.step, loss })?;
                }
            }
        }
        self.adapter().save(output)?;
        if state.exists() {
            std::fs::remove_file(state)?;
        }
        Ok(())
    }
}

/// Where a run that writes `output` keeps its state: `output` with `.state` appended.
pub fn state_path(output: &Path) -> PathBuf {
    let mut name = output.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(".state");
    output.with_file_name(name)
}
