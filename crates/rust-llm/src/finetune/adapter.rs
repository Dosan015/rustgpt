//! Adapter parameters and their file.

use std::collections::BTreeMap;
use std::path::Path;

use rust_gpt::dataset::json::{self, Json};

use crate::qwen3::{LoraTarget, Qwen3Config};
use crate::rglm::{write_f32, Rglm};
use crate::{Error, Result};

/// The shape of a LoRA adapter.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraSpec {
    /// Rank of every correction.
    pub rank: usize,
    /// The correction is scaled by `alpha / rank`.
    pub alpha: f64,
    /// Adapted matrices (of every layer), sorted.
    pub targets: Vec<LoraTarget>,
}

impl LoraSpec {
    /// Checks and normalises the settings.
    ///
    /// # Errors
    /// [`Error::Config`] if `rank` is 0, `alpha` is not positive, or no target is given.
    pub fn new(rank: usize, alpha: f64, targets: &[LoraTarget]) -> Result<Self> {
        if rank == 0 || !(alpha.is_finite() && alpha > 0.0) || targets.is_empty() {
            return Err(Error::Config("LoRA needs a rank of at least 1, a positive alpha and at least one target".into()));
        }
        let mut targets = targets.to_vec();
        targets.sort_unstable();
        targets.dedup();
        Ok(Self { rank, alpha, targets })
    }

    /// Parses a comma-separated list of target names.
    ///
    /// # Errors
    /// [`Error::Config`] for an unknown name.
    pub fn parse_targets(list: &str) -> Result<Vec<LoraTarget>> {
        let one = |n: &str| LoraTarget::from_name(n).ok_or_else(|| Error::Config(format!("unknown LoRA target {n:?} (q, k, v, o, gate, up, down)")));
        list.split(',').map(one).collect()
    }

    /// `alpha / rank`.
    pub fn scale(&self) -> f32 {
        (self.alpha / self.rank as f64) as f32
    }

    /// As JSON.
    pub fn to_json(&self) -> String {
        let targets: Vec<&str> = self.targets.iter().map(|t| t.name()).collect();
        format!(r#"{{"rank":{},"alpha":{},"targets":"{}"}}"#, self.rank, self.alpha, targets.join(","))
    }

    /// Parses [`LoraSpec::to_json`].
    ///
    /// # Errors
    /// [`Error::Format`] for invalid JSON or fields.
    pub fn from_json(text: &str) -> Result<Self> {
        let bad = || Error::Format("lora.json: needs a valid rank, alpha and targets".into());
        let root = json::parse(text).map_err(|_| bad())?;
        let rank = root.get("rank").and_then(Json::as_usize).ok_or_else(bad)?;
        let alpha = root.get("alpha").and_then(Json::as_f64).ok_or_else(bad)?;
        let targets = root.get("targets").and_then(Json::as_str).ok_or_else(bad)?;
        Self::parse_targets(targets).and_then(|t| Self::new(rank, alpha, &t)).map_err(|_| bad())
    }
}

/// A trained LoRA adapter: `A` and `B` of every adapted matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct Adapter {
    /// Its shape.
    pub spec: LoraSpec,
    /// `(layer, target)` → (`A`: `rank × in`, `B`: `out × rank`).
    matrices: BTreeMap<(usize, LoraTarget), (Vec<f32>, Vec<f32>)>,
}

/// Name of a matrix in a file.
pub(crate) fn tensor_name(layer: usize, target: LoraTarget, part: &str) -> String {
    format!("layers.{layer}.{}.{part}", target.name())
}

impl Adapter {
    /// An adapter from its matrices; [`Adapter::check`] compares them with a model.
    pub(crate) fn new(spec: LoraSpec, matrices: BTreeMap<(usize, LoraTarget), (Vec<f32>, Vec<f32>)>) -> Self {
        Self { spec, matrices }
    }

    /// `(layer, target, A, B)` of every adapted matrix.
    pub fn pairs(&self) -> impl Iterator<Item = (usize, LoraTarget, &[f32], &[f32])> {
        self.matrices.iter().map(|(&(l, t), (a, b))| (l, t, a.as_slice(), b.as_slice()))
    }

    /// Number of parameters.
    pub fn num_parameters(&self) -> usize {
        self.matrices.values().map(|(a, b)| a.len() + b.len()).sum()
    }

    /// Checks that the adapter fits a model: every target of every layer, with the right
    /// sizes.
    ///
    /// # Errors
    /// [`Error::Config`] otherwise.
    pub fn check(&self, c: &Qwen3Config) -> Result<()> {
        let fits = self.matrices.len() == c.num_layers * self.spec.targets.len()
            && (0..c.num_layers).all(|l| {
                self.spec.targets.iter().all(|&t| {
                    let (rows, cols) = t.shape(c);
                    self.matrices.get(&(l, t)).is_some_and(|(a, b)| a.len() == self.spec.rank * cols && b.len() == rows * self.spec.rank)
                })
            });
        if fits { Ok(()) } else { Err(Error::Config("the adapter was trained for a model of another shape".into())) }
    }

    /// The tensors as stored in files.
    pub(crate) fn tensors(&self) -> Vec<(String, Vec<usize>, Vec<f32>)> {
        let r = self.spec.rank;
        self.pairs()
            .flat_map(|(l, t, a, b)| {
                [
                    (tensor_name(l, t, "a"), vec![r, a.len() / r], a.to_vec()),
                    (tensor_name(l, t, "b"), vec![b.len() / r, r], b.to_vec()),
                ]
            })
            .collect()
    }

    /// Writes the adapter to a file (an `.rglm` with `lora.json` in its metadata).
    ///
    /// # Errors
    /// [`Error::Io`] if writing fails.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        write_f32(path.as_ref(), &[("lora.json".into(), self.spec.to_json())], &self.tensors())
    }

    /// Reads an adapter for a model with configuration `c`.
    ///
    /// # Errors
    /// [`Error::Config`] if the file is not an adapter or does not fit the model; otherwise
    /// as [`Rglm::open`] and [`Rglm::read_f32`].
    pub fn load(path: impl AsRef<Path>, c: &Qwen3Config) -> Result<Self> {
        Self::from_file(&Rglm::open(path)?, c)
    }

    pub(crate) fn from_file(file: &Rglm, c: &Qwen3Config) -> Result<Self> {
        let text = file.meta("lora.json").ok_or_else(|| Error::Config(format!("{} is not a LoRA adapter", file.path().display())))?;
        let spec = LoraSpec::from_json(text)?;
        let mut matrices = BTreeMap::new();
        for layer in 0..c.num_layers {
            for &t in &spec.targets {
                let (rows, cols) = t.shape(c);
                let read = |part: &str, shape: [usize; 2]| {
                    let name = tensor_name(layer, t, part);
                    if file.get(&name).is_none_or(|x| x.shape != shape) {
                        return Err(Error::Config(format!("the adapter does not fit the model ({name})")));
                    }
                    file.read_f32(&name)
                };
                matrices.insert((layer, t), (read("a", [spec.rank, cols])?, read("b", [rows, spec.rank])?));
            }
        }
        let adapter = Self { spec, matrices };
        if file.get(&tensor_name(c.num_layers, adapter.spec.targets[0], "a")).is_some() {
            return Err(Error::Config("the adapter was trained for a model with more layers".into()));
        }
        Ok(adapter)
    }
}
