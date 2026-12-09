//! Calibrated 4-bit quantisation: how much each weight matters is learned from text.
//!
//! A weight `W[r][c]` is multiplied with the input column `x[c]`, so its rounding error
//! costs about `E[x[c]²] · error²`. [`ActivationStats`] collects `E[x[c]²]` for the input
//! of every layer matrix while the model reads a text ([`Qwen3::forward_stats`](crate::qwen3::Qwen3::forward_stats)), and
//! [`quantize`] then rounds the selected matrices to `Q4` with
//! [`rust_math::quant::quantize_q4_weighted`], which picks each block's scale to keep the
//! weighted error small. The file format and the kernels stay as they are (`Q4_0`).
//!
//! The weights are read from the model file as they are stored: from `Q8` (as on the phone,
//! where no original checkpoint is available) they are already rounded once, but `Q8`'s
//! error is about 16 times smaller than `Q4`'s.

use std::path::Path;

use crate::mix::{layer_matrix, write_parts, MatrixKind, MixReport, Part, Selection};
use crate::qwen3::{LayerKind, Qwen3Config};
use crate::rglm::{write_f32, Rglm, StoredDType};
use crate::{Error, Result};
use rust_gpt::dataset::json::{self, Json};

/// The four distinct inputs of a layer's matrices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixInput {
    /// The normalised input of the mixer: of `q`, `k` and `v`, or of DeltaNet's `qkv`, `z`,
    /// `b` and `a`.
    Attention,
    /// The mixer's result: the attention output (input of `o`) or DeltaNet's gated output
    /// (input of `out`).
    Output,
    /// The normalised input of `gate` and `up`.
    FeedForward,
    /// `SiLU(gate) ⊙ up`, input of `down`.
    Down,
}

impl MatrixInput {
    /// Every input; `ALL[i] as usize == i`.
    pub const ALL: [Self; 4] = [Self::Attention, Self::Output, Self::FeedForward, Self::Down];

    /// The input of a matrix kind.
    pub const fn of(kind: MatrixKind) -> Self {
        match kind {
            MatrixKind::Q | MatrixKind::K | MatrixKind::V | MatrixKind::Qkv | MatrixKind::Z | MatrixKind::B | MatrixKind::A => Self::Attention,
            MatrixKind::O | MatrixKind::Out => Self::Output,
            MatrixKind::Gate | MatrixKind::Up => Self::FeedForward,
            MatrixKind::Down => Self::Down,
        }
    }

    /// Name in a statistics file.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Attention => "attention",
            Self::Output => "output",
            Self::FeedForward => "feed_forward",
            Self::Down => "down",
        }
    }

    /// Number of columns in `layer` of a model with configuration `c` (`Output` is wider or
    /// narrower in DeltaNet layers).
    ///
    /// # Panics
    /// If `layer` is out of range.
    pub fn width(self, c: &Qwen3Config, layer: usize) -> usize {
        match (self, c.layer_kinds[layer], c.delta_net) {
            (Self::Attention | Self::FeedForward, ..) => c.hidden_size,
            (Self::Output, LayerKind::DeltaNet, Some(dn)) => dn.value_heads * dn.value_dim,
            (Self::Output, ..) => c.num_heads * c.head_dim,
            (Self::Down, ..) => c.intermediate_size,
        }
    }
}

/// Sums of squared inputs of every layer matrix, per column, over the tokens seen.
#[derive(Debug, Clone, PartialEq)]
pub struct ActivationStats {
    /// `[layer][input as usize][column]`.
    sums: Vec<[Vec<f64>; 4]>,
    /// Tokens added.
    pub(crate) tokens: usize,
}

impl ActivationStats {
    /// Empty statistics for a model with configuration `c`.
    pub fn new(c: &Qwen3Config) -> Self {
        Self { sums: (0..c.num_layers).map(|l| MatrixInput::ALL.map(|i| vec![0.0; i.width(c, l)])).collect(), tokens: 0 }
    }

    /// Tokens seen.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// `E[x[c]²]` of `input` in `layer`, per column (zeros before any token).
    ///
    /// # Panics
    /// If `layer` is out of range.
    pub fn mean_squares(&self, layer: usize, input: MatrixInput) -> Vec<f32> {
        let n = self.tokens.max(1) as f64;
        self.sums[layer][input as usize].iter().map(|s| (s / n) as f32).collect()
    }

    /// Adds the rows of `xs` (`tokens × width`).
    pub(crate) fn add(&mut self, layer: usize, input: MatrixInput, xs: &[f32]) {
        let sums = &mut self.sums[layer][input as usize];
        for row in xs.chunks_exact(sums.len()) {
            for (s, &x) in sums.iter_mut().zip(row) {
                *s += x as f64 * x as f64;
            }
        }
    }

    /// [`Error::Config`] unless these statistics fit a model with configuration `c`.
    pub(crate) fn check(&self, c: &Qwen3Config) -> Result<()> {
        let fits = self.sums.len() == c.num_layers
            && self.sums.iter().enumerate().all(|(layer, l)| MatrixInput::ALL.iter().all(|&i| l[i as usize].len() == i.width(c, layer)));
        if fits { Ok(()) } else { Err(Error::Config("the statistics belong to a model of another shape".into())) }
    }

    /// Saves the means as an `.rglm` file (tensors `layers.N.INPUT`, metadata
    /// `calibration.json` with the token count and the model's `config_json`).
    ///
    /// # Errors
    /// [`Error::Config`] if no token was seen; [`Error::Io`] if writing fails.
    pub fn save(&self, path: &Path, config_json: &str) -> Result<()> {
        if self.tokens == 0 {
            return Err(Error::Config("no tokens were seen".into()));
        }
        let mut tensors = Vec::new();
        for layer in 0..self.sums.len() {
            for input in MatrixInput::ALL {
                let means = self.mean_squares(layer, input);
                tensors.push((format!("layers.{layer}.{}", input.name()), vec![means.len()], means));
            }
        }
        let metadata = [("calibration.json".to_string(), format!("{{\"tokens\":{}}}", self.tokens)), ("config.json".to_string(), config_json.to_string())];
        write_f32(path, &metadata, &tensors)
    }

    /// Loads [`ActivationStats::save`]d statistics for a model with configuration `c`. The
    /// means come back exactly; the sums are `mean · tokens`.
    ///
    /// # Errors
    /// [`Error::Format`] (with the path) if the file is not such statistics or a value is
    /// negative or not finite; [`Error::Config`] if they are for a model of another shape;
    /// errors of [`Rglm::open`].
    pub fn load(path: &Path, c: &Qwen3Config) -> Result<Self> {
        let file = Rglm::open(path)?;
        let bad = |what: String| Error::Format(format!("{}: {what}", path.display()));
        let info = file.meta("calibration.json").ok_or_else(|| bad("no calibration.json; not a statistics file".into()))?;
        let tokens = json::parse(info).ok().as_ref().and_then(|j| j.get("tokens")).and_then(Json::as_usize).filter(|&t| t > 0);
        let tokens = tokens.ok_or_else(|| bad("calibration.json needs a positive token count".into()))?;
        let mut stats = Self::new(c);
        stats.tokens = tokens;
        if file.tensors().len() != c.num_layers * MatrixInput::ALL.len() {
            return Err(Error::Config(format!("{}: the statistics belong to a model of another shape", path.display())));
        }
        for (layer, sums) in stats.sums.iter_mut().enumerate() {
            for input in MatrixInput::ALL {
                let name = format!("layers.{layer}.{}", input.name());
                let t = file.get(&name).ok_or_else(|| Error::Config(format!("{}: {name} is missing; the statistics belong to another model", path.display())))?;
                if t.shape != [input.width(c, layer)] || t.dtype != StoredDType::F32 {
                    return Err(Error::Config(format!("{}: {name} does not fit this model", path.display())));
                }
                let means = file.read_f32(&name)?;
                if let Some(v) = means.iter().find(|v| !(v.is_finite() && **v >= 0.0)) {
                    return Err(bad(format!("{name} holds {v}")));
                }
                sums[input as usize] = means.iter().map(|&m| m as f64 * tokens as f64).collect();
            }
        }
        Ok(stats)
    }
}

/// Columns whose input is (nearly) never active still get this fraction of the mean weight,
/// so that their rounding is not completely ignored.
pub const WEIGHT_FLOOR: f32 = 1e-3;

/// Writes `output`: `model` with the layer matrices of `q4` re-quantised to `Q4` from their
/// stored values, weighted by `stats` (plain `Q4_0` rounding without). Everything else is
/// copied as it is stored.
///
/// # Errors
/// * [`Error::Config`] if `q4` selects no matrix, a selected matrix is already `Q4`, its
///   columns are not a multiple of 32, or `stats` do not fit `c`.
/// * Errors from reading `model` (a damaged tensor: [`Error::Format`]) or writing `output`
///   ([`Error::Io`]; the temporary file is removed).
pub fn quantize(model: &Rglm, c: &Qwen3Config, stats: Option<&ActivationStats>, q4: &Selection, output: &Path) -> Result<MixReport> {
    if let Some(s) = stats {
        s.check(c)?;
    }
    let mut plan = Vec::with_capacity(model.tensors().len());
    let mut taken = 0;
    for t in model.tensors() {
        let Some((layer, kind)) = layer_matrix(&t.name).filter(|_| q4.contains(&t.name)) else {
            plan.push(Part::Copy(model, t.clone()));
            continue;
        };
        if t.dtype == StoredDType::Q4 {
            return Err(Error::Config(format!("{:?} is already Q4; quantise from Q8 or better", t.name)));
        }
        if t.shape.len() != 2 || StoredDType::Q4.byte_len(&t.shape).is_none() {
            return Err(Error::Config(format!("{:?} with shape {:?} cannot be stored as Q4", t.name, t.shape)));
        }
        let weights = match stats {
            None => None,
            Some(s) => {
                let input = MatrixInput::of(kind);
                if layer >= c.num_layers || t.shape[1] != input.width(c, layer) {
                    return Err(Error::Config(format!("{:?} does not fit the statistics", t.name)));
                }
                let means = s.mean_squares(layer, input);
                let floor = WEIGHT_FLOOR * means.iter().sum::<f32>() / means.len() as f32;
                Some(means.iter().map(|m| m + floor).collect())
            }
        };
        plan.push(Part::Q4 { file: model, tensor: t.clone(), weights });
        taken += 1;
    }
    if taken == 0 {
        return Err(Error::Config(format!("the selection {q4} matches no matrix")));
    }
    let report = write_parts(&plan, model.metadata(), output)?;
    Ok(MixReport { taken, ..report })
}
