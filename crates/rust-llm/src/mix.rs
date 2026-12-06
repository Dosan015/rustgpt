//! Mixed precision: choosing which matrices of a model to store in 4 bits.
//!
//! A [`Selection`] names matrices by kind and layer, e.g. `gate,up,down:2-25`. It is used
//! by `convert` ([`Target::Mixed`](crate::convert::Target::Mixed): the selected matrices as
//! `Q4`, the others as `Q8`) and by [`mix`], which builds the same file from an existing
//! `Q8` and `Q4` conversion of a model by copying tensors, without the original checkpoint.
//! That makes it cheap to measure how much each kind of matrix suffers from 4 bits.

use std::fmt;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::convert::temp_path;
use crate::hash::Fnv;
use crate::qwen3::LoraTarget;
use crate::rglm::{align, data_start, encode_header, write_preamble, Rglm, RglmTensor, StoredDType};
use crate::{Error, Result};

/// The kind of a layer matrix: attention and feed-forward (every architecture), and the
/// Gated DeltaNet matrices of Qwen3.5's linear-attention layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatrixKind {
    /// Attention query (in Qwen3.5 with its output gate).
    Q,
    /// Attention key.
    K,
    /// Attention value.
    V,
    /// Attention output.
    O,
    /// Feed-forward gate.
    Gate,
    /// Feed-forward up projection.
    Up,
    /// Feed-forward down projection.
    Down,
    /// DeltaNet query, key and value (`linear_attn.in_proj_qkv`).
    Qkv,
    /// DeltaNet output gate (`linear_attn.in_proj_z`).
    Z,
    /// DeltaNet write strength β (`linear_attn.in_proj_b`).
    B,
    /// DeltaNet decay (`linear_attn.in_proj_a`).
    A,
    /// DeltaNet output (`linear_attn.out_proj`).
    Out,
}

impl MatrixKind {
    /// Every kind; `ALL[k as usize] == k`.
    pub const ALL: [Self; 12] = [Self::Q, Self::K, Self::V, Self::O, Self::Gate, Self::Up, Self::Down, Self::Qkv, Self::Z, Self::B, Self::A, Self::Out];

    /// Name in a [`Selection`].
    pub const fn name(self) -> &'static str {
        match self {
            Self::Q => "q",
            Self::K => "k",
            Self::V => "v",
            Self::O => "o",
            Self::Gate => "gate",
            Self::Up => "up",
            Self::Down => "down",
            Self::Qkv => "qkv",
            Self::Z => "z",
            Self::B => "b",
            Self::A => "a",
            Self::Out => "out",
        }
    }

    /// The kind called `name`.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.name() == name)
    }

    /// The tensor name inside a layer (`….layers.N.<this>`).
    pub const fn tensor(self) -> &'static str {
        match self {
            Self::Q => "self_attn.q_proj.weight",
            Self::K => "self_attn.k_proj.weight",
            Self::V => "self_attn.v_proj.weight",
            Self::O => "self_attn.o_proj.weight",
            Self::Gate => "mlp.gate_proj.weight",
            Self::Up => "mlp.up_proj.weight",
            Self::Down => "mlp.down_proj.weight",
            Self::Qkv => "linear_attn.in_proj_qkv.weight",
            Self::Z => "linear_attn.in_proj_z.weight",
            Self::B => "linear_attn.in_proj_b.weight",
            Self::A => "linear_attn.in_proj_a.weight",
            Self::Out => "linear_attn.out_proj.weight",
        }
    }
}

impl From<LoraTarget> for MatrixKind {
    fn from(t: LoraTarget) -> Self {
        match t {
            LoraTarget::Q => Self::Q,
            LoraTarget::K => Self::K,
            LoraTarget::V => Self::V,
            LoraTarget::O => Self::O,
            LoraTarget::Gate => Self::Gate,
            LoraTarget::Up => Self::Up,
            LoraTarget::Down => Self::Down,
        }
    }
}

/// The layer and kind of a layer matrix such as `model.layers.3.mlp.up_proj.weight` (or
/// Qwen3.5's `model.language_model.layers.3.linear_attn.out_proj.weight`); `None` for
/// anything else (embeddings, norms, `lm_head`, DeltaNet's convolution).
pub fn layer_matrix(name: &str) -> Option<(usize, MatrixKind)> {
    let rest = name.strip_prefix("model.layers.").or_else(|| name.strip_prefix("model.language_model.layers."))?;
    let (layer, part) = rest.split_once('.')?;
    if layer.is_empty() || !layer.bytes().all(|b| b.is_ascii_digit()) || (layer.len() > 1 && layer.starts_with('0')) {
        return None;
    }
    let kind = MatrixKind::ALL.into_iter().find(|k| k.tensor() == part)?;
    Some((layer.parse().ok()?, kind))
}

/// A set of layer matrices: kinds, each in all layers or in a range of layers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Selection {
    /// `(kind, first layer, last layer)`; `None` for all layers.
    rules: Vec<(MatrixKind, Option<(usize, usize)>)>,
}

impl Selection {
    /// Parses a comma-separated list of `KIND` or `KIND:FIRST-LAST` (or `KIND:LAYER`), where
    /// `KIND` is `q`, `k`, `v`, `o`, `gate`, `up`, `down`, the DeltaNet kinds `qkv`, `z`,
    /// `b`, `a`, `out`, or `all` (every kind). Layers
    /// count from 0 and the range includes both ends: `gate,up,down:2-25`, `all:0-3`.
    ///
    /// # Errors
    /// [`Error::Config`] for an empty list or item, an unknown kind, or a bad layer range.
    pub fn parse(spec: &str) -> Result<Self> {
        let bad = |what: String| Error::Config(format!("bad matrix selection {spec:?}: {what}"));
        let mut rules = Vec::new();
        for item in spec.split(',') {
            let item = item.trim();
            let (kind, layers) = match item.split_once(':') {
                Some((k, l)) => (k, Some(l)),
                None => (item, None),
            };
            let kinds: Vec<MatrixKind> = match kind {
                "" => return Err(bad("an empty item".into())),
                "all" => MatrixKind::ALL.to_vec(),
                k => vec![MatrixKind::from_name(k).ok_or_else(|| bad(format!("unknown kind {k:?} (q, k, v, o, gate, up, down, qkv, z, b, a, out, all)")))?],
            };
            let range = match layers {
                None => None,
                Some(l) => {
                    let number = |s: &str| s.trim().parse::<usize>().map_err(|_| bad(format!("{l:?} is not a layer or a range FIRST-LAST")));
                    let (first, last) = match l.split_once('-') {
                        Some((a, b)) => (number(a)?, number(b)?),
                        None => (number(l)?, number(l)?),
                    };
                    if first > last {
                        return Err(bad(format!("the range {l:?} is empty")));
                    }
                    Some((first, last))
                }
            };
            rules.extend(kinds.into_iter().map(|k| (k, range)));
        }
        Ok(Self { rules })
    }

    /// Whether nothing is selected.
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Whether the tensor called `name` is selected.
    pub fn contains(&self, name: &str) -> bool {
        layer_matrix(name).is_some_and(|(layer, kind)| {
            self.rules.iter().any(|&(k, range)| k == kind && range.is_none_or(|(a, b)| (a..=b).contains(&layer)))
        })
    }
}

impl fmt::Display for Selection {
    /// One item per kind and range, e.g. `gate,up,down:2-25`; `all` where it was given.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let n = MatrixKind::ALL.len();
        let (mut i, mut first) = (0, true);
        while i < self.rules.len() {
            let range = self.rules[i].1;
            let rest = &self.rules[i..];
            let all = rest.len() >= n && rest[..n].iter().zip(MatrixKind::ALL).all(|(&(k, r), want)| k == want && r == range);
            let name = if all { "all" } else { self.rules[i].0.name() };
            let sep = if first { "" } else { "," };
            match range {
                None => write!(f, "{sep}{name}")?,
                Some((a, b)) if a == b => write!(f, "{sep}{name}:{a}")?,
                Some((a, b)) => write!(f, "{sep}{name}:{a}-{b}")?,
            }
            i += if all { n } else { 1 };
            first = false;
        }
        Ok(())
    }
}

/// Summary of a [`mix`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MixReport {
    /// Tensors written.
    pub tensors: usize,
    /// Of these, taken from the second file.
    pub taken: usize,
    /// Size of the output file in bytes.
    pub bytes: u64,
}

/// `tensor` of `file` as `Q4` bytes (all quants, then the scales).
fn quantize_q4(file: &Rglm, tensor: &RglmTensor, weights: Option<&[f32]>) -> Result<Vec<u8>> {
    let values = file.read_f32(&tensor.name)?;
    let cols = *tensor.shape.last().expect("a matrix");
    let bad = |e: rust_math::MathError| Error::Config(format!("cannot quantise {:?}: {e}", tensor.name));
    let (mut packed, mut scales) = (Vec::with_capacity(values.len() / 2), Vec::with_capacity(values.len() / 8));
    let (mut row_packed, mut row_scales) = (Vec::new(), Vec::new());
    for row in values.chunks_exact(cols) {
        match weights {
            Some(w) => rust_math::quant::quantize_q4_weighted(row, w, &mut row_packed, &mut row_scales).map_err(bad)?,
            None => rust_math::quant::quantize_q4(row, &mut row_packed, &mut row_scales).map_err(bad)?,
        }
        packed.extend_from_slice(&row_packed);
        scales.extend(row_scales.iter().flat_map(|s| s.to_le_bytes()));
    }
    packed.extend(scales);
    Ok(packed)
}

/// Bytes copied at a time.
const COPY_CHUNK: usize = 1 << 20;

/// Writes `output`: `base` with the tensors in `take` replaced by those of `with`, copied
/// as they are stored. Metadata and tensor order come from `base`. Mixing a `Q8` and a `Q4`
/// conversion of one model gives the same bytes as converting it with
/// [`Target::Mixed`](crate::convert::Target::Mixed) and the same selection.
///
/// # Errors
/// * [`Error::Config`] if the files do not hold the same tensors with the same shapes or
///   have different `config.json`s, or `take` selects no tensor.
/// * [`Error::Format`] if a copied tensor does not match its checksum (the output is not
///   written).
/// * [`Error::Io`] if reading or writing fails (the temporary file is removed).
pub fn mix(base: &Rglm, with: &Rglm, take: &Selection, output: &Path) -> Result<MixReport> {
    let (a, b) = (base.tensors(), with.tensors());
    let differ = |what: String| Error::Config(format!("{} and {} are not the same model: {what}", base.path().display(), with.path().display()));
    if a.len() != b.len() {
        return Err(differ(format!("{} tensors against {}", a.len(), b.len())));
    }
    if base.meta("config.json") != with.meta("config.json") {
        return Err(differ("config.json differs".into()));
    }
    let mut plan: Vec<Part<'_>> = Vec::with_capacity(a.len());
    for t in a {
        let other = with.get(&t.name).ok_or_else(|| differ(format!("{:?} is missing from the second", t.name)))?;
        if other.shape != t.shape {
            return Err(differ(format!("{:?} has shape {:?} against {:?}", t.name, t.shape, other.shape)));
        }
        let (file, chosen) = if take.contains(&t.name) { (with, other) } else { (base, t) };
        plan.push(Part::Copy(file, chosen.clone()));
    }
    let taken = plan.iter().filter(|p| matches!(p, Part::Copy(f, _) if std::ptr::eq(*f, with))).count();
    if taken == 0 {
        return Err(Error::Config(format!("the selection {take} matches no tensor")));
    }
    let report = write_parts(&plan, base.metadata(), output)?;
    Ok(MixReport { taken, ..report })
}

/// Where a tensor of a written file comes from.
pub(crate) enum Part<'a> {
    /// Copied as it is stored.
    Copy(&'a Rglm, RglmTensor),
    /// Read as `f32` and quantised to `Q4`, rows weighted by these column weights (or
    /// plainly).
    Q4 {
        /// The file to read.
        file: &'a Rglm,
        /// The tensor (a matrix).
        tensor: RglmTensor,
        /// One weight per column.
        weights: Option<Vec<f32>>,
    },
}

impl Part<'_> {
    /// The tensor as it will be written (offset and checksum still to be set).
    fn planned(&self) -> RglmTensor {
        match self {
            Self::Copy(_, t) => t.clone(),
            Self::Q4 { tensor, .. } => RglmTensor {
                dtype: StoredDType::Q4,
                len: StoredDType::Q4.byte_len(&tensor.shape).expect("checked by the caller"),
                ..tensor.clone()
            },
        }
    }
}

/// Writes `parts` with `metadata` to `output` (through a temporary file). `taken` in the
/// report is 0.
pub(crate) fn write_parts(plan: &[Part<'_>], metadata: &[(String, String)], output: &Path) -> Result<MixReport> {
    let metadata = metadata.to_vec();
    let mut tensors: Vec<RglmTensor> = plan.iter().map(Part::planned).collect();
    let header_len = encode_header(&metadata, &tensors).len() as u64;
    let mut pos = data_start(header_len);
    for t in &mut tensors {
        t.offset = pos;
        pos = align(pos + t.len);
    }
    let tmp = temp_path(output);
    let result = write_mix(&tmp, header_len, plan, &mut tensors, &metadata).and_then(|bytes| {
        std::fs::rename(&tmp, output)?;
        Ok(bytes)
    });
    match result {
        Ok(bytes) => Ok(MixReport { tensors: tensors.len(), taken: 0, bytes }),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

fn write_mix(tmp: &Path, header_len: u64, plan: &[Part<'_>], tensors: &mut [RglmTensor], metadata: &[(String, String)]) -> Result<u64> {
    let mut out = BufWriter::with_capacity(COPY_CHUNK, File::create(tmp)?);
    out.write_all(&vec![0u8; data_start(header_len) as usize])?;
    let mut written = data_start(header_len);
    let mut buf = vec![0u8; COPY_CHUNK];
    for (part, target) in plan.iter().zip(tensors.iter_mut()) {
        out.write_all(&vec![0u8; (target.offset - written) as usize])?;
        let (file, source) = match part {
            Part::Copy(file, source) => (file, source),
            Part::Q4 { file, tensor, weights } => {
                let bytes = quantize_q4(file, tensor, weights.as_deref())?;
                debug_assert_eq!(bytes.len() as u64, target.len);
                target.checksum = crate::hash::fnv(&bytes);
                out.write_all(&bytes)?;
                written = target.offset + target.len;
                continue;
            }
        };
        let mut input = File::open(file.path())?;
        input.seek(SeekFrom::Start(source.offset))?;
        let mut hash = Fnv::new();
        let mut left = source.len;
        while left > 0 {
            let n = (left as usize).min(COPY_CHUNK);
            input.read_exact(&mut buf[..n])?;
            hash.update(&buf[..n]);
            out.write_all(&buf[..n])?;
            left -= n as u64;
        }
        if hash.finish() != source.checksum {
            return Err(Error::Format(format!("{}: tensor {:?} does not match its checksum", file.path().display(), source.name)));
        }
        written = target.offset + target.len;
    }
    let total = align(written);
    out.write_all(&vec![0u8; (total - written) as usize])?;
    let mut file = out.into_inner().map_err(|e| Error::Io(e.to_string()))?;
    write_preamble(&mut file, &encode_header(metadata, tensors))?;
    file.sync_all()?;
    Ok(total)
}
