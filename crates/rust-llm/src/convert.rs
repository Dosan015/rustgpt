//! Streams a [`Checkpoint`] into an [`.rglm`](crate::rglm) file in constant memory.
//!
//! Tensors are copied in chunks of [`CHUNK_ELEMENTS`] elements, so converting a model
//! never holds more than a few megabytes of weights, however large a tensor is (an
//! embedding table alone can be hundreds of megabytes). Everything is validated before
//! the first byte is written, and the result is written to a temporary file that is
//! renamed only when complete: an interrupted conversion never leaves a half-written
//! `.rglm` under the final name.

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::checkpoint::Checkpoint;
use crate::dtype::{bf16_to_f32, decode_f32, f32_to_bf16, DType};
use crate::hash::Fnv;
use crate::mix::Selection;
use crate::rglm::{align, data_start, encode_header, write_preamble, RglmTensor, StoredDType};
use crate::{Error, Result};

/// Elements converted per chunk.
pub const CHUNK_ELEMENTS: usize = 1 << 20;

/// The element type to store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Target {
    /// `F32` stays `F32`, `BF16` stays `BF16`; `F16` and `F64` become `F32` (exact for
    /// `F16`).
    #[default]
    Keep,
    /// Everything as `F32`.
    F32,
    /// Everything as `BF16` (rounded to nearest, ties to even).
    BF16,
    /// Matrices (rank ≥ 2, last axis a multiple of 32) as `Q8`; other tensors as `F32`.
    Q8,
    /// Matrices as `Q4`, except embedding and output tables (`…embed_tokens.weight`,
    /// `lm_head.weight`), which stay `Q8`; other tensors as `F32`.
    Q4,
    /// The layer matrices in [`Options::q4`] as `Q4`, other matrices as `Q8`, other
    /// tensors as `F32`.
    Mixed,
}

/// What to convert.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Options {
    /// Element type of the stored tensors.
    pub target: Target,
    /// Tensors whose name starts with one of these are left out (e.g. a vision tower).
    pub skip_prefixes: Vec<String>,
    /// Metadata to store, e.g. `("config.json", contents)`.
    pub metadata: Vec<(String, String)>,
    /// With [`Target::Mixed`]: the matrices to store as `Q4`.
    pub q4: Selection,
}

/// Summary of a conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Report {
    /// Tensors written.
    pub tensors: usize,
    /// Tensors left out by [`Options::skip_prefixes`].
    pub skipped: usize,
    /// Elements written.
    pub elements: u64,
    /// Size of the output file in bytes.
    pub bytes: u64,
}

fn stored_type(source: DType, target: Target, shape: &[usize], name: &str, q4: &Selection) -> StoredDType {
    let matrix = shape.len() >= 2 && StoredDType::Q8.byte_len(shape).is_some();
    let table = name.ends_with("embed_tokens.weight") || name == "lm_head.weight";
    match (target, source) {
        (Target::Q4, _) if matrix && !table => StoredDType::Q4,
        (Target::Mixed, _) if matrix && q4.contains(name) => StoredDType::Q4,
        (Target::Q8 | Target::Q4 | Target::Mixed, _) if matrix => StoredDType::Q8,
        (Target::BF16, _) | (Target::Keep, DType::BF16) => StoredDType::BF16,
        _ => StoredDType::F32,
    }
}

/// Converts `checkpoint` to an `.rglm` file at `output`. Tensors are stored in name order.
/// A tensor that PyTorch saved once for two names (a `__metadata__` entry `"removed":
/// "kept"`, as for tied embeddings) is stored under both.
///
/// # Errors
/// * [`Error::Config`] if a tensor that is not skipped has a non-float dtype, if every
///   tensor is skipped, or if a metadata key repeats; with [`Target::Mixed`], if
///   [`Options::q4`] selects no matrix; with another target, if it is not empty.
/// * [`Error::Io`] if reading or writing fails (the temporary file is removed).
pub fn convert(checkpoint: &Checkpoint, output: &Path, options: &Options) -> Result<Report> {
    let skip = |name: &str| options.skip_prefixes.iter().any(|p| name.starts_with(p.as_str()));
    if options.target != Target::Mixed && !options.q4.is_empty() {
        return Err(Error::Config("a Q4 selection needs the mixed target".into()));
    }
    let mut plan = Vec::new();
    let mut skipped = 0;
    for (file, info) in checkpoint.tensors() {
        if skip(&info.name) {
            skipped += 1;
            continue;
        }
        if !info.dtype.is_float() {
            return Err(Error::Config(format!(
                "tensor {:?} has dtype {}, which cannot be stored; leave it out with a skip prefix",
                info.name,
                info.dtype.name()
            )));
        }
        let dtype = stored_type(info.dtype, options.target, &info.shape, &info.name, &options.q4);
        let len = dtype.byte_len(&info.shape).ok_or_else(|| Error::Config(format!("tensor {:?} is too large", info.name)))?;
        let tensor = RglmTensor { name: info.name.clone(), dtype, shape: info.shape.clone(), offset: 0, len, checksum: 0 };
        plan.push((file, info, tensor));
    }
    // PyTorch drops shared tensors when saving and records `"removed": "kept"` in
    // `__metadata__` (llama2.c-stories15M keeps only `lm_head.weight` of the tied pair):
    // store the kept tensor under the removed name too, so loaders find both.
    for file in checkpoint.files() {
        for (alias, target) in file.metadata() {
            let Some(info) = file.get(target) else { continue };
            if checkpoint.get(alias).is_some() || skip(alias) || skip(target) || plan.iter().any(|p| p.2.name == *alias) {
                continue;
            }
            let dtype = stored_type(info.dtype, options.target, &info.shape, alias, &options.q4);
            let len = dtype.byte_len(&info.shape).ok_or_else(|| Error::Config(format!("tensor {alias:?} is too large")))?;
            plan.push((file, info, RglmTensor { name: alias.clone(), dtype, shape: info.shape.clone(), offset: 0, len, checksum: 0 }));
        }
    }
    plan.sort_by(|x, y| x.2.name.cmp(&y.2.name));
    if plan.is_empty() {
        return Err(Error::Config("no tensors left to convert".into()));
    }
    if options.target == Target::Mixed && !plan.iter().any(|p| p.2.dtype == StoredDType::Q4) {
        return Err(Error::Config(format!("the Q4 selection {:?} matches no matrix", options.q4.to_string())));
    }
    for (i, (k, _)) in options.metadata.iter().enumerate() {
        if options.metadata[..i].iter().any(|(other, _)| other == k) {
            return Err(Error::Config(format!("metadata key {k:?} given twice")));
        }
    }
    // Lay out the file: the header's size does not depend on offsets or checksums.
    let header_len = encode_header(&options.metadata, &plan.iter().map(|p| p.2.clone()).collect::<Vec<_>>()).len() as u64;
    let mut pos = data_start(header_len);
    for (_, _, t) in &mut plan {
        t.offset = pos;
        pos = align(pos + t.len);
    }
    let tmp = temp_path(output);
    let result = write_file(&tmp, header_len, &mut plan, &options.metadata).and_then(|bytes| {
        std::fs::rename(&tmp, output)?;
        Ok(bytes)
    });
    match result {
        Ok(bytes) => Ok(Report {
            tensors: plan.len(),
            skipped,
            elements: plan.iter().map(|p| p.1.numel() as u64).sum(),
            bytes,
        }),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

type Plan<'a> = Vec<(&'a crate::safetensors::SafeTensors, &'a crate::safetensors::TensorInfo, RglmTensor)>;

fn write_file(tmp: &Path, header_len: u64, plan: &mut Plan<'_>, metadata: &[(String, String)]) -> Result<u64> {
    let mut out = BufWriter::with_capacity(1 << 20, File::create(tmp)?);
    // Placeholder header (zero checksums); rewritten once the checksums are known.
    out.write_all(&vec![0u8; data_start(header_len) as usize])?;
    let mut written = data_start(header_len);
    for (file, info, tensor) in plan.iter_mut() {
        out.write_all(&vec![0u8; (tensor.offset - written) as usize])?;
        let mut source = File::open(file.path())?;
        source.seek(SeekFrom::Start(info.offset))?;
        tensor.checksum = if matches!(tensor.dtype, StoredDType::Q8 | StoredDType::Q4) {
            let cols = *info.shape.last().expect("rank ≥ 2");
            copy_quantized(&mut source, info.dtype, info.numel(), cols, tensor.dtype == StoredDType::Q4, &mut out)?
        } else {
            copy_tensor(&mut source, info.dtype, info.numel(), tensor.dtype, &mut out)?
        };
        written = tensor.offset + tensor.len;
    }
    let total = align(written);
    out.write_all(&vec![0u8; (total - written) as usize])?;
    let tensors: Vec<RglmTensor> = plan.iter().map(|p| p.2.clone()).collect();
    let header = encode_header(metadata, &tensors);
    debug_assert_eq!(header.len() as u64, header_len);
    let mut file = out.into_inner().map_err(|e| Error::Io(e.to_string()))?;
    write_preamble(&mut file, &header)?;
    file.sync_all()?;
    Ok(total)
}

/// Copies `numel` elements of `from` to `out` as `to`, chunk by chunk, and returns the
/// FNV-1a of the bytes written.
fn copy_tensor(source: &mut File, from: DType, numel: usize, to: StoredDType, out: &mut impl Write) -> Result<u64> {
    let mut hash = Fnv::new();
    let mut raw = Vec::new();
    let mut floats = Vec::new();
    let mut bytes = Vec::new();
    let mut left = numel;
    while left > 0 {
        let n = left.min(CHUNK_ELEMENTS);
        raw.resize(n * from.size(), 0);
        source.read_exact(&mut raw)?;
        bytes.clear();
        match (from, to) {
            (DType::F32, StoredDType::F32) | (DType::BF16, StoredDType::BF16) => bytes.extend_from_slice(&raw),
            (DType::BF16, StoredDType::F32) => {
                for c in raw.chunks_exact(2) {
                    bytes.extend(bf16_to_f32(u16::from_le_bytes([c[0], c[1]])).to_le_bytes());
                }
            }
            (_, StoredDType::F32) => {
                floats.clear();
                decode_f32(from, &raw, &mut floats)?;
                for x in &floats {
                    bytes.extend(x.to_le_bytes());
                }
            }
            (_, StoredDType::BF16) => {
                floats.clear();
                decode_f32(from, &raw, &mut floats)?;
                for &x in &floats {
                    bytes.extend(f32_to_bf16(x).to_le_bytes());
                }
            }
            (_, StoredDType::Q8 | StoredDType::Q4) => unreachable!("quantised tensors use copy_quantized"),
        }
        hash.update(&bytes);
        out.write_all(&bytes)?;
        left -= n;
    }
    Ok(hash.finish())
}

/// Quantises `numel` elements of `from` to `Q8` (or `Q4` if `four_bit`), in rows of `cols`,
/// writing the quants as they are produced and the scales at the end; returns the FNV-1a
/// of the bytes written.
fn copy_quantized(source: &mut File, from: DType, numel: usize, cols: usize, four_bit: bool, out: &mut impl Write) -> Result<u64> {
    let mut hash = Fnv::new();
    let rows_per_chunk = (CHUNK_ELEMENTS / cols).max(1);
    let (mut raw, mut floats, mut quants, mut block_scales) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut scales = Vec::with_capacity(numel / rust_math::quant::BLOCK * 4);
    let mut left = numel;
    while left > 0 {
        let n = left.min(rows_per_chunk * cols);
        raw.resize(n * from.size(), 0);
        source.read_exact(&mut raw)?;
        floats.clear();
        decode_f32(from, &raw, &mut floats)?;
        let bytes: Vec<u8> = if four_bit {
            let mut packed = Vec::new();
            rust_math::quant::quantize_q4(&floats, &mut packed, &mut block_scales)
                .map_err(|e| Error::Config(format!("cannot quantise: {e}")))?;
            packed
        } else {
            rust_math::quant::quantize_q8(&floats, &mut quants, &mut block_scales)
                .map_err(|e| Error::Config(format!("cannot quantise: {e}")))?;
            quants.iter().map(|&q| q as u8).collect()
        };
        hash.update(&bytes);
        out.write_all(&bytes)?;
        scales.extend(block_scales.iter().flat_map(|s| s.to_le_bytes()));
        left -= n;
    }
    hash.update(&scales);
    out.write_all(&scales)?;
    Ok(hash.finish())
}

/// `output` with `.tmp` appended to its file name.
pub(crate) fn temp_path(output: &Path) -> PathBuf {
    let mut name = output.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(".tmp");
    output.with_file_name(name)
}
