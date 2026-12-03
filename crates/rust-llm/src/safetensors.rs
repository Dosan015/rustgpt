//! Reader for Hugging Face `.safetensors` files.
//!
//! ```text
//! u64 (LE) N | N bytes of JSON header | data buffer
//! header: { "name": { "dtype": "BF16", "shape": [r, c], "data_offsets": [begin, end] },
//!           …, "__metadata__": { "key": "value" } }
//! ```
//!
//! Offsets are relative to the data buffer. [`SafeTensors::open`] validates the whole
//! header before anything is read: every tensor's byte length must match its dtype and
//! shape, and the tensors must cover the data buffer exactly, without gaps or overlaps
//! (as the format requires). Tensor data is read on demand, so opening a multi-gigabyte
//! file costs only the header.

use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use rust_gpt::dataset::json::{self, Json};

use crate::dtype::{decode_f32, DType};
use crate::{Error, Result};

/// Largest header accepted (the format's reference implementation uses the same limit).
pub const MAX_HEADER_BYTES: u64 = 100_000_000;

/// One tensor of a safetensors file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// Tensor name, e.g. `model.layers.0.self_attn.q_proj.weight`.
    pub name: String,
    /// Element type.
    pub dtype: DType,
    /// Dimensions (may be empty for a scalar, and may contain 0).
    pub shape: Vec<usize>,
    /// Absolute byte offset of the data in the file.
    pub offset: u64,
    /// Length of the data in bytes.
    pub len: u64,
}

impl TensorInfo {
    /// Number of elements (the product of the dimensions; 1 for a scalar).
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// An opened `.safetensors` file: its validated header, with data read on demand.
#[derive(Debug, Clone)]
pub struct SafeTensors {
    path: PathBuf,
    tensors: Vec<TensorInfo>,
    metadata: Vec<(String, String)>,
}

impl SafeTensors {
    /// Opens `path` and validates its header.
    ///
    /// # Errors
    /// * [`Error::Io`] if the file cannot be read.
    /// * [`Error::Format`] for a malformed or inconsistent header: a size field larger
    ///   than the file or [`MAX_HEADER_BYTES`], invalid UTF-8 or JSON, an unknown dtype,
    ///   a shape whose size overflows, a byte length that does not match dtype and shape,
    ///   offsets outside the data, gaps or overlaps between tensors, or a repeated name.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let bad = |msg: String| Error::Format(format!("{}: {msg}", path.display()));
        let mut file = File::open(&path)?;
        let file_len = file.metadata()?.len();
        if file_len < 8 {
            return Err(bad(format!("{file_len} bytes is too short for a safetensors file")));
        }
        let mut n = [0u8; 8];
        file.read_exact(&mut n)?;
        let header_len = u64::from_le_bytes(n);
        if header_len > MAX_HEADER_BYTES || header_len > file_len - 8 {
            return Err(bad(format!("header size {header_len} exceeds the file or the {MAX_HEADER_BYTES}-byte limit")));
        }
        let mut header = vec![0u8; header_len as usize];
        file.read_exact(&mut header)?;
        let data_start = 8 + header_len;
        let (tensors, metadata) = parse_header(&header, data_start, file_len - data_start).map_err(bad)?;
        Ok(Self { path, tensors, metadata })
    }

    /// The file's path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// All tensors, in header order.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// The tensor named `name`, if present.
    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// The `__metadata__` entries, in header order.
    pub fn metadata(&self) -> &[(String, String)] {
        &self.metadata
    }

    /// Reads the raw little-endian bytes of `name`.
    ///
    /// # Errors
    /// * [`Error::Config`] if there is no such tensor.
    /// * [`Error::Io`] if the file cannot be read (e.g. it was truncated after opening).
    pub fn read_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let info = self.get(name).ok_or_else(|| Error::Config(format!("no tensor {name:?} in {}", self.path.display())))?;
        let len = usize::try_from(info.len).map_err(|_| Error::Config(format!("tensor {name:?} does not fit in memory")))?;
        let mut bytes = vec![0u8; len];
        let mut file = File::open(&self.path)?;
        file.seek(SeekFrom::Start(info.offset))?;
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    /// Reads `name` as `f32` values (row-major, like the stored data).
    ///
    /// # Errors
    /// As [`SafeTensors::read_bytes`]; [`Error::Config`] if the dtype is not a float type.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let dtype = self.get(name).map(|t| t.dtype);
        let bytes = self.read_bytes(name)?;
        let mut out = Vec::new();
        decode_f32(dtype.expect("read_bytes found the tensor"), &bytes, &mut out)?;
        Ok(out)
    }
}

type Header = (Vec<TensorInfo>, Vec<(String, String)>);

/// Parses and validates a header. `data_start` is the absolute offset of the data buffer
/// and `data_len` its length.
fn parse_header(header: &[u8], data_start: u64, data_len: u64) -> std::result::Result<Header, String> {
    let text = std::str::from_utf8(header).map_err(|e| format!("header is not UTF-8: {e}"))?;
    let root = json::parse(text).map_err(|e| format!("header is not valid JSON: {e}"))?;
    let Json::Object(fields) = root else {
        return Err("header is not a JSON object".into());
    };
    let mut tensors = Vec::with_capacity(fields.len());
    let mut metadata = Vec::new();
    let mut names = HashSet::with_capacity(fields.len());
    for (name, value) in fields {
        if !names.insert(name.clone()) {
            return Err(format!("{name:?} appears twice"));
        }
        if name == "__metadata__" {
            metadata = parse_metadata(&value)?;
            continue;
        }
        let (dtype, shape, begin, end) = parse_entry(&value).map_err(|e| format!("tensor {name:?}: {e}"))?;
        let numel = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| format!("tensor {name:?}: shape {shape:?} overflows"))?;
        if end < begin {
            return Err(format!("tensor {name:?}: data_offsets [{begin}, {end}] end before they begin"));
        }
        let expected = (numel as u64).checked_mul(dtype.size() as u64);
        if expected != Some(end - begin) {
            return Err(format!(
                "tensor {name:?}: data_offsets [{begin}, {end}] hold {} bytes, but {} {shape:?} needs {}",
                end - begin,
                dtype.name(),
                expected.map_or("more than 2^64".into(), |e| e.to_string())
            ));
        }
        if end > data_len {
            return Err(format!("tensor {name:?}: data_offsets end {end} is past the data ({data_len} bytes)"));
        }
        tensors.push(TensorInfo { name, dtype, shape, offset: data_start + begin, len: end - begin });
    }
    // The tensors must tile the data buffer exactly.
    let mut spans: Vec<(u64, u64, &str)> = tensors.iter().map(|t| (t.offset - data_start, t.len, t.name.as_str())).collect();
    spans.sort_unstable();
    let mut pos = 0u64;
    for (begin, len, name) in spans {
        if begin != pos {
            let what = if begin > pos { "a gap" } else { "an overlap" };
            return Err(format!("{what} in the data before tensor {name:?} (offset {begin}, expected {pos})"));
        }
        pos = begin + len;
    }
    if pos != data_len {
        return Err(format!("the tensors cover {pos} bytes, but the data holds {data_len}"));
    }
    Ok((tensors, metadata))
}

fn parse_entry(value: &Json) -> std::result::Result<(DType, Vec<usize>, u64, u64), String> {
    let Json::Object(fields) = value else {
        return Err("entry is not an object".into());
    };
    for (key, _) in fields {
        if !matches!(key.as_str(), "dtype" | "shape" | "data_offsets") {
            return Err(format!("unexpected field {key:?}"));
        }
    }
    let dtype_name = value.get("dtype").and_then(Json::as_str).ok_or("missing string field \"dtype\"")?;
    let dtype = DType::from_name(dtype_name).ok_or_else(|| format!("unknown dtype {dtype_name:?}"))?;
    let shape = value
        .get("shape")
        .and_then(Json::as_array)
        .ok_or("missing array field \"shape\"")?
        .iter()
        .map(|d| d.as_usize().ok_or_else(|| format!("shape entry {d} is not a non-negative integer")))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let offsets = value.get("data_offsets").and_then(Json::as_array).ok_or("missing array field \"data_offsets\"")?;
    let [begin, end] = offsets else {
        return Err(format!("data_offsets has {} entries, expected 2", offsets.len()));
    };
    let offset = |j: &Json| j.as_usize().map(|v| v as u64).ok_or_else(|| format!("data_offsets entry {j} is not a non-negative integer"));
    Ok((dtype, shape, offset(begin)?, offset(end)?))
}

fn parse_metadata(value: &Json) -> std::result::Result<Vec<(String, String)>, String> {
    let Json::Object(fields) = value else {
        return Err("__metadata__ is not an object".into());
    };
    fields
        .iter()
        .map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())).ok_or_else(|| format!("__metadata__ value for {k:?} is not a string")))
        .collect()
}
