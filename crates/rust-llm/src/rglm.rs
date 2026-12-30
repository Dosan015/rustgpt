//! The `.rglm` weight format: one file per model, written by [`convert`](crate::convert).
//!
//! ```text
//! "RGLM" | u32 version (1) | u64 header length H | u64 FNV-1a of the header | header (H bytes)
//! zero padding to a multiple of 64 | tensor data, each tensor starting at a multiple of 64
//!
//! header (all integers little-endian):
//!   u32 metadata count, then per entry: u32 key length, key, u64 value length, value
//!   u32 tensor count,   then per tensor: u32 name length, name, u8 dtype (0 = F32, 1 = BF16, 2 = Q8, 3 = Q4),
//!                       u8 rank, u64 × rank dims, u64 offset, u64 length, u64 FNV-1a of the data
//! ```
//!
//! `Q8` (since rust-llm 0.4.0) is [`rust_math::quant`]'s `Q8_0`: all `i8` quants of the
//! tensor, then one little-endian `f32` scale per block of 32 values along the last axis
//! (whose size must be a multiple of 32). `Q4` is `Q4_0`: 16 bytes per block of 32 values
//! (two 4-bit values per byte), then the scales the same way.
//!
//! Metadata carries text files the model needs, such as `config.json`. Every tensor has
//! its own checksum, verified whenever it is read, so a damaged file is detected without
//! reading all of it. [`Rglm::open`] validates the whole header first.

use std::collections::HashSet;
use std::fs::File;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::dtype::bf16_to_f32;
use crate::hash::fnv;
use crate::mmap::Mapping;
use crate::{Error, Result};

/// File signature.
pub const MAGIC: &[u8; 4] = b"RGLM";
/// Format version written by this crate.
pub const VERSION: u32 = 1;
/// Alignment of the data section and of every tensor, in bytes.
pub const ALIGN: u64 = 64;
/// Bytes before the header: magic, version, header length, header checksum.
pub(crate) const PREAMBLE: u64 = 24;
/// Largest header accepted.
const MAX_HEADER_BYTES: u64 = 1 << 30;
/// Largest tensor rank accepted.
const MAX_RANK: usize = 8;

/// Element type of a stored tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StoredDType {
    /// 32-bit float.
    F32,
    /// bfloat16.
    BF16,
    /// 8-bit blocks of 32 values with an `f32` scale each.
    Q8,
    /// 4-bit blocks of 32 values with an `f32` scale each.
    Q4,
}

impl StoredDType {
    /// Bytes of a tensor of this type with `shape`, or `None` if the size overflows or
    /// the shape is not allowed (`Q8` needs a last axis that is a positive multiple of 32).
    pub fn byte_len(self, shape: &[usize]) -> Option<u64> {
        let numel = shape.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))?;
        match self {
            Self::F32 => numel.checked_mul(4),
            Self::BF16 => numel.checked_mul(2),
            Self::Q8 | Self::Q4 => {
                let last = *shape.last()?;
                (last > 0 && last.is_multiple_of(rust_math::quant::BLOCK)).then_some(())?;
                let values = if self == Self::Q8 { numel } else { numel / 2 };
                values.checked_add(numel / rust_math::quant::BLOCK as u64 * 4)
            }
        }
    }

    /// Display name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::BF16 => "BF16",
            Self::Q8 => "Q8",
            Self::Q4 => "Q4",
        }
    }

    pub(crate) const fn code(self) -> u8 {
        match self {
            Self::F32 => 0,
            Self::BF16 => 1,
            Self::Q8 => 2,
            Self::Q4 => 3,
        }
    }

    fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::F32),
            1 => Some(Self::BF16),
            2 => Some(Self::Q8),
            3 => Some(Self::Q4),
            _ => None,
        }
    }
}

/// One tensor of an `.rglm` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RglmTensor {
    /// Tensor name.
    pub name: String,
    /// Element type.
    pub dtype: StoredDType,
    /// Dimensions.
    pub shape: Vec<usize>,
    /// Absolute byte offset of the data (a multiple of [`ALIGN`]).
    pub offset: u64,
    /// Length of the data in bytes.
    pub len: u64,
    /// FNV-1a of the data.
    pub checksum: u64,
}

impl RglmTensor {
    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Whether [`Rglm::open`] maps files ([`set_mapping`]).
static MAPPING: AtomicBool = AtomicBool::new(false);

/// Makes every later [`Rglm::open`] map the file ([`Rglm::open_mapped`]) when `on`, or read
/// tensors with `read` calls (the default). The CLI's `--load mmap|read`.
pub fn set_mapping(on: bool) {
    MAPPING.store(on, Ordering::Relaxed);
}

/// The setting of [`set_mapping`].
pub fn mapping() -> bool {
    MAPPING.load(Ordering::Relaxed)
}

/// An opened `.rglm` file: its validated header, with data read on demand, from the file or
/// from a memory map of it ([`Rglm::open_mapped`]).
#[derive(Debug, Clone)]
pub struct Rglm {
    path: PathBuf,
    metadata: Vec<(String, String)>,
    tensors: Vec<RglmTensor>,
    map: Option<Arc<Mapping>>,
}

impl Rglm {
    /// Opens `path` and validates its header.
    ///
    /// # Errors
    /// * [`Error::Io`] if the file cannot be read.
    /// * [`Error::Format`] for a wrong signature, an unsupported version, a header that
    ///   is too long, truncated, corrupt (checksum) or has trailing bytes, an unknown
    ///   dtype, a rank above 8, a shape that overflows or does not match the length, an
    ///   unaligned or out-of-file offset, overlapping tensors, or a repeated name.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        if mapping() { Self::open_mapped(path) } else { Self::open_read(path) }
    }

    /// [`Rglm::open`], then maps the whole file read-only: matrices loaded from it
    /// (`qwen3::read_matrix`) share its pages instead of copying them. The file must not be
    /// changed while anything loaded from it lives (see [`crate::mmap`]).
    ///
    /// # Errors
    /// As [`Rglm::open`]; [`Error::Io`] if the file cannot be mapped.
    pub fn open_mapped(path: impl AsRef<Path>) -> Result<Self> {
        let mut r = Self::open_read(path)?;
        let file = File::open(&r.path)?;
        let map = Mapping::new(&file)?;
        let len = r.tensors.iter().map(|t| t.offset + t.len).max().unwrap_or(0);
        if (map.len() as u64) < len {
            return Err(Error::Format(format!("{}: the file changed while it was opened", r.path.display())));
        }
        r.map = Some(Arc::new(map));
        Ok(r)
    }

    /// Whether the file is memory-mapped.
    pub fn is_mapped(&self) -> bool {
        self.map.is_some()
    }

    /// The mapping and the byte range of tensor `name` in it, after verifying its checksum;
    /// `None` if the file is not mapped.
    ///
    /// # Errors
    /// As [`Rglm::read_bytes`].
    pub fn mapped(&self, name: &str) -> Result<Option<(&Arc<Mapping>, usize, usize)>> {
        let Some(map) = &self.map else { return Ok(None) };
        let t = self.get(name).ok_or_else(|| Error::Config(format!("no tensor {name:?} in {}", self.path.display())))?;
        // the end was checked against the mapping's length in `open_mapped`
        let (offset, len) = (t.offset as usize, t.len as usize);
        if fnv(&map.bytes()[offset..offset + len]) != t.checksum {
            return Err(Error::Format(format!("{}: tensor {name:?} is corrupt (checksum mismatch)", self.path.display())));
        }
        Ok(Some((map, offset, len)))
    }

    fn open_read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let bad = |msg: String| Error::Format(format!("{}: {msg}", path.display()));
        let mut file = File::open(&path)?;
        let file_len = file.metadata()?.len();
        if file_len < PREAMBLE {
            return Err(bad(format!("{file_len} bytes is too short for an .rglm file")));
        }
        let mut pre = [0u8; PREAMBLE as usize];
        file.read_exact(&mut pre)?;
        if &pre[..4] != MAGIC {
            return Err(bad("not an .rglm file (wrong signature)".into()));
        }
        let version = u32::from_le_bytes(pre[4..8].try_into().expect("4 bytes"));
        if version != VERSION {
            return Err(bad(format!("unsupported version {version} (this build reads {VERSION})")));
        }
        let header_len = u64::from_le_bytes(pre[8..16].try_into().expect("8 bytes"));
        let header_sum = u64::from_le_bytes(pre[16..24].try_into().expect("8 bytes"));
        if header_len > MAX_HEADER_BYTES || header_len > file_len - PREAMBLE {
            return Err(bad(format!("header length {header_len} exceeds the file")));
        }
        let mut header = vec![0u8; header_len as usize];
        file.read_exact(&mut header)?;
        if fnv(&header) != header_sum {
            return Err(bad("header checksum mismatch (the file is corrupt)".into()));
        }
        let (metadata, tensors) = decode_header(&header, data_start(header_len), file_len).map_err(bad)?;
        Ok(Self { path, metadata, tensors, map: None })
    }

    /// The file's path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// All metadata entries, in file order.
    pub fn metadata(&self) -> &[(String, String)] {
        &self.metadata
    }

    /// The metadata value for `key` (e.g. `"config.json"`), if present.
    pub fn meta(&self, key: &str) -> Option<&str> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    /// All tensors, in file order.
    pub fn tensors(&self) -> &[RglmTensor] {
        &self.tensors
    }

    /// The tensor named `name`, if present.
    pub fn get(&self, name: &str) -> Option<&RglmTensor> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Total number of elements over all tensors.
    pub fn num_elements(&self) -> u64 {
        self.tensors.iter().map(|t| t.numel() as u64).sum()
    }

    /// Reads the raw bytes of `name` and verifies their checksum.
    ///
    /// # Errors
    /// * [`Error::Config`] if there is no such tensor.
    /// * [`Error::Io`] if the file cannot be read.
    /// * [`Error::Format`] if the data does not match its checksum.
    pub fn read_bytes(&self, name: &str) -> Result<Vec<u8>> {
        if let Some((map, offset, len)) = self.mapped(name)? {
            return Ok(map.bytes()[offset..offset + len].to_vec());
        }
        let t = self.get(name).ok_or_else(|| Error::Config(format!("no tensor {name:?} in {}", self.path.display())))?;
        let len = usize::try_from(t.len).map_err(|_| Error::Config(format!("tensor {name:?} does not fit in memory")))?;
        let mut bytes = vec![0u8; len];
        let mut file = File::open(&self.path)?;
        file.seek(SeekFrom::Start(t.offset))?;
        file.read_exact(&mut bytes)?;
        if fnv(&bytes) != t.checksum {
            return Err(Error::Format(format!("{}: tensor {name:?} is corrupt (checksum mismatch)", self.path.display())));
        }
        Ok(bytes)
    }

    /// Reads `name` as `f32` values.
    ///
    /// # Errors
    /// As [`Rglm::read_bytes`].
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let dtype = self.get(name).map(|t| t.dtype);
        let bytes = self.read_bytes(name)?;
        let t = self.get(name).expect("read_bytes found the tensor");
        if t.dtype == StoredDType::Q4 {
            let cols = *t.shape.last().expect("Q4 tensors have a last axis");
            let rows = t.numel() / cols;
            let (packed, scales) = bytes.split_at(t.numel() / 2);
            let scales = scales.chunks_exact(4).map(|s| f32::from_le_bytes([s[0], s[1], s[2], s[3]])).collect::<Vec<f32>>();
            let m = rust_math::quant::Q4Matrix::from_parts(packed.to_vec(), scales, rows, cols)
                .map_err(|e| Error::Format(format!("tensor {name:?}: {e}")))?;
            let mut out = vec![0.0; t.numel()];
            for (r, row) in out.chunks_exact_mut(cols).enumerate() {
                m.dequantize_row(r, row).expect("sizes match");
            }
            return Ok(out);
        }
        Ok(match dtype.expect("read_bytes found the tensor") {
            StoredDType::F32 => bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            StoredDType::BF16 => bytes.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect(),
            StoredDType::Q8 => {
                let n = bytes.len() * rust_math::quant::BLOCK / (rust_math::quant::BLOCK + 4);
                let (quants, scales) = bytes.split_at(n);
                quants
                    .chunks_exact(rust_math::quant::BLOCK)
                    .zip(scales.chunks_exact(4))
                    .flat_map(|(q, s)| {
                        let s = f32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                        q.iter().map(move |&v| f32::from(v as i8) * s)
                    })
                    .collect()
            }
            StoredDType::Q4 => unreachable!("handled above"),
        })
    }
}

/// Whether `path` is a file that starts with the `.rglm` signature.
pub fn is_rglm(path: &Path) -> bool {
    let mut magic = [0u8; 4];
    path.is_file() && File::open(path).and_then(|mut f| f.read_exact(&mut magic)).is_ok() && &magic == MAGIC
}

/// Writes `F32` tensors (name, shape, values) that are already in memory to an `.rglm`
/// file, atomically (a temporary file is renamed when complete).
///
/// # Errors
/// * [`Error::Config`] if a shape does not match its values or a name or key repeats.
/// * [`Error::Io`] if writing fails (the temporary file is removed).
pub fn write_f32(path: &Path, metadata: &[(String, String)], tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Result<()> {
    let (mut names, mut keys) = (HashSet::new(), HashSet::new());
    for (name, shape, values) in tensors {
        if StoredDType::F32.byte_len(shape) != Some(4 * values.len() as u64) || shape.len() > MAX_RANK {
            return Err(Error::Config(format!("tensor {name:?}: {} values do not fit the shape {shape:?}", values.len())));
        }
        if !names.insert(name) {
            return Err(Error::Config(format!("tensor {name:?} given twice")));
        }
    }
    if let Some((k, _)) = metadata.iter().find(|(k, _)| !keys.insert(k)) {
        return Err(Error::Config(format!("metadata key {k:?} given twice")));
    }
    let bytes = |values: &[f32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    let mut entries: Vec<RglmTensor> = tensors
        .iter()
        .map(|(name, shape, values)| RglmTensor {
            name: name.clone(),
            dtype: StoredDType::F32,
            shape: shape.clone(),
            offset: 0,
            len: 4 * values.len() as u64,
            checksum: fnv(&bytes(values)),
        })
        .collect();
    let mut pos = data_start(encode_header(metadata, &entries).len() as u64);
    for e in &mut entries {
        e.offset = pos;
        pos = align(pos + e.len);
    }
    let header = encode_header(metadata, &entries);
    let mut file = Vec::with_capacity(pos as usize);
    file.extend(MAGIC);
    file.extend(VERSION.to_le_bytes());
    file.extend((header.len() as u64).to_le_bytes());
    file.extend(fnv(&header).to_le_bytes());
    file.extend(&header);
    for (e, (_, _, values)) in entries.iter().zip(tensors) {
        file.resize(e.offset as usize, 0);
        file.extend(bytes(values));
    }
    file.resize(pos as usize, 0);
    let tmp = crate::convert::temp_path(path);
    let write = || -> std::io::Result<()> {
        let mut f = File::create(&tmp)?;
        std::io::Write::write_all(&mut f, &file)?;
        f.sync_all()?;
        std::fs::rename(&tmp, path)
    };
    write().map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        e.into()
    })
}

/// Rounds `n` up to a multiple of [`ALIGN`].
pub(crate) const fn align(n: u64) -> u64 {
    n.div_ceil(ALIGN) * ALIGN
}

/// Absolute offset of the data section for a header of `header_len` bytes.
pub(crate) const fn data_start(header_len: u64) -> u64 {
    align(PREAMBLE + header_len)
}

/// Writes the preamble and `header` at the start of `file`, whose data section has already
/// been written after a placeholder of [`data_start`]`(header.len())` bytes.
pub(crate) fn write_preamble(file: &mut File, header: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(MAGIC)?;
    file.write_all(&VERSION.to_le_bytes())?;
    file.write_all(&(header.len() as u64).to_le_bytes())?;
    file.write_all(&fnv(header).to_le_bytes())?;
    file.write_all(header)
}

/// Serialises a header. Its length depends only on the names, ranks and metadata, not on
/// offsets or checksums, so a writer can size the file before computing checksums.
pub(crate) fn encode_header(metadata: &[(String, String)], tensors: &[RglmTensor]) -> Vec<u8> {
    let mut h = Vec::new();
    h.extend((metadata.len() as u32).to_le_bytes());
    for (k, v) in metadata {
        h.extend((k.len() as u32).to_le_bytes());
        h.extend(k.as_bytes());
        h.extend((v.len() as u64).to_le_bytes());
        h.extend(v.as_bytes());
    }
    h.extend((tensors.len() as u32).to_le_bytes());
    for t in tensors {
        h.extend((t.name.len() as u32).to_le_bytes());
        h.extend(t.name.as_bytes());
        h.push(t.dtype.code());
        h.push(t.shape.len() as u8);
        for &d in &t.shape {
            h.extend((d as u64).to_le_bytes());
        }
        h.extend(t.offset.to_le_bytes());
        h.extend(t.len.to_le_bytes());
        h.extend(t.checksum.to_le_bytes());
    }
    h
}

type Decoded = (Vec<(String, String)>, Vec<RglmTensor>);

fn decode_header(header: &[u8], data_start: u64, file_len: u64) -> std::result::Result<Decoded, String> {
    let mut c = Cursor { bytes: header, pos: 0 };
    let n_meta = c.u32()? as usize;
    // Every entry takes at least 12 bytes: never pre-allocate more than the header holds.
    let mut metadata = Vec::with_capacity(n_meta.min(header.len() / 12));
    for _ in 0..n_meta {
        let klen = c.u32()? as usize;
        let key = c.string(klen)?;
        let vlen = usize::try_from(c.u64()?).map_err(|_| "metadata value too long")?;
        let value = c.string(vlen)?;
        if metadata.iter().any(|(k, _): &(String, String)| *k == key) {
            return Err(format!("metadata key {key:?} appears twice"));
        }
        metadata.push((key, value));
    }
    let n_tensors = c.u32()? as usize;
    let mut tensors = Vec::with_capacity(n_tensors.min(header.len() / 30));
    let mut names = HashSet::new();
    for _ in 0..n_tensors {
        let nlen = c.u32()? as usize;
        let name = c.string(nlen)?;
        let code = c.u8()?;
        let dtype = StoredDType::from_code(code).ok_or_else(|| format!("tensor {name:?}: unknown dtype code {code}"))?;
        let rank = c.u8()? as usize;
        if rank > MAX_RANK {
            return Err(format!("tensor {name:?}: rank {rank} exceeds {MAX_RANK}"));
        }
        let shape = (0..rank)
            .map(|_| c.u64().and_then(|d| usize::try_from(d).map_err(|_| format!("dimension {d} too large"))))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let (offset, len, checksum) = (c.u64()?, c.u64()?, c.u64()?);
        let expected = dtype
            .byte_len(&shape)
            .ok_or_else(|| format!("tensor {name:?}: shape {shape:?} overflows or does not suit {}", dtype.name()))?;
        if expected != len {
            return Err(format!("tensor {name:?}: {len} bytes, but {} {shape:?} needs {expected}", dtype.name()));
        }
        if offset < data_start || !offset.is_multiple_of(ALIGN) || offset.checked_add(len).is_none_or(|end| end > file_len) {
            return Err(format!("tensor {name:?}: offset {offset} (+{len} bytes) is unaligned or outside the data"));
        }
        if !names.insert(name.clone()) {
            return Err(format!("tensor {name:?} appears twice"));
        }
        tensors.push(RglmTensor { name, dtype, shape, offset, len, checksum });
    }
    if c.pos != header.len() {
        return Err(format!("{} unexpected bytes after the header", header.len() - c.pos));
    }
    let mut spans: Vec<(u64, u64, &str)> = tensors.iter().map(|t| (t.offset, t.len, t.name.as_str())).collect();
    spans.sort_unstable();
    for w in spans.windows(2) {
        if w[0].0 + w[0].1 > w[1].0 {
            return Err(format!("tensors {:?} and {:?} overlap", w[0].2, w[1].2));
        }
    }
    Ok((metadata, tensors))
}

/// Bounds-checked reader over the header bytes.
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    fn take(&mut self, n: usize) -> std::result::Result<&[u8], String> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.bytes.len()).ok_or("header is truncated")?;
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> std::result::Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> std::result::Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }

    fn u64(&mut self) -> std::result::Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }

    fn string(&mut self, n: usize) -> std::result::Result<String, String> {
        let bytes = self.take(n)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| "a name or value is not UTF-8".into())
    }
}
