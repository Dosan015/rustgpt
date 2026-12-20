mod common;

use common::{f32s, f64s, fnv, u16s, write_safetensors, TempDir, T};
use rust_llm::checkpoint::Checkpoint;
use rust_llm::convert::{convert, Options, Target, CHUNK_ELEMENTS};
use rust_llm::dtype::{bf16_to_f32, f32_to_bf16};
use rust_llm::rglm::{Rglm, StoredDType, ALIGN, MAGIC, VERSION};
use rust_llm::Error;

/// A checkpoint with every float type, an integer tensor and a "vision" tensor.
fn source(dir: &TempDir) -> Checkpoint {
    let path = dir.join("model.safetensors");
    write_safetensors(
        &path,
        &[
            T { name: "f32", dtype: "F32", shape: vec![2, 2], data: f32s(&[1.0, -2.5, 3.0e-3, 1.0 + 1.0 / 256.0]) },
            T { name: "bf16", dtype: "BF16", shape: vec![3], data: u16s(&[0x3F80, 0xC000, 0x4049]) },
            T { name: "f16", dtype: "F16", shape: vec![2], data: u16s(&[0x3C00, 0x0001]) },
            T { name: "f64", dtype: "F64", shape: vec![1], data: f64s(&[0.1]) },
            T { name: "visual.patch", dtype: "F32", shape: vec![1], data: f32s(&[9.0]) },
            T { name: "position_ids", dtype: "I64", shape: vec![1], data: 0i64.to_le_bytes().to_vec() },
        ],
        &[],
    );
    Checkpoint::open(&path).unwrap()
}

fn options(target: Target) -> Options {
    Options {
        target,
        skip_prefixes: vec!["visual.".into(), "position_ids".into()],
        metadata: vec![("config.json".into(), "{\"a\":1}".into())],
        ..Options::default()
    }
}

#[test]
fn keep_preserves_values() {
    let dir = TempDir::new("rglm-keep");
    let ck = source(&dir);
    let out = dir.join("m.rglm");
    let report = convert(&ck, &out, &options(Target::Keep)).unwrap();
    assert_eq!((report.tensors, report.skipped, report.elements), (4, 2, 10));
    assert_eq!(report.bytes, std::fs::metadata(&out).unwrap().len());
    assert!(!dir.join("m.rglm.tmp").exists(), "no temporary file is left");
    let m = Rglm::open(&out).unwrap();
    assert_eq!(m.path(), out);
    assert_eq!(m.meta("config.json"), Some("{\"a\":1}"));
    assert_eq!(m.meta("missing"), None);
    assert_eq!(m.metadata().len(), 1);
    let names: Vec<_> = m.tensors().iter().map(|t| (t.name.as_str(), t.dtype)).collect();
    assert_eq!(
        names,
        [("bf16", StoredDType::BF16), ("f16", StoredDType::F32), ("f32", StoredDType::F32), ("f64", StoredDType::F32)]
    );
    assert_eq!(m.num_elements(), 10);
    assert_eq!(m.get("f32").unwrap().shape, [2, 2]);
    assert_eq!(m.get("f32").unwrap().numel(), 4);
    assert_eq!(m.read_f32("f32").unwrap(), [1.0, -2.5, 3.0e-3, 1.0 + 1.0 / 256.0]);
    assert_eq!(m.read_f32("bf16").unwrap(), [1.0, -2.0, bf16_to_f32(0x4049)]);
    assert_eq!(m.read_f32("f16").unwrap(), [1.0, 2f32.powi(-24)], "f16 → f32 is exact");
    assert_eq!(m.read_f32("f64").unwrap(), [0.1f32]);
    for t in m.tensors() {
        assert_eq!(t.offset % ALIGN, 0, "{} is aligned", t.name);
        assert_eq!(fnv(&m.read_bytes(&t.name).unwrap()), t.checksum);
    }
    assert_eq!(report.bytes % ALIGN, 0);
    assert!(matches!(m.read_f32("visual.patch"), Err(Error::Config(_))), "skipped");
}

#[test]
fn bf16_and_f32_targets() {
    let dir = TempDir::new("rglm-targets");
    let ck = source(&dir);
    let out = dir.join("bf16.rglm");
    convert(&ck, &out, &options(Target::BF16)).unwrap();
    let m = Rglm::open(&out).unwrap();
    assert!(m.tensors().iter().all(|t| t.dtype == StoredDType::BF16));
    let rounded: Vec<f32> = [1.0f32, -2.5, 3.0e-3, 1.0 + 1.0 / 256.0].iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect();
    assert_eq!(m.read_f32("f32").unwrap(), rounded);
    assert_eq!(m.read_f32("f32").unwrap()[3], 1.0, "1 + 2⁻⁸ is a tie and rounds to even");
    assert_eq!(m.read_f32("bf16").unwrap(), [1.0, -2.0, bf16_to_f32(0x4049)], "bf16 is copied");
    let out = dir.join("f32.rglm");
    convert(&ck, &out, &options(Target::F32)).unwrap();
    let m = Rglm::open(&out).unwrap();
    assert!(m.tensors().iter().all(|t| t.dtype == StoredDType::F32));
    assert_eq!(m.read_f32("bf16").unwrap(), [1.0, -2.0, bf16_to_f32(0x4049)], "bf16 → f32 is exact");
    assert_eq!(StoredDType::BF16.name(), "BF16");
}

#[test]
fn large_tensors_are_streamed_in_chunks() {
    let dir = TempDir::new("rglm-chunks");
    let n = CHUNK_ELEMENTS + 3;
    let bits: Vec<u16> = (0..n).map(|i| 0x3F80 + (i % 97) as u16).collect();
    let path = dir.join("model.safetensors");
    write_safetensors(&path, &[T { name: "emb", dtype: "BF16", shape: vec![n], data: u16s(&bits) }], &[]);
    let ck = Checkpoint::open(&path).unwrap();
    for target in [Target::Keep, Target::F32] {
        let out = dir.join("m.rglm");
        convert(&ck, &out, &Options { target, ..Options::default() }).unwrap();
        let values = Rglm::open(&out).unwrap().read_f32("emb").unwrap();
        assert_eq!(values.len(), n);
        assert!(values.iter().zip(&bits).all(|(&v, &b)| v == bf16_to_f32(b)));
    }
}

#[test]
fn conversion_errors_leave_no_file() {
    let dir = TempDir::new("rglm-errors");
    let ck = source(&dir);
    let out = dir.join("m.rglm");
    let not_skipped = Options { skip_prefixes: vec!["visual.".into()], ..Options::default() };
    assert!(matches!(convert(&ck, &out, &not_skipped), Err(Error::Config(m)) if m.contains("I64")));
    let all = Options { skip_prefixes: vec![String::new()], ..Options::default() };
    assert!(matches!(convert(&ck, &out, &all), Err(Error::Config(_))));
    let mut dup = options(Target::Keep);
    dup.metadata.push(("config.json".into(), "{}".into()));
    assert!(matches!(convert(&ck, &out, &dup), Err(Error::Config(_))));
    assert!(!out.exists() && !dir.join("m.rglm.tmp").exists());
    // an unwritable destination: the error is reported and nothing is left behind
    let missing_dir = dir.join("no/such/dir/m.rglm");
    assert!(matches!(convert(&ck, &missing_dir, &options(Target::Keep)), Err(Error::Io(_))));
    // a source truncated after opening fails while copying; the temp file is removed
    let src = dir.join("model.safetensors");
    let bytes = std::fs::read(&src).unwrap();
    std::fs::write(&src, &bytes[..bytes.len() - 20]).unwrap();
    assert!(matches!(convert(&ck, &out, &options(Target::Keep)), Err(Error::Io(_))));
    assert!(!out.exists() && !dir.join("m.rglm.tmp").exists());
}

#[test]
fn overwrites_an_existing_output() {
    let dir = TempDir::new("rglm-overwrite");
    let ck = source(&dir);
    let out = dir.join("m.rglm");
    std::fs::write(&out, b"old").unwrap();
    convert(&ck, &out, &options(Target::Keep)).unwrap();
    assert!(Rglm::open(&out).is_ok());
}

#[test]
fn corruption_is_detected() {
    let dir = TempDir::new("rglm-corrupt");
    let ck = source(&dir);
    let out = dir.join("m.rglm");
    convert(&ck, &out, &options(Target::Keep)).unwrap();
    let good = std::fs::read(&out).unwrap();
    let m = Rglm::open(&out).unwrap();
    let t = m.get("f32").unwrap().clone();

    let mut bytes = good.clone();
    bytes[t.offset as usize] ^= 1;
    std::fs::write(&out, &bytes).unwrap();
    let m = Rglm::open(&out).unwrap();
    assert!(matches!(m.read_f32("f32"), Err(Error::Format(e)) if e.contains("checksum")));
    assert_eq!(m.read_f32("bf16").unwrap().len(), 3, "other tensors still read");
    assert!(matches!(m.read_bytes("nope"), Err(Error::Config(_))));

    let mut bytes = good.clone();
    bytes[30] ^= 1; // inside the header
    std::fs::write(&out, &bytes).unwrap();
    assert!(matches!(Rglm::open(&out), Err(Error::Format(e)) if e.contains("header checksum")));

    let mut bytes = good.clone();
    bytes[0] = b'X';
    std::fs::write(&out, &bytes).unwrap();
    assert!(matches!(Rglm::open(&out), Err(Error::Format(e)) if e.contains("signature")));

    let mut bytes = good.clone();
    bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
    std::fs::write(&out, &bytes).unwrap();
    assert!(matches!(Rglm::open(&out), Err(Error::Format(e)) if e.contains("version 2")));

    std::fs::write(&out, &good[..good.len() - 64]).unwrap();
    assert!(matches!(Rglm::open(&out), Err(Error::Format(e)) if e.contains("outside")), "truncated file");

    std::fs::write(&out, &good[..10]).unwrap();
    assert!(matches!(Rglm::open(&out), Err(Error::Format(e)) if e.contains("too short")));

    let mut bytes = good.clone();
    bytes[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    std::fs::write(&out, &bytes).unwrap();
    assert!(matches!(Rglm::open(&out), Err(Error::Format(e)) if e.contains("exceeds")));

    assert!(matches!(Rglm::open(dir.join("missing.rglm")), Err(Error::Io(_))));
}

/// Builds an `.rglm` file around a hand-made header, with `data` 64-aligned after it.
fn crafted(path: &std::path::Path, header: &[u8], data_len: usize) {
    let mut bytes = MAGIC.to_vec();
    bytes.extend(VERSION.to_le_bytes());
    bytes.extend((header.len() as u64).to_le_bytes());
    bytes.extend(fnv(header).to_le_bytes());
    bytes.extend(header);
    while !bytes.len().is_multiple_of(64) {
        bytes.push(0);
    }
    bytes.extend(vec![0u8; data_len]);
    std::fs::write(path, bytes).unwrap();
}

struct H(Vec<u8>);

impl H {
    fn new() -> Self {
        Self(Vec::new())
    }
    fn u8(mut self, v: u8) -> Self {
        self.0.push(v);
        self
    }
    fn u32(mut self, v: u32) -> Self {
        self.0.extend(v.to_le_bytes());
        self
    }
    fn u64(mut self, v: u64) -> Self {
        self.0.extend(v.to_le_bytes());
        self
    }
    fn bytes(mut self, b: &[u8]) -> Self {
        self.0.extend(b);
        self
    }
    /// A tensor entry: name, dtype code, shape, offset, length, checksum 0.
    fn tensor(self, name: &str, code: u8, shape: &[u64], offset: u64, len: u64) -> Self {
        let mut h = self.u32(name.len() as u32).bytes(name.as_bytes()).u8(code).u8(shape.len() as u8);
        for &d in shape {
            h = h.u64(d);
        }
        h.u64(offset).u64(len).u64(0)
    }
}

#[test]
fn header_errors() {
    // With no metadata and one tensor, the data starts at 64 or 128 depending on the header size.
    let one = |name: &str, code: u8, shape: &[u64], offset: u64, len: u64| H::new().u32(0).u32(1).tensor(name, code, shape, offset, len);
    let cases: Vec<(H, &str)> = vec![
        (H::new().u32(0), "truncated"),
        (H::new().u32(1).u32(1).bytes(b"k").u64(5).bytes(b"v"), "truncated"),
        (H::new().u32(1).u32(1).bytes(&[0xFF]).u64(0).u32(0), "UTF-8"),
        (H::new().u32(2).u32(1).bytes(b"k").u64(0).u32(1).bytes(b"k").u64(0).u32(0), "appears twice"),
        (one("a", 7, &[1], 128, 4), "unknown dtype"),
        (one("a", 0, &[1; 9], 128, 4), "rank 9"),
        (one("a", 0, &[2], 128, 4), "needs 8"),
        (one("a", 0, &[u64::MAX, 2], 128, 4), "overflows"),
        (one("a", 0, &[1], 130, 4), "unaligned"),
        (one("a", 0, &[1], 0, 4), "outside"),
        (one("a", 0, &[1], 128, 4).u8(0), "unexpected bytes"),
        (H::new().u32(0).u32(2).tensor("a", 0, &[2], 128, 8).tensor("a", 0, &[1], 192, 4), "appears twice"),
        (H::new().u32(0).u32(2).tensor("a", 0, &[32], 128, 128).tensor("b", 0, &[1], 192, 4), "overlap"),
    ];
    for (i, (h, expected)) in cases.into_iter().enumerate() {
        let dir = TempDir::new("rglm-hdr");
        let path = dir.join("x.rglm");
        crafted(&path, &h.0, 256);
        match Rglm::open(&path) {
            Err(Error::Format(msg)) => assert!(msg.contains(expected), "case {i}: {msg:?} should mention {expected:?}"),
            other => panic!("case {i}: expected a format error, got {other:?}"),
        }
    }
    // a well-formed hand-made header is accepted
    let dir = TempDir::new("rglm-hdr-ok");
    let path = dir.join("x.rglm");
    crafted(&path, &H::new().u32(0).u32(1).tensor("a", 1, &[2], 128, 4).0, 64);
    let m = Rglm::open(&path).unwrap();
    assert_eq!(m.get("a").unwrap().dtype, StoredDType::BF16);
    assert!(matches!(m.read_f32("a"), Err(Error::Format(_))), "checksum 0 does not match");
}

#[test]
fn quantized_targets() {
    let dir = TempDir::new("rglm-quant");
    let path = dir.join("model.safetensors");
    let w: Vec<f32> = (0..4 * 64).map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0).collect();
    write_safetensors(
        &path,
        &[
            T { name: "model.embed_tokens.weight", dtype: "F32", shape: vec![4, 64], data: f32s(&w) },
            T { name: "w", dtype: "F32", shape: vec![4, 64], data: f32s(&w) },
            T { name: "odd", dtype: "F32", shape: vec![2, 3], data: f32s(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]) },
            T { name: "norm", dtype: "BF16", shape: vec![64], data: u16s(&[0x3F80; 64]) },
        ],
        &[],
    );
    let ck = Checkpoint::open(&path).unwrap();
    for (target, w_type) in [(Target::Q8, StoredDType::Q8), (Target::Q4, StoredDType::Q4)] {
        let out = dir.join("q.rglm");
        convert(&ck, &out, &Options { target, ..Options::default() }).unwrap();
        let m = Rglm::open(&out).unwrap();
        let types: Vec<_> = m.tensors().iter().map(|t| (t.name.as_str(), t.dtype)).collect();
        assert_eq!(
            types,
            [("model.embed_tokens.weight", StoredDType::Q8), ("norm", StoredDType::F32), ("odd", StoredDType::F32), ("w", w_type)],
            "{target:?}: tables stay 8-bit, vectors and odd widths stay f32"
        );
        assert_eq!(m.get("w").unwrap().len, if w_type == StoredDType::Q8 { 256 + 32 } else { 128 + 32 });
        let back = m.read_f32("w").unwrap();
        // Q8: within half a step. Q4_0 has levels −8 … 7 with the step set by the value of
        // largest magnitude (here −2.0 → step 0.25), so positive values above 7 steps clip:
        // within one step.
        let bound = if w_type == StoredDType::Q8 { 0.5 * 2.0 / 127.0 } else { 2.0 / 8.0 };
        for (a, b) in w.iter().zip(&back) {
            assert!((a - b).abs() <= bound + 1e-6, "{target:?}: {a} → {b}");
        }
        assert_eq!(m.read_f32("norm").unwrap(), vec![1.0; 64]);
        assert_eq!(StoredDType::Q4.name(), "Q4");
    }
    // a Q8 tensor whose last axis is not a multiple of 32 is rejected in the header
    let dir2 = TempDir::new("rglm-quant-bad");
    let bad = dir2.join("x.rglm");
    crafted(&bad, &H::new().u32(0).u32(1).tensor("a", 2, &[2, 33], 128, 66 + 8).0, 256);
    assert!(matches!(Rglm::open(&bad), Err(Error::Format(e)) if e.contains("does not suit Q8")));
    assert_eq!(StoredDType::Q8.byte_len(&[2, 64]), Some(128 + 16));
    assert_eq!(StoredDType::Q4.byte_len(&[2, 64]), Some(64 + 16));
    assert_eq!(StoredDType::Q4.byte_len(&[]), None);
}

/// PyTorch saves a tensor shared by two names once and records `"removed": "kept"` in
/// `__metadata__` (tied embeddings in llama2.c-stories15M): both names are stored.
#[test]
fn shared_tensors_are_stored_under_both_names() {
    let dir = TempDir::new("rglm-shared");
    let path = dir.join("model.safetensors");
    let head = [1.0f32, 2.0, 3.0, 4.0];
    write_safetensors(
        &path,
        &[T { name: "lm_head.weight", dtype: "F32", shape: vec![2, 2], data: f32s(&head) }, T { name: "norm", dtype: "F32", shape: vec![2], data: f32s(&[1.0, 1.0]) }],
        &[("model.embed_tokens.weight", "lm_head.weight"), ("format", "pt"), ("other", "missing.tensor")],
    );
    let out = dir.join("m.rglm");
    let report = convert(&Checkpoint::open(&path).unwrap(), &out, &Options::default()).unwrap();
    assert_eq!((report.tensors, report.elements), (3, 10));
    let m = Rglm::open(&out).unwrap();
    let names: Vec<_> = m.tensors().iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["lm_head.weight", "model.embed_tokens.weight", "norm"], "name order");
    assert_eq!(m.read_f32("model.embed_tokens.weight").unwrap(), head);
    assert_eq!(m.read_f32("lm_head.weight").unwrap(), head);
    // a skipped name is not added back
    let skip = Options { skip_prefixes: vec!["model.".into()], ..Options::default() };
    assert_eq!(convert(&Checkpoint::open(&path).unwrap(), &out, &skip).unwrap().tensors, 2);
}
