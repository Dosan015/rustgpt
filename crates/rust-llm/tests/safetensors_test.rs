mod common;

use common::{f32s, u16s, write_raw, write_safetensors, TempDir, T};
use rust_llm::dtype::DType;
use rust_llm::safetensors::{SafeTensors, MAX_HEADER_BYTES};
use rust_llm::Error;

fn sample(dir: &TempDir) -> std::path::PathBuf {
    let path = dir.join("model.safetensors");
    write_safetensors(
        &path,
        &[
            T { name: "w", dtype: "F32", shape: vec![2, 3], data: f32s(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]) },
            T { name: "b", dtype: "BF16", shape: vec![2], data: u16s(&[0x3F80, 0xC000]) },
            T { name: "s", dtype: "F16", shape: vec![], data: u16s(&[0x3800]) },
            T { name: "empty", dtype: "F32", shape: vec![0, 3], data: vec![] },
            T { name: "ids", dtype: "I64", shape: vec![1], data: 7i64.to_le_bytes().to_vec() },
        ],
        &[("format", "pt")],
    );
    path
}

#[test]
fn reads_a_valid_file() {
    let dir = TempDir::new("st-ok");
    let path = sample(&dir);
    let st = SafeTensors::open(&path).unwrap();
    assert_eq!(st.path(), path);
    let names: Vec<_> = st.tensors().iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["w", "b", "s", "empty", "ids"], "header order is kept");
    assert_eq!(st.metadata(), [("format".to_string(), "pt".to_string())]);
    let w = st.get("w").unwrap();
    assert_eq!((w.dtype, w.shape.clone(), w.numel(), w.len), (DType::F32, vec![2, 3], 6, 24));
    assert_eq!(st.get("s").unwrap().numel(), 1, "a scalar has one element");
    assert_eq!(st.get("empty").unwrap().numel(), 0);
    assert_eq!(st.read_f32("w").unwrap(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(st.read_f32("b").unwrap(), [1.0, -2.0]);
    assert_eq!(st.read_f32("s").unwrap(), [0.5]);
    assert_eq!(st.read_f32("empty").unwrap(), Vec::<f32>::new());
    assert_eq!(st.read_bytes("ids").unwrap(), 7i64.to_le_bytes());
    assert!(st.get("missing").is_none());
}

#[test]
fn read_errors() {
    let dir = TempDir::new("st-read");
    let path = sample(&dir);
    let st = SafeTensors::open(&path).unwrap();
    assert!(matches!(st.read_bytes("missing"), Err(Error::Config(_))));
    assert!(matches!(st.read_f32("ids"), Err(Error::Config(_))), "integers are not floats");
    // truncated after opening
    let bytes = std::fs::read(&path).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() - 4]).unwrap();
    assert!(matches!(st.read_bytes("ids"), Err(Error::Io(_))));
    assert!(matches!(SafeTensors::open(dir.join("nope.safetensors")), Err(Error::Io(_))));
}

/// Opens a file with the given header and `data_len` zero bytes of data; returns the message.
fn format_error(header: &str, data_len: usize) -> String {
    let dir = TempDir::new("st-bad");
    let path = dir.join("bad.safetensors");
    write_raw(&path, header, &vec![0u8; data_len]);
    match SafeTensors::open(&path) {
        Err(Error::Format(msg)) => msg,
        other => panic!("expected a format error for {header}, got {other:?}"),
    }
}

fn entry(dtype: &str, shape: &str, offsets: &str) -> String {
    format!("{{\"dtype\":\"{dtype}\",\"shape\":{shape},\"data_offsets\":{offsets}}}")
}

#[test]
fn header_errors() {
    let ok = entry("F32", "[2]", "[0,8]");
    let cases: Vec<(String, usize, &str)> = vec![
        ("[1,2]".into(), 0, "not a JSON object"),
        ("{".into(), 0, "not valid JSON"),
        (format!("{{\"a\":{ok},\"a\":{ok}}}"), 16, "appears twice"),
        ("{\"a\":1}".into(), 0, "not an object"),
        (format!("{{\"a\":{}}}", entry("Q4", "[2]", "[0,8]")), 8, "unknown dtype"),
        ("{\"a\":{\"dtype\":\"F32\",\"data_offsets\":[0,8]}}".into(), 8, "\"shape\""),
        ("{\"a\":{\"shape\":[2],\"data_offsets\":[0,8]}}".into(), 8, "\"dtype\""),
        ("{\"a\":{\"dtype\":\"F32\",\"shape\":[2]}}".into(), 8, "\"data_offsets\""),
        ("{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8],\"x\":1}}".into(), 8, "unexpected field"),
        (format!("{{\"a\":{}}}", entry("F32", "[-1]", "[0,8]")), 8, "not a non-negative integer"),
        (format!("{{\"a\":{}}}", entry("F32", "[1.5]", "[0,8]")), 8, "not a non-negative integer"),
        (format!("{{\"a\":{}}}", entry("F32", "[2]", "[0]")), 8, "expected 2"),
        (format!("{{\"a\":{}}}", entry("F32", "[2]", "[0,\"8\"]")), 8, "not a non-negative integer"),
        (format!("{{\"a\":{}}}", entry("F32", "[2]", "[8,0]")), 8, "end before"),
        (format!("{{\"a\":{}}}", entry("F32", "[3]", "[0,8]")), 8, "needs 12"),
        (format!("{{\"a\":{}}}", entry("F32", "[1099511627776,1099511627776]", "[0,8]")), 8, "overflows"),
        (format!("{{\"a\":{}}}", entry("F32", "[2]", "[4,12]")), 8, "past the data"),
        (format!("{{\"a\":{}}}", entry("F32", "[1]", "[4,8]")), 8, "a gap"),
        (format!("{{\"a\":{},\"b\":{}}}", entry("F32", "[2]", "[0,8]"), entry("F32", "[1]", "[4,8]")), 8, "an overlap"),
        (format!("{{\"a\":{ok}}}"), 12, "cover 8 bytes"),
        ("{\"__metadata__\":[]}".into(), 0, "__metadata__ is not an object"),
        ("{\"__metadata__\":{\"k\":1}}".into(), 0, "not a string"),
    ];
    for (header, data_len, expected) in cases {
        let msg = format_error(&header, data_len);
        assert!(msg.contains(expected), "{header}: {msg:?} should mention {expected:?}");
    }
}

#[test]
fn size_field_errors() {
    let dir = TempDir::new("st-size");
    let path = dir.join("x.safetensors");
    std::fs::write(&path, [1, 2, 3]).unwrap();
    assert!(matches!(SafeTensors::open(&path), Err(Error::Format(m)) if m.contains("too short")));
    // header length larger than the file
    let mut bytes = 100u64.to_le_bytes().to_vec();
    bytes.extend(b"{}");
    std::fs::write(&path, &bytes).unwrap();
    assert!(matches!(SafeTensors::open(&path), Err(Error::Format(m)) if m.contains("exceeds")));
    // header length above the limit (the file need not be that large to be rejected)
    let mut bytes = (MAX_HEADER_BYTES + 1).to_le_bytes().to_vec();
    bytes.extend(b"{}");
    std::fs::write(&path, &bytes).unwrap();
    assert!(matches!(SafeTensors::open(&path), Err(Error::Format(m)) if m.contains("exceeds")));
    // header that is not UTF-8
    let mut bytes = 2u64.to_le_bytes().to_vec();
    bytes.extend([0xFF, 0xFE]);
    std::fs::write(&path, &bytes).unwrap();
    assert!(matches!(SafeTensors::open(&path), Err(Error::Format(m)) if m.contains("UTF-8")));
    // an empty object with no data is a valid (empty) file; trailing spaces are allowed
    write_raw(&path, "{}  ", &[]);
    assert!(SafeTensors::open(&path).unwrap().tensors().is_empty());
}
