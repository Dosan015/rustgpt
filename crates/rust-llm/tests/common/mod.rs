//! Helpers shared by the integration tests: temporary directories and synthetic
//! `.safetensors` files.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// A fresh, empty directory under the system temp dir, removed on drop.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "rust-llm-test-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }

    pub fn join(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A tensor to put into a synthetic file: name, dtype name, shape, raw bytes.
pub struct T<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

pub fn f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn u16s(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn f64s(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Writes `8-byte length | header | data` with an arbitrary header text.
pub fn write_raw(path: &Path, header: &str, data: &[u8]) {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    bytes.extend(data);
    std::fs::write(path, bytes).unwrap();
}

/// Writes a well-formed safetensors file (tensors stored in the given order).
pub fn write_safetensors(path: &Path, tensors: &[T<'_>], metadata: &[(&str, &str)]) {
    let mut entries = Vec::new();
    if !metadata.is_empty() {
        let m: Vec<String> = metadata.iter().map(|(k, v)| format!("\"{k}\":\"{v}\"")).collect();
        entries.push(format!("\"__metadata__\":{{{}}}", m.join(",")));
    }
    let mut data = Vec::new();
    for t in tensors {
        let begin = data.len();
        data.extend(&t.data);
        entries.push(format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":{:?},\"data_offsets\":[{begin},{}]}}",
            t.name,
            t.dtype,
            t.shape,
            data.len()
        ));
    }
    write_raw(path, &format!("{{{}}}", entries.join(",")), &data);
}

/// Independent FNV-1a (64-bit) for checking the `.rglm` checksums.
pub fn fnv(bytes: &[u8]) -> u64 {
    let mut h: u64 = 14695981039346656037;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

use rust_llm::tokenizer::byte_level::byte_to_char;
use rust_llm::tokenizer::pretokenize::QWEN_PATTERN;

/// JSON string literal.
pub fn q(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// A small Qwen-style tokenizer: the 256 byte symbols (ids 0..256 in byte order), merges
/// h+e, l+l, he+ll, Ġ+w, a+a, then added tokens `<|im_start|>` (special) and `<think>`.
pub struct Spec {
    pub normalizer: String,
    pub pre: String,
    pub decoder: String,
    pub post: String,
    pub model_extra: String,
    pub vocab: Vec<(String, u32)>,
    pub merges: String,
    pub added: String,
}

impl Spec {
    pub fn new() -> Self {
        let mut vocab: Vec<(String, u32)> = byte_to_char().iter().enumerate().map(|(b, c)| (c.to_string(), b as u32)).collect();
        for (i, t) in ["he", "ll", "hell", "Ġw", "aa"].iter().enumerate() {
            vocab.push((t.to_string(), 256 + i as u32));
        }
        Self {
            normalizer: r#"{"type":"NFC"}"#.into(),
            pre: format!(
                r#"{{"type":"Sequence","pretokenizers":[{{"type":"Split","pattern":{{"Regex":{}}},"behavior":"Isolated","invert":false}},{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false}}]}}"#,
                q(QWEN_PATTERN)
            ),
            decoder: r#"{"type":"ByteLevel"}"#.into(),
            post: r#"{"type":"ByteLevel"}"#.into(),
            model_extra: r#""dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","byte_fallback":false,"ignore_merges":false"#.into(),
            vocab,
            merges: r#"[["h","e"],"l l",["he","ll"],["Ġ","w"],["a","a"]]"#.into(),
            added: r#"[{"id":261,"content":"<|im_start|>","special":true,"normalized":false},{"id":262,"content":"<think>","special":false}]"#.into(),
        }
    }

    pub fn json(&self) -> String {
        let vocab: Vec<String> = self.vocab.iter().map(|(t, i)| format!("{}:{i}", q(t))).collect();
        format!(
            r#"{{"added_tokens":{},"normalizer":{},"pre_tokenizer":{},"post_processor":{},"decoder":{},"model":{{"type":"BPE",{},"vocab":{{{}}},"merges":{}}}}}"#,
            self.added,
            self.normalizer,
            self.pre,
            self.post,
            self.decoder,
            self.model_extra,
            vocab.join(","),
            self.merges
        )
    }

    pub fn load(&self) -> rust_llm::Result<rust_llm::tokenizer::Tokenizer> {
        use rust_llm::tokenizer::Tokenizer;
        Tokenizer::from_json(&self.json())
    }
}

