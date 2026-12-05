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


/// A random Qwen3 model with every width a multiple of 32 (so that it can be quantised),
/// converted to `.rglm` with `target`, with the [`Spec`] tokenizer (264 embeddings).
pub fn random_qwen3(dir: &TempDir, name: &str, target: rust_llm::convert::Target, tied: bool) -> PathBuf {
    use rust_llm::checkpoint::Checkpoint;
    use rust_llm::convert::{convert, Options};
    let (v, d, ff, heads, kv, hd, layers) = (264usize, 32usize, 64usize, 4usize, 2usize, 8usize, 2usize);
    let config = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_act":"silu","attention_bias":false,
        "use_sliding_window":false,"rope_scaling":null,"vocab_size":{v},"hidden_size":{d},"intermediate_size":{ff},
        "num_hidden_layers":{layers},"num_attention_heads":{heads},"num_key_value_heads":{kv},"head_dim":{hd},"rms_norm_eps":1e-6,
        "rope_theta":10000.0,"tie_word_embeddings":{tied},"max_position_embeddings":256}}"#
    );
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut values = |n: usize, scale: f32, base: f32| -> Vec<u8> {
        let v: Vec<f32> = (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                base + ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect();
        f32s(&v)
    };
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        ("model.embed_tokens.weight".into(), vec![v, d], values(v * d, 1.0, 0.0)),
        ("model.norm.weight".into(), vec![d], values(d, 0.2, 1.0)),
    ];
    if !tied {
        tensors.push(("lm_head.weight".into(), vec![v, d], values(v * d, 0.3, 0.0)));
    }
    for l in 0..layers {
        let p = |s: &str| format!("model.layers.{l}.{s}");
        tensors.push((p("input_layernorm.weight"), vec![d], values(d, 0.2, 1.0)));
        tensors.push((p("post_attention_layernorm.weight"), vec![d], values(d, 0.2, 1.0)));
        tensors.push((p("self_attn.q_norm.weight"), vec![hd], values(hd, 0.2, 1.0)));
        tensors.push((p("self_attn.k_norm.weight"), vec![hd], values(hd, 0.2, 1.0)));
        for (n, rows, cols) in [("self_attn.q_proj", heads * hd, d), ("self_attn.k_proj", kv * hd, d), ("self_attn.v_proj", kv * hd, d), ("self_attn.o_proj", d, heads * hd), ("mlp.gate_proj", ff, d), ("mlp.up_proj", ff, d), ("mlp.down_proj", d, ff)] {
            tensors.push((p(&format!("{n}.weight")), vec![rows, cols], values(rows * cols, 0.3, 0.0)));
        }
    }
    let src = dir.join(&format!("{name}.safetensors"));
    let ts: Vec<T<'_>> = tensors.iter().map(|(n, s, data)| T { name: n, dtype: "F32", shape: s.clone(), data: data.clone() }).collect();
    write_safetensors(&src, &ts, &[]);
    let out = dir.join(name);
    let metadata = vec![("config.json".to_string(), config), ("tokenizer.json".to_string(), Spec::new().json())];
    convert(&Checkpoint::open(&src).unwrap(), &out, &Options { target, metadata, ..Options::default() }).unwrap();
    out
}
