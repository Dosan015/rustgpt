//! Matrix selections, `convert` with mixed precision, and `mix`.

mod common;

use std::path::{Path, PathBuf};

use common::{f32s, write_safetensors, TempDir, T};
use rust_llm::checkpoint::Checkpoint;
use rust_llm::convert::{convert, Options, Target};
use rust_llm::mix::{layer_matrix, mix, MatrixKind, Selection};
use rust_llm::qwen3::LoraTarget;
use rust_llm::rglm::{Rglm, StoredDType};
use rust_llm::Error;

fn config_error<T: std::fmt::Debug>(r: rust_llm::Result<T>) -> String {
    match r {
        Err(Error::Config(m)) => m,
        other => panic!("expected a config error, got {other:?}"),
    }
}

#[test]
fn finds_layer_matrices() {
    assert_eq!(layer_matrix("model.layers.0.self_attn.q_proj.weight"), Some((0, MatrixKind::Q)));
    assert_eq!(layer_matrix("model.layers.27.mlp.down_proj.weight"), Some((27, MatrixKind::Down)));
    for (name, kind) in [
        ("self_attn.k_proj", MatrixKind::K),
        ("self_attn.v_proj", MatrixKind::V),
        ("self_attn.o_proj", MatrixKind::O),
        ("mlp.gate_proj", MatrixKind::Gate),
        ("mlp.up_proj", MatrixKind::Up),
        ("linear_attn.in_proj_qkv", MatrixKind::Qkv),
        ("linear_attn.in_proj_z", MatrixKind::Z),
        ("linear_attn.in_proj_b", MatrixKind::B),
        ("linear_attn.in_proj_a", MatrixKind::A),
        ("linear_attn.out_proj", MatrixKind::Out),
    ] {
        assert_eq!(layer_matrix(&format!("model.layers.3.{name}.weight")), Some((3, kind)));
        // Qwen3.5's prefix
        assert_eq!(layer_matrix(&format!("model.language_model.layers.12.{name}.weight")), Some((12, kind)));
    }
    // the kinds, their names and LoRA's
    for (i, k) in MatrixKind::ALL.into_iter().enumerate() {
        assert_eq!((k as usize, MatrixKind::from_name(k.name())), (i, Some(k)));
    }
    assert_eq!(MatrixKind::ALL.map(MatrixKind::name), ["q", "k", "v", "o", "gate", "up", "down", "qkv", "z", "b", "a", "out"]);
    assert_eq!(MatrixKind::from_name("all"), None);
    for t in LoraTarget::ALL {
        assert_eq!(MatrixKind::from(t).name(), t.name());
    }
    for name in [
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.norm.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.0.self_attn.q_proj.bias",
        "model.layers.x.mlp.up_proj.weight",
        "model.layers..mlp.up_proj.weight",
        "model.layers.01.mlp.up_proj.weight",
        "model.layers.-1.mlp.up_proj.weight",
        "model.layers.99999999999999999999999.mlp.up_proj.weight",
        "layers.0.mlp.up_proj.weight",
        "model.layers.0",
        "model.language_model.layers.0.linear_attn.conv1d.weight",
        "model.language_model.layers.0.linear_attn.A_log",
        "model.language_model.layers.0.linear_attn.norm.weight",
        "model.language_model.embed_tokens.weight",
        "model.visual.layers.0.mlp.up_proj.weight",
    ] {
        assert_eq!(layer_matrix(name), None, "{name}");
    }
}

#[test]
fn parses_selections() {
    let s = Selection::parse("gate, up,down:2-25,v:3").unwrap();
    assert_eq!(s.to_string(), "gate,up,down:2-25,v:3");
    assert!(!s.is_empty() && Selection::default().is_empty());
    assert!(s.contains("model.layers.0.mlp.gate_proj.weight"));
    assert!(s.contains("model.layers.40.mlp.up_proj.weight"));
    assert!(!s.contains("model.layers.1.mlp.down_proj.weight"));
    assert!(s.contains("model.layers.2.mlp.down_proj.weight"));
    assert!(s.contains("model.layers.25.mlp.down_proj.weight"));
    assert!(!s.contains("model.layers.26.mlp.down_proj.weight"));
    assert!(s.contains("model.layers.3.self_attn.v_proj.weight"));
    assert!(!s.contains("model.layers.4.self_attn.v_proj.weight"));
    assert!(!s.contains("model.layers.0.self_attn.q_proj.weight"));
    assert!(!s.contains("model.embed_tokens.weight"));
    let all = Selection::parse("all:0-1").unwrap();
    assert_eq!(all.to_string(), "all:0-1");
    assert_eq!(Selection::parse("up,all,down:3").unwrap().to_string(), "up,all,down:3");
    assert_eq!(Selection::parse("all:1,all:2").unwrap().to_string(), "all:1,all:2");
    // the twelve kinds one by one, with the same range, read as all
    let spelled = MatrixKind::ALL.map(|k| format!("{}:0-1", k.name())).join(",");
    assert_eq!(Selection::parse(&spelled).unwrap(), all);
    assert!(all.contains("model.language_model.layers.1.linear_attn.in_proj_a.weight"));
    let dn = Selection::parse("qkv,out:4-5").unwrap();
    assert_eq!(dn.to_string(), "qkv,out:4-5");
    assert!(dn.contains("model.language_model.layers.0.linear_attn.in_proj_qkv.weight"));
    assert!(dn.contains("model.language_model.layers.5.linear_attn.out_proj.weight"));
    assert!(!dn.contains("model.language_model.layers.6.linear_attn.out_proj.weight"));
    assert!(!dn.contains("model.language_model.layers.0.self_attn.q_proj.weight"));
    assert!(all.contains("model.layers.1.self_attn.k_proj.weight") && !all.contains("model.layers.2.self_attn.k_proj.weight"));
    for (spec, needle) in [
        ("", "an empty item"),
        ("gate,", "an empty item"),
        ("gates", "unknown kind \"gates\""),
        ("lm_head", "unknown kind"),
        ("up:", "is not a layer"),
        ("up:x", "is not a layer"),
        ("up:1-", "is not a layer"),
        ("up:-1", "is not a layer"),
        ("up:3-2", "is empty"),
    ] {
        let m = config_error(Selection::parse(spec));
        assert!(m.starts_with(&format!("bad matrix selection {spec:?}: ")) && m.contains(needle), "{spec}: {m}");
    }
}

/// A checkpoint with two layers of every matrix kind (last axes of 32 or 64), an
/// embedding table, a norm and a matrix that cannot be quantised.
fn source(dir: &TempDir, name: &str, wide_down: bool) -> Checkpoint {
    let mut tensors = Vec::new();
    let mut names = Vec::new();
    for layer in 0..2 {
        for part in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"] {
            names.push(format!("model.layers.{layer}.{part}.weight"));
        }
        names.push(format!("model.layers.{layer}.input_layernorm.weight"));
    }
    names.push("model.embed_tokens.weight".into());
    names.push("model.odd.weight".into());
    for (i, n) in names.iter().enumerate() {
        let shape = match n.as_str() {
            n if n.ends_with("layernorm.weight") => vec![32],
            n if n.ends_with("odd.weight") => vec![2, 3],
            n if n.ends_with("down_proj.weight") => vec![3, if wide_down { 64 } else { 32 }],
            _ => vec![2, 64],
        };
        let numel: usize = shape.iter().product();
        let values: Vec<f32> = (0..numel).map(|j| ((i * 131 + j * 17) % 23) as f32 / 7.0 - 1.5).collect();
        tensors.push((n.clone(), shape, f32s(&values)));
    }
    let ts: Vec<T<'_>> = tensors.iter().map(|(n, s, d)| T { name: n, dtype: "F32", shape: s.clone(), data: d.clone() }).collect();
    let path = dir.join(name);
    write_safetensors(&path, &ts, &[]);
    Checkpoint::open(&path).unwrap()
}

fn options(target: Target, q4: &str, config: &str) -> Options {
    Options {
        target,
        q4: if q4.is_empty() { Selection::default() } else { Selection::parse(q4).unwrap() },
        metadata: vec![("config.json".into(), config.into())],
        ..Options::default()
    }
}

fn write(dir: &TempDir, name: &str, checkpoint: &Checkpoint, o: &Options) -> PathBuf {
    let out = dir.join(name);
    convert(checkpoint, &out, o).unwrap();
    out
}

fn dtypes(path: &Path) -> Vec<(String, StoredDType)> {
    Rglm::open(path).unwrap().tensors().iter().map(|t| (t.name.clone(), t.dtype)).collect()
}

#[test]
fn converts_mixed_precision() {
    let dir = TempDir::new("mix-convert");
    let ck = source(&dir, "m.safetensors", false);
    let out = write(&dir, "mixed.rglm", &ck, &options(Target::Mixed, "gate,down:1", "{}"));
    for (name, dtype) in dtypes(&out) {
        let expected = match name.as_str() {
            "model.layers.0.mlp.gate_proj.weight" | "model.layers.1.mlp.gate_proj.weight" | "model.layers.1.mlp.down_proj.weight" => StoredDType::Q4,
            n if n.ends_with("layernorm.weight") || n.ends_with("odd.weight") => StoredDType::F32,
            _ => StoredDType::Q8,
        };
        assert_eq!(dtype, expected, "{name}");
    }
    // a mixed file reads like any other
    let file = Rglm::open(&out).unwrap();
    let q8 = write(&dir, "q8.rglm", &ck, &options(Target::Q8, "", "{}"));
    let q4 = write(&dir, "q4.rglm", &ck, &options(Target::Q4, "", "{}"));
    let (q8, q4) = (Rglm::open(&q8).unwrap(), Rglm::open(&q4).unwrap());
    for t in file.tensors() {
        let same = if t.dtype == StoredDType::Q4 { &q4 } else { &q8 };
        assert_eq!(file.read_f32(&t.name).unwrap(), same.read_f32(&t.name).unwrap(), "{}", t.name);
    }
    // the selection must fit the target
    let m = config_error(convert(&ck, &dir.join("x.rglm"), &options(Target::Q8, "gate", "{}")));
    assert!(m.contains("needs the mixed target"), "{m}");
    let m = config_error(convert(&ck, &dir.join("x.rglm"), &options(Target::Mixed, "", "{}")));
    assert!(m.contains("matches no matrix"), "{m}");
    let m = config_error(convert(&ck, &dir.join("x.rglm"), &options(Target::Mixed, "all:5-9", "{}")));
    assert_eq!(m, "the Q4 selection \"all:5-9\" matches no matrix");
    assert!(!dir.join("x.rglm").exists() && !dir.join("x.rglm.tmp").exists());
}

#[test]
fn mixing_conversions_equals_converting_mixed() {
    let dir = TempDir::new("mix-equal");
    let ck = source(&dir, "m.safetensors", false);
    let q8 = write(&dir, "q8.rglm", &ck, &options(Target::Q8, "", "{\"a\":1}"));
    let q4 = write(&dir, "q4.rglm", &ck, &options(Target::Q4, "", "{\"a\":1}"));
    for spec in ["gate,up", "down:1", "all", "q:0,v,o:1"] {
        let direct = write(&dir, "direct.rglm", &ck, &options(Target::Mixed, spec, "{\"a\":1}"));
        let mixed = dir.join("mixed.rglm");
        let r = mix(&Rglm::open(&q8).unwrap(), &Rglm::open(&q4).unwrap(), &Selection::parse(spec).unwrap(), &mixed).unwrap();
        let bytes = std::fs::read(&mixed).unwrap();
        assert_eq!(bytes, std::fs::read(&direct).unwrap(), "{spec}");
        assert_eq!((r.tensors, r.bytes), (18, bytes.len() as u64));
        let selected = Selection::parse(spec).unwrap();
        let expected = Rglm::open(&q8).unwrap().tensors().iter().filter(|t| selected.contains(&t.name)).count();
        assert_eq!(r.taken, expected, "{spec}");
    }
    // the other way round: Q4 with some matrices back in 8 bits
    let back = dir.join("back.rglm");
    let r = mix(&Rglm::open(&q4).unwrap(), &Rglm::open(&q8).unwrap(), &Selection::parse("down").unwrap(), &back).unwrap();
    assert_eq!(r.taken, 2);
    let types = dtypes(&back);
    assert!(types.iter().all(|(n, t)| (*t == StoredDType::Q8) == (n.contains("down") || n.contains("embed"))));
}

#[test]
fn mix_errors() {
    let dir = TempDir::new("mix-errors");
    let ck = source(&dir, "m.safetensors", false);
    let q8 = write(&dir, "q8.rglm", &ck, &options(Target::Q8, "", "{}"));
    let q4 = write(&dir, "q4.rglm", &ck, &options(Target::Q4, "", "{}"));
    let other_config = write(&dir, "c.rglm", &ck, &options(Target::Q4, "", "{\"b\":2}"));
    let fewer = write(&dir, "f.rglm", &ck, &Options { skip_prefixes: vec!["model.odd".into()], ..options(Target::Q4, "", "{}") });
    let wide = write(&dir, "w.rglm", &source(&dir, "w.safetensors", true), &options(Target::Q4, "", "{}"));
    let renamed = {
        // the same tensors under other names: write a checkpoint with one name changed
        let path = dir.join("r.rglm");
        let file = Rglm::open(&q4).unwrap();
        let tensors: Vec<(String, Vec<usize>, Vec<f32>)> = file
            .tensors()
            .iter()
            .map(|t| (t.name.replace("model.odd", "model.even"), t.shape.clone(), file.read_f32(&t.name).unwrap()))
            .collect();
        rust_llm::rglm::write_f32(&path, file.metadata(), &tensors).unwrap();
        path
    };
    let out = dir.join("out.rglm");
    let all = Selection::parse("all").unwrap();
    let run = |with: &Path, take: &Selection| mix(&Rglm::open(&q8).unwrap(), &Rglm::open(with).unwrap(), take, &out);
    let base = q8.display().to_string();
    for (with, needle) in [
        (&other_config, "config.json differs"),
        (&fewer, "18 tensors against 17"),
        (&wide, "\"model.layers.0.mlp.down_proj.weight\" has shape [3, 32] against [3, 64]"),
        (&renamed, "\"model.odd.weight\" is missing from the second"),
    ] {
        let m = config_error(run(with, &all));
        assert!(m.starts_with(&format!("{base} and {} are not the same model: ", with.display())) && m.ends_with(needle), "{m}");
    }
    assert_eq!(config_error(run(&q4, &Selection::default())), "the selection  matches no tensor");
    assert_eq!(config_error(run(&q4, &Selection::parse("up:7").unwrap())), "the selection up:7 matches no tensor");
    // a damaged tensor that is copied is detected, and nothing is left behind
    let damaged = dir.join("d.rglm");
    std::fs::copy(&q4, &damaged).unwrap();
    let t = Rglm::open(&damaged).unwrap().get("model.layers.1.mlp.up_proj.weight").unwrap().clone();
    let mut bytes = std::fs::read(&damaged).unwrap();
    bytes[t.offset as usize + 3] ^= 1;
    std::fs::write(&damaged, bytes).unwrap();
    assert!(run(&damaged, &Selection::parse("gate").unwrap()).is_ok(), "the damaged tensor is not copied");
    std::fs::remove_file(&out).unwrap();
    match run(&damaged, &Selection::parse("up").unwrap()) {
        Err(Error::Format(m)) => assert_eq!(m, format!("{}: tensor \"model.layers.1.mlp.up_proj.weight\" does not match its checksum", damaged.display())),
        other => panic!("{other:?}"),
    }
    assert!(!out.exists() && !dir.join("out.rglm.tmp").exists());
    // an output that cannot be written
    assert!(matches!(mix(&Rglm::open(&q8).unwrap(), &Rglm::open(&q4).unwrap(), &all, &dir.join("no/such/dir/x.rglm")), Err(Error::Io(_))));
}
