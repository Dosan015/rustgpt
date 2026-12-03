mod common;

use common::{f32s, u16s, write_safetensors, TempDir, T};
use rust_llm::checkpoint::{Checkpoint, INDEX_FILE, SINGLE_FILE};
use rust_llm::Error;

fn tensor<'a>(name: &'a str, values: &[f32]) -> T<'a> {
    T { name, dtype: "F32", shape: vec![values.len()], data: f32s(values) }
}

/// Two shards: a = {x, y}, b = {z}; plus an index mapping them.
fn sharded(dir: &TempDir, index: &str) {
    write_safetensors(&dir.join("a.safetensors"), &[tensor("y", &[2.0]), tensor("x", &[1.0, 1.5])], &[]);
    write_safetensors(&dir.join("b.safetensors"), &[T { name: "z", dtype: "BF16", shape: vec![1], data: u16s(&[0x4040]) }], &[]);
    std::fs::write(dir.join(INDEX_FILE), index).unwrap();
}

const INDEX: &str = r#"{"metadata":{"total_size":14},"weight_map":{"x":"a.safetensors","y":"a.safetensors","z":"b.safetensors"}}"#;

#[test]
fn opens_a_sharded_model() {
    let dir = TempDir::new("ck-shards");
    sharded(&dir, INDEX);
    let ck = Checkpoint::open(dir.path()).unwrap();
    assert_eq!((ck.len(), ck.files().len(), ck.is_empty()), (3, 2, false));
    let names: Vec<_> = ck.tensors().map(|(_, t)| t.name.as_str()).collect();
    assert_eq!(names, ["x", "y", "z"], "sorted by name");
    assert_eq!(ck.read_f32("x").unwrap(), [1.0, 1.5]);
    assert_eq!(ck.read_f32("z").unwrap(), [3.0]);
    assert!(ck.get("z").unwrap().0.path().ends_with("b.safetensors"));
    assert_eq!(ck.num_elements(), 4);
    assert_eq!(ck.directory().unwrap(), dir.path());
    assert!(matches!(ck.read_f32("nope"), Err(Error::Config(_))));
}

#[test]
fn opens_single_files() {
    let dir = TempDir::new("ck-single");
    write_safetensors(&dir.join(SINGLE_FILE), &[tensor("w", &[4.0])], &[]);
    let from_dir = Checkpoint::open(dir.path()).unwrap();
    let from_file = Checkpoint::open(dir.join(SINGLE_FILE)).unwrap();
    for ck in [from_dir, from_file] {
        assert_eq!(ck.len(), 1);
        assert_eq!(ck.read_f32("w").unwrap(), [4.0]);
    }
    let empty = TempDir::new("ck-empty");
    assert!(matches!(Checkpoint::open(empty.path()), Err(Error::Config(_))));
    write_safetensors(&empty.join(SINGLE_FILE), &[], &[]);
    assert!(Checkpoint::open(empty.path()).unwrap().is_empty());
}

#[test]
fn index_errors() {
    let cases = [
        ("{", "not valid JSON"),
        (r#"{"metadata":{}}"#, "weight_map"),
        (r#"{"weight_map":{"x":1}}"#, "not a string"),
        (r#"{"weight_map":{"x":"../a.safetensors"}}"#, "plain file name"),
        (r#"{"weight_map":{"x":"sub/a.safetensors"}}"#, "plain file name"),
        (r#"{"weight_map":{"x":".."}}"#, "plain file name"),
        (r#"{"weight_map":{"x":""}}"#, "plain file name"),
        (r#"{"weight_map":{"x":"a.safetensors","x":"a.safetensors"}}"#, "listed twice"),
        (r#"{"weight_map":{"x":"a.safetensors","y":"a.safetensors","z":"b.safetensors","w":"b.safetensors"}}"#, "\"w\" is not in"),
        (r#"{"weight_map":{"x":"a.safetensors","y":"b.safetensors","z":"b.safetensors"}}"#, "listed under b.safetensors"),
        (r#"{"weight_map":{"x":"a.safetensors","z":"b.safetensors"}}"#, "\"y\" is stored in a shard but not listed"),
    ];
    for (index, expected) in cases {
        let dir = TempDir::new("ck-bad");
        sharded(&dir, index);
        match Checkpoint::open(dir.path()) {
            Err(Error::Format(msg)) => assert!(msg.contains(expected), "{index}: {msg:?}"),
            other => panic!("{index}: expected a format error, got {other:?}"),
        }
    }
    // a shard that does not exist
    let dir = TempDir::new("ck-missing");
    sharded(&dir, r#"{"weight_map":{"x":"c.safetensors"}}"#);
    assert!(matches!(Checkpoint::open(dir.path()), Err(Error::Io(_))));
}

#[test]
fn a_name_in_two_shards_is_rejected() {
    let dir = TempDir::new("ck-dup");
    write_safetensors(&dir.join("a.safetensors"), &[tensor("x", &[1.0])], &[]);
    write_safetensors(&dir.join("b.safetensors"), &[tensor("x", &[2.0])], &[]);
    // the index can name only one file per tensor, but both shards are referenced
    std::fs::write(dir.join(INDEX_FILE), r#"{"weight_map":{"x":"a.safetensors","q":"b.safetensors"}}"#).unwrap();
    match Checkpoint::open(dir.path()) {
        Err(Error::Format(msg)) => assert!(msg.contains("is in both"), "{msg}"),
        other => panic!("{other:?}"),
    }
}
