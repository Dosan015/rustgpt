//! Memory-mapped `.rglm` files (`Rglm::open_mapped`, `rust_llm::mmap`, `--load mmap`): the
//! same matrices, logits and errors as the read path.

mod common;

use std::sync::{Arc, Mutex};

use common::TempDir;
use rust_llm::convert::Target;
use rust_llm::mmap::{store, Mapping};
use rust_llm::qwen3::Qwen3;
use rust_llm::rglm::{self, Rglm};
use rust_llm::Error;

/// Tests that change `rglm::set_mapping`, or open files with `Rglm::open` and expect it to read, hold this.
static SETTING: Mutex<()> = Mutex::new(());

fn layer_matrices(m: &Qwen3) -> Vec<&rust_llm::qwen3::Matrix> {
    (0..m.config().num_layers)
        .flat_map(|l| {
            let a = m.attention_layer(l).unwrap();
            [a.q, a.k, a.v, a.o, a.gate, a.up, a.down]
        })
        .collect()
}

#[test]
fn a_mapped_model_gives_the_bits_of_a_read_one() {
    let _g = SETTING.lock().unwrap();
    let dir = TempDir::new("mmap-model");
    for target in [Target::Keep, Target::BF16, Target::Q8, Target::Q4] {
        let path = common::random_qwen3(&dir, &format!("{target:?}"), target, false);
        let read = Qwen3::load(&Rglm::open(&path).unwrap()).unwrap();
        let file = Rglm::open_mapped(&path).unwrap();
        assert!(file.is_mapped() && !Rglm::open(&path).unwrap().is_mapped());
        let mapped = Qwen3::load(&file).unwrap();
        drop(file); // the matrices keep the mapping alive
        for (a, b) in layer_matrices(&read).into_iter().zip(layer_matrices(&mapped)) {
            assert!(!a.is_shared() && b.is_shared(), "{target:?}");
            assert_eq!(a, b, "{target:?}");
        }
        assert_eq!(read.output_head().0, mapped.output_head().0);
        let prompt = [1u32, 7, 42, 99, 3, 200, 17];
        let (mut c1, mut c2) = (read.new_cache(), mapped.new_cache());
        assert_eq!(read.forward(&prompt, &mut c1).unwrap(), mapped.forward(&prompt, &mut c2).unwrap(), "{target:?}");
        assert_eq!(read.forward(&[5], &mut c1).unwrap(), mapped.forward(&[5], &mut c2).unwrap(), "{target:?}");
    }
}

#[test]
fn mapped_bytes_are_checked_and_equal_the_read_ones() {
    let _g = SETTING.lock().unwrap();
    let dir = TempDir::new("mmap-bytes");
    let path = common::random_qwen3(&dir, "m", Target::Q8, false);
    let (read, mapped) = (Rglm::open(&path).unwrap(), Rglm::open_mapped(&path).unwrap());
    for t in read.tensors() {
        assert_eq!(read.read_bytes(&t.name).unwrap(), mapped.read_bytes(&t.name).unwrap());
    }
    assert!(read.mapped("model.norm.weight").unwrap().is_none());
    assert!(matches!(mapped.mapped("nope"), Err(Error::Config(_))));
    // a damaged tensor: its checksum fails when it is mapped, as when it is read
    let t = read.get("model.layers.0.mlp.down_proj.weight").unwrap().clone();
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[t.offset as usize + 5] ^= 1;
    let bad = dir.0.join("bad.rglm");
    std::fs::write(&bad, &bytes).unwrap();
    let file = Rglm::open_mapped(&bad).unwrap();
    assert!(matches!(file.mapped(&t.name), Err(Error::Format(m)) if m.contains("checksum")));
    assert!(matches!(Qwen3::load(&file), Err(Error::Format(m)) if m.contains("checksum")));
}

#[test]
fn views_check_range_and_alignment() {
    let dir = TempDir::new("mmap-views");
    let path = dir.0.join("f.bin");
    let values: Vec<u8> = (0..64u8).collect();
    std::fs::write(&path, &values).unwrap();
    let map = Arc::new(Mapping::new(&std::fs::File::open(&path).unwrap()).unwrap());
    assert_eq!((map.len(), map.bytes()), (64, &values[..]));
    let f = store::<f32>(&map, 8, 4).unwrap();
    assert_eq!(f[0].to_bits(), u32::from_le_bytes([8, 9, 10, 11]));
    assert_eq!(&*store::<i8>(&map, 60, 4).unwrap(), &[60, 61, 62, 63]);
    assert_eq!(&*store::<u16>(&map, 62, 1).unwrap(), &[u16::from_le_bytes([62, 63])]);
    assert!(store::<u8>(&map, 0, 64).is_some() && store::<u8>(&map, 64, 0).is_some());
    assert!(store::<u8>(&map, 1, 64).is_none()); // past the end
    assert!(store::<f32>(&map, 60, 2).is_none());
    assert!(store::<f32>(&map, 2, 1).is_none()); // unaligned
    assert!(store::<u16>(&map, 3, 1).is_none());
    assert!(store::<u8>(&map, usize::MAX, 2).is_none()); // overflow
    map.will_need(10, 20);
    std::fs::write(&path, b"").unwrap();
    assert!(Mapping::new(&std::fs::File::open(&path).unwrap()).is_err()); // empty
}

#[test]
fn the_load_setting_and_flag() {
    let _g = SETTING.lock().unwrap();
    let dir = TempDir::new("mmap-setting");
    let path = common::random_qwen3(&dir, "m", Target::Q4, true);
    rglm::set_mapping(true);
    let on = Rglm::open(&path).map(|f| f.is_mapped());
    rglm::set_mapping(false);
    assert!(on.unwrap() && !rglm::mapping() && !Rglm::open(&path).unwrap().is_mapped());
    let args = |s: &str| s.split(' ').map(String::from).collect::<Vec<_>>();
    use rust_llm::cli::split_load;
    assert_eq!(split_load(&args("generate --load mmap --model m")).unwrap(), (args("generate --model m"), true));
    assert_eq!(split_load(&args("generate --model m --load read")).unwrap(), (args("generate --model m"), false));
    assert!(!split_load(&args("generate --model m")).unwrap().1);
    for (bad, needle) in [("generate --load", "--load needs a value: mmap or read"), ("generate --load disk", "--load must be mmap or read, not \"disk\""),
                          ("generate --load mmap --load read", "--load given twice")] {
        assert!(matches!(split_load(&args(bad)), Err(Error::Config(m)) if m.contains(needle)), "{bad}");
    }
}
