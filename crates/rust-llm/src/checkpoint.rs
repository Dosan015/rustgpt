//! A model's weights as published on Hugging Face: one `.safetensors` file, or several
//! shards listed in `model.safetensors.index.json`.
//!
//! ```text
//! model.safetensors.index.json:
//! { "metadata": { "total_size": … },
//!   "weight_map": { "model.embed_tokens.weight": "model-00001-of-00002.safetensors", … } }
//! ```

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use rust_gpt::dataset::json::{self, Json};

use crate::safetensors::{SafeTensors, TensorInfo};
use crate::{Error, Result};

/// Name of the shard index in a model directory.
pub const INDEX_FILE: &str = "model.safetensors.index.json";
/// Name of the single weight file in an unsharded model directory.
pub const SINGLE_FILE: &str = "model.safetensors";

/// All weight files of one model, validated against each other.
#[derive(Debug, Clone)]
pub struct Checkpoint {
    files: Vec<SafeTensors>,
    /// Tensor name → (file, index within that file), sorted by name.
    by_name: BTreeMap<String, (usize, usize)>,
}

impl Checkpoint {
    /// Opens a checkpoint. `path` is a `.safetensors` file, or a directory holding
    /// [`INDEX_FILE`] (sharded) or [`SINGLE_FILE`].
    ///
    /// # Errors
    /// * [`Error::Config`] if a directory has neither file.
    /// * [`Error::Io`] if a file cannot be read.
    /// * [`Error::Format`] for a malformed file (see [`SafeTensors::open`]), a malformed
    ///   index, a shard name that is not a plain file name, a tensor listed in the index
    ///   but missing from its shard, a tensor in a shard that the index does not list
    ///   under that shard, or a name that appears in two files.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if !path.is_dir() {
            return Self::from_files(vec![SafeTensors::open(path)?], None);
        }
        let index = path.join(INDEX_FILE);
        if index.is_file() {
            let map = read_index(&index)?;
            let mut shard_names: Vec<&str> = map.values().map(String::as_str).collect();
            shard_names.sort_unstable();
            shard_names.dedup();
            let files = shard_names.iter().map(|s| SafeTensors::open(path.join(s))).collect::<Result<Vec<_>>>()?;
            return Self::from_files(files, Some((&index, &map)));
        }
        let single = path.join(SINGLE_FILE);
        if single.is_file() {
            return Self::from_files(vec![SafeTensors::open(single)?], None);
        }
        Err(Error::Config(format!("{} holds neither {INDEX_FILE} nor {SINGLE_FILE}", path.display())))
    }

    fn from_files(files: Vec<SafeTensors>, index: Option<(&Path, &HashMap<String, String>)>) -> Result<Self> {
        let mut by_name: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for (f, file) in files.iter().enumerate() {
            for (i, t) in file.tensors().iter().enumerate() {
                if let Some(&(other, _)) = by_name.get(&t.name) {
                    return Err(Error::Format(format!(
                        "tensor {:?} is in both {} and {}",
                        t.name,
                        files[other].path().display(),
                        file.path().display()
                    )));
                }
                by_name.insert(t.name.clone(), (f, i));
            }
        }
        if let Some((index_path, map)) = index {
            let bad = |msg: String| Error::Format(format!("{}: {msg}", index_path.display()));
            for (name, shard) in map {
                match by_name.get(name) {
                    None => return Err(bad(format!("tensor {name:?} is not in {shard}"))),
                    Some(&(f, _)) if !files[f].path().ends_with(shard) => {
                        return Err(bad(format!("tensor {name:?} is listed under {shard} but stored in {}", files[f].path().display())));
                    }
                    Some(_) => {}
                }
            }
            if let Some(extra) = by_name.keys().find(|n| !map.contains_key(*n)) {
                return Err(bad(format!("tensor {extra:?} is stored in a shard but not listed")));
            }
        }
        Ok(Self { files, by_name })
    }

    /// The weight files.
    pub fn files(&self) -> &[SafeTensors] {
        &self.files
    }

    /// Number of tensors.
    pub fn len(&self) -> usize {
        self.by_name.len()
    }

    /// Whether the checkpoint holds no tensors.
    pub fn is_empty(&self) -> bool {
        self.by_name.is_empty()
    }

    /// All tensors with the file holding each, sorted by name.
    pub fn tensors(&self) -> impl Iterator<Item = (&SafeTensors, &TensorInfo)> {
        self.by_name.values().map(|&(f, i)| (&self.files[f], &self.files[f].tensors()[i]))
    }

    /// The tensor named `name` and the file holding it.
    pub fn get(&self, name: &str) -> Option<(&SafeTensors, &TensorInfo)> {
        self.by_name.get(name).map(|&(f, i)| (&self.files[f], &self.files[f].tensors()[i]))
    }

    /// Total number of elements over all tensors.
    pub fn num_elements(&self) -> u64 {
        self.tensors().map(|(_, t)| t.numel() as u64).sum()
    }

    /// Reads `name` as `f32` values.
    ///
    /// # Errors
    /// As [`SafeTensors::read_f32`]; [`Error::Config`] if there is no such tensor.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let (file, _) = self.get(name).ok_or_else(|| Error::Config(format!("no tensor {name:?} in the checkpoint")))?;
        file.read_f32(name)
    }

    /// The directory of the (first) weight file, where `config.json` and the tokenizer live.
    pub fn directory(&self) -> Option<PathBuf> {
        self.files.first().and_then(|f| f.path().parent()).map(Path::to_path_buf)
    }
}

/// Reads the `weight_map` of an index file.
fn read_index(path: &Path) -> Result<HashMap<String, String>> {
    let bad = |msg: String| Error::Format(format!("{}: {msg}", path.display()));
    let text = std::fs::read_to_string(path)?;
    let root = json::parse(&text).map_err(|e| bad(format!("not valid JSON: {e}")))?;
    let Some(Json::Object(entries)) = root.get("weight_map") else {
        return Err(bad("missing object \"weight_map\"".into()));
    };
    let mut map = HashMap::with_capacity(entries.len());
    for (name, shard) in entries {
        let shard = shard.as_str().ok_or_else(|| bad(format!("shard of {name:?} is not a string")))?;
        let plain = !shard.is_empty() && !shard.contains(['/', '\\']) && shard != "." && shard != "..";
        if !plain {
            return Err(bad(format!("shard {shard:?} is not a plain file name")));
        }
        if map.insert(name.clone(), shard.to_string()).is_some() {
            return Err(bad(format!("tensor {name:?} is listed twice")));
        }
    }
    Ok(map)
}
