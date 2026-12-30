//! Checkpoint tensors with their shapes checked while the model is built.

use std::path::Path;

use rust_llm::safetensors::SafeTensors;
use rust_math::quant::BLOCK;

use crate::nn::Linear;
use crate::{Error, Result};

/// An open `model.safetensors`.
#[derive(Debug)]
pub struct Weights {
    file: SafeTensors,
    q8: bool,
}

impl Weights {
    /// Opens a file and validates its header.
    ///
    /// # Errors
    /// [`Error::Io`] or [`Error::Format`] if the file cannot be read or is malformed.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Ok(Self { file: SafeTensors::open(path)?, q8: false })
    }

    /// Whether [`linear`](Self::linear) stores layers in 8 bits from now on.
    pub fn set_q8(&mut self, q8: bool) {
        self.q8 = q8;
    }

    /// Whether the file has the tensor `name`.
    pub fn has(&self, name: &str) -> bool {
        self.file.get(name).is_some()
    }

    /// The shape of `name`.
    ///
    /// # Errors
    /// [`Error::Config`] if there is no such tensor.
    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        self.file.get(name).map(|t| t.shape.as_slice()).ok_or_else(|| Error::Config(format!("no tensor {name:?} in {}", self.file.path().display())))
    }

    /// The values of `name`, which must have `shape` and be finite.
    ///
    /// # Errors
    /// [`Error::Config`] if the tensor is missing or has another shape, [`Error::Format`] if a value
    /// is not finite, [`Error::Io`] if reading fails.
    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let found = self.shape(name)?;
        if found != shape {
            return Err(Error::Config(format!("tensor {name:?} has shape {found:?}, expected {shape:?}")));
        }
        let v = self.file.read_f32(name)?;
        if v.iter().any(|x| !x.is_finite()) {
            return Err(Error::Format(format!("{}: tensor {name:?} has a value that is not finite", self.file.path().display())));
        }
        Ok(v)
    }

    /// A tensor with one value (shape `[]` or `[1]`).
    ///
    /// # Errors
    /// As [`tensor`](Self::tensor).
    pub fn scalar(&self, name: &str) -> Result<f32> {
        let shape: &[usize] = if self.shape(name)?.is_empty() { &[] } else { &[1] };
        Ok(self.tensor(name, shape)?[0])
    }

    /// The layer `name.weight` (`[outputs, inputs]`) with `name.bias` if the file has one; in 8 bits after
    /// [`set_q8`](Self::set_q8), unless `inputs` is not a multiple of [`BLOCK`].
    ///
    /// # Errors
    /// As [`tensor`](Self::tensor).
    pub fn linear(&self, name: &str, inputs: usize, outputs: usize) -> Result<Linear> {
        let weight = self.tensor(&format!("{name}.weight"), &[outputs, inputs])?;
        let bias = format!("{name}.bias");
        let bias = if self.has(&bias) { Some(self.tensor(&bias, &[outputs])?) } else { None };
        let new = if self.q8 && inputs.is_multiple_of(BLOCK) { Linear::quantized } else { Linear::new };
        new(&weight, bias, inputs, outputs)
    }
}
