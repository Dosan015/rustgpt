//! The joint network of a token-and-duration transducer (TDT): `hid = tanh(P_e · enc + P_d · state)`, then one
//! linear layer for the token and one for how many frames to advance.

use rust_math::parallel;

use crate::nn::Linear;
use crate::weights::Weights;
use crate::{Error, Result};

/// The frames a move can advance; the index is the output of `duration_linear` (RESEARCH.md 3.11).
pub const DURATIONS: [usize; 5] = [0, 1, 2, 3, 4];

/// The joint network.
#[derive(Debug, Clone)]
pub struct Joiner {
    encoder: Linear,
    decoder: Linear,
    tokens: Linear,
    durations: Linear,
}

impl Joiner {
    /// Reads the network for encoder rows and decoder states of the given widths and a vocabulary of `tokens`.
    ///
    /// # Errors
    /// As [`Weights::tensor`].
    pub fn load(w: &Weights, encoder: usize, decoder: usize, tokens: usize) -> Result<Self> {
        let hidden = *w.shape("joiner.encoder_proj.weight")?.first().unwrap_or(&0);
        Ok(Self {
            encoder: w.linear("joiner.encoder_proj", encoder, hidden)?,
            decoder: w.linear("joiner.decoder_proj", decoder, hidden)?,
            tokens: w.linear("joiner.output_linear", hidden, tokens)?,
            durations: w.linear("joiner.duration_linear", hidden, DURATIONS.len())?,
        })
    }

    /// Values per projected row.
    pub fn hidden(&self) -> usize {
        self.encoder.outputs()
    }

    /// Projects encoder rows; done once for all frames.
    ///
    /// # Errors
    /// [`Error::Config`] if `rows` is not whole encoder rows.
    pub fn project_encoder(&self, rows: &[f32]) -> Result<Vec<f32>> {
        project(&self.encoder, rows)
    }

    /// Projects one decoder state.
    ///
    /// # Errors
    /// [`Error::Config`] if `state` is not whole decoder states.
    pub fn project_state(&self, state: &[f32]) -> Result<Vec<f32>> {
        project(&self.decoder, state)
    }

    /// Token and duration logits for one projected frame and any number of projected states, one after the other: a
    /// row of each per state, the same whether states are given together or alone.
    ///
    /// # Errors
    /// [`Error::Config`] if `frame` is not [`hidden`](Self::hidden) values long or `states` not whole rows of that.
    pub fn logits(&self, frame: &[f32], states: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        if frame.len() != self.hidden() || !states.len().is_multiple_of(self.hidden()) {
            return Err(Error::Config(format!("the joiner needs rows of {}, got {} and {}", self.hidden(), frame.len(), states.len())));
        }
        let mut hid = states.to_vec();
        parallel::for_each_chunk(&mut hid, self.hidden(), |_, row| row.iter_mut().zip(frame).for_each(|(s, f)| *s = (f + *s).tanh()));
        Ok((self.tokens.apply(&hid), self.durations.apply(&hid)))
    }
}

fn project(layer: &Linear, rows: &[f32]) -> Result<Vec<f32>> {
    if !rows.len().is_multiple_of(layer.inputs()) {
        return Err(Error::Config(format!("{} values are not rows of {}", rows.len(), layer.inputs())));
    }
    Ok(layer.apply(rows))
}
