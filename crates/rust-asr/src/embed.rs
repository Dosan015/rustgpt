//! Convolutional subsampling: icefall's `Conv2dSubsampling` with a ConvNeXt block. 100 Hz features
//! `[T, 80]` become 50 Hz rows `[(T − 7) / 2, width]`.
//!
//! Maps are stored as `[time, frequency, channels]`.

use rust_math::parallel;

use crate::nn::{Linear, add, gemm_serial, swash_r};
use crate::weights::Weights;
use crate::{Error, Result};

/// Called with a module's name (the prefix of its weights) and its output; see [`no_trace`].
pub type Trace<'a> = dyn FnMut(&str, &[f32]) + 'a;

/// A [`Trace`] that ignores everything.
pub fn no_trace(_: &str, _: &[f32]) {}

/// The scale of the output (RESEARCH.md 3.9).
const OUTPUT_SCALE: f32 = 0.15;
/// The fewest feature frames that give an output row.
pub const MIN_FRAMES: usize = 9;

#[derive(Debug, Clone)]
struct Conv2d {
    name: String,
    /// `[inputs · kt · kf, outputs]`
    weight: Vec<f32>,
    bias: Vec<f32>,
    inputs: usize,
    outputs: usize,
    kernel: usize,
    stride: (usize, usize),
    /// Zeros on both sides of the frequency axis.
    pad: usize,
}

impl Conv2d {
    fn load(w: &Weights, name: &str, inputs: usize, kernel: usize, stride: (usize, usize), pad: usize) -> Result<Self> {
        let outputs = *w.shape(&format!("{name}.weight"))?.first().unwrap_or(&0);
        let raw = w.tensor(&format!("{name}.weight"), &[outputs, inputs, kernel, kernel])?;
        let len = inputs * kernel * kernel;
        // patch order [kt, kf, input], as patches are gathered from [time, frequency, channels]
        let weight = (0..kernel * kernel)
            .flat_map(|k| (0..inputs).map(move |i| i * kernel * kernel + k))
            .flat_map(|at| (0..outputs).map(move |o| o * len + at))
            .map(|at| raw[at])
            .collect();
        Ok(Self { name: name.into(), weight, bias: w.tensor(&format!("{name}.bias"), &[outputs])?, inputs, outputs, kernel, stride, pad })
    }

    /// `x` of `bins` frequency bins → (output, its bins).
    fn apply(&self, x: &[f32], bins: usize, trace: &mut Trace) -> (Vec<f32>, usize) {
        let (c, k) = (self.inputs, self.kernel);
        let frames = x.len() / (bins * c);
        let (to, fo) = ((frames - k) / self.stride.0 + 1, (bins + 2 * self.pad - k) / self.stride.1 + 1);
        let mut y = self.bias.repeat(to * fo);
        let len = c * k * k;
        // one output frame per task
        parallel::for_each_chunk(&mut y, fo * self.outputs, |t, out| {
            let mut patches = vec![0.0f32; fo * len];
            for (f, patch) in patches.chunks_exact_mut(len).enumerate() {
                for i in 0..k {
                    for j in 0..k {
                        let at = &mut patch[(i * k + j) * c..][..c];
                        match (f * self.stride.1 + j).checked_sub(self.pad).filter(|&b| b < bins) {
                            Some(b) => at.copy_from_slice(&x[((t * self.stride.0 + i) * bins + b) * c..][..c]),
                            None => at.fill(0.0),
                        }
                    }
                }
            }
            gemm_serial(&patches, &self.weight, out, len, self.outputs);
        });
        trace(&self.name, &y);
        (y, fo)
    }
}

/// The subsampling module.
#[derive(Debug, Clone)]
pub struct Embed {
    convs: [Conv2d; 3],
    /// Depthwise `[channels, 7, 7]`, padded by 3 on all sides.
    depthwise: (Vec<f32>, Vec<f32>),
    pointwise: [Conv2d; 2],
    out: Linear,
    bins: usize,
}

const CNX: &str = "encoder_embed.convnext";

impl Embed {
    /// Reads the module for features of `bins` bins and an output of `width`.
    ///
    /// # Errors
    /// As [`Weights::tensor`]; [`Error::Config`] if `bins` is too small for the convolutions.
    pub fn load(w: &Weights, bins: usize, width: usize) -> Result<Self> {
        if bins < 9 {
            return Err(Error::Config(format!("{bins} feature bins are too few for the subsampling")));
        }
        let a = Conv2d::load(w, "encoder_embed.conv.0", 1, 3, (1, 1), 1)?;
        let b = Conv2d::load(w, "encoder_embed.conv.3", a.outputs, 3, (2, 2), 0)?;
        let c = Conv2d::load(w, "encoder_embed.conv.5", b.outputs, 3, (1, 2), 0)?;
        let ch = c.outputs;
        let depthwise = (w.tensor(&format!("{CNX}.depthwise_conv.weight"), &[ch, 1, 7, 7])?, w.tensor(&format!("{CNX}.depthwise_conv.bias"), &[ch])?);
        let p1 = Conv2d::load(w, &format!("{CNX}.pointwise_conv1"), ch, 1, (1, 1), 0)?;
        let p2 = Conv2d::load(w, &format!("{CNX}.pointwise_conv2"), p1.outputs, 1, (1, 1), 0)?;
        if p2.outputs != ch {
            return Err(Error::Config(format!("the ConvNeXt block maps {ch} channels to {}", p2.outputs)));
        }
        let left = ((bins - 3) / 2 + 1 - 3) / 2 + 1;
        Ok(Self { convs: [a, b, c], depthwise, pointwise: [p1, p2], out: w.linear("encoder_embed.out", ch * left, width)?, bins })
    }

    /// Features (`frames × bins`) → rows of `width`.
    ///
    /// # Errors
    /// [`Error::Config`] for fewer than [`MIN_FRAMES`] frames or an incomplete frame.
    pub fn forward(&self, features: &[f32], trace: &mut Trace) -> Result<Vec<f32>> {
        let frames = features.len() / self.bins;
        if !features.len().is_multiple_of(self.bins) || frames < MIN_FRAMES {
            return Err(Error::Config(format!("{} feature values: the subsampling needs at least {MIN_FRAMES} frames of {}", features.len(), self.bins)));
        }
        let (mut x, mut bins) = (features.to_vec(), self.bins);
        for conv in &self.convs {
            (x, bins) = conv.apply(&x, bins, trace);
            swash_r(&mut x);
        }
        let y = self.depthwise(&x, bins, trace);
        let (mut y, _) = self.pointwise[0].apply(&y, bins, trace);
        swash_r(&mut y);
        let (y, _) = self.pointwise[1].apply(&y, bins, trace);
        add(&mut x, &y);
        // the linear layer reads channel by channel
        let ch = self.convs[2].outputs;
        let flat: Vec<f32> = x.chunks_exact(bins * ch).flat_map(|r| (0..ch).flat_map(move |c| (0..bins).map(move |f| r[f * ch + c]))).collect();
        let mut out = self.out.apply(&flat);
        out.iter_mut().for_each(|v| *v *= OUTPUT_SCALE);
        trace("embed", &out);
        Ok(out)
    }

    fn depthwise(&self, x: &[f32], bins: usize, trace: &mut Trace) -> Vec<f32> {
        let (w, b) = &self.depthwise;
        let ch = b.len();
        let frames = x.len() / (bins * ch);
        let taps: Vec<f32> = (0..49).flat_map(|k| (0..ch).map(move |c| w[c * 49 + k])).collect();
        let mut y = b.repeat(frames * bins);
        parallel::for_each_chunk(&mut y, bins * ch, |t, frame| {
            for (f, out) in frame.chunks_exact_mut(ch).enumerate() {
                for i in 3usize.saturating_sub(t)..(frames + 3 - t).min(7) {
                    for j in 3usize.saturating_sub(f)..(bins + 3 - f).min(7) {
                        let row = &x[((t + i - 3) * bins + f + j - 3) * ch..][..ch];
                        out.iter_mut().zip(row).zip(&taps[(i * 7 + j) * ch..][..ch]).for_each(|((o, a), b)| *o += a * b);
                    }
                }
            }
        });
        trace(&format!("{CNX}.depthwise_conv"), &y);
        y
    }
}
