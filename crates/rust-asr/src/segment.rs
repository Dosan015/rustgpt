//! Cutting long audio into segments the encoder can take.
//!
//! This is not a voice-activity detector: it looks only for the quietest place, so in speech without pauses or over
//! loud noise a cut can fall inside a word. Silence stays in the segments.

use std::ops::Range;

/// The longest segment, in seconds.
const LONGEST: f64 = crate::model::MAX_SECONDS as f64;
/// A cut comes at least this many seconds after the last one.
const EARLIEST: f64 = 15.0;
/// What is left after a cut has at least this many seconds.
const SMALLEST_REST: f64 = 5.0;
/// The loudness of a place is the energy of this many seconds around it.
const WINDOW: f64 = 0.3;
/// Places are this many seconds apart.
const HOP: f64 = 0.01;

/// Splits `samples` at quiet places into segments of at most [`MAX_SECONDS`](crate::model::MAX_SECONDS), which
/// together are the whole audio. Audio up to that length stays in one piece; empty audio gives no segment.
///
/// Every cut is the quietest place between 15 and 30 seconds after the last one (the latest of equally quiet ones).
pub fn split(samples: &[f32], sample_rate: u32) -> Vec<Range<usize>> {
    let at = |seconds: f64| (seconds * f64::from(sample_rate)) as usize;
    let (longest, half, hop) = (at(LONGEST), at(WINDOW / 2.0), at(HOP).max(1));
    let mut segments = Vec::new();
    let mut start = 0;
    while samples.len() - start > longest {
        let latest = longest.min(samples.len() - start - at(SMALLEST_REST));
        let energy = |cut: usize| samples[cut - half..(cut + half).min(samples.len())].iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>();
        let mut best = (f64::INFINITY, start + latest);
        for cut in (start + at(EARLIEST)..=start + latest).step_by(hop) {
            let e = energy(cut);
            if e <= best.0 {
                best = (e, cut);
            }
        }
        segments.push(start..best.1);
        start = best.1;
    }
    if start < samples.len() {
        segments.push(start..samples.len());
    }
    segments
}
