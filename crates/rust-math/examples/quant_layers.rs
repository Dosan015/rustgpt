//! Is a quantised linear layer faster than the f32 product when many rows go through a small matrix (the encoder of
//! `rust-asr`, SPEC §5j S6), not a few tokens through a large one? The shapes, their counts and the rows are those of
//! its feed-forward, attention and convolution layers.
//!
//! A quantised layer quantises the rows, multiplies `GROUP` rows at a time (each group is a task) and transposes the
//! result; all of it is timed. `panels` is f32 without loss: the matrix in contiguous blocks of 16 columns, so that no
//! task packs it, with the bits of the f32 product. Times are the best of interleaved rounds.
//!
//! `cargo run -p rust-math --release --example quant_layers [-- FRAMES THREADS]`: `FRAMES` at 50 Hz.

use rust_math::parallel::{for_each_chunk, set_num_threads};
use rust_math::quant::{BLOCK, Q4Matrix, Q8Matrix, quantize_q8};
use rust_math::{Rng, blas};
use std::hint::black_box;
use std::time::Instant;

const ROUNDS: usize = 7;
const GROUPS: [usize; 4] = [4, 8, 16, 32];

/// (name, inputs, outputs, frames of the stream per row, layers of this shape)
const SHAPES: [(&str, usize, usize, usize, usize); 17] = [
    ("ff in 256", 256, 1024, 1, 6),
    ("ff out 256", 1024, 256, 1, 6),
    ("ff in 384", 384, 1536, 2, 16),
    ("ff out 384", 1536, 384, 2, 16),
    ("ff in 512", 512, 1536, 4, 12),
    ("ff out 512", 1536, 512, 4, 12),
    ("qkp 256", 256, 400, 1, 3),
    ("vg 256", 256, 768, 1, 3),
    ("attn out 256", 256, 256, 1, 3),
    ("qkp 384", 384, 400, 2, 8),
    ("vg 384", 384, 768, 2, 8),
    ("attn out 384", 256, 384, 2, 8),
    ("qkp 512", 512, 400, 4, 12),
    ("vg 512", 512, 768, 4, 12),
    ("attn out 512", 256, 512, 4, 12),
    ("conv in 384", 384, 768, 2, 8),
    ("conv out 384", 384, 384, 2, 8),
];

/// `y[t] = W · x[t]` with `product(rows' quants, scales, out[output][t])`, `group` rows per task.
fn quantised(x: &[f32], inputs: usize, outputs: usize, group: usize, y: &mut [f32], product: impl Fn(&[i8], &[f32], &mut [f32]) + Sync) {
    for_each_chunk(y, group * outputs, |i, y| {
        let t = y.len() / outputs;
        let (mut q, mut s) = (Vec::new(), Vec::new());
        quantize_q8(&x[i * group * inputs..][..t * inputs], &mut q, &mut s).unwrap();
        let mut out = vec![0.0f32; t * outputs];
        product(&q, &s, &mut out);
        for (o, values) in out.chunks_exact(t).enumerate() {
            for (j, &v) in values.iter().enumerate() {
                y[j * outputs + o] = v;
            }
        }
    });
}

/// `y = x · W` with `W` as `[panel][inputs][16]` (`outputs` a multiple of 16), `group` rows per task.
fn panelled(x: &[f32], panels: &[f32], inputs: usize, outputs: usize, group: usize, y: &mut [f32]) {
    for_each_chunk(y, group * outputs, |i, y| {
        let t = y.len() / outputs;
        let x = &x[i * group * inputs..][..t * inputs];
        let mut tile = vec![0.0f32; t * 16];
        for (p, panel) in panels.chunks_exact(inputs * 16).enumerate() {
            tile.fill(0.0);
            blas::gemm_acc(x, panel, &mut tile, t, inputs, 16).unwrap();
            for (y, row) in y.chunks_exact_mut(outputs).zip(tile.chunks_exact(16)) {
                y[p * 16..][..16].copy_from_slice(row);
            }
        }
    });
}

fn main() {
    let args: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().expect("FRAMES THREADS")).collect();
    let stream = args.first().copied().unwrap_or(700);
    let threads = args.get(1).map_or(vec![1, 4], |&t| vec![t]);
    let mut rng = Rng::new(1);
    for &th in &threads {
        set_num_threads(th);
        println!("{stream} frames, {th} threads: ms per product (f32 GMAC/s; q8, q4 and f32 panels by rows per task {GROUPS:?})");
        let mut totals = [0.0f64; 1 + 3 * GROUPS.len()];
        for (name, inputs, outputs, every, count) in SHAPES {
            let rows = stream.div_ceil(every);
            let mut random = |n: usize| (0..n).map(|_| rng.next_f64() as f32 - 0.5).collect::<Vec<f32>>();
            let (w, x) = (random(inputs * outputs), random(rows * inputs));
            assert!(inputs.is_multiple_of(BLOCK));
            let (q8, q4) = (Q8Matrix::quantize(&w, outputs, inputs).unwrap(), Q4Matrix::quantize(&w, outputs, inputs).unwrap());
            let transposed: Vec<f32> = (0..inputs * outputs).map(|i| w[i % outputs * inputs + i / outputs]).collect();
            let panels: Vec<f32> = (0..outputs / 16).flat_map(|p| (0..inputs).flat_map(move |k| (0..16).map(move |c| (p * 16 + c) * inputs + k))).map(|at| w[at]).collect();
            let mut y = vec![0.0f32; rows * outputs];
            blas::gemm_acc_parallel(&x, &transposed, &mut y, rows, inputs, outputs).unwrap();
            let want = y.clone();
            panelled(&x, &panels, inputs, outputs, 8, &mut y);
            assert!(y == want, "{name}: the panels change bits");
            let mut best = [f64::INFINITY; 1 + 3 * GROUPS.len()];
            for _ in 0..ROUNDS {
                for (i, best) in best.iter_mut().enumerate() {
                    let start = Instant::now();
                    match i.checked_sub(1) {
                        None => {
                            y.fill(0.0);
                            blas::gemm_acc_parallel(&x, &transposed, &mut y, rows, inputs, outputs).unwrap();
                        }
                        Some(g) if g < GROUPS.len() => quantised(&x, inputs, outputs, GROUPS[g], &mut y, |q, s, out| q8.matvec_rows_multi(0, q, s, out).unwrap()),
                        Some(g) if g >= 2 * GROUPS.len() => panelled(&x, &panels, inputs, outputs, GROUPS[g - 2 * GROUPS.len()], &mut y),
                        Some(g) => quantised(&x, inputs, outputs, GROUPS[g - GROUPS.len()], &mut y, |q, s, out| q4.matvec_rows_multi(0, q, s, out).unwrap()),
                    }
                    *best = best.min(start.elapsed().as_secs_f64() * 1e3);
                    black_box(&y);
                }
            }
            let gmacs = (rows * inputs * outputs) as f64 / best[0] / 1e6;
            let cells: String = best[1..].iter().map(|b| format!("{b:7.2}")).collect();
            println!("{name:13} {rows:4} rows ×{count:3}  f32 {:7.2} ({gmacs:4.1})  {cells}", best[0]);
            totals.iter_mut().zip(best).for_each(|(t, b)| *t += b * count as f64);
        }
        let cells: String = totals[1..].iter().map(|b| format!("{b:7.0}")).collect();
        println!("{:13} {:14}  f32 {:7.0}         {cells}\n", "all layers", "", totals[0]);
    }
}
