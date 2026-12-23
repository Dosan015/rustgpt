//! Speed of `matvec_rows_multi` (each weight row read once for `t` vectors) against `t` calls
//! of `matvec_rows`, on a matrix larger than the caches. Every time is the best of several
//! interleaved rounds, per vector.
//!
//! `cargo run -p rust-math --release --example quant_multi [-- ROWS COLS THREADS]`

use rust_math::Rng;
use rust_math::parallel::{for_each_chunk, set_num_threads};
use rust_math::quant::{BLOCK, Q4Matrix, Q8Matrix, quantize_q8};
use std::hint::black_box;
use std::time::Instant;

const ROUNDS: usize = 7;
const ROWS_PER_TASK: usize = 16;

fn main() {
    let args: Vec<usize> = std::env::args().skip(1).map(|a| a.parse().expect("ROWS COLS THREADS")).collect();
    let (rows, cols) = (args.first().copied().unwrap_or(6144), args.get(1).copied().unwrap_or(2048));
    let threads = args.get(2).map_or(vec![1, 4], |&t| vec![t]);
    let mut rng = Rng::new(1);
    let w: Vec<f32> = (0..rows * cols).map(|_| rng.next_f64() as f32 - 0.5).collect();
    let q8 = Q8Matrix::quantize(&w, rows, cols).unwrap();
    let q4 = Q4Matrix::quantize(&w, rows, cols).unwrap();
    println!("{rows} x {cols}, ms per vector\nformat\tthreads\tt\tsingle\tmulti\tratio");
    for &th in &threads {
        set_num_threads(th);
        for packed in [false, true] {
            for t in [1, 2, 4, 8, 12, 16, 24] {
                let x: Vec<f32> = (0..t * cols).map(|_| rng.next_f64() as f32 - 0.5).collect();
                let (mut q, mut s) = (Vec::new(), Vec::new());
                quantize_q8(&x, &mut q, &mut s).unwrap();
                let n = cols / BLOCK;
                let mut out = vec![0.0f32; rows * t];
                let (mut single, mut multi) = (f64::INFINITY, f64::INFINITY);
                for _ in 0..ROUNDS {
                    let start = Instant::now();
                    for (j, o) in out.chunks_exact_mut(rows).enumerate() {
                        let (x, xs) = (&q[j * cols..(j + 1) * cols], &s[j * n..(j + 1) * n]);
                        for_each_chunk(o, ROWS_PER_TASK, |c, o| {
                            if packed { q4.matvec_rows(c * ROWS_PER_TASK, x, xs, o) } else { q8.matvec_rows(c * ROWS_PER_TASK, x, xs, o) }.unwrap();
                        });
                    }
                    single = single.min(start.elapsed().as_secs_f64());
                    black_box(&out);
                    let start = Instant::now();
                    for_each_chunk(&mut out, ROWS_PER_TASK * t, |c, o| {
                        if packed { q4.matvec_rows_multi(c * ROWS_PER_TASK, &q, &s, o) } else { q8.matvec_rows_multi(c * ROWS_PER_TASK, &q, &s, o) }.unwrap();
                    });
                    multi = multi.min(start.elapsed().as_secs_f64());
                    black_box(&out);
                }
                let ms = 1e3 / t as f64;
                println!("{}\t{th}\t{t}\t{:.3}\t{:.3}\t{:.2}", if packed { "q4" } else { "q8" }, single * ms, multi * ms, single / multi);
            }
        }
    }
}
