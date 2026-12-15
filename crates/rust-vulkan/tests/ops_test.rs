//! Training kernels against independent CPU references: the sequential fused multiply-add
//! loop for products (the unfused `a * b + acc` loop on devices whose `fma` rounds twice), `rust-grad` in `f32` where the GPU must give the same bits, and in
//! `f64` (with a tolerance) where it divides, takes roots or reduces in another order.
//! Skips without Vulkan or shaderc unless `RUST_VULKAN_REQUIRED=1`.

use rust_grad::nn::{causal_mask, Rope};
use rust_grad::optim::{AdamW, Optimizer};
use rust_grad::Var;
use rust_math::Tensor;
use rust_vulkan::{AdamWStep, Buffer, Device, Error, Gemm, Ops};

fn ops() -> Option<Ops> {
    let required = std::env::var("RUST_VULKAN_REQUIRED").as_deref() == Ok("1");
    match Device::best().and_then(|d| Ops::new(&d)) {
        Ok(o) => Some(o),
        Err(Error::Unavailable(msg)) if !required => {
            eprintln!("skipped: {msg}");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

/// Values in [−0.5, 0.5) with full mantissas, some exact zeros and mixed magnitudes, so
/// that rounding differences show.
fn values(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..len)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let x = (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            match i % 11 {
                0 => 0.0,
                3 => x * 1e3,
                7 => x * 1e-3,
                _ => x,
            }
        })
        .collect()
}

/// Uniform values in [−1, 1).
fn uniform(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

fn assert_bits(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if let Some(i) = (0..got.len()).find(|&i| got[i].to_bits() != want[i].to_bits()) {
        panic!("{what}: element {i} is {} (bits {:#x}), expected {} ({:#x})", got[i], got[i].to_bits(), want[i], want[i].to_bits());
    }
}

/// max |gpu − ref| / max |ref|
fn rel_err(gpu: &[f32], reference: &[f64]) -> f64 {
    assert_eq!(gpu.len(), reference.len());
    let scale = reference.iter().fold(0.0f64, |m, &r| m.max(r.abs())).max(1e-30);
    gpu.iter().zip(reference).map(|(&g, &r)| (g as f64 - r).abs()).fold(0.0, f64::max) / scale
}

fn f64s(x: &[f32]) -> Vec<f64> {
    x.iter().map(|&v| v as f64).collect()
}

fn var(shape: &[usize], data: &[f32]) -> Var<f64> {
    Var::param(Tensor::new(shape.to_vec(), f64s(data)).unwrap())
}

fn grad(v: &Var<f64>) -> Vec<f64> {
    v.grad().unwrap().as_slice().to_vec()
}

fn up(ops: &Ops, x: &[f32]) -> Buffer<f32> {
    ops.device().upload(x).unwrap()
}

/// Records one operation, runs it and waits.
fn run(ops: &Ops, f: impl FnOnce(&mut rust_vulkan::Commands) -> rust_vulkan::Result<()>) {
    let mut cmd = ops.device().commands().unwrap();
    f(&mut cmd).unwrap();
    cmd.submit().unwrap();
}

// ------------------------------------------------------------------ GEMM

/// The sequential loop `acc = a.mul_add(b, acc)` over p = 0, 1, … from 0 (or from C) for
/// every product of `g`, on the host buffers; with `fused == false` (a device whose GLSL
/// `fma` rounds twice, see `Device::fused_fma`) the loop `acc = a * b + acc`.
fn gemm_reference(g: &Gemm, a: &[f32], b: &[f32], c: &mut [f32], fused: bool) {
    for z in 0..g.batch {
        for i in 0..g.m {
            for j in 0..g.n {
                let at = g.offset_c + z * g.stride_c + i * g.ldc + j;
                let mut acc = if g.accumulate { c[at] } else { 0.0 };
                for p in 0..g.k {
                    let x = a[g.offset_a + z * g.stride_a + if g.trans_a { p * g.lda + i } else { i * g.lda + p }];
                    let y = b[g.offset_b + z * g.stride_b + if g.trans_b { j * g.ldb + p } else { p * g.ldb + j }];
                    acc = if fused { x.mul_add(y, acc) } else { x * y + acc };
                }
                c[at] = acc;
            }
        }
    }
}

/// Runs `g` on buffers of the given lengths (C starts as `values` too, so untouched
/// elements and accumulation are checked) and compares every element of C with the loop.
fn check_gemm(ops: &Ops, g: Gemm, (la, lb, lc): (usize, usize, usize), seed: u64) {
    let (a, b, mut c) = (values(la, seed), values(lb, seed + 1), values(lc, seed + 2));
    let (ga, gb, gc) = (up(ops, &a), up(ops, &b), up(ops, &c));
    run(ops, |cmd| ops.gemm(cmd, &g, &ga, &gb, &gc));
    gemm_reference(&g, &a, &b, &mut c, ops.device().fused_fma().unwrap());
    assert_bits(&gc.download().unwrap(), &c, &format!("{g:?}"));
}

#[test]
fn gemm_matches_the_fma_loop_bit_for_bit() {
    let Some(ops) = ops() else { return };
    // Tiled (m, n % 64 == 0, k % 16 == 0) and bounds-checked shapes, in every layout.
    let shapes = [(64, 16, 64), (128, 32, 192), (192, 48, 64), (1, 1, 1), (2, 1, 2), (3, 5, 7), (65, 17, 130), (64, 15, 64), (64, 16, 60), (100, 1000, 37), (1, 300, 1), (130, 64, 65)];
    for (s, &(m, k, n)) in shapes.iter().enumerate() {
        for layout in 0..4 {
            let mut g = Gemm::new(m, n, k);
            if layout & 1 != 0 {
                g = g.trans_a();
            }
            if layout & 2 != 0 {
                g = g.trans_b();
            }
            check_gemm(&ops, g, (m * k, k * n, m * n), 10 * s as u64 + layout);
        }
    }
}

#[test]
fn gemm_with_batches_offsets_leading_dimensions_and_accumulation() {
    let Some(ops) = ops() else { return };
    let cases = [
        // tiled kernel: batch, offsets and strides in multiples of 4
        (Gemm::new(64, 64, 32).batched(3), 0),
        (Gemm::new(64, 128, 16).batched(2).offsets(8, 4, 12).accumulate(), 16),
        // a shared B (stride 0), as the weights of a batch of sequences
        (Gemm::new(64, 64, 64).batched(3).strides(64 * 64, 0, 64 * 64), 0),
        // column blocks of a wider matrix (q, k, v of one packed product)
        (Gemm::new(64, 64, 64).leading(64, 192, 192).offsets(0, 64, 128), 0),
        // ragged shapes, transposes, odd offsets and leading dimensions
        (Gemm::new(7, 9, 11).batched(4).trans_b().accumulate(), 0),
        (Gemm::new(33, 20, 17).trans_a().leading(40, 25, 21).offsets(3, 5, 1), 7),
        (Gemm::new(5, 6, 70).batched(3).trans_a().trans_b().strides(400, 450, 31).offsets(1, 2, 3).accumulate(), 0),
        // the attention products: q·kᵀ and p·v per head
        (Gemm::new(40, 40, 16).batched(6).trans_b(), 0),
        (Gemm::new(40, 16, 40).batched(6), 0),
    ];
    for (s, (g, extra)) in cases.into_iter().enumerate() {
        let span = |rows: usize, cols: usize, ld: usize, stride: usize, offset: usize| offset + (g.batch - 1) * stride + (rows - 1) * ld + cols + extra;
        let (ar, ac) = if g.trans_a { (g.k, g.m) } else { (g.m, g.k) };
        let (br, bc) = if g.trans_b { (g.n, g.k) } else { (g.k, g.n) };
        let lens = (span(ar, ac, g.lda, g.stride_a, g.offset_a), span(br, bc, g.ldb, g.stride_b, g.offset_b), span(g.m, g.n, g.ldc, g.stride_c, g.offset_c));
        check_gemm(&ops, g, lens, 100 + s as u64);
    }
}

#[test]
fn chained_products_in_one_batch() {
    let Some(ops) = ops() else { return };
    let dev = ops.device();
    let (m, k, n, q) = (128, 64, 64, 33);
    let (a, b, d) = (values(m * k, 11), values(k * n, 12), values(n * q, 13));
    let (ga, gb, gd) = (up(&ops, &a), up(&ops, &b), up(&ops, &d));
    let (c1, c2) = (dev.alloc::<f32>(m * n).unwrap(), dev.alloc::<f32>(m * q).unwrap());
    let mut cmd = dev.commands().unwrap();
    ops.gemm(&mut cmd, &Gemm::new(m, n, k), &ga, &gb, &c1).unwrap();
    ops.gemm(&mut cmd, &Gemm::new(m, q, n), &c1, &gd, &c2).unwrap();
    cmd.submit().unwrap();
    let fused = dev.fused_fma().unwrap();
    let mut r1 = vec![0.0; m * n];
    gemm_reference(&Gemm::new(m, n, k), &a, &b, &mut r1, fused);
    let mut r2 = vec![0.0; m * q];
    gemm_reference(&Gemm::new(m, q, n), &r1, &d, &mut r2, fused);
    assert_bits(&c1.download().unwrap(), &r1, "first");
    assert_bits(&c2.download().unwrap(), &r2, "second");
}

#[test]
fn gemm_checks_its_arguments() {
    let Some(ops) = ops() else { return };
    let dev = ops.device();
    let (a, b, c) = (dev.alloc::<f32>(6).unwrap(), dev.alloc::<f32>(12).unwrap(), dev.alloc::<f32>(8).unwrap());
    let mut cmd = dev.commands().unwrap();
    let bad = [
        Gemm::new(0, 4, 3),
        Gemm::new(2, 4, 0),
        Gemm::new(2, 0, 3),
        Gemm::new(3, 4, 2),
        Gemm::new(2, 5, 3),
        Gemm::new(2, 4, 3).offsets(1, 0, 0),
        Gemm::new(2, 4, 3).leading(2, 4, 4),
        Gemm::new(1, 4, 3).batched(2).strides(3, 0, 3),
        Gemm::new(2, 4, 3).batched(70_000).strides(0, 0, 0),
    ];
    for g in bad {
        assert!(matches!(ops.gemm(&mut cmd, &g, &a, &b, &c), Err(Error::Config(_))), "{g:?}");
    }
    let sq = dev.alloc::<f32>(4).unwrap();
    assert!(matches!(ops.gemm(&mut cmd, &Gemm::new(2, 2, 2), &sq, &sq, &sq), Err(Error::Config(_))));
    let other = Device::new(dev.info().index).unwrap();
    let foreign = other.alloc::<f32>(8).unwrap();
    assert!(matches!(ops.gemm(&mut cmd, &Gemm::new(2, 4, 3), &a, &b, &foreign), Err(Error::Config(_))));
    assert!(cmd.is_empty());
    ops.gemm(&mut cmd, &Gemm::new(2, 4, 3), &a, &b, &c).unwrap();
    cmd.submit().unwrap();
    assert_eq!(Gemm::new(2, 4, 3).batched(5).flops(), 240.0);
    assert!(format!("{ops:?}").starts_with("Ops("));
}

// ------------------------------------------------------------------ element-wise

#[test]
fn add_axpy_scale_give_the_cpu_bits() {
    let Some(ops) = ops() else { return };
    let n = 100_003;
    let (x, y) = (values(n, 1), values(n, 2));
    let (dx, dy) = (up(&ops, &x), up(&ops, &y));
    let out = ops.device().alloc::<f32>(n).unwrap();
    run(&ops, |cmd| ops.add(cmd, &dx, &dy, &out));
    let mut want: Vec<f32> = x.iter().zip(&y).map(|(a, b)| a + b).collect();
    assert_bits(&out.download().unwrap(), &want, "add");
    run(&ops, |cmd| ops.add_assign(cmd, &out, &dx));
    want.iter_mut().zip(&x).for_each(|(w, a)| *w += a);
    assert_bits(&out.download().unwrap(), &want, "add_assign");
    run(&ops, |cmd| ops.axpy(cmd, &out, 0.37, &dy));
    want.iter_mut().zip(&y).for_each(|(w, b)| *w += 0.37 * b);
    assert_bits(&out.download().unwrap(), &want, "axpy");
    run(&ops, |cmd| ops.scale(cmd, &out, -1.3));
    want.iter_mut().for_each(|w| *w *= -1.3);
    assert_bits(&out.download().unwrap(), &want, "scale");

    let short = ops.device().alloc::<f32>(n - 1).unwrap();
    let mut cmd = ops.device().commands().unwrap();
    assert!(matches!(ops.add(&mut cmd, &dx, &short, &out), Err(Error::Config(_))));
    assert!(matches!(ops.axpy(&mut cmd, &out, 1.0, &short), Err(Error::Config(_))));
    assert!(matches!(ops.add_assign(&mut cmd, &short, &dx), Err(Error::Config(_))));
}

#[test]
fn swiglu_matches_rust_grad() {
    let Some(ops) = ops() else { return };
    let n = 30_001;
    // up to ±120 reaches both ends of exp (overflow to ∞ and underflow to 0 in σ)
    let g: Vec<f32> = uniform(n, 1).iter().enumerate().map(|(i, v)| v * if i % 7 == 0 { 120.0 } else { 6.0 }).collect();
    let (u, dh) = (uniform(n, 2), uniform(n, 3));
    let (gv, uv) = (var(&[n], &g), var(&[n], &u));
    let h = gv.silu().mul(&uv).unwrap();
    h.backward_with(Tensor::new([n], f64s(&dh)).unwrap()).unwrap();

    let (g_, u_, dh_) = (up(&ops, &g), up(&ops, &u), up(&ops, &dh));
    let dev = ops.device();
    let (out, dg, du) = (dev.alloc::<f32>(n).unwrap(), dev.alloc::<f32>(n).unwrap(), dev.alloc::<f32>(n).unwrap());
    run(&ops, |cmd| {
        ops.silu_mul(cmd, &g_, &u_, &out)?;
        ops.silu_mul_backward(cmd, &g_, &u_, &dh_, &dg, &du)
    });
    assert!(rel_err(&out.download().unwrap(), h.value().as_slice()) < 1e-6);
    assert!(rel_err(&dg.download().unwrap(), &grad(&gv)) < 1e-6);
    assert!(rel_err(&du.download().unwrap(), &grad(&uv)) < 1e-6);
    let mut cmd = dev.commands().unwrap();
    assert!(matches!(ops.silu_mul(&mut cmd, &g_, &dev.alloc::<f32>(n + 1).unwrap(), &out), Err(Error::Config(_))));
}

// ------------------------------------------------------------------ embedding

#[test]
fn embedding_matches_index_select_bit_for_bit() {
    let Some(ops) = ops() else { return };
    let (vocab, d) = (50, 24);
    let ids: Vec<usize> = (0..300).map(|i| (i * 7 + i / 5) % 37).collect();
    let (table, dout) = (values(vocab * d, 1), values(ids.len() * d, 2));
    let tv = Var::param(Tensor::new([vocab, d], table.clone()).unwrap());
    let rows = tv.index_select(&ids).unwrap();
    rows.backward_with(Tensor::new([ids.len(), d], dout.clone()).unwrap()).unwrap();

    let tokens = ops.tokens(&ids, vocab).unwrap();
    assert_eq!((tokens.len(), tokens.vocab(), tokens.distinct()), (300, 50, 37));
    assert!(!tokens.is_empty());
    let dev = ops.device();
    let (out, dtable) = (dev.alloc::<f32>(ids.len() * d).unwrap(), dev.alloc::<f32>(vocab * d).unwrap());
    let (gt, gd) = (up(&ops, &table), up(&ops, &dout));
    run(&ops, |cmd| {
        ops.embedding(cmd, &gt, &tokens, &out, d)?;
        ops.embedding_backward(cmd, &gd, &tokens, &dtable, d)
    });
    assert_bits(&out.download().unwrap(), rows.value().as_slice(), "embedding");
    assert_bits(&dtable.download().unwrap(), tv.grad().unwrap().as_slice(), "embedding_backward");
    // it accumulates: the sum of the rows is added to what is there
    run(&ops, |cmd| ops.embedding_backward(cmd, &gd, &tokens, &dtable, d));
    let twice: Vec<f32> = tv.grad().unwrap().as_slice().iter().map(|g| g + g).collect();
    assert_bits(&dtable.download().unwrap(), &twice, "accumulated");

    assert!(matches!(ops.tokens(&[1, 50], 50), Err(Error::Config(_))));
    assert!(matches!(ops.tokens(&[], 50), Err(Error::Config(_))));
    let mut cmd = dev.commands().unwrap();
    assert!(matches!(ops.embedding(&mut cmd, &gt, &tokens, &out, d + 1), Err(Error::Config(_))));
    assert!(matches!(ops.embedding_backward(&mut cmd, &gd, &tokens, &out, d), Err(Error::Config(_))));
}

// ------------------------------------------------------------------ RMSNorm

#[test]
fn rms_norm_matches_rust_grad() {
    let Some(ops) = ops() else { return };
    for (rows, d) in [(37, 96), (1, 7), (130, 512), (2000, 64), (3, 1000), (40, 2048), (300, 576)] {
        let x = uniform(rows * d, 1);
        let w: Vec<f32> = uniform(d, 2).iter().map(|v| 1.0 + 0.5 * v).collect();
        let (dy, dw0) = (uniform(rows * d, 3), uniform(d, 4));
        let eps = 1e-5;
        let (xv, wv) = (var(&[rows, d], &x), var(&[d], &w));
        let y = xv.rms_norm(&wv, eps as f64).unwrap();
        y.backward_with(Tensor::new([rows, d], f64s(&dy)).unwrap()).unwrap();

        let dev = ops.device();
        let (x_, w_, dy_) = (up(&ops, &x), up(&ops, &w), up(&ops, &dy));
        let (out, rstd, gx, gw) = (dev.alloc::<f32>(rows * d).unwrap(), dev.alloc::<f32>(rows).unwrap(), dev.alloc::<f32>(rows * d).unwrap(), up(&ops, &dw0));
        run(&ops, |cmd| {
            ops.rms_norm(cmd, &x_, &w_, &out, &rstd, eps)?;
            ops.rms_norm_backward(cmd, &x_, &w_, &rstd, &dy_, &gx, &gw, false)
        });
        assert!(rel_err(&out.download().unwrap(), y.value().as_slice()) < 1e-6, "{rows}×{d}");
        assert!(rel_err(&gx.download().unwrap(), &grad(&xv)) < 1e-5, "{rows}×{d}");
        let expected: Vec<f64> = grad(&wv).iter().zip(&dw0).map(|(g, &w0)| g + w0 as f64).collect();
        assert!(rel_err(&gw.download().unwrap(), &expected) < 1e-5, "{rows}×{d}");
        // the accumulating form equals a separate add_assign, bit for bit
        let acc0 = uniform(rows * d, 5);
        let (added, separate, gw2) = (up(&ops, &acc0), up(&ops, &acc0), up(&ops, &dw0));
        run(&ops, |cmd| {
            ops.rms_norm_backward(cmd, &x_, &w_, &rstd, &dy_, &added, &gw2, true)?;
            ops.add_assign(cmd, &separate, &gx)
        });
        assert_bits(&added.download().unwrap(), &separate.download().unwrap(), "rms_norm_backward add");
        assert_bits(&gw2.download().unwrap(), &gw.download().unwrap(), "weight gradient");
    }
    let dev = ops.device();
    let (x, w) = (up(&ops, &uniform(10, 1)), up(&ops, &uniform(3, 2)));
    let (y, r) = (dev.alloc::<f32>(10).unwrap(), dev.alloc::<f32>(3).unwrap());
    let mut cmd = dev.commands().unwrap();
    assert!(matches!(ops.rms_norm(&mut cmd, &x, &w, &y, &r, 1e-5), Err(Error::Config(_))));
}

// ------------------------------------------------------------------ RoPE and heads

/// [b, t, h, hd] → [b, h, t, hd] on the host.
fn to_heads(x: &[f32], [b, t, h, hd]: [usize; 4]) -> Vec<f32> {
    let mut y = vec![0.0; x.len()];
    for bi in 0..b {
        for ti in 0..t {
            for hi in 0..h {
                for k in 0..hd {
                    y[((bi * h + hi) * t + ti) * hd + k] = x[((bi * t + ti) * h + hi) * hd + k];
                }
            }
        }
    }
    y
}

#[test]
fn permute_heads_round_trips() {
    let Some(ops) = ops() else { return };
    let dims = [2, 5, 3, 4];
    let x = values(120, 1);
    let dev = ops.device();
    let (gx, y, back) = (up(&ops, &x), dev.alloc::<f32>(120).unwrap(), dev.alloc::<f32>(120).unwrap());
    run(&ops, |cmd| {
        ops.permute_heads(cmd, &gx, &y, dims, true)?;
        ops.permute_heads(cmd, &y, &back, dims, false)
    });
    assert_bits(&y.download().unwrap(), &to_heads(&x, dims), "to heads");
    assert_bits(&back.download().unwrap(), &x, "back");
    let mut cmd = dev.commands().unwrap();
    assert!(matches!(ops.permute_heads(&mut cmd, &y, &back, [2, 5, 3, 5], true), Err(Error::Config(_))));
}

#[test]
fn rope_gives_the_bits_of_rust_grad() {
    let Some(ops) = ops() else { return };
    let dims @ [b, t, h, hd] = [2, 5, 3, 8];
    let (positions, offset) = (12, 4);
    let (x, g) = (uniform(b * t * h * hd, 1), uniform(b * t * h * hd, 2));
    let rope = Rope::<f32>::new(hd, positions, 10_000.0).unwrap();
    let xv = Var::param(Tensor::new([b, h, t, hd], to_heads(&x, dims)).unwrap());
    let y = rope.forward(&xv, offset).unwrap();
    y.backward_with(Tensor::new([b, h, t, hd], to_heads(&g, dims)).unwrap()).unwrap();

    let tables = ops.rope_tables(rope.cos().as_slice(), rope.sin().as_slice(), hd / 2).unwrap();
    assert_eq!((tables.half(), tables.positions()), (hd / 2, positions));
    let (gx, gg) = (up(&ops, &x), up(&ops, &g));
    run(&ops, |cmd| {
        ops.rope(cmd, &gx, &tables, dims, offset, false)?;
        ops.rope(cmd, &gg, &tables, dims, offset, true)
    });
    assert_bits(&to_heads(&gx.download().unwrap(), dims), y.value().as_slice(), "rope");
    assert_bits(&to_heads(&gg.download().unwrap(), dims), xv.grad().unwrap().as_slice(), "inverse rope");

    let mut cmd = ops.device().commands().unwrap();
    assert!(matches!(ops.rope(&mut cmd, &gx, &tables, dims, positions - t + 1, false), Err(Error::Config(_))));
    assert!(matches!(ops.rope(&mut cmd, &gx, &tables, [b, t, h * 2, hd / 2], 0, false), Err(Error::Config(_))));
    assert!(matches!(ops.rope_tables(&[1.0; 6], &[1.0; 6], 4), Err(Error::Config(_))));
    assert!(matches!(ops.rope_tables(&[1.0; 8], &[1.0; 4], 4), Err(Error::Config(_))));
}

// ------------------------------------------------------------------ attention softmax

#[test]
fn causal_softmax_matches_rust_grad() {
    let Some(ops) = ops() else { return };
    for (n, t) in [(3, 7), (2, 130), (1, 1), (2, 300)] {
        let scale = 0.35f32;
        let s: Vec<f32> = uniform(n * t * t, 1).iter().map(|v| v * 8.0).collect();
        let dp = uniform(n * t * t, 2);
        let sv = var(&[n, t, t], &s);
        let p = sv.scale(scale as f64).masked_fill(&causal_mask(t).unwrap(), f64::NEG_INFINITY).unwrap().softmax(2).unwrap();
        p.backward_with(Tensor::new([n, t, t], f64s(&dp)).unwrap()).unwrap();
        let (ds, ddp) = (up(&ops, &s), up(&ops, &dp));
        run(&ops, |cmd| {
            ops.causal_softmax(cmd, &ds, t, scale)?;
            ops.softmax_backward(cmd, &ds, &ddp, t, scale)
        });
        let probs = ds.download().unwrap();
        assert!(rel_err(&probs, p.value().as_slice()) < 1e-6, "{n}×{t}");
        assert!(probs.iter().enumerate().all(|(i, &v)| (i % t <= (i / t) % t) || v == 0.0));
        assert!(rel_err(&ddp.download().unwrap(), &grad(&sv)) < 1e-5, "{n}×{t}");
    }
    let s = ops.device().alloc::<f32>(12).unwrap();
    let mut cmd = ops.device().commands().unwrap();
    assert!(matches!(ops.causal_softmax(&mut cmd, &s, 3, 1.0), Err(Error::Config(_))));
    assert!(matches!(ops.softmax_backward(&mut cmd, &s, &ops.device().alloc::<f32>(9).unwrap(), 3, 1.0), Err(Error::Config(_))));
}

// ------------------------------------------------------------------ cross-entropy

#[test]
fn cross_entropy_matches_rust_grad() {
    let Some(ops) = ops() else { return };
    for (n, v) in [(37, 1000), (5, 3), (300, 4096)] {
        let logits: Vec<f32> = uniform(n * v, 1).iter().map(|x| x * 10.0).collect();
        let targets: Vec<usize> = (0..n).map(|i| (i * 131) % v).collect();
        let lv = var(&[n, v], &logits);
        let loss = rust_grad::loss::cross_entropy(&lv, &targets).unwrap();
        loss.backward().unwrap();

        let tokens = ops.tokens(&targets, v).unwrap();
        let (dl, losses) = (up(&ops, &logits), ops.device().alloc::<f32>(n).unwrap());
        run(&ops, |cmd| ops.cross_entropy(cmd, &dl, &tokens, &losses, 1.0 / n as f32));
        let mean: f64 = losses.download().unwrap().iter().map(|&l| l as f64).sum::<f64>() / n as f64;
        let expected = loss.value().as_slice()[0];
        assert!((mean - expected).abs() < 1e-6 * expected.abs(), "{n}×{v}: {mean} vs {expected}");
        assert!(rel_err(&dl.download().unwrap(), &grad(&lv)) < 1e-6, "{n}×{v}");
    }
    let tokens = ops.tokens(&[1, 2], 4).unwrap();
    let mut cmd = ops.device().commands().unwrap();
    let (l9, l2) = (ops.device().alloc::<f32>(9).unwrap(), ops.device().alloc::<f32>(2).unwrap());
    assert!(matches!(ops.cross_entropy(&mut cmd, &l9, &tokens, &l2, 1.0), Err(Error::Config(_))));
}

// ------------------------------------------------------------------ optimiser

#[test]
fn adamw_matches_rust_grad() {
    let Some(ops) = ops() else { return };
    let n = 100_000;
    let p0 = uniform(n, 1);
    let param = Var::param(Tensor::new([n], p0.clone()).unwrap());
    let (lr, wd) = (3e-3f32, 0.1f32);
    let mut opt = AdamW::new(vec![param.clone()], lr).unwrap().with_weight_decay(wd).unwrap();
    let dev = ops.device();
    let (mut p, m, v) = (up(&ops, &p0), dev.alloc::<f32>(n).unwrap(), dev.alloc::<f32>(n).unwrap());
    let (mut m_cpu, mut v_cpu) = (vec![0.0f32; n], vec![0.0f32; n]);
    let mut differ = 0;
    for step in 1..=5 {
        let g: Vec<f32> = uniform(n, 10 + step as u64).iter().enumerate().map(|(i, x)| if i % 13 == 0 { 0.0 } else { x * 0.1 }).collect();
        param.set_grad(Some(Tensor::new([n], g.clone()).unwrap())).unwrap();
        opt.step().unwrap();
        let gg = up(&ops, &g);
        run(&ops, |cmd| ops.adamw(cmd, &p, &gg, &m, &v, AdamWStep::new(lr, wd, step)));
        // the moments as rust-grad computes them, exactly
        for i in 0..n {
            m_cpu[i] = 0.9 * m_cpu[i] + (1.0 - 0.9) * g[i];
            v_cpu[i] = 0.999 * v_cpu[i] + (1.0 - 0.999) * g[i] * g[i];
        }
        assert_bits(&m.download().unwrap(), &m_cpu, "first moment");
        assert_bits(&v.download().unwrap(), &v_cpu, "second moment");
        // the parameters: the update (≈ lr) differs by the GPU's division and sqrt (a few
        // ulp), so at most a few ulp of lr plus one rounding of p; mostly equal
        let (gpu, cpu) = (p.download().unwrap(), param.value().as_slice().to_vec());
        for (a, b) in gpu.iter().zip(&cpu) {
            assert!((a - b).abs() <= lr * 1e-6 + b.abs() * 1.2e-7, "step {step}: {a} vs {b}");
        }
        differ += gpu.iter().zip(&cpu).filter(|(a, b)| a != b).count();
        // continue from the CPU's parameters so the steps do not drift apart
        p.copy_from_host(&cpu).unwrap();
    }
    assert!(differ < n * 5 / 100, "{differ} of {} parameters differ", n * 5);
    let mut cmd = dev.commands().unwrap();
    assert!(matches!(ops.adamw(&mut cmd, &p, &m, &v, &m, AdamWStep::new(lr, wd, 0)), Err(Error::Config(_))));
    assert!(matches!(ops.adamw(&mut cmd, &p, &dev.alloc::<f32>(3).unwrap(), &v, &m, AdamWStep::new(lr, wd, 1)), Err(Error::Config(_))));
}

#[test]
fn sum_squares_of_many_buffers() {
    let Some(ops) = ops() else { return };
    let xs: Vec<Vec<f32>> = [1, 255, 256, 257, 4097, 100_000, 1_000_000].iter().enumerate().map(|(i, &n)| uniform(n, i as u64)).collect();
    let bufs: Vec<Buffer<f32>> = xs.iter().map(|x| up(&ops, x)).collect();
    let got = ops.sum_squares(&bufs.iter().collect::<Vec<_>>()).unwrap();
    let expected: f64 = xs.iter().flatten().map(|&v| v as f64 * v as f64).sum();
    assert!((got - expected).abs() < 1e-6 * expected, "{got} vs {expected}");
    assert_eq!(ops.sum_squares(&[]).unwrap(), 0.0);
}

// ------------------------------------------------------------------ dropout

fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// rust-cuda's mask: element `i` is dropped when uniform(seed, i) < p.
fn dropped(seed: u64, p: f32, i: u64) -> bool {
    ((splitmix64(seed ^ splitmix64(i)) >> 40) as f32 * (1.0 / 16_777_216.0)) < p
}

#[test]
fn dropout_gives_rust_cudas_masks_bit_for_bit() {
    let Some(ops) = ops() else { return };
    let n = 200_003;
    let x = values(n, 1);
    let dev = ops.device();
    let (gx, y) = (up(&ops, &x), dev.alloc::<f32>(n).unwrap());
    for (p, seed) in [(0.25f32, 7u64), (0.1, 0xdead_beef_0123_4567), (0.0, 3)] {
        run(&ops, |cmd| ops.dropout(cmd, &gx, &y, p, seed));
        let keep = 1.0 / (1.0 - p);
        let want: Vec<f32> = x.iter().enumerate().map(|(i, &v)| if dropped(seed, p, i as u64) { 0.0 } else { v * keep }).collect();
        assert_bits(&y.download().unwrap(), &want, &format!("p {p} seed {seed:#x}"));
        if p > 0.0 {
            let share = (0..n).filter(|&i| dropped(seed, p, i as u64)).count() as f64 / n as f64;
            assert!((share - p as f64).abs() < 0.005, "{share}");
        }
    }
    // in place
    let gz = up(&ops, &x);
    run(&ops, |cmd| ops.dropout(cmd, &gz, &gz, 0.25, 7));
    run(&ops, |cmd| ops.dropout(cmd, &gx, &y, 0.25, 7));
    assert_bits(&gz.download().unwrap(), &y.download().unwrap(), "in place");
    let mut cmd = dev.commands().unwrap();
    for p in [1.0, -0.1, f32::NAN] {
        assert!(matches!(ops.dropout(&mut cmd, &gx, &y, p, 1), Err(Error::Config(_))));
    }
    assert!(matches!(ops.dropout(&mut cmd, &gx, &dev.alloc::<f32>(3).unwrap(), 0.1, 1), Err(Error::Config(_))));
}
