//! Training kernels against the CPU reference (`rust-grad` in f64, or bit for bit in f32).
//! Without CUDA every test prints "skipped" and passes, unless `RUST_CUDA_REQUIRED=1`.

use rust_cuda::{AdamWStep, Bf16, Device, DeviceBuffer, Epilogue, Gemm, Ops};
use rust_cuda::Error;
use rust_grad::nn::{causal_mask, Rope};
use rust_grad::optim::{AdamW, Optimizer};
use rust_grad::Var;
use rust_math::{Rng, Tensor};
use std::sync::OnceLock;

fn ops() -> Option<Ops> {
    match Device::new(0) {
        Ok(d) => Some(Ops::new(&d).unwrap()),
        Err(Error::Unavailable(msg)) if std::env::var("RUST_CUDA_REQUIRED").as_deref() != Ok("1") => {
            static ONCE: OnceLock<()> = OnceLock::new();
            ONCE.get_or_init(|| eprintln!("skipped: {msg}"));
            None
        }
        Err(e) => panic!("{e}"),
    }
}

fn rand(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| rng.uniform(-1.0f32, 1.0).unwrap()).collect()
}

fn f64s(x: &[f32]) -> Vec<f64> {
    x.iter().map(|&v| v as f64).collect()
}

/// max |gpu − ref| / max |ref|
fn rel_err(gpu: &[f32], reference: &[f64]) -> f64 {
    assert_eq!(gpu.len(), reference.len());
    let scale = reference.iter().fold(0.0f64, |m, &r| m.max(r.abs())).max(1e-30);
    gpu.iter().zip(reference).map(|(&g, &r)| (g as f64 - r).abs()).fold(0.0, f64::max) / scale
}

fn up(ops: &Ops, x: &[f32]) -> DeviceBuffer<f32> {
    ops.device().upload(x).unwrap()
}

fn var(shape: &[usize], data: &[f32]) -> Var<f64> {
    Var::param(Tensor::new(shape.to_vec(), f64s(data)).unwrap())
}

fn grad(v: &Var<f64>) -> Vec<f64> {
    v.grad().unwrap().as_slice().to_vec()
}

// ------------------------------------------------------------------ GEMM

/// Naive reference in f64, plus Σ|a·b| per element for the error bound.
fn gemm_reference(g: &Gemm, a: &[f32], b: &[f32], c0: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let (mut c, mut mag) = (f64s(c0), vec![0.0; c0.len()]);
    for p in 0..g.batch {
        for i in 0..g.m {
            for j in 0..g.n {
                let (mut s, mut m) = (0.0, 0.0);
                for k in 0..g.k {
                    let av = if g.trans_a { a[p * g.stride_a + k * g.lda + i] } else { a[p * g.stride_a + i * g.lda + k] } as f64;
                    let bv = if g.trans_b { b[p * g.stride_b + j * g.ldb + k] } else { b[p * g.stride_b + k * g.ldb + j] } as f64;
                    s += av * bv;
                    m += (av * bv).abs();
                }
                let idx = p * g.stride_c + i * g.ldc + j;
                c[idx] = g.alpha as f64 * s + if g.beta == 0.0 { 0.0 } else { g.beta as f64 * c[idx] };
                mag[idx] = m;
            }
        }
    }
    (c, mag)
}

fn check_gemm(ops: &Ops, g: Gemm, seed: u64) {
    let len = |rows: usize, cols: usize, ld: usize, stride: usize| (g.batch - 1) * stride + (rows - 1) * ld + cols;
    let (ar, ac) = if g.trans_a { (g.k, g.m) } else { (g.m, g.k) };
    let (br, bc) = if g.trans_b { (g.n, g.k) } else { (g.k, g.n) };
    let a = rand(len(ar, ac, g.lda, g.stride_a), seed);
    let b = rand(len(br, bc, g.ldb, g.stride_b), seed + 1);
    let c0 = rand(len(g.m, g.n, g.ldc, g.stride_c), seed + 2);
    let (da, db, mut dc) = (up(ops, &a), up(ops, &b), up(ops, &c0));
    ops.gemm(&g, &da, &db, &mut dc).unwrap();
    let c = dc.download().unwrap();
    let (reference, mag) = gemm_reference(&g, &a, &b, &c0);
    for p in 0..g.batch {
        for i in 0..g.m {
            for j in 0..g.n {
                let idx = p * g.stride_c + i * g.ldc + j;
                // bf16 inputs: each product is off by at most ≈ 2 · 2⁻⁸ relative
                let tol = if g.bf16 { 8e-3 } else { 2e-6 };
                let bound = tol * (g.alpha.abs() as f64 * mag[idx] + g.beta.abs() as f64 * c0[idx].abs() as f64) + 1e-30;
                let err = (c[idx] as f64 - reference[idx]).abs();
                assert!(err <= bound, "{g:?}: c[{p},{i},{j}] = {} vs {} (err {err:e}, bound {bound:e})", c[idx], reference[idx]);
            }
        }
    }
    // gaps between C rows (ldc > n) are untouched
    for p in 0..g.batch {
        for i in 0..g.m {
            for j in g.n..g.ldc.min(g.n + 3) {
                let idx = p * g.stride_c + i * g.ldc + j;
                if idx < c.len() && (idx - p * g.stride_c) / g.ldc == i {
                    assert_eq!(c[idx], c0[idx], "gap at [{p},{i},{j}] was written");
                }
            }
        }
    }
}


/// Whether the device is older than `min`; then the test is skipped with `what` as the reason.
fn older_than(info: &rust_cuda::DeviceInfo, min: (u32, u32), what: &str) -> bool {
    let old = info.compute_capability < min;
    if old {
        eprintln!("skipped on {} ({}): {what} needs sm_{}{}+", info.sm(), info.name, min.0, min.1);
    }
    old
}

#[test]
fn gemm_matches_the_reference_in_every_layout() {
    let Some(ops) = ops() else { return };
    let mut seed = 1;
    for (m, n, k) in [(1, 1, 1), (131, 77, 45), (128, 128, 8), (5, 300, 129), (257, 3, 17)] {
        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut g = Gemm::new(m, n, k);
            if ta {
                g = g.trans_a();
            }
            if tb {
                g = g.trans_b();
            }
            check_gemm(&ops, g, seed);
            check_gemm(&ops, g.batched(3).scale(0.5, -1.5), seed + 10);
            seed += 100;
        }
    }
}

/// Runs `g` with the cp.async kernels on and off and returns both outputs (C starts from the
/// same values) and whether the two used the same number of K splits.
fn pipelined_and_staged(ops: &Ops, g: &Gemm, seed: u64) -> (Vec<f32>, Vec<f32>, bool) {
    let len = |rows: usize, cols: usize, ld: usize, stride: usize| (g.batch - 1) * stride + (rows - 1) * ld + cols;
    let (ar, ac) = if g.trans_a { (g.k, g.m) } else { (g.m, g.k) };
    let (br, bc) = if g.trans_b { (g.n, g.k) } else { (g.k, g.n) };
    let (a, b) = (up(ops, &rand(g.offset_a + len(ar, ac, g.lda, g.stride_a), seed)), up(ops, &rand(g.offset_b + len(br, bc, g.ldb, g.stride_b), seed + 1)));
    let c0 = rand(g.offset_c + len(g.m, g.n, g.ldc, g.stride_c), seed + 2);
    let run = |on: bool| {
        ops.set_f32_pipeline(on);
        let mut c = up(ops, &c0);
        ops.gemm(g, &a, &b, &mut c).unwrap();
        (c.download().unwrap(), ops.gemm_splits(g))
    };
    let ((x, sx), (y, sy)) = (run(true), run(false));
    ops.set_f32_pipeline(true);
    (x, y, sx == sy)
}

#[test]
fn pipelined_f32_gemm_matches_the_reference_and_the_staged_kernel() {
    let Some(ops) = ops() else { return };
    if older_than(ops.device().info(), (8, 0), "the cp.async f32 GEMM (gemm_pipe.cu)") {
        return;
    }
    let ld = |v: usize| v.next_multiple_of(4);
    let mut seed = 1;
    // 64 × 64 tiles (few tiles), 128 × 128 tiles (768², ≥ SMs / 4 tiles on 142 SMs), 256 ×
    // 128 tiles (a batch of 20: 120, one wave of ¾ to all SMs), ragged edges, K not a multiple of 4 or 8
    // (partial quads), split-K on the two smaller tile sizes
    for (m, n, k, batch) in [(1, 1, 1, 2), (131, 77, 45, 3), (5, 300, 129, 2), (257, 3, 17, 2), (130, 70, 1030, 1), (768, 768, 1030, 1), (700, 900, 40, 1), (300, 260, 70, 20)] {
        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            let (lda, ldb) = (ld(if ta { m } else { k }), ld(if tb { k } else { n }));
            let (rows_a, rows_b) = (if ta { k } else { m }, if tb { n } else { k });
            let mut g = Gemm::new(m, n, k);
            if ta {
                g = g.trans_a();
            }
            if tb {
                g = g.trans_b();
            }
            let g = g.leading(lda, ldb, n + 1).batched(batch).strides(rows_a * lda, rows_b * ldb, m * (n + 1)).scale(0.5, -1.5);
            check_gemm(&ops, g, seed);
            let (pipe, staged, same_splits) = pipelined_and_staged(&ops, &g, seed);
            if same_splits {
                assert!(pipe.iter().zip(&staged).all(|(p, q)| p.to_bits() == q.to_bits()), "{g:?}");
            }
            seed += 10;
        }
    }
    // offsets (column blocks of wider matrices), and B shared by the batch
    let g = Gemm::new(70, 60, 50).leading(200, 64, 60).offsets(12, 4, 0).batched(2).strides(16, 0, 70 * 60);
    check_gemm_with_offsets(&ops, g);
    // a 128 × 128 product split in K gives the staged kernel's bits (same splits)
    let g = Gemm::new(768, 768, 4096);
    let (pipe, staged, same_splits) = pipelined_and_staged(&ops, &g, 5);
    assert!(same_splits && ops.gemm_splits(&g) > 1);
    assert!(pipe.iter().zip(&staged).all(|(p, q)| p.to_bits() == q.to_bits()));
}

/// The pipelined and staged kernels agree to f32 rounding on a product with offsets (whose
/// reference `check_gemm` does not cover).
fn check_gemm_with_offsets(ops: &Ops, g: Gemm) {
    let (pipe, staged, same_splits) = pipelined_and_staged(ops, &g, 7);
    assert!(same_splits);
    assert!(pipe.iter().zip(&staged).all(|(p, q)| p.to_bits() == q.to_bits()), "{g:?}");
}

#[test]
fn gemm_with_leading_dimensions_strides_and_shared_operands() {
    let Some(ops) = ops() else { return };
    // padded rows
    check_gemm(&ops, Gemm::new(33, 20, 19).leading(23, 25, 27), 1);
    check_gemm(&ops, Gemm::new(33, 20, 19).trans_a().trans_b().leading(40, 21, 22), 2);
    // B shared by every product (stride 0), C with padding between matrices
    check_gemm(&ops, Gemm::new(17, 9, 31).batched(4).strides(17 * 31, 0, 17 * 9 + 5), 3);
    // per-head slices of a [t, h·hd] matrix: lda = h·hd, stride hd
    let (t, h, hd) = (19, 3, 8);
    check_gemm(&ops, Gemm::new(t, t, hd).trans_b().leading(h * hd, h * hd, t).batched(h).strides(hd, hd, t * t), 4);
}

#[test]
fn gemm_splits_k_when_the_grid_is_small() {
    let Some(ops) = ops() else { return };
    let g = Gemm::new(64, 96, 4100).trans_a();
    assert!(ops.gemm_splits(&g) > 1, "{}", ops.gemm_splits(&g));
    check_gemm(&ops, g, 7);
    check_gemm(&ops, g.accumulate(), 8);
    check_gemm(&ops, Gemm::new(40, 33, 3000).batched(2).scale(2.0, 0.25), 9);
    assert_eq!(ops.gemm_splits(&Gemm::new(4096, 4096, 4096)), 1);
}

#[test]
fn vectorised_split_reduction_gives_the_bits_of_the_scalar_one() {
    let Some(ops) = ops() else { return };
    // the same split product into C with ldc = n (float4 reduction) and ldc = n + 1 (scalar);
    // the bf16 case only where the bf16 kernels exist (sm_80+)
    let mut cases = vec![Gemm::new(64, 96, 4100).trans_a(), Gemm::new(40, 48, 3000).batched(2).scale(2.0, 0.25)];
    if !older_than(ops.device().info(), (8, 0), "the bf16 case (gemm_bf16.cu)") {
        cases.push(Gemm::new(64, 96, 4096).trans_a().bf16().accumulate());
    }
    for g in cases {
        assert!(ops.gemm_splits(&g) > 1, "{g:?}");
        let (a, b) = (up(&ops, &rand(g.batch * g.m * g.k, 1)), up(&ops, &rand(g.batch * g.k * g.n, 2)));
        let wide = Gemm { ldc: g.n, stride_c: g.m * g.n, ..g };
        let narrow = Gemm { ldc: g.n + 1, stride_c: g.m * (g.n + 1), ..g };
        let c0 = rand(g.batch * g.m * (g.n + 1), 3);
        let c_wide: Vec<f32> = (0..g.batch * g.m * g.n).map(|e| c0[e / g.n * (g.n + 1) + e % g.n]).collect();
        let (mut cw, mut cn) = (up(&ops, &c_wide), up(&ops, &c0));
        ops.gemm(&wide, &a, &b, &mut cw).unwrap();
        ops.gemm(&narrow, &a, &b, &mut cn).unwrap();
        let (cw, cn) = (cw.download().unwrap(), cn.download().unwrap());
        for e in 0..cw.len() {
            assert_eq!(cw[e].to_bits(), cn[e / g.n * (g.n + 1) + e % g.n].to_bits(), "{g:?} element {e}");
        }
    }
}

#[test]
fn gemm_is_deterministic() {
    let Some(ops) = ops() else { return };
    for g in [Gemm::new(300, 200, 500), Gemm::new(64, 64, 8192).trans_a()] {
        let (a, b) = (up(&ops, &rand(g.m * g.k, 1)), up(&ops, &rand(g.k * g.n, 2)));
        let mut c1 = ops.device().alloc::<f32>(g.m * g.n).unwrap();
        let mut c2 = ops.device().alloc::<f32>(g.m * g.n).unwrap();
        ops.gemm(&g, &a, &b, &mut c1).unwrap();
        ops.gemm(&g, &a, &b, &mut c2).unwrap();
        let (x, y) = (c1.download().unwrap(), c2.download().unwrap());
        assert!(x.iter().zip(&y).all(|(p, q)| p.to_bits() == q.to_bits()));
    }
}

#[test]
fn bf16_gemm_matches_the_reference_within_bf16_rounding() {
    let Some(ops) = ops() else { return };
    if older_than(ops.device().info(), (8, 0), "the bf16 GEMM (refusal checked)") {
        let g = Gemm::new(4, 4, 4).bf16();
        let (a, b) = (up(&ops, &rand(16, 1)), up(&ops, &rand(16, 2)));
        let mut c = ops.device().alloc::<f32>(16).unwrap();
        assert!(matches!(ops.gemm(&g, &a, &b, &mut c), Err(Error::Config(_))));
        return;
    }
    let mut seed = 1;
    for (m, n, k) in [(1, 1, 1), (131, 77, 45), (128, 128, 32), (5, 300, 129), (257, 3, 17), (200, 260, 70)] {
        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut g = Gemm::new(m, n, k).bf16();
            if ta {
                g = g.trans_a();
            }
            if tb {
                g = g.trans_b();
            }
            check_gemm(&ops, g, seed);
            check_gemm(&ops, g.batched(3).scale(0.5, -1.5), seed + 10);
            seed += 100;
        }
    }
    // odd leading dimensions (unaligned rows), shared operands, split-K
    check_gemm(&ops, Gemm::new(33, 20, 19).leading(23, 25, 27).bf16(), 1);
    check_gemm(&ops, Gemm::new(33, 20, 19).trans_a().trans_b().leading(41, 21, 22).bf16(), 2);
    check_gemm(&ops, Gemm::new(17, 9, 31).batched(4).strides(17 * 31, 0, 17 * 9 + 5).bf16(), 3);
    let g = Gemm::new(64, 96, 4100).trans_a().bf16();
    assert!(ops.gemm_splits(&g) > 1);
    check_gemm(&ops, g.accumulate(), 8);
    // deterministic, and different from f32 (the tensor cores were used)
    let g = Gemm::new(300, 200, 500);
    let (a, b) = (up(&ops, &rand(g.m * g.k, 1)), up(&ops, &rand(g.k * g.n, 2)));
    let mut runs = Vec::new();
    for gg in [g.bf16(), g.bf16(), g] {
        let mut c = ops.device().alloc::<f32>(g.m * g.n).unwrap();
        ops.gemm(&gg, &a, &b, &mut c).unwrap();
        runs.push(c.download().unwrap());
    }
    assert!(runs[0].iter().zip(&runs[1]).all(|(p, q)| p.to_bits() == q.to_bits()));
    assert_ne!(runs[0], runs[2]);
}

#[test]
fn gemm_rejects_bad_shapes() {
    let Some(ops) = ops() else { return };
    let (a, b) = (up(&ops, &rand(12, 1)), up(&ops, &rand(12, 2)));
    let mut c = ops.device().alloc::<f32>(16).unwrap();
    let bad = |g: Gemm, c: &mut DeviceBuffer<f32>| matches!(ops.gemm(&g, &a, &b, c), Err(Error::Config(_)));
    assert!(bad(Gemm::new(0, 4, 3), &mut c));
    assert!(bad(Gemm::new(4, 4, 4), &mut c)); // A and B need 16
    assert!(bad(Gemm::new(4, 4, 3).leading(2, 4, 4), &mut c)); // lda < k
    assert!(bad(Gemm::new(4, 5, 3).leading(3, 4, 5), &mut c)); // C needs 20
    assert!(bad(Gemm::new(2, 2, 3).batched(2).strides(6, 6, 0), &mut c)); // C overlaps
    assert!(bad(Gemm::new(1 << 31, 1, 1), &mut c));
    ops.gemm(&Gemm::new(4, 4, 3), &a, &b, &mut c).unwrap();
}

#[test]
fn fused_epilogues_give_the_bits_of_the_separate_ops() {
    let Some(ops) = ops() else { return };
    let dev = ops.device();
    let precisions: &[bool] = if dev.info().compute_capability.0 >= 8 { &[false, true] } else { &[false] };
    // ragged (n % 4 ≠ 0, partial tiles), whole tiles, and a split-K product (reduce kernel)
    for &(m, n, k) in &[(200, 333, 70), (256, 256, 64), (64, 64, 2048)] {
        for &bf16 in precisions {
            let g = Gemm::new(m, n, k).with_bf16(bf16);
            let case = format!("{m}×{n}×{k} bf16 {bf16}");
            let (a, b) = (up(&ops, &rand(m * k, 1)), up(&ops, &rand(k * n, 2)));
            let x = rand(m * n, 3);
            let gate: Vec<f32> = rand(m * n, 4).iter().map(|v| v * 6.0).collect();
            let (x, gate, up_) = (up(&ops, &x), up(&ops, &gate), up(&ops, &rand(m * n, 5)));
            let zeros = || dev.alloc::<f32>(m * n).unwrap();
            let mut product = zeros();
            ops.gemm(&g, &a, &b, &mut product).unwrap();
            for p in [0.0, 0.3] {
                let mut tmp = zeros();
                ops.gemm(&g, &a, &b, &mut tmp).unwrap();
                if p > 0.0 {
                    ops.dropout_in_place(&mut tmp, p, 77).unwrap();
                }
                let (mut separate, mut fused) = (zeros(), zeros());
                ops.add(&x, &tmp, &mut separate).unwrap();
                ops.gemm_with(&g, &a, &b, &mut fused, Epilogue::Residual { x: &x, p, seed: 77 }).unwrap();
                assert_eq!(fused.download().unwrap(), separate.download().unwrap(), "residual p {p}, {case}");
            }
            let (mut h, mut u, mut h_fused) = (zeros(), zeros(), zeros());
            ops.silu_mul(&gate, &product, &mut h).unwrap();
            ops.gemm_with(&g, &a, &b, &mut u, Epilogue::SwiGlu { gate: (&gate).into(), h: (&mut h_fused).into() }).unwrap();
            assert_eq!(u.download().unwrap(), product.download().unwrap(), "SwiGLU product, {case}");
            assert_eq!(h_fused.download().unwrap(), h.download().unwrap(), "SwiGLU, {case}");
            let (mut dg, mut du, mut dg_fused, mut du_fused) = (zeros(), zeros(), zeros(), zeros());
            ops.silu_mul_backward(&gate, &up_, &product, &mut dg, &mut du).unwrap();
            ops.gemm_with(&g, &a, &b, &mut dg_fused, Epilogue::SwiGluBackward { gate: (&gate).into(), up: (&up_).into(), d_up: (&mut du_fused).into() }).unwrap();
            assert_eq!(dg_fused.download().unwrap(), dg.download().unwrap(), "SwiGLU backward d(gate), {case}");
            assert_eq!(du_fused.download().unwrap(), du.download().unwrap(), "SwiGLU backward d(up), {case}");
        }
    }
}

#[test]
fn rope_epilogue_gives_the_bits_of_a_separate_rope() {
    let Some(ops) = ops() else { return };
    let dev = ops.device();
    let precisions: &[bool] = if dev.info().compute_capability.0 >= 8 { &[false, true] } else { &[false] };
    // [b, t, heads, hd]: head 64 in 128-column tiles (fused in bf16), head 32, head 16 with a
    // ragged last tile, head 48 (128 % 48 ≠ 0: separate RoPE), and a split-K product
    for &(b, t, heads, hd, k) in &[(2, 70, 3, 64, 40), (1, 130, 4, 32, 64), (3, 9, 5, 16, 24), (1, 33, 2, 48, 16), (1, 64, 1, 64, 2048)] {
        let (m, n) = (b * t, heads * hd);
        let rope = Rope::<f32>::new(hd, t + 1, 10_000.0).unwrap();
        let tables = ops.rope_tables(rope.cos().as_slice(), rope.sin().as_slice(), hd / 2).unwrap();
        let (a, w) = (up(&ops, &rand(m * k, 1)), up(&ops, &rand(k * n, 2)));
        for &bf16 in precisions {
            let g = Gemm::new(m, n, k).with_bf16(bf16);
            let (mut separate, mut fused) = (dev.alloc::<f32>(m * n).unwrap(), dev.alloc::<f32>(m * n).unwrap());
            ops.gemm(&g, &a, &w, &mut separate).unwrap();
            ops.rope(&mut separate, &tables, [b, t, heads, hd], 0, false).unwrap();
            ops.gemm_with(&g, &a, &w, &mut fused, Epilogue::Rope { tables: &tables, t, columns: n }).unwrap();
            assert_eq!(fused.download().unwrap(), separate.download().unwrap(), "[{b}, {t}, {heads}, {hd}] k {k} bf16 {bf16}");
        }
        let mut c = dev.alloc::<f32>(m * n).unwrap();
        let bad = Epilogue::Rope { tables: &tables, t: t + 2, columns: n }; // more positions than the tables
        assert!(matches!(ops.gemm_with(&Gemm::new(m, n, k), &a, &w, &mut c, bad), Err(Error::Config(_))));
    }
}

#[test]
fn fused_epilogues_reject_bad_arguments() {
    let Some(ops) = ops() else { return };
    let dev = ops.device();
    let (a, b) = (up(&ops, &rand(16, 1)), up(&ops, &rand(16, 2)));
    let (x, short) = (up(&ops, &rand(16, 3)), up(&ops, &rand(15, 4)));
    let mut c = dev.alloc::<f32>(32).unwrap();
    let res = |x| Epilogue::Residual { x, p: 0.0, seed: 0 };
    let bad = |g: Gemm, c: &mut DeviceBuffer<f32>, ep| matches!(ops.gemm_with(&g, &a, &b, c, ep), Err(Error::Config(_)));
    assert!(bad(Gemm::new(4, 4, 4), &mut c, res(&x))); // C is not m × n
    let mut c = dev.alloc::<f32>(16).unwrap();
    assert!(bad(Gemm::new(4, 4, 4), &mut c, res(&short)));
    assert!(bad(Gemm::new(2, 2, 2).batched(2), &mut c, res(&x)));
    assert!(bad(Gemm::new(4, 4, 4).accumulate(), &mut c, res(&x)));
    assert!(bad(Gemm::new(4, 4, 4), &mut c, Epilogue::Residual { x: &x, p: 1.0, seed: 0 }));
    let mut h = dev.alloc::<f32>(15).unwrap();
    assert!(bad(Gemm::new(4, 4, 4), &mut c, Epilogue::SwiGlu { gate: (&x).into(), h: (&mut h).into() }));
    ops.gemm_with(&Gemm::new(4, 4, 4), &a, &b, &mut c, res(&x)).unwrap();
}

// ------------------------------------------------------------------ element-wise

#[test]
fn add_axpy_scale() {
    let Some(ops) = ops() else { return };
    let (x, y) = (rand(1000, 1), rand(1000, 2));
    let (dx, dy) = (up(&ops, &x), up(&ops, &y));
    let mut out = ops.device().alloc::<f32>(1000).unwrap();
    ops.add(&dx, &dy, &mut out).unwrap();
    assert_eq!(out.download().unwrap(), x.iter().zip(&y).map(|(a, b)| a + b).collect::<Vec<_>>());
    ops.add_assign(&mut out, &dx).unwrap();
    assert_eq!(out.download().unwrap(), x.iter().zip(&y).map(|(a, b)| a + b + a).collect::<Vec<_>>());
    let mut z = up(&ops, &y);
    ops.axpy(&mut z, 0.5, &dx).unwrap();
    assert_eq!(z.download().unwrap(), x.iter().zip(&y).map(|(a, b)| 0.5f32.mul_add(*a, *b)).collect::<Vec<_>>());
    ops.scale(&mut z, -2.0).unwrap();
    assert_eq!(z.download().unwrap(), x.iter().zip(&y).map(|(a, b)| -2.0 * 0.5f32.mul_add(*a, *b)).collect::<Vec<_>>());
    let short = ops.device().alloc::<f32>(999).unwrap();
    assert!(matches!(ops.add(&dx, &short, &mut out), Err(Error::Config(_))));
    assert!(matches!(ops.axpy(&mut out, 1.0, &short), Err(Error::Config(_))));
}

#[test]
fn swiglu_matches_rust_grad() {
    let Some(ops) = ops() else { return };
    let n = 3001;
    let (g, u, dh) = (rand(n, 1).iter().map(|v| v * 6.0).collect::<Vec<_>>(), rand(n, 2), rand(n, 3));
    let (gv, uv) = (var(&[n], &g), var(&[n], &u));
    let h = gv.silu().mul(&uv).unwrap();
    h.backward_with(Tensor::new([n], f64s(&dh)).unwrap()).unwrap();
    let (dg_, du_, dh_) = (up(&ops, &g), up(&ops, &u), up(&ops, &dh));
    let mut out = ops.device().alloc::<f32>(n).unwrap();
    ops.silu_mul(&dg_, &du_, &mut out).unwrap();
    assert!(rel_err(&out.download().unwrap(), h.value().as_slice()) < 1e-6);
    let (mut dg, mut du) = (ops.device().alloc::<f32>(n).unwrap(), ops.device().alloc::<f32>(n).unwrap());
    ops.silu_mul_backward(&dg_, &du_, &dh_, &mut dg, &mut du).unwrap();
    assert!(rel_err(&dg.download().unwrap(), &grad(&gv)) < 1e-6);
    assert!(rel_err(&du.download().unwrap(), &grad(&uv)) < 1e-6);
}

#[test]
fn dropout_masks_are_reproducible() {
    let Some(ops) = ops() else { return };
    let n = 200_000;
    let x: Vec<f32> = (0..n).map(|i| 1.0 + i as f32 * 1e-6).collect();
    let dx = up(&ops, &x);
    let mut y = ops.device().alloc::<f32>(n).unwrap();
    ops.dropout(&dx, &mut y, 0.0, 1).unwrap();
    assert_eq!(y.download().unwrap(), x);
    ops.dropout(&dx, &mut y, 0.25, 7).unwrap();
    let a = y.download().unwrap();
    let dropped = a.iter().filter(|&&v| v == 0.0).count() as f64 / n as f64;
    assert!((dropped - 0.25).abs() < 0.005, "{dropped}");
    assert!(a.iter().zip(&x).all(|(&a, &x)| a == 0.0 || a == x * (1.0 / 0.75)));
    // the same seed gives the same mask (the backward pass), another seed another one
    ops.dropout(&dx, &mut y, 0.25, 7).unwrap();
    assert_eq!(y.download().unwrap(), a);
    ops.dropout(&dx, &mut y, 0.25, 8).unwrap();
    let b = y.download().unwrap();
    let same = a.iter().zip(&b).filter(|(p, q)| (**p == 0.0) == (**q == 0.0)).count() as f64 / n as f64;
    assert!(same < 0.7, "{same}");
    let mut z = up(&ops, &x);
    ops.dropout_in_place(&mut z, 0.25, 7).unwrap();
    assert_eq!(z.download().unwrap(), a);
    assert!(matches!(ops.dropout_in_place(&mut z, 1.0, 7), Err(Error::Config(_))));
    for p in [1.0, -0.1, f32::NAN] {
        assert!(matches!(ops.dropout(&dx, &mut y, p, 1), Err(Error::Config(_))));
    }
}

// ------------------------------------------------------------------ embedding

#[test]
fn embedding_matches_index_select_bit_for_bit() {
    let Some(ops) = ops() else { return };
    let (vocab, d) = (50, 24);
    let ids: Vec<usize> = (0..300).map(|i| (i * 7 + i / 5) % 37).collect();
    let table = rand(vocab * d, 1);
    let dout = rand(ids.len() * d, 2);
    let tv = Var::param(Tensor::new([vocab, d], table.clone()).unwrap());
    let rows = tv.index_select(&ids).unwrap();
    rows.backward_with(Tensor::new([ids.len(), d], dout.clone()).unwrap()).unwrap();

    let tokens = ops.tokens(&ids, vocab).unwrap();
    assert_eq!((tokens.len(), tokens.vocab()), (300, 50));
    assert!(!tokens.is_empty());
    let mut out = ops.device().alloc::<f32>(ids.len() * d).unwrap();
    ops.embedding(&up(&ops, &table), &tokens, &mut out, d).unwrap();
    assert_eq!(out.download().unwrap(), rows.value().as_slice());
    let mut dtable = ops.device().alloc::<f32>(vocab * d).unwrap();
    ops.embedding_backward(&up(&ops, &dout), &tokens, &mut dtable, d).unwrap();
    assert_eq!(dtable.download().unwrap(), tv.grad().unwrap().as_slice());
    // it accumulates
    ops.embedding_backward(&up(&ops, &dout), &tokens, &mut dtable, d).unwrap();
    let twice: Vec<f32> = tv.grad().unwrap().as_slice().iter().map(|g| g + g).collect();
    assert_eq!(dtable.download().unwrap(), twice);

    assert!(matches!(ops.tokens(&[1, 50], 50), Err(Error::Config(_))));
    assert!(matches!(ops.tokens(&[], 50), Err(Error::Config(_))));
    assert!(matches!(ops.embedding(&up(&ops, &table), &tokens, &mut out, d + 1), Err(Error::Config(_))));
}

// ------------------------------------------------------------------ RMSNorm

#[test]
fn rms_norm_matches_rust_grad() {
    let Some(ops) = ops() else { return };
    // one-pass kernel (d a multiple of 4 up to 1024: 96, 512, 64, 1000, 576) and the per-row
    // kernels (7, 2048)
    for (rows, d) in [(37, 96), (1, 7), (130, 512), (5000, 64), (3, 1000), (40, 2048), (300, 576)] {
        let x = rand(rows * d, 1);
        let w: Vec<f32> = rand(d, 2).iter().map(|v| 1.0 + 0.5 * v).collect();
        let dy = rand(rows * d, 3);
        let dw0 = rand(d, 4);
        let eps = 1e-5;
        let (xv, wv) = (var(&[rows, d], &x), var(&[d], &w));
        let y = xv.rms_norm(&wv, eps as f64).unwrap();
        y.backward_with(Tensor::new([rows, d], f64s(&dy)).unwrap()).unwrap();

        let (dx_, dw_) = (up(&ops, &x), up(&ops, &w));
        let (mut out, mut rstd) = (ops.device().alloc::<f32>(rows * d).unwrap(), ops.device().alloc::<f32>(rows).unwrap());
        ops.rms_norm(&dx_, &dw_, &mut out, &mut rstd, eps).unwrap();
        assert!(rel_err(&out.download().unwrap(), y.value().as_slice()) < 1e-6, "{rows}×{d}");
        let (mut gx, mut gw) = (ops.device().alloc::<f32>(rows * d).unwrap(), up(&ops, &dw0));
        ops.rms_norm_backward(&dx_, &dw_, &rstd, &up(&ops, &dy), &mut gx, &mut gw).unwrap();
        assert!(rel_err(&gx.download().unwrap(), &grad(&xv)) < 1e-5, "{rows}×{d}");
        let expected: Vec<f64> = grad(&wv).iter().zip(&dw0).map(|(g, &w0)| g + w0 as f64).collect();
        assert!(rel_err(&gw.download().unwrap(), &expected) < 1e-6, "{rows}×{d}");
        // the accumulating form equals a separate add_assign, bit for bit
        let acc0 = rand(rows * d, 5);
        let (mut added, mut gw2) = (up(&ops, &acc0), up(&ops, &dw0));
        ops.rms_norm_backward_add(&dx_, &dw_, &rstd, &up(&ops, &dy), &mut added, &mut gw2).unwrap();
        let mut separate = up(&ops, &acc0);
        ops.add_assign(&mut separate, &gx).unwrap();
        assert_eq!(added.download().unwrap(), separate.download().unwrap(), "{rows}×{d}");
        assert_eq!(gw2.download().unwrap(), gw.download().unwrap(), "{rows}×{d}");
    }
    let (x, w) = (up(&ops, &rand(10, 1)), up(&ops, &rand(3, 2)));
    let (mut y, mut r) = (ops.device().alloc::<f32>(10).unwrap(), ops.device().alloc::<f32>(3).unwrap());
    assert!(matches!(ops.rms_norm(&x, &w, &mut y, &mut r, 1e-5), Err(Error::Config(_))));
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
    let x = rand(120, 1);
    let mut y = ops.device().alloc::<f32>(120).unwrap();
    ops.permute_heads(&up(&ops, &x), &mut y, dims, true).unwrap();
    assert_eq!(y.download().unwrap(), to_heads(&x, dims));
    let mut back = ops.device().alloc::<f32>(120).unwrap();
    ops.permute_heads(&y, &mut back, dims, false).unwrap();
    assert_eq!(back.download().unwrap(), x);
    assert!(matches!(ops.permute_heads(&y, &mut back, [2, 5, 3, 5], true), Err(Error::Config(_))));
}

#[test]
fn rope_matches_rust_grad() {
    let Some(ops) = ops() else { return };
    let dims @ [b, t, h, hd] = [2, 5, 3, 8];
    let (positions, offset) = (12, 4);
    let x = rand(b * t * h * hd, 1);
    let g = rand(b * t * h * hd, 2);
    let rope64 = Rope::<f64>::new(hd, positions, 10_000.0).unwrap();
    let rope32 = Rope::<f32>::new(hd, positions, 10_000.0).unwrap();
    let xv = var(&[b, h, t, hd], &to_heads(&x, dims));
    let y = rope64.forward(&xv, offset).unwrap();
    y.backward_with(Tensor::new([b, h, t, hd], f64s(&to_heads(&g, dims))).unwrap()).unwrap();

    let tables = ops.rope_tables(rope32.cos().as_slice(), rope32.sin().as_slice(), hd / 2).unwrap();
    assert_eq!((tables.half(), tables.positions()), (hd / 2, positions));
    let mut dx = up(&ops, &x);
    ops.rope(&mut dx, &tables, dims, offset, false).unwrap();
    assert!(rel_err(&to_heads(&dx.download().unwrap(), dims), y.value().as_slice()) < 1e-6);
    let mut dg = up(&ops, &g);
    ops.rope(&mut dg, &tables, dims, offset, true).unwrap();
    assert!(rel_err(&to_heads(&dg.download().unwrap(), dims), &grad(&xv)) < 1e-6);

    assert!(matches!(ops.rope(&mut dx, &tables, dims, positions - t + 1, false), Err(Error::Config(_))));
    assert!(matches!(ops.rope(&mut dx, &tables, [b, t, h * 2, hd / 2], 0, false), Err(Error::Config(_))));
    assert!(matches!(ops.rope_tables(&[1.0; 6], &[1.0; 6], 4), Err(Error::Config(_))));
    assert!(matches!(ops.rope_tables(&[1.0; 8], &[1.0; 4], 4), Err(Error::Config(_))));
}

// ------------------------------------------------------------------ attention softmax

#[test]
fn causal_softmax_matches_rust_grad() {
    let Some(ops) = ops() else { return };
    for (n, t) in [(3, 7), (2, 130), (1, 1)] {
        let scale = 0.35f32;
        let s: Vec<f32> = rand(n * t * t, 1).iter().map(|v| v * 8.0).collect();
        let dp = rand(n * t * t, 2);
        let sv = var(&[n, t, t], &s);
        let p = sv.scale(scale as f64).masked_fill(&causal_mask(t).unwrap(), f64::NEG_INFINITY).unwrap().softmax(2).unwrap();
        p.backward_with(Tensor::new([n, t, t], f64s(&dp)).unwrap()).unwrap();
        let mut ds = up(&ops, &s);
        ops.causal_softmax(&mut ds, t, scale).unwrap();
        let probs = ds.download().unwrap();
        assert!(rel_err(&probs, p.value().as_slice()) < 1e-6, "{n}×{t}");
        assert!(probs.iter().enumerate().all(|(i, &v)| (i % t <= (i / t) % t) || v == 0.0));
        let mut ddp = up(&ops, &dp);
        ops.softmax_backward(&ds, &mut ddp, t, scale).unwrap();
        assert!(rel_err(&ddp.download().unwrap(), &grad(&sv)) < 1e-5, "{n}×{t}");
    }
    let mut s = ops.device().alloc::<f32>(12).unwrap();
    assert!(matches!(ops.causal_softmax(&mut s, 3, 1.0), Err(Error::Config(_))));
}

// ------------------------------------------------------------------ cross-entropy

#[test]
fn cross_entropy_matches_rust_grad() {
    let Some(ops) = ops() else { return };
    let (n, v) = (37, 1000);
    let logits: Vec<f32> = rand(n * v, 1).iter().map(|x| x * 10.0).collect();
    let targets: Vec<usize> = (0..n).map(|i| (i * 131) % v).collect();
    let lv = var(&[n, v], &logits);
    let loss = rust_grad::loss::cross_entropy(&lv, &targets).unwrap();
    loss.backward().unwrap();

    let tokens = ops.tokens(&targets, v).unwrap();
    let mut dl = up(&ops, &logits);
    let mut losses = ops.device().alloc::<f32>(n).unwrap();
    ops.cross_entropy(&mut dl, &tokens, &mut losses, 1.0 / n as f32).unwrap();
    let mean: f64 = losses.download().unwrap().iter().map(|&l| l as f64).sum::<f64>() / n as f64;
    let expected = loss.value().as_slice()[0];
    assert!((mean - expected).abs() < 1e-6 * expected.abs(), "{mean} vs {expected}");
    assert!(rel_err(&dl.download().unwrap(), &grad(&lv)) < 1e-6);
    let wrong = ops.tokens(&targets, v + 1).unwrap();
    assert!(matches!(ops.cross_entropy(&mut dl, &wrong, &mut losses, 1.0), Err(Error::Config(_))));
}

/// Skipped rows: loss and gradient 0; the kept rows have the bits of the unskipped kernel,
/// and the mean over them is `rust-grad`'s `cross_entropy_ignoring`.
#[test]
fn cross_entropy_skips_ignored_targets() {
    let Some(ops) = ops() else { return };
    const SKIP: usize = usize::MAX;
    for (n, v) in [(37, 1000), (5, 3), (64, 4099)] {
        let logits: Vec<f32> = rand(n * v, 2).iter().map(|x| x * 10.0).collect();
        let full: Vec<usize> = (0..n).map(|i| (i * 131) % v).collect();
        let masked: Vec<usize> = full.iter().enumerate().map(|(i, &t)| if i % 3 == 1 { SKIP } else { t }).collect();
        let kept = masked.iter().filter(|&&t| t != SKIP).count();
        let targets = ops.targets(&masked, v, SKIP).unwrap();
        assert_eq!((targets.len(), targets.kept(), targets.vocab(), targets.is_empty()), (n, kept, v, false));
        let scale = 1.0 / kept as f32;
        let (mut dl, mut losses) = (up(&ops, &logits), ops.device().alloc::<f32>(n).unwrap());
        ops.cross_entropy(&mut dl, &targets, &mut losses, scale).unwrap();
        let (got, got_losses) = (dl.download().unwrap(), losses.download().unwrap());

        let (mut dl, mut losses) = (up(&ops, &logits), ops.device().alloc::<f32>(n).unwrap());
        let tokens = ops.tokens(&full, v).unwrap();
        assert_eq!(tokens.kept(), n);
        ops.cross_entropy(&mut dl, &tokens, &mut losses, scale).unwrap();
        let (mut want, mut want_losses) = (dl.download().unwrap(), losses.download().unwrap());
        for r in (0..n).filter(|&r| masked[r] == SKIP) {
            want[r * v..(r + 1) * v].fill(0.0);
            want_losses[r] = 0.0;
        }
        let bits = |x: &[f32]| x.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&want), "gradient {n}×{v}");
        assert_eq!(bits(&got_losses), bits(&want_losses), "losses {n}×{v}");

        let lv = var(&[n, v], &logits);
        let loss = rust_grad::loss::cross_entropy_ignoring(&lv, &masked, SKIP).unwrap();
        loss.backward().unwrap();
        let mean = got_losses.iter().map(|&l| l as f64).sum::<f64>() / kept as f64;
        let expected = loss.value().as_slice()[0];
        assert!((mean - expected).abs() < 1e-6 * expected.abs(), "{n}×{v}: {mean} vs {expected}");
        assert!(rel_err(&got, &grad(&lv)) < 1e-6, "{n}×{v}");
    }
    // refilling, every row skipped, bad arguments, targets refused by the embedding
    let mut t = ops.targets(&[1, SKIP], 4, SKIP).unwrap();
    ops.refill_targets(&mut t, &[SKIP, SKIP], SKIP).unwrap();
    assert_eq!(t.kept(), 0);
    let (mut dl, mut losses) = (up(&ops, &rand(8, 3)), up(&ops, &[7.0, 7.0]));
    ops.cross_entropy(&mut dl, &t, &mut losses, 1.0).unwrap();
    assert!(dl.download().unwrap().iter().chain(&losses.download().unwrap()).all(|&x| x == 0.0));
    let config = |r: Result<(), Error>| assert!(matches!(r, Err(Error::Config(_))), "{r:?}");
    config(ops.refill_targets(&mut t, &[1], SKIP));
    config(ops.refill_targets(&mut t, &[1, 4], SKIP));
    config(ops.targets(&[], 4, SKIP).map(|_| ()));
    config(ops.targets(&[4], 4, SKIP).map(|_| ()));
    let unmasked = ops.targets(&[1, 2], 4, SKIP).unwrap();
    assert_eq!(unmasked.kept(), 2);
    let (table, mut out) = (up(&ops, &rand(4 * 3, 4)), ops.device().alloc::<f32>(2 * 3).unwrap());
    config(ops.embedding(&table, &unmasked, &mut out, 3));
    let mut dtable = ops.device().alloc::<f32>(4 * 3).unwrap();
    config(ops.embedding_backward(&out, &unmasked, &mut dtable, 3));
}

// ------------------------------------------------------------------ optimiser

#[test]
fn adamw_matches_rust_grad_bit_for_bit() {
    let Some(ops) = ops() else { return };
    let n = 1000;
    let p0 = rand(n, 1);
    let param = Var::param(Tensor::new([n], p0.clone()).unwrap());
    let (lr, wd) = (3e-3f32, 0.1f32);
    let mut opt = AdamW::new(vec![param.clone()], lr).unwrap().with_weight_decay(wd).unwrap();
    let mut p = up(&ops, &p0);
    let (mut m, mut v) = (ops.device().alloc::<f32>(n).unwrap(), ops.device().alloc::<f32>(n).unwrap());
    for step in 1..=5 {
        let g: Vec<f32> = rand(n, 10 + step as u64).iter().map(|x| x * 0.1).collect();
        param.set_grad(Some(Tensor::new([n], g.clone()).unwrap())).unwrap();
        opt.step().unwrap();
        ops.adamw(&mut p, &up(&ops, &g), &mut m, &mut v, AdamWStep::new(lr, wd, step)).unwrap();
        let (gpu, cpu) = (p.download().unwrap(), param.value().as_slice().to_vec());
        assert!(gpu.iter().zip(&cpu).all(|(a, b)| a.to_bits() == b.to_bits()), "step {step}");
    }
    assert!(matches!(ops.adamw(&mut p, &m, &mut v.clone_for_test(&ops), &mut m.clone_for_test(&ops), AdamWStep::new(lr, wd, 0)), Err(Error::Config(_))));
}

trait CloneForTest {
    fn clone_for_test(&self, ops: &Ops) -> DeviceBuffer<f32>;
}

impl CloneForTest for DeviceBuffer<f32> {
    fn clone_for_test(&self, ops: &Ops) -> DeviceBuffer<f32> {
        up(ops, &self.download().unwrap())
    }
}

#[test]
fn sum_squares_of_many_buffers() {
    let Some(ops) = ops() else { return };
    let xs: Vec<Vec<f32>> = [1, 255, 256, 257, 100_000].iter().enumerate().map(|(i, &n)| rand(n, i as u64)).collect();
    let bufs: Vec<DeviceBuffer<f32>> = xs.iter().map(|x| up(&ops, x)).collect();
    let got = ops.sum_squares(&bufs.iter().collect::<Vec<_>>()).unwrap();
    let expected: f64 = xs.iter().flatten().map(|&v| v as f64 * v as f64).sum();
    assert!((got - expected).abs() < 1e-12 * expected, "{got} vs {expected}");
    assert_eq!(ops.sum_squares(&[]).unwrap(), 0.0);
}

// ------------------------------------------------------------------ fused attention

fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The dropout kernel's factor for element `i` (0 or 1 / (1 − p)).
fn keep(seed: u64, p: f32, i: u64) -> f64 {
    let u = (splitmix64(seed ^ splitmix64(i)) >> 40) as f32 * (1.0 / 16_777_216.0);
    if u < p { 0.0 } else { (1.0 / (1.0 - p)) as f64 }
}

struct AttentionReference {
    o: Vec<f64>,
    lse: Vec<f64>,
    dq: Vec<f64>,
    dk: Vec<f64>,
    dv: Vec<f64>,
}

/// Causal attention with dropout and its gradients, in f64 (heads [bh, t, hd]).
#[allow(clippy::too_many_arguments)]
fn attention_reference(q: &[f32], k: &[f32], v: &[f32], d_o: &[f32], bh: usize, t: usize, hd: usize, scale: f64, p: f32, seed: u64) -> AttentionReference {
    let n = bh * t * hd;
    let mut r = AttentionReference { o: vec![0.0; n], lse: vec![0.0; bh * t], dq: vec![0.0; n], dk: vec![0.0; n], dv: vec![0.0; n] };
    let at = |x: &[f32], b: usize, i: usize, d: usize| x[(b * t + i) * hd + d] as f64;
    for b in 0..bh {
        for i in 0..t {
            let s: Vec<f64> = (0..=i).map(|j| scale * (0..hd).map(|d| at(q, b, i, d) * at(k, b, j, d)).sum::<f64>()).collect();
            let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = s.iter().map(|x| (x - m).exp()).sum();
            r.lse[b * t + i] = m + sum.ln();
            let pr: Vec<f64> = s.iter().map(|x| (x - m).exp() / sum).collect();
            let z: Vec<f64> = (0..=i).map(|j| keep(seed, p, ((b * t + i) * t + j) as u64)).collect();
            // dP̃ = dO · Vᵀ, dP = Z ∘ dP̃, delta = Σ P·dP, dS = P ∘ (dP − delta)
            let dpt: Vec<f64> = (0..=i).map(|j| (0..hd).map(|d| at(d_o, b, i, d) * at(v, b, j, d)).sum::<f64>()).collect();
            let delta: f64 = (0..=i).map(|j| pr[j] * z[j] * dpt[j]).sum();
            for j in 0..=i {
                let ds = pr[j] * (z[j] * dpt[j] - delta);
                for d in 0..hd {
                    r.o[(b * t + i) * hd + d] += pr[j] * z[j] * at(v, b, j, d);
                    r.dv[(b * t + j) * hd + d] += pr[j] * z[j] * at(d_o, b, i, d);
                    r.dq[(b * t + i) * hd + d] += scale * ds * at(k, b, j, d);
                    r.dk[(b * t + j) * hd + d] += scale * ds * at(q, b, i, d);
                }
            }
        }
    }
    r
}

#[test]
fn flash_attention_matches_the_reference() {
    let Some(ops) = ops() else { return };
    if !ops.has_flash_attention() {
        eprintln!("skipped on {}: fused attention (attention.cu) needs sm_80+", ops.device().info().sm());
        return;
    }
    let hd = rust_cuda::FLASH_HEAD_DIM;
    // [b, t, h]: several heads interleaved, partial tiles, one token
    for ([b, t, h], p, seed) in [([1, 150, 3], 0.0f32, 1u64), ([2, 128, 1], 0.2, 7), ([1, 1, 1], 0.0, 3), ([2, 65, 2], 0.1, 9)] {
        let n = b * t * h * hd;
        let dims = [b, t, h, hd];
        // inputs in the model's [b, t, h, hd] layout; the reference works on heads
        let (q, k, v, d_o) = (rand(n, seed), rand(n, seed + 1), rand(n, seed + 2), rand(n, seed + 3));
        let scale = 1.0 / (hd as f32).sqrt();
        let heads = |x: &[f32]| to_heads(x, dims);
        let r = attention_reference(&heads(&q), &heads(&k), &heads(&v), &heads(&d_o), b * h, t, hd, scale as f64, p, seed);
        let (gq_in, gk_in, gv_in) = (up(&ops, &q), up(&ops, &k), up(&ops, &v));
        let dev = ops.device();
        let (mut o, mut lse, mut delta) = (dev.alloc(n).unwrap(), dev.alloc(b * h * t).unwrap(), dev.alloc(b * h * t).unwrap());
        ops.flash_attention(&gq_in, &gk_in, &gv_in, &mut o, &mut lse, [b, t, h], scale, p, seed).unwrap();
        let (mut gq, mut gk, mut gv) = (dev.alloc(n).unwrap(), dev.alloc(n).unwrap(), dev.alloc(n).unwrap());
        ops.flash_attention_backward(&gq_in, &gk_in, &gv_in, &o, &up(&ops, &d_o), &lse, &mut delta, [&mut gq, &mut gk, &mut gv], [b, t, h], scale, p, seed, None).unwrap();
        // bf16 operands: about 2⁻⁸ relative (relative to at least 1: with t = 1, dq and dk are 0)
        let check = |name: &str, gpu: Vec<f32>, reference: &[f64], tol: f64| {
            let scale = reference.iter().fold(1.0f64, |m, r| m.max(r.abs()));
            let e = gpu.iter().zip(reference).map(|(&g, r)| (g as f64 - r).abs()).fold(0.0, f64::max) / scale;
            assert!(e < tol, "{name} ([b, t, h] = {:?}, p {p}): error {e:e}", [b, t, h]);
        };
        let down = |x: &DeviceBuffer<f32>| heads(&x.download().unwrap());
        check("o", down(&o), &r.o, 1e-2);
        check("lse", lse.download().unwrap(), &r.lse, 1e-2);
        check("dq", down(&gq), &r.dq, 2e-2);
        check("dk", down(&gk), &r.dk, 2e-2);
        check("dv", down(&gv), &r.dv, 1e-2);
        // deterministic
        let mut o2 = dev.alloc(n).unwrap();
        ops.flash_attention(&gq_in, &gk_in, &gv_in, &mut o2, &mut lse, [b, t, h], scale, p, seed).unwrap();
        assert_eq!(o.download().unwrap(), o2.download().unwrap());
        // the inverse RoPE fused into the dq/dk writes has the bits of a separate one
        let rope = Rope::<f32>::new(hd, t + 3, 10_000.0).unwrap();
        let tables = ops.rope_tables(rope.cos().as_slice(), rope.sin().as_slice(), hd / 2).unwrap();
        let (mut rq, mut rk, mut rv) = (dev.alloc(n).unwrap(), dev.alloc(n).unwrap(), dev.alloc(n).unwrap());
        ops.flash_attention_backward(&gq_in, &gk_in, &gv_in, &o, &up(&ops, &d_o), &lse, &mut delta, [&mut rq, &mut rk, &mut rv], [b, t, h], scale, p, seed, Some(&tables)).unwrap();
        ops.rope(&mut gq, &tables, dims, 0, true).unwrap();
        ops.rope(&mut gk, &tables, dims, 0, true).unwrap();
        assert_eq!(rq.download().unwrap(), gq.download().unwrap(), "rotated dq");
        assert_eq!(rk.download().unwrap(), gk.download().unwrap(), "rotated dk");
        assert_eq!(rv.download().unwrap(), gv.download().unwrap(), "dv");
        let short = ops.rope_tables(&rope.cos().as_slice()[..(t - 1).max(1) * hd / 2], &rope.sin().as_slice()[..(t - 1).max(1) * hd / 2], hd / 2).unwrap();
        if t > 1 {
            let r = ops.flash_attention_backward(&gq_in, &gk_in, &gv_in, &o, &up(&ops, &d_o), &lse, &mut delta, [&mut rq, &mut rk, &mut rv], [b, t, h], scale, p, seed, Some(&short));
            assert!(matches!(r, Err(Error::Config(_))));
        }
    }
}

#[test]
fn flash_attention_rejects_bad_arguments() {
    let Some(ops) = ops() else { return };
    let dev = ops.device();
    let x = dev.alloc::<f32>(2 * 64).unwrap();
    let mut o = dev.alloc::<f32>(2 * 64).unwrap();
    let mut lse = dev.alloc::<f32>(2).unwrap();
    if !ops.has_flash_attention() {
        assert!(matches!(ops.flash_attention(&x, &x, &x, &mut o, &mut lse, [1, 2, 1], 1.0, 0.0, 0), Err(Error::Config(_))));
        return;
    }
    ops.flash_attention(&x, &x, &x, &mut o, &mut lse, [1, 2, 1], 1.0, 0.0, 0).unwrap();
    ops.flash_attention(&x, &x, &x, &mut o, &mut lse, [1, 1, 2], 1.0, 0.0, 0).unwrap();
    let bad = |r: rust_cuda::Result<()>| matches!(r, Err(Error::Config(_)));
    let mut o2 = dev.alloc::<f32>(2 * 64).unwrap();
    assert!(bad(ops.flash_attention(&x, &x, &x, &mut o2, &mut lse, [1, 3, 1], 1.0, 0.0, 0))); // t
    let mut lse3 = dev.alloc::<f32>(3).unwrap();
    assert!(bad(ops.flash_attention(&x, &x, &x, &mut o2, &mut lse3, [1, 2, 1], 1.0, 0.0, 0))); // lse
    assert!(bad(ops.flash_attention(&x, &x, &x, &mut o2, &mut lse, [1, 2, 1], 1.0, 1.0, 0))); // p
    assert!(bad(ops.flash_attention(&x, &x, &x, &mut o2, &mut lse, [0, 2, 1], 1.0, 0.0, 0)));
}

// ------------------------------------------------------------------ mixture of experts

/// Routing, dispatch and combination (stage A3.2) against host references: the CPU's
/// `top_k` and softmax, `rust-grad` for the router's backward pass.
/// The router's own kernels (the bf16 path): logits, weight gradient, the scatter fused with
/// the input gradient, and the load-balancing factors, against f64 references; more than 16
/// experts and widths that are not multiples of 32 included.
#[test]
fn moe_router_kernels_match_the_reference() {
    let Some(ops) = ops() else { return };
    let dev = ops.device();
    for (n, e, k, d) in [(300, 8, 2, 64), (77, 20, 3, 40), (5, 3, 1, 8)] {
        let x = rand(n * d, 1 + n as u64);
        let r = rand(d * e, 2);
        let mut logits = dev.alloc::<f32>(n * e).unwrap();
        ops.moe_router_logits(&up(&ops, &x), &up(&ops, &r), d, &mut logits).unwrap();
        let mut want = vec![0.0f64; n * e];
        for t in 0..n {
            for j in 0..e {
                want[t * e + j] = (0..d).map(|c| x[t * d + c] as f64 * r[c * e + j] as f64).sum();
            }
        }
        assert!(rel_err(&logits.download().unwrap(), &want) < 1e-6, "logits {n} {e} {d}");
        // gradient of the weights, accumulated
        let dl = rand(n * e, 3);
        let g0 = rand(d * e, 4);
        let mut grad = up(&ops, &g0);
        ops.moe_router_weight_grad(&up(&ops, &x), &up(&ops, &dl), d, &mut grad).unwrap();
        let mut want = f64s(&g0);
        for c in 0..d {
            for j in 0..e {
                want[c * e + j] += (0..n).map(|t| x[t * d + c] as f64 * dl[t * e + j] as f64).sum::<f64>();
            }
        }
        assert!(rel_err(&grad.download().unwrap(), &want) < 1e-6, "weight gradient {n} {e} {d}");
        // scatter + input gradient = moe_scatter on top of dl · Rᵀ
        let mut probs = up(&ops, &rand(n * e, 5));
        let mut routing = ops.moe_routing(n, e, k).unwrap();
        ops.moe_route(&mut probs, &mut routing).unwrap();
        let dxg = rand(n * k * d, 6);
        let mut dx = dev.alloc::<f32>(n * d).unwrap();
        ops.moe_scatter_router(&up(&ops, &dxg), d, &routing, &up(&ops, &dl), &up(&ops, &r), &mut dx).unwrap();
        let mut scattered = dev.alloc::<f32>(n * d).unwrap();
        ops.moe_scatter(&up(&ops, &dxg), d, &routing, &mut scattered, false).unwrap();
        let scattered = scattered.download().unwrap();
        let want: Vec<f64> = (0..n * d).map(|i| (0..e).map(|j| dl[i / d * e + j] as f64 * r[i % d * e + j] as f64).sum::<f64>() + scattered[i] as f64).collect();
        assert!(rel_err(&dx.download().unwrap(), &want) < 1e-6, "scatter {n} {e} {d}");
        // load-balancing factors: the host formula's bits
        let mut aux = dev.alloc::<f32>(e).unwrap();
        ops.moe_aux(&routing, 0.37, &mut aux).unwrap();
        let want: Vec<f32> = routing.counts().unwrap().iter().map(|&c| (0.37 * c as f64 / (n * k) as f64) as f32).collect();
        assert_eq!(aux.download().unwrap(), want);
        // mismatched shapes
        let mut wrong = dev.alloc::<f32>(n * e + 1).unwrap();
        assert!(matches!(ops.moe_router_logits(&up(&ops, &x), &up(&ops, &r), d, &mut wrong), Err(Error::Config(_))));
        assert!(matches!(ops.moe_router_weight_grad(&up(&ops, &x), &wrong, d, &mut grad), Err(Error::Config(_))));
        assert!(matches!(ops.moe_scatter_router(&up(&ops, &dxg), d, &routing, &wrong, &up(&ops, &r), &mut dx), Err(Error::Config(_))));
        assert!(matches!(ops.moe_aux(&routing, 1.0, &mut wrong), Err(Error::Config(_))));
    }
    let routing = ops.moe_routing(4, 2, 1).unwrap();
    let mut aux = dev.alloc::<f32>(2).unwrap();
    assert!(matches!(ops.moe_aux(&routing, 1.0, &mut aux), Err(Error::Config(_))), "not routed");
}

#[test]
fn moe_ops_match_the_cpu() {
    let Some(ops) = ops() else { return };
    for (n, e, k, d) in [(37, 4, 2, 24), (300, 8, 2, 70), (5, 3, 1, 8), (64, 5, 5, 16)] {
        let logits = rand(n * e, 1 + n as u64);
        let mut probs = up(&ops, &logits);
        let mut routing = ops.moe_routing(n, e, k).unwrap();
        assert_eq!(routing.counts().unwrap(), vec![0; e]);
        ops.moe_route(&mut probs, &mut routing).unwrap();
        let p = probs.download().unwrap();
        // softmax and top-k as the CPU layer computes them
        let lv = var(&[n, e], &logits);
        let pv = lv.softmax(1).unwrap();
        assert!(rel_err(&p, pv.value().as_slice()) < 1e-6);
        let (chosen, weights) = (routing.chosen().unwrap(), routing.weights().unwrap());
        let mut counts = vec![0; e];
        let mut want_w = Vec::new();
        for r in 0..n {
            let row = &p[r * e..][..e];
            let top = rust_gpt::transformer::top_k(row, k);
            assert_eq!(chosen[r * k..][..k].iter().map(|&c| c as usize).collect::<Vec<_>>(), top, "token {r}");
            let s: f64 = top.iter().map(|&x| row[x] as f64).sum();
            want_w.extend(top.iter().map(|&x| row[x] as f64 / s));
            top.iter().for_each(|&x| counts[x] += 1);
        }
        assert!(rel_err(&weights, &want_w) < 1e-6);
        assert_eq!(routing.counts().unwrap(), counts);
        let blocks = routing.blocks().unwrap();
        assert_eq!(blocks.last().map(|b| b.0 + b.1), Some(n * k));
        // the grouped rows: by expert, tokens ascending
        let mut grouped = Vec::new(); // (token, slot)
        for x in 0..e {
            grouped.extend(chosen.iter().enumerate().filter(|(_, c)| **c as usize == x).map(|(s, _)| (s / k, s)));
        }
        let x = rand(n * d, 7);
        let mut xg = ops.device().alloc::<f32>(n * k * d).unwrap();
        ops.moe_gather(&up(&ops, &x), d, &routing, &mut xg).unwrap();
        let want: Vec<f32> = grouped.iter().flat_map(|&(r, _)| x[r * d..][..d].to_vec()).collect();
        assert_eq!(xg.download().unwrap(), want);
        // combine: Σ w·yg in ascending expert order
        let yg = rand(n * k * d, 8);
        let mut out = ops.device().alloc::<f32>(n * d).unwrap();
        ops.moe_combine(&up(&ops, &yg), d, &routing, &mut out).unwrap();
        let mut want = vec![0.0f64; n * d];
        for (pos, &(r, s)) in grouped.iter().enumerate() {
            for c in 0..d {
                want[r * d + c] += weights[s] as f64 * yg[pos * d + c] as f64;
            }
        }
        assert!(rel_err(&out.download().unwrap(), &want) < 1e-6);
        // combine backward
        let dout = rand(n * d, 9);
        let (mut dyg, mut dw) = (ops.device().alloc::<f32>(n * k * d).unwrap(), ops.device().alloc::<f32>(n * k).unwrap());
        ops.moe_combine_backward(&up(&ops, &dout), &up(&ops, &yg), d, &routing, &mut dyg, &mut dw).unwrap();
        let mut want_dyg = vec![0.0f64; n * k * d];
        let mut want_dw = vec![0.0f64; n * k];
        for (pos, &(r, s)) in grouped.iter().enumerate() {
            for c in 0..d {
                want_dyg[pos * d + c] = weights[s] as f64 * dout[r * d + c] as f64;
                want_dw[s] += dout[r * d + c] as f64 * yg[pos * d + c] as f64;
            }
        }
        assert!(rel_err(&dyg.download().unwrap(), &want_dyg) < 1e-6);
        assert!(rel_err(&dw.download().unwrap(), &want_dw) < 1e-5);
        // bf16 (the fast path): gather copies bf16 rows; the backward pass of combine on a bf16
        // gradient gives the f32 run's dw on the same values, and its dyg rounded once
        let to16 = |v: &[f32]| v.iter().map(|&x| Bf16::from_f32(x)).collect::<Vec<_>>();
        let mut xg16 = ops.device().alloc::<Bf16>(n * k * d).unwrap();
        ops.moe_gather(&ops.device().upload(&to16(&x)).unwrap(), d, &routing, &mut xg16).unwrap();
        assert_eq!(xg16.download().unwrap(), to16(&xg.download().unwrap()));
        let dout_r: Vec<f32> = dout.iter().map(|&v| Bf16::from_f32(v).to_f32()).collect();
        ops.moe_combine_backward(&up(&ops, &dout_r), &up(&ops, &yg), d, &routing, &mut dyg, &mut dw).unwrap();
        let (mut dyg16, mut dw16) = (ops.device().alloc::<Bf16>(n * k * d).unwrap(), ops.device().alloc::<f32>(n * k).unwrap());
        ops.moe_combine_backward(&ops.device().upload(&to16(&dout)).unwrap(), &up(&ops, &yg), d, &routing, &mut dyg16, &mut dw16).unwrap();
        assert_eq!(dyg16.download().unwrap(), to16(&dyg.download().unwrap()));
        assert_eq!(dw16.download().unwrap(), dw.download().unwrap());
        // scatter (the backward pass of gather), written and accumulated
        let dxg = rand(n * k * d, 10);
        let base = rand(n * d, 11);
        let mut dx = up(&ops, &base);
        ops.moe_scatter(&up(&ops, &dxg), d, &routing, &mut dx, true).unwrap();
        let mut want: Vec<f64> = f64s(&base);
        for (pos, &(r, _)) in grouped.iter().enumerate() {
            for c in 0..d {
                want[r * d + c] += dxg[pos * d + c] as f64;
            }
        }
        assert!(rel_err(&dx.download().unwrap(), &want) < 1e-6);
        ops.moe_scatter(&up(&ops, &dxg), d, &routing, &mut dx, false).unwrap();
        let plain: Vec<f64> = want.iter().zip(&base).map(|(w, &b)| w - b as f64).collect();
        assert!(rel_err(&dx.download().unwrap(), &plain) < 1e-6);
        // router backward: d/dlogits of Σ w·dw + Σ p·aux, through rust-grad
        let dw_up = rand(n * k, 12);
        let aux = rand(e, 13);
        let mut dlogits = ops.device().alloc::<f32>(n * e).unwrap();
        ops.moe_router_backward(&probs, &routing, &up(&ops, &dw_up), &up(&ops, &aux), &mut dlogits).unwrap();
        let flat: Vec<usize> = chosen.iter().enumerate().map(|(s, &c)| (s / k) * e + c as usize).collect();
        let sel = pv.reshape([n * e, 1]).unwrap().index_select(&flat).unwrap().reshape([n, k]).unwrap();
        let w = sel.div(&sel.sum_axis(1, true).unwrap()).unwrap();
        let c = |shape: &[usize], v: &[f32]| Var::constant(Tensor::new(shape.to_vec(), f64s(v)).unwrap());
        let loss = w.mul(&c(&[n, k], &dw_up)).unwrap().sum().unwrap().add(&pv.mul(&c(&[e], &aux)).unwrap().sum().unwrap()).unwrap();
        loss.backward().unwrap();
        let err = rel_err(&dlogits.download().unwrap(), &grad(&lv));
        assert!(err < 1e-5, "router backward {n}×{e} top-{k}: {err:e}");
    }
}

#[test]
fn moe_ops_reject_bad_arguments() {
    let Some(ops) = ops() else { return };
    for (n, e, k) in [(0, 4, 2), (4, 0, 1), (4, 4, 0), (4, 2, 3)] {
        assert!(matches!(ops.moe_routing(n, e, k), Err(Error::Config(_))), "{n} {e} {k}");
    }
    let (n, e, k, d) = (6, 3, 2, 4);
    let mut routing = ops.moe_routing(n, e, k).unwrap();
    let x = up(&ops, &rand(n * d, 1));
    let mut xg = ops.device().alloc::<f32>(n * k * d).unwrap();
    // not routed yet
    assert!(matches!(ops.moe_gather(&x, d, &routing, &mut xg), Err(Error::Config(_))));
    let mut wrong = up(&ops, &rand(n * e + 1, 2));
    assert!(matches!(ops.moe_route(&mut wrong, &mut routing), Err(Error::Config(_))));
    ops.moe_route(&mut up(&ops, &rand(n * e, 3)), &mut routing).unwrap();
    let mut short = ops.device().alloc::<f32>(n * k * d - 1).unwrap();
    assert!(matches!(ops.moe_gather(&x, d, &routing, &mut short), Err(Error::Config(_))));
    assert!(matches!(ops.moe_gather(&x, d + 1, &routing, &mut xg), Err(Error::Config(_))));
    let mut out = ops.device().alloc::<f32>(n * d).unwrap();
    assert!(matches!(ops.moe_combine(&short, d, &routing, &mut out), Err(Error::Config(_))));
    assert!(matches!(ops.moe_scatter(&short, d, &routing, &mut out, false), Err(Error::Config(_))));
    let mut dw = ops.device().alloc::<f32>(n * k).unwrap();
    assert!(matches!(ops.moe_combine_backward(&x, &short, d, &routing, &mut xg, &mut dw), Err(Error::Config(_))));
    let probs = up(&ops, &rand(n * e, 4));
    let mut dl = ops.device().alloc::<f32>(n * e).unwrap();
    assert!(matches!(ops.moe_router_backward(&probs, &routing, &dw, &x, &mut dl), Err(Error::Config(_))), "aux of the wrong length");
    assert!(format!("{routing:?}").contains("experts: 3"));
    // routing biases: one per expert
    let mut probs = up(&ops, &rand(n * e, 3));
    assert!(matches!(ops.moe_route_biased(&mut probs, Some(&up(&ops, &[0.0; 4])), &mut routing), Err(Error::Config(_))));
    let mut load = ops.device().alloc::<i32>(e + 1).unwrap();
    assert!(matches!(ops.moe_add_load(&routing, &mut load), Err(Error::Config(_))));
}

/// Routing with biases (the loss-free balancing): the experts are chosen by p + b as the CPU
/// layer chooses them, the weights stay p / Σ p; the step's load adds up the counts.
#[test]
fn biased_routing_matches_the_cpu() {
    let Some(ops) = ops() else { return };
    for (n, e, k) in [(200, 8, 2), (37, 4, 1), (64, 5, 3)] {
        let logits = rand(n * e, 21 + n as u64);
        let bias: Vec<f32> = rand(e, 22).iter().map(|v| v * 0.3).collect();
        let mut probs = up(&ops, &logits);
        let mut routing = ops.moe_routing(n, e, k).unwrap();
        ops.moe_route_biased(&mut probs, Some(&up(&ops, &bias)), &mut routing).unwrap();
        let p = probs.download().unwrap();
        let (chosen, weights) = (routing.chosen().unwrap(), routing.weights().unwrap());
        let mut unbiased = up(&ops, &logits);
        let mut plain = ops.moe_routing(n, e, k).unwrap();
        ops.moe_route(&mut unbiased, &mut plain).unwrap();
        assert_ne!(plain.chosen().unwrap(), chosen, "the biases change some choices");
        let mut counts = vec![0usize; e];
        for r in 0..n {
            let row = &p[r * e..][..e];
            let top = rust_gpt::transformer::top_k_biased(row, &bias, k);
            assert_eq!(chosen[r * k..][..k].iter().map(|&c| c as usize).collect::<Vec<_>>(), top, "token {r}");
            let s: f32 = top.iter().map(|&x| row[x]).sum();
            for (j, &x) in top.iter().enumerate() {
                assert!((weights[r * k + j] - row[x] / s).abs() < 1e-6);
                counts[x] += 1;
            }
        }
        assert_eq!(routing.counts().unwrap(), counts);
        // zero biases route as no biases
        let mut zero = ops.moe_routing(n, e, k).unwrap();
        ops.moe_route_biased(&mut up(&ops, &logits), Some(&up(&ops, &vec![0.0; e])), &mut zero).unwrap();
        assert_eq!(zero.chosen().unwrap(), plain.chosen().unwrap());
        assert_eq!(zero.weights().unwrap(), plain.weights().unwrap());
        // the step's load
        let mut load = ops.device().alloc::<i32>(e).unwrap();
        ops.moe_add_load(&routing, &mut load).unwrap();
        ops.moe_add_load(&plain, &mut load).unwrap();
        let want: Vec<i32> = counts.iter().zip(plain.counts().unwrap()).map(|(a, b)| (a + b) as i32).collect();
        assert_eq!(load.download().unwrap(), want);
    }
}
