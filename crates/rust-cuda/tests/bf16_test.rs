//! The bf16 path (stage G7): bf16 operands copied with cp.async (`Ops::gemm_bf16`) and bf16
//! activations (RMSNorm, dropout, cross-entropy, fused attention). Each bf16 kernel computes
//! what its f32 counterpart computes on the same rounded inputs, so the results are checked
//! bit for bit: f32 outputs equal the f32 kernel's, bf16 outputs equal its values rounded.
//! Each test asks for the kernel module it runs (`Needs`): the bf16 RMSNorm, dropout and
//! cross-entropy of `ops.cu` run everywhere; the bf16 GEMMs and conversions (`gemm_bf16.cu`)
//! and the fused attention (`attention.cu`) need compute capability 8.0 and skip, saying why,
//! below it (also with `RUST_CUDA_REQUIRED=1`, which only makes a missing CUDA fail).

use rust_cuda::{Bf16, Device, DeviceBuffer, Epilogue, Error, Gemm, Ops, Output, RmsBackward};
use rust_grad::nn::Rope;
use rust_math::Rng;
use std::sync::OnceLock;

/// The kernel module a test runs, and so the oldest device it runs on (`Ops::new` compiles
/// only what the device can build).
#[derive(Clone, Copy)]
enum Needs {
    /// `ops.cu`: the bf16 forms of RMSNorm, dropout and cross-entropy round with the portable
    /// `bf16_rn`, so they run on every device (a T4, sm_75, too).
    OpsCu,
    /// `gemm_bf16.cu`: bf16 `mma.sync` (m16n8k16) and `cp.async`, sm_80+. It also holds the
    /// staged bf16 GEMM (`Gemm::bf16()` on f32 operands), `to_bf16` and `to_bf16_block`.
    GemmBf16,
    /// `attention.cu`: the fused attention on bf16 `mma.sync`, sm_80+.
    Attention,
}

/// Kernels for a test that needs `needs`, or `None` (skipped, saying why). Without CUDA the
/// test fails under `RUST_CUDA_REQUIRED=1`; a device too old for `needs` always skips.
fn ops(needs: Needs) -> Option<Ops> {
    let skip = |msg: String| {
        if std::env::var("RUST_CUDA_REQUIRED").as_deref() == Ok("1") {
            panic!("{msg}");
        }
        static ONCE: OnceLock<()> = OnceLock::new();
        ONCE.get_or_init(|| eprintln!("skipped: {msg}"));
        None
    };
    match Device::new(0) {
        Ok(d) => Some(Ops::new(&d).unwrap()).filter(|ops| !lacks(ops, needs)),
        Err(Error::Unavailable(msg)) => skip(msg),
        Err(e) => panic!("{e}"),
    }
}

/// Whether the device is too old for `needs`; then it prints why (colab_t4.sh counts skipped
/// tests by this line), after checking that the entry points refuse with "... requires
/// sm_80+ (this GPU: sm_XY)".
fn lacks(ops: &Ops, needs: Needs) -> bool {
    let d = ops.device();
    let what = match needs {
        Needs::OpsCu => return false,
        Needs::GemmBf16 => "gemm_bf16.cu (bf16 mma.sync, cp.async)",
        Needs::Attention => "attention.cu (bf16 mma.sync)",
    };
    if d.info().compute_capability >= (8, 0) {
        assert!(ops.has_flash_attention());
        return false;
    }
    // below 8.0 neither module is compiled, and their entry points refuse
    assert!(!ops.has_flash_attention());
    let x = d.alloc::<f32>(8).unwrap();
    let mut y = d.alloc::<Bf16>(8).unwrap();
    let err = ops.to_bf16(&x, &mut y).unwrap_err();
    assert!(matches!(&err, Error::Config(m) if m.contains("requires sm_80+ (this GPU: sm_")), "{err}");
    eprintln!("skipped on {} ({}): {what} needs sm_80+", d.info().sm(), d.info().name);
    true
}

fn rand(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| rng.uniform(-1.0f32, 1.0).unwrap()).collect()
}

fn to16(x: &[f32]) -> Vec<Bf16> {
    x.iter().map(|&v| Bf16::from_f32(v)).collect()
}

/// `x` rounded to bf16, as f32 values.
fn rounded(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| Bf16::from_f32(v).to_f32()).collect()
}

fn bits(x: &[f32]) -> Vec<u32> {
    x.iter().map(|v| v.to_bits()).collect()
}

fn down16(x: &DeviceBuffer<Bf16>) -> Vec<f32> {
    x.download().unwrap().iter().map(|v| v.to_f32()).collect()
}

#[test]
fn bf16_conversion_rounds_to_nearest_even() {
    let cases = [
        (1.0f32, 0x3f80u16),
        (f32::from_bits(0x3f80_8000), 0x3f80), // tie, even stays
        (f32::from_bits(0x3f81_8000), 0x3f82), // tie, odd rounds up
        (f32::from_bits(0x3f80_8001), 0x3f81),
        (-2.5, 0xc020),
        (f32::INFINITY, 0x7f80),
        (f32::NEG_INFINITY, 0xff80),
        (f32::MAX, 0x7f80), // rounds to infinity
        (0.0, 0),
        (-0.0, 0x8000),
    ];
    for (x, b) in cases {
        assert_eq!(Bf16::from_f32(x), Bf16(b), "{x:e}");
    }
    assert!(Bf16::from_f32(f32::NAN).to_f32().is_nan());
    assert_eq!(Bf16(0x3f80).to_f32(), 1.0);

    // dropout without dropout is the same rounding: portable C (`bf16_rn` in ops.cu), so on
    // every device
    let Some(ops) = ops(Needs::OpsCu) else { return };
    let dev = ops.device();
    let mut x = rand(10_000, 1);
    x.extend(cases.iter().map(|c| c.0));
    x.push(f32::from_bits(1)); // subnormal
    let xd = dev.upload(&x).unwrap();
    let mut z = dev.alloc::<Bf16>(x.len()).unwrap();
    ops.dropout(&xd, &mut z, 0.0, 9).unwrap();
    assert_eq!(z.download().unwrap(), to16(&x));
    // to_bf16 (the cvt instruction) lives in gemm_bf16.cu
    if lacks(&ops, Needs::GemmBf16) {
        return;
    }
    let mut y = dev.alloc::<Bf16>(x.len()).unwrap();
    ops.to_bf16(&xd, &mut y).unwrap();
    assert_eq!(y.download().unwrap(), to16(&x));
    let mut short = dev.alloc::<Bf16>(3).unwrap();
    assert!(matches!(ops.to_bf16(&xd, &mut short), Err(Error::Config(_))));
}

/// The staged kernel on f32 inputs that are already bf16 values, against `gemm_bf16` on
/// the same values stored as bf16: an f32 C bit for bit, a bf16 C rounded from it (a bf16 C
/// is written by one unsplit pass, so after split-K only to within rounding).
fn check_operands(ops: &Ops, g: Gemm, seed: u64) {
    let dev = ops.device();
    let (ar, ac) = if g.trans_a { (g.k, g.m) } else { (g.m, g.k) };
    let (br, bc) = if g.trans_b { (g.n, g.k) } else { (g.k, g.n) };
    let a_len = (g.batch - 1) * g.stride_a + (ar - 1) * g.lda + ac;
    let b_len = (g.batch - 1) * g.stride_b + (br - 1) * g.ldb + bc;
    let c_len = (g.batch - 1) * g.stride_c + (g.m - 1) * g.ldc + g.n;
    let (a, b, c0) = (rand(a_len, seed), rand(b_len, seed + 1), rand(c_len, seed + 2));
    let (a16, b16) = (dev.upload(&to16(&a)).unwrap(), dev.upload(&to16(&b)).unwrap());
    let (ar32, br32) = (dev.upload(&rounded(&a)).unwrap(), dev.upload(&rounded(&b)).unwrap());
    let mut staged = dev.upload(&c0).unwrap();
    ops.gemm(&g.bf16(), &ar32, &br32, &mut staged).unwrap();
    let staged = staged.download().unwrap();
    let mut cp = dev.upload(&c0).unwrap();
    ops.gemm_bf16(&g, &a16, &b16, (&mut cp).into(), Epilogue::Plain).unwrap();
    assert_eq!(bits(&cp.download().unwrap()), bits(&staged), "{g:?}");
    if g.beta == 0.0 {
        let mut c16 = dev.alloc::<Bf16>(c_len).unwrap();
        ops.gemm_bf16(&g, &a16, &b16, (&mut c16).into(), Epilogue::Plain).unwrap();
        let got = c16.download().unwrap();
        let split = ops.gemm_splits(&g.bf16()) > 1;
        // only the elements of C; the gaps between rows and matrices are not written
        for p in 0..g.batch {
            for i in 0..g.m {
                let at = p * g.stride_c + i * g.ldc;
                if split {
                    for (x, y) in got[at..at + g.n].iter().zip(&staged[at..at + g.n]) {
                        assert!((x.to_f32() - y).abs() <= 1e-2 * y.abs().max(1.0), "{g:?} bf16 C after split-K");
                    }
                } else {
                    assert_eq!(got[at..at + g.n], to16(&staged[at..at + g.n])[..], "{g:?} bf16 C");
                }
            }
        }
    }
}

#[test]
fn bf16_operand_gemm_gives_the_bits_of_the_staged_kernel() {
    let Some(ops) = ops(Needs::GemmBf16) else { return };
    let mut seed = 1;
    // partial tiles in m and n, K steps of 32 with a partial last one, exact tiles
    for (m, n, k) in [(8, 8, 8), (136, 80, 40), (200, 264, 72), (256, 256, 64), (24, 512, 8)] {
        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut g = Gemm::new(m, n, k);
            if ta {
                g = g.trans_a();
            }
            if tb {
                g = g.trans_b();
            }
            check_operands(&ops, g, seed);
            check_operands(&ops, g.batched(3).scale(0.5, -1.5), seed + 10);
            seed += 100;
        }
    }
    // leading dimensions and strides (multiples of 8), a shared operand, odd ldc, split-K
    check_operands(&ops, Gemm::new(40, 24, 16).leading(24, 40, 27), 1);
    check_operands(&ops, Gemm::new(40, 24, 16).trans_a().trans_b().leading(48, 32, 30), 2);
    check_operands(&ops, Gemm::new(16, 8, 32).batched(4).strides(16 * 32, 0, 16 * 8 + 5), 3);
    let g = Gemm::new(64, 96, 4104).trans_a();
    assert!(ops.gemm_splits(&g.bf16()) > 1);
    check_operands(&ops, g.accumulate(), 8);
    check_operands(&ops, g, 9);
}

#[test]
fn bf16_operand_epilogues_give_the_bits_of_the_staged_ones() {
    let Some(ops) = ops(Needs::GemmBf16) else { return };
    let dev = ops.device();
    // fused epilogues run unsplit: shapes whose staged product is not split
    for &(m, n, k) in &[(200, 336, 72), (256, 256, 64), (128, 64, 504)] {
        let g = Gemm::new(m, n, k);
        let case = format!("{m}×{n}×{k}");
        assert_eq!(ops.gemm_splits(&g.bf16()), 1, "{case}");
        let (a, b) = (rounded(&rand(m * k, 1)), rounded(&rand(k * n, 2)));
        let (a32, b32) = (dev.upload(&a).unwrap(), dev.upload(&b).unwrap());
        let (a16, b16) = (dev.upload(&to16(&a)).unwrap(), dev.upload(&to16(&b)).unwrap());
        let gate: Vec<f32> = rand(m * n, 4).iter().map(|v| v * 6.0).collect();
        let (x, gate, up) = (dev.upload(&rand(m * n, 3)).unwrap(), dev.upload(&gate).unwrap(), dev.upload(&rand(m * n, 5)).unwrap());
        let z32 = || dev.alloc::<f32>(m * n).unwrap();
        let z16 = || dev.alloc::<Bf16>(m * n).unwrap();
        for p in [0.0, 0.3] {
            let (mut want, mut got, mut got16) = (z32(), z32(), z16());
            ops.gemm_with(&g.bf16(), &a32, &b32, &mut want, Epilogue::Residual { x: &x, p, seed: 77 }).unwrap();
            ops.gemm_bf16(&g, &a16, &b16, (&mut got).into(), Epilogue::Residual { x: &x, p, seed: 77 }).unwrap();
            ops.gemm_bf16(&g, &a16, &b16, (&mut got16).into(), Epilogue::Residual { x: &x, p, seed: 77 }).unwrap();
            let want = want.download().unwrap();
            assert_eq!(bits(&got.download().unwrap()), bits(&want), "residual p {p}, {case}");
            assert_eq!(got16.download().unwrap(), to16(&want), "bf16 residual p {p}, {case}");
        }
        let (mut u, mut h) = (z32(), z32());
        ops.gemm_with(&g.bf16(), &a32, &b32, &mut u, Epilogue::SwiGlu { gate: (&gate).into(), h: (&mut h).into() }).unwrap();
        let (mut u2, mut h2) = (z32(), z16());
        ops.gemm_bf16(&g, &a16, &b16, (&mut u2).into(), Epilogue::SwiGlu { gate: (&gate).into(), h: (&mut h2).into() }).unwrap();
        assert_eq!(bits(&u2.download().unwrap()), bits(&u.download().unwrap()), "SwiGLU product, {case}");
        assert_eq!(h2.download().unwrap(), to16(&h.download().unwrap()), "SwiGLU, {case}");
        let (mut dg, mut du) = (z32(), z32());
        ops.gemm_with(&g.bf16(), &a32, &b32, &mut dg, Epilogue::SwiGluBackward { gate: (&gate).into(), up: (&up).into(), d_up: (&mut du).into() }).unwrap();
        let (mut dg2, mut du2) = (z16(), z16());
        ops.gemm_bf16(&g, &a16, &b16, (&mut dg2).into(), Epilogue::SwiGluBackward { gate: (&gate).into(), up: (&up).into(), d_up: (&mut du2).into() }).unwrap();
        assert_eq!(dg2.download().unwrap(), to16(&dg.download().unwrap()), "SwiGLU backward d(gate), {case}");
        assert_eq!(du2.download().unwrap(), to16(&du.download().unwrap()), "SwiGLU backward d(up), {case}");
    }
    // RoPE: heads of 64 and 32 inside the 128-column tiles, f32 and bf16 outputs
    for &(b, t, heads, hd, k) in &[(2, 70, 3, 64, 40), (1, 130, 4, 32, 64), (1, 64, 1, 64, 256)] {
        let (m, n) = (b * t, heads * hd);
        let rope = Rope::<f32>::new(hd, t + 1, 10_000.0).unwrap();
        let tables = ops.rope_tables(rope.cos().as_slice(), rope.sin().as_slice(), hd / 2).unwrap();
        let (a, w) = (rounded(&rand(m * k, 1)), rounded(&rand(k * n, 2)));
        let (a16, w16) = (dev.upload(&to16(&a)).unwrap(), dev.upload(&to16(&w)).unwrap());
        let mut want = dev.alloc::<f32>(m * n).unwrap();
        ops.gemm(&Gemm::new(m, n, k).bf16(), &dev.upload(&a).unwrap(), &dev.upload(&w).unwrap(), &mut want).unwrap();
        ops.rope(&mut want, &tables, [b, t, heads, hd], 0, false).unwrap();
        let want = want.download().unwrap();
        let (mut got, mut got16) = (dev.alloc::<f32>(m * n).unwrap(), dev.alloc::<Bf16>(m * n).unwrap());
        ops.gemm_bf16(&Gemm::new(m, n, k), &a16, &w16, (&mut got).into(), Epilogue::Rope { tables: &tables, t, columns: n }).unwrap();
        ops.gemm_bf16(&Gemm::new(m, n, k), &a16, &w16, (&mut got16).into(), Epilogue::Rope { tables: &tables, t, columns: n }).unwrap();
        assert_eq!(bits(&got.download().unwrap()), bits(&want), "RoPE [{b}, {t}, {heads}, {hd}]");
        assert_eq!(got16.download().unwrap(), to16(&want), "bf16 RoPE [{b}, {t}, {heads}, {hd}]");
    }
}

/// The SwiGLU epilogues on a block of rows (`offset_c`, as the experts of a mixture of
/// experts use them): the block of every matrix gets the bits of the same product on its own
/// rows, and nothing outside it is written. Other epilogues refuse an offset.
#[test]
fn swiglu_epilogues_at_a_row_offset_give_the_bits_of_a_separate_product() {
    let Some(ops) = ops(Needs::GemmBf16) else { return };
    let dev = ops.device();
    let (rows, n, k) = (300, 96, 64);
    for (o, c) in [(0, 300), (72, 100), (299, 1), (8, 7)] {
        let a = rand(rows * k, 1);
        let (a16, b16) = (dev.upload(&to16(&a)).unwrap(), dev.upload(&to16(&rand(k * n, 2))).unwrap());
        let block16 = dev.upload(&to16(&a[o * k..(o + c) * k])).unwrap();
        let gate = to16(&rand(rows * n, 3).iter().map(|v| v * 6.0).collect::<Vec<_>>());
        let up = to16(&rand(rows * n, 4));
        let (gate_all, up_all) = (dev.upload(&gate).unwrap(), dev.upload(&up).unwrap());
        let (gate_blk, up_blk) = (dev.upload(&gate[o * n..(o + c) * n]).unwrap(), dev.upload(&up[o * n..(o + c) * n]).unwrap());
        let at = Gemm::new(c, n, k).offsets(o * k, 0, o * n);
        let own = Gemm::new(c, n, k);
        let zero = || dev.upload(&vec![Bf16::from_f32(0.0); rows * n]).unwrap();
        let outside = |v: &[Bf16]| v[..o * n].iter().chain(&v[(o + c) * n..]).all(|x| x.to_f32() == 0.0);
        // forward: u = x·W, h = silu(gate)·u
        let (mut u, mut h) = (zero(), zero());
        ops.gemm_bf16(&at, &a16, &b16, (&mut u).into(), Epilogue::SwiGlu { gate: (&gate_all).into(), h: (&mut h).into() }).unwrap();
        let (mut u1, mut h1) = (dev.alloc::<Bf16>(c * n).unwrap(), dev.alloc::<Bf16>(c * n).unwrap());
        ops.gemm_bf16(&own, &block16, &b16, (&mut u1).into(), Epilogue::SwiGlu { gate: (&gate_blk).into(), h: (&mut h1).into() }).unwrap();
        let (u, h) = (u.download().unwrap(), h.download().unwrap());
        assert_eq!(&u[o * n..(o + c) * n], &u1.download().unwrap()[..], "u, rows {o}..+{c}");
        assert_eq!(&h[o * n..(o + c) * n], &h1.download().unwrap()[..], "h, rows {o}..+{c}");
        assert!(outside(&u) && outside(&h), "rows {o}..+{c}");
        // backward: d(gate), d(up)
        let (mut dg, mut du) = (zero(), zero());
        ops.gemm_bf16(&at, &a16, &b16, (&mut dg).into(), Epilogue::SwiGluBackward { gate: (&gate_all).into(), up: (&up_all).into(), d_up: (&mut du).into() }).unwrap();
        let (mut dg1, mut du1) = (dev.alloc::<Bf16>(c * n).unwrap(), dev.alloc::<Bf16>(c * n).unwrap());
        ops.gemm_bf16(&own, &block16, &b16, (&mut dg1).into(), Epilogue::SwiGluBackward { gate: (&gate_blk).into(), up: (&up_blk).into(), d_up: (&mut du1).into() }).unwrap();
        let (dg, du) = (dg.download().unwrap(), du.download().unwrap());
        assert_eq!(&dg[o * n..(o + c) * n], &dg1.download().unwrap()[..], "d(gate), rows {o}..+{c}");
        assert_eq!(&du[o * n..(o + c) * n], &du1.download().unwrap()[..], "d(up), rows {o}..+{c}");
        assert!(outside(&dg) && outside(&du), "rows {o}..+{c}");
    }
    // the residual (and RoPE) epilogues depend on the index: no offset
    let (a16, x) = (dev.alloc::<Bf16>(64 * 64).unwrap(), dev.alloc::<f32>(64 * 64).unwrap());
    let mut c = dev.alloc::<f32>(64 * 64).unwrap();
    let g = Gemm::new(32, 64, 64).offsets(0, 0, 32 * 64);
    assert!(matches!(ops.gemm_bf16(&g, &a16, &a16, (&mut c).into(), Epilogue::Residual { x: &x, p: 0.0, seed: 0 }), Err(Error::Config(_))));
}

/// The grouped products of a mixture of experts (`gemm_bf16_experts`: every expert's rows
/// times its own matrix; `gemm_bf16_expert_grads`: every expert's weight gradient) have the
/// bits of per-expert products on the same rows (K < 512: none of them is split).
#[test]
fn grouped_expert_products_give_the_bits_of_per_expert_products() {
    let Some(ops) = ops(Needs::GemmBf16) else { return };
    let dev = ops.device();
    let (tokens, experts, top_k, d, f) = (400, 4, 2, 64, 72);
    let nk = tokens * top_k;
    let mut logits = rand(tokens * experts, 11);
    for r in 0..tokens {
        logits[r * experts + experts - 1] = -50.0; // the last expert gets no rows
    }
    let mut probs = dev.upload(&logits).unwrap();
    let mut routing = ops.moe_routing(tokens, experts, top_k).unwrap();
    let x16 = dev.upload(&to16(&rand(nk * d, 12))).unwrap();
    let w16 = dev.upload(&to16(&rand(experts * d * f, 13))).unwrap(); // [experts][d, f] (or [f, d])
    let start = rand(nk * f, 14);
    let rows = Gemm::new(nk, f, d).strides(0, d * f, 0);
    let mut c = dev.upload(&start).unwrap();
    assert!(matches!(ops.gemm_bf16_experts(&rows, &routing, &x16, &w16, (&mut c).into(), Epilogue::Plain), Err(Error::Config(_))), "not routed yet");
    ops.moe_route(&mut probs, &mut routing).unwrap();
    let blocks = routing.blocks().unwrap();
    assert_eq!(blocks[experts - 1].1, 0);
    assert!(blocks[..experts - 1].iter().all(|b| b.1 > 128 && b.1 < 512), "{blocks:?}");
    let used: Vec<(usize, usize, usize)> = blocks.iter().enumerate().filter(|(_, b)| b.1 > 0).map(|(e, b)| (e, b.0, b.1)).collect();

    // rows × the expert's matrix: plain (beta 0 and 1), B transposed
    for (trans_b, accumulate) in [(false, false), (false, true), (true, false), (true, true)] {
        let set = |g: Gemm| {
            let g = if trans_b { g.trans_b() } else { g };
            if accumulate { g.accumulate() } else { g }
        };
        let mut c = dev.upload(&start).unwrap();
        ops.gemm_bf16_experts(&set(rows), &routing, &x16, &w16, (&mut c).into(), Epilogue::Plain).unwrap();
        let mut want = dev.upload(&start).unwrap();
        for &(e, o, n) in &used {
            ops.gemm_bf16(&set(Gemm::new(n, f, d)).offsets(o * d, e * d * f, o * f), &x16, &w16, (&mut want).into(), Epilogue::Plain).unwrap();
        }
        assert_eq!(bits(&c.download().unwrap()), bits(&want.download().unwrap()), "trans_b {trans_b}, accumulate {accumulate}");
    }

    // the SwiGLU epilogues with bf16 matrices
    let gate = dev.upload(&to16(&rand(nk * f, 15).iter().map(|v| v * 6.0).collect::<Vec<_>>())).unwrap();
    let up = dev.upload(&to16(&rand(nk * f, 16))).unwrap();
    let zero = || dev.upload(&vec![Bf16::from_f32(0.0); nk * f]).unwrap();
    let (mut u, mut h, mut u1, mut h1) = (zero(), zero(), zero(), zero());
    ops.gemm_bf16_experts(&rows, &routing, &x16, &w16, (&mut u).into(), Epilogue::SwiGlu { gate: (&gate).into(), h: (&mut h).into() }).unwrap();
    for &(e, o, n) in &used {
        ops.gemm_bf16(&Gemm::new(n, f, d).offsets(o * d, e * d * f, o * f), &x16, &w16, (&mut u1).into(), Epilogue::SwiGlu { gate: (&gate).into(), h: (&mut h1).into() }).unwrap();
    }
    assert_eq!(u.download().unwrap(), u1.download().unwrap());
    assert_eq!(h.download().unwrap(), h1.download().unwrap());
    let (mut dg, mut du, mut dg1, mut du1) = (zero(), zero(), zero(), zero());
    ops.gemm_bf16_experts(&rows, &routing, &x16, &w16, (&mut dg).into(), Epilogue::SwiGluBackward { gate: (&gate).into(), up: (&up).into(), d_up: (&mut du).into() }).unwrap();
    for &(e, o, n) in &used {
        let g = Gemm::new(n, f, d).offsets(o * d, e * d * f, o * f);
        ops.gemm_bf16(&g, &x16, &w16, (&mut dg1).into(), Epilogue::SwiGluBackward { gate: (&gate).into(), up: (&up).into(), d_up: (&mut du1).into() }).unwrap();
    }
    assert_eq!(dg.download().unwrap(), dg1.download().unwrap());
    assert_eq!(du.download().unwrap(), du1.download().unwrap());

    // every expert's gradient [f, d] = rowsᵀ · dy, into its own buffer (the expert without
    // rows gets beta · C)
    let (h16, dy16) = (dev.upload(&to16(&rand(nk * f, 17))).unwrap(), dev.upload(&to16(&rand(nk * d, 18))).unwrap());
    let grads0: Vec<Vec<f32>> = (0..experts).map(|e| rand(f * d + 8, 19 + e as u64)).collect();
    for (accumulate, offset) in [(true, 0), (false, 0), (true, 8)] {
        let set = |g: Gemm| {
            let g = if accumulate { g.accumulate() } else { g };
            g.offsets(0, 0, offset)
        };
        let mut c: Vec<DeviceBuffer<f32>> = grads0.iter().map(|g| dev.upload(g).unwrap()).collect();
        ops.gemm_bf16_expert_grads(&set(Gemm::new(f, d, nk).trans_a()), &routing, &h16, &dy16, &mut c.iter_mut().collect::<Vec<_>>()).unwrap();
        for (e, ce) in c.iter().enumerate() {
            let mut want = dev.upload(&grads0[e]).unwrap();
            match used.iter().find(|u| u.0 == e) {
                Some(&(_, o, n)) => {
                    let g = set(Gemm::new(f, d, n).trans_a());
                    ops.gemm_bf16(&g.offsets(o * f, o * d, offset), &h16, &dy16, (&mut want).into(), Epilogue::Plain).unwrap();
                }
                None if !accumulate => {
                    let mut z = grads0[e].clone();
                    z[offset..offset + f * d].iter_mut().for_each(|v| *v = 0.0);
                    want = dev.upload(&z).unwrap();
                }
                None => {}
            }
            assert_eq!(bits(&ce.download().unwrap()), bits(&want.download().unwrap()), "expert {e}, accumulate {accumulate}, offset {offset}");
        }
    }

    // refused: a wrong row count, a transposed A, the residual epilogue, a B outside the buffer,
    // a K that is not the slot count
    let mut c = dev.alloc::<f32>(nk * f).unwrap();
    let bad = |g: Gemm, c: &mut DeviceBuffer<f32>| ops.gemm_bf16_experts(&g, &routing, &x16, &w16, c.into(), Epilogue::Plain);
    assert!(matches!(bad(Gemm::new(nk - 8, f, d).strides(0, d * f, 0), &mut c), Err(Error::Config(_))));
    assert!(matches!(bad(Gemm::new(nk, f, d).strides(0, d * f + 8, 0), &mut c), Err(Error::Config(_))));
    assert!(matches!(bad(Gemm::new(nk, f, d).strides(0, d * f + 4, 0), &mut c), Err(Error::Config(_))));
    let xf = dev.alloc::<f32>(nk * f).unwrap();
    assert!(matches!(ops.gemm_bf16_experts(&rows, &routing, &x16, &w16, (&mut c).into(), Epilogue::Residual { x: &xf, p: 0.0, seed: 0 }), Err(Error::Config(_))));
    let mut g: Vec<DeviceBuffer<f32>> = (0..experts).map(|_| dev.alloc::<f32>(f * d).unwrap()).collect();
    for wrong in [Gemm::new(f, d, nk - 8).trans_a(), Gemm::new(f, d, nk), Gemm::new(f, d, nk).trans_a().trans_b(), Gemm::new(f, d, nk).trans_a().offsets(0, 0, 1)] {
        assert!(matches!(ops.gemm_bf16_expert_grads(&wrong, &routing, &h16, &dy16, &mut g.iter_mut().collect::<Vec<_>>()), Err(Error::Config(_))), "{wrong:?}");
    }
    let mut short = g.iter_mut().take(experts - 1).collect::<Vec<_>>();
    assert!(matches!(ops.gemm_bf16_expert_grads(&Gemm::new(f, d, nk).trans_a(), &routing, &h16, &dy16, &mut short), Err(Error::Config(_))), "one buffer short");
}

#[test]
fn bf16_operand_gemm_rejects_bad_arguments() {
    let Some(ops) = ops(Needs::GemmBf16) else { return };
    let dev = ops.device();
    let a = dev.alloc::<Bf16>(1024).unwrap();
    let mut c = dev.alloc::<f32>(1024).unwrap();
    let mut c16 = dev.alloc::<Bf16>(1024).unwrap();
    let bad = |g: Gemm, c: Output<'_>, ep| matches!(ops.gemm_bf16(&g, &a, &a, c, ep), Err(Error::Config(_)));
    assert!(bad(Gemm::new(8, 8, 12), (&mut c).into(), Epilogue::Plain)); // k: rows of A
    assert!(bad(Gemm::new(8, 12, 8), (&mut c).into(), Epilogue::Plain)); // n: rows of B
    assert!(bad(Gemm::new(12, 8, 8).trans_a(), (&mut c).into(), Epilogue::Plain)); // m: rows of Aᵀ
    assert!(bad(Gemm::new(8, 8, 8).leading(12, 8, 8), (&mut c).into(), Epilogue::Plain));
    assert!(bad(Gemm::new(8, 8, 8).batched(2).strides(68, 64, 64), (&mut c).into(), Epilogue::Plain));
    assert!(bad(Gemm::new(8, 8, 8).accumulate(), (&mut c16).into(), Epilogue::Plain)); // bf16 C with beta
    assert!(bad(Gemm::new(8, 8, 256), (&mut c).into(), Epilogue::Plain)); // A too short
    let rope = Rope::<f32>::new(48, 8, 10_000.0).unwrap();
    let tables = ops.rope_tables(rope.cos().as_slice(), rope.sin().as_slice(), 24).unwrap();
    assert!(bad(Gemm::new(8, 48, 8), (&mut c).into(), Epilogue::Rope { tables: &tables, t: 8, columns: 48 })); // 128 % 48 ≠ 0
    ops.gemm_bf16(&Gemm::new(8, 8, 8).accumulate(), &a, &a, (&mut c).into(), Epilogue::Plain).unwrap();
    ops.gemm_bf16(&Gemm::new(32, 32, 32), &a, &a, (&mut c16).into(), Epilogue::Plain).unwrap();
}

#[test]
fn bf16_norm_dropout_and_loss_round_the_f32_results() {
    let Some(ops) = ops(Needs::OpsCu) else { return };
    let dev = ops.device();
    let (rows, d) = (37, 200);
    let x = dev.upload(&rand(rows * d, 1)).unwrap();
    let w = dev.upload(&rand(d, 2)).unwrap();
    let (mut y, mut rstd) = (dev.alloc::<f32>(rows * d).unwrap(), dev.alloc::<f32>(rows).unwrap());
    ops.rms_norm(&x, &w, &mut y, &mut rstd, 1e-5).unwrap();
    let (mut y16, mut rstd16) = (dev.alloc::<Bf16>(rows * d).unwrap(), dev.alloc::<f32>(rows).unwrap());
    ops.rms_norm(&x, &w, &mut y16, &mut rstd16, 1e-5).unwrap();
    assert_eq!(y16.download().unwrap(), to16(&y.download().unwrap()));
    assert_eq!(bits(&rstd16.download().unwrap()), bits(&rstd.download().unwrap()));

    let mut dropped = dev.alloc::<f32>(rows * d).unwrap();
    ops.dropout(&x, &mut dropped, 0.3, 5).unwrap();
    let mut dropped16 = dev.alloc::<Bf16>(rows * d).unwrap();
    ops.dropout(&x, &mut dropped16, 0.3, 5).unwrap();
    assert_eq!(dropped16.download().unwrap(), to16(&dropped.download().unwrap()));

    // cross-entropy on bf16 logits: the f32 kernel's losses on the same values, gradients rounded
    let v = 1000;
    let logits: Vec<f32> = rounded(&rand(rows * v, 3).iter().map(|x| x * 8.0).collect::<Vec<_>>());
    let ids: Vec<usize> = (0..rows).map(|i| (i * 37) % v).collect();
    let targets = ops.tokens(&ids, v).unwrap();
    let mut l32 = dev.upload(&logits).unwrap();
    let mut l16 = dev.upload(&to16(&logits)).unwrap();
    let (mut loss32, mut loss16) = (dev.alloc::<f32>(rows).unwrap(), dev.alloc::<f32>(rows).unwrap());
    ops.cross_entropy(&mut l32, &targets, &mut loss32, 0.25).unwrap();
    ops.cross_entropy(&mut l16, &targets, &mut loss16, 0.25).unwrap();
    assert_eq!(bits(&loss16.download().unwrap()), bits(&loss32.download().unwrap()));
    assert_eq!(l16.download().unwrap(), to16(&l32.download().unwrap()));
    // skipped targets (fine-tuning): the same on bf16 logits
    let masked: Vec<usize> = ids.iter().enumerate().map(|(i, &t)| if i % 4 == 0 { usize::MAX } else { t }).collect();
    let targets = ops.targets(&masked, v, usize::MAX).unwrap();
    let mut l32 = dev.upload(&logits).unwrap();
    let mut l16 = dev.upload(&to16(&logits)).unwrap();
    ops.cross_entropy(&mut l32, &targets, &mut loss32, 0.25).unwrap();
    ops.cross_entropy(&mut l16, &targets, &mut loss16, 0.25).unwrap();
    let (losses, grads) = (loss32.download().unwrap(), l32.download().unwrap());
    assert!((0..rows).filter(|r| r % 4 == 0).all(|r| losses[r] == 0.0 && grads[r * v..(r + 1) * v].iter().all(|&g| g == 0.0)));
    assert_eq!(bits(&loss16.download().unwrap()), bits(&losses));
    assert_eq!(l16.download().unwrap(), to16(&grads));
}

#[test]
fn bf16_flash_attention_gives_the_rounded_bits_of_the_f32_kernels() {
    let Some(ops) = ops(Needs::Attention) else { return };
    let dev = ops.device();
    let hd = rust_cuda::FLASH_HEAD_DIM;
    for ([b, t, h], p, seed) in [([1, 150, 3], 0.0f32, 1u64), ([2, 65, 2], 0.1, 9)] {
        let n = b * t * h * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let (q, k, v, d_o) = (rounded(&rand(n, seed)), rounded(&rand(n, seed + 1)), rounded(&rand(n, seed + 2)), rounded(&rand(n, seed + 3)));
        let up32 = |x: &[f32]| dev.upload(x).unwrap();
        let up16 = |x: &[f32]| dev.upload(&to16(x)).unwrap();
        let (q32, k32, v32) = (up32(&q), up32(&k), up32(&v));
        let (q16, k16, v16) = (up16(&q), up16(&k), up16(&v));
        let (mut o32, mut lse32) = (dev.alloc::<f32>(n).unwrap(), dev.alloc::<f32>(b * h * t).unwrap());
        ops.flash_attention(&q32, &k32, &v32, &mut o32, &mut lse32, [b, t, h], scale, p, seed).unwrap();
        let (mut o16, mut lse16) = (dev.alloc::<Bf16>(n).unwrap(), dev.alloc::<f32>(b * h * t).unwrap());
        ops.flash_attention(&q16, &k16, &v16, &mut o16, &mut lse16, [b, t, h], scale, p, seed).unwrap();
        let o = o32.download().unwrap();
        assert_eq!(o16.download().unwrap(), to16(&o), "o {:?}", [b, t, h]);
        assert_eq!(bits(&lse16.download().unwrap()), bits(&lse32.download().unwrap()), "lse");

        // the backward pass reads the rounded output, as the bf16 path stores it
        let o_r = up32(&rounded(&o));
        let rope = Rope::<f32>::new(hd, t, 10_000.0).unwrap();
        let tables = ops.rope_tables(rope.cos().as_slice(), rope.sin().as_slice(), hd / 2).unwrap();
        let mut delta = dev.alloc::<f32>(b * h * t).unwrap();
        let (mut dq, mut dk, mut dv) = (dev.alloc::<f32>(n).unwrap(), dev.alloc::<f32>(n).unwrap(), dev.alloc::<f32>(n).unwrap());
        ops.flash_attention_backward(&q32, &k32, &v32, &o_r, &up32(&d_o), &lse32, &mut delta, [&mut dq, &mut dk, &mut dv], [b, t, h], scale, p, seed, Some(&tables)).unwrap();
        let (mut dq16, mut dk16, mut dv16) = (dev.alloc::<Bf16>(n).unwrap(), dev.alloc::<Bf16>(n).unwrap(), dev.alloc::<Bf16>(n).unwrap());
        ops.flash_attention_backward(&q16, &k16, &v16, &o16, &up16(&d_o), &lse16, &mut delta, [&mut dq16, &mut dk16, &mut dv16], [b, t, h], scale, p, seed, Some(&tables)).unwrap();
        assert_eq!(dq16.download().unwrap(), to16(&dq.download().unwrap()), "dq");
        assert_eq!(dk16.download().unwrap(), to16(&dk.download().unwrap()), "dk");
        assert_eq!(dv16.download().unwrap(), to16(&dv.download().unwrap()), "dv");
        // and the values are those of the f32 tensors (within bf16 rounding)
        let max_err = down16(&dv16).iter().zip(dv.download().unwrap()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-2, "dv rounding {max_err}");
    }
}

#[test]
fn packed_qkv_gemm_with_offsets_and_partial_rope_matches_separate_products() {
    let Some(ops) = ops(Needs::GemmBf16) else { return };
    let dev = ops.device();
    // x [b·t, d] · [wq | wk | wv] (one [d, 3d] matrix): RoPE on the first 2d columns only
    let (b, t, heads, hd, d) = (2, 70, 2, 64, 128);
    let (m, n) = (b * t, 3 * d);
    let rope = Rope::<f32>::new(hd, t, 10_000.0).unwrap();
    let tables = ops.rope_tables(rope.cos().as_slice(), rope.sin().as_slice(), hd / 2).unwrap();
    let (x, w) = (rounded(&rand(m * d, 1)), rounded(&rand(d * n, 2)));
    let (x32, w32) = (dev.upload(&x).unwrap(), dev.upload(&w).unwrap());
    let (x16, w16) = (dev.upload(&to16(&x)).unwrap(), dev.upload(&to16(&w)).unwrap());
    // the three blocks through B offsets and a leading dimension of 3d, f32 and bf16 operands
    let block = |j: usize| Gemm::new(m, d, d).leading(d, n, d).offsets(0, j * d, 0);
    let mut want = Vec::new();
    for j in 0..3 {
        let mut c = dev.alloc::<f32>(m * d).unwrap();
        ops.gemm(&block(j).bf16(), &x32, &w32, &mut c).unwrap();
        let mut c2 = dev.alloc::<f32>(m * d).unwrap();
        ops.gemm_bf16(&block(j), &x16, &w16, (&mut c2).into(), Epilogue::Plain).unwrap();
        assert_eq!(bits(&c2.download().unwrap()), bits(&c.download().unwrap()), "block {j}");
        if j < 2 {
            ops.rope(&mut c, &tables, [b, t, heads, hd], 0, false).unwrap();
        }
        want.push(c.download().unwrap());
    }
    let want: Vec<f32> = (0..m).flat_map(|r| (0..3).flat_map(|j| want[j][r * d..(r + 1) * d].to_vec()).collect::<Vec<_>>()).collect();
    let mut got = dev.alloc::<Bf16>(m * n).unwrap();
    ops.gemm_bf16(&Gemm::new(m, n, d), &x16, &w16, (&mut got).into(), Epilogue::Rope { tables: &tables, t, columns: 2 * d }).unwrap();
    assert_eq!(got.download().unwrap(), to16(&want));
    // a C offset writes the product into a larger buffer
    let mut c = dev.upload(&vec![7.0f32; m * d + 8]).unwrap();
    ops.gemm_bf16(&block(2).offsets(0, 2 * d, 8), &x16, &w16, (&mut c).into(), Epilogue::Plain).unwrap();
    let c = c.download().unwrap();
    assert_eq!(bits(&c[..8]), bits(&[7.0; 8]));
    assert_eq!(bits(&c[8..]), bits(&(0..m).flat_map(|r| want[r * n + 2 * d..(r + 1) * n].to_vec()).collect::<Vec<_>>()));
    // bf16 offsets of A and B must be multiples of 8; the columns to rotate must fit in C
    let mut c = dev.alloc::<f32>(m * d).unwrap();
    assert!(matches!(ops.gemm_bf16(&block(0).offsets(0, 4, 0), &x16, &w16, (&mut c).into(), Epilogue::Plain), Err(Error::Config(_))));
    assert!(matches!(ops.gemm_bf16(&block(0).offsets(4, 0, 0), &x16, &w16, (&mut c).into(), Epilogue::Plain), Err(Error::Config(_))));
    assert!(matches!(ops.gemm_bf16(&block(1).offsets(0, 2 * d + 8, 0), &x16, &w16, (&mut c).into(), Epilogue::Plain), Err(Error::Config(_))));
    let mut c = dev.alloc::<f32>(m * n).unwrap();
    let rope_ep = Epilogue::Rope { tables: &tables, t, columns: n + 64 };
    assert!(matches!(ops.gemm_bf16(&Gemm::new(m, n, d), &x16, &w16, (&mut c).into(), rope_ep), Err(Error::Config(_))));
}

#[test]
fn bf16_swiglu_inputs_give_the_bits_of_rounded_f32_inputs() {
    let Some(ops) = ops(Needs::GemmBf16) else { return };
    let dev = ops.device();
    let (m, n, k) = (130, 192, 64);
    let g = Gemm::new(m, n, k);
    let (a16, b16) = (dev.upload(&to16(&rand(m * k, 1))).unwrap(), dev.upload(&to16(&rand(k * n, 2))).unwrap());
    let gate = rounded(&rand(m * n, 3).iter().map(|v| v * 6.0).collect::<Vec<_>>());
    let up = rounded(&rand(m * n, 4));
    let (gate32, up32) = (dev.upload(&gate).unwrap(), dev.upload(&up).unwrap());
    let (gate16, up16) = (dev.upload(&to16(&gate)).unwrap(), dev.upload(&to16(&up)).unwrap());
    let z16 = || dev.alloc::<Bf16>(m * n).unwrap();
    let (mut u, mut h, mut u2, mut h2) = (z16(), z16(), z16(), z16());
    ops.gemm_bf16(&g, &a16, &b16, (&mut u).into(), Epilogue::SwiGlu { gate: (&gate32).into(), h: (&mut h).into() }).unwrap();
    ops.gemm_bf16(&g, &a16, &b16, (&mut u2).into(), Epilogue::SwiGlu { gate: (&gate16).into(), h: (&mut h2).into() }).unwrap();
    assert_eq!(u2.download().unwrap(), u.download().unwrap());
    assert_eq!(h2.download().unwrap(), h.download().unwrap());
    let (mut dg, mut du, mut dg2, mut du2) = (z16(), z16(), z16(), z16());
    ops.gemm_bf16(&g, &a16, &b16, (&mut dg).into(), Epilogue::SwiGluBackward { gate: (&gate32).into(), up: (&up32).into(), d_up: (&mut du).into() }).unwrap();
    ops.gemm_bf16(&g, &a16, &b16, (&mut dg2).into(), Epilogue::SwiGluBackward { gate: (&gate16).into(), up: (&up16).into(), d_up: (&mut du2).into() }).unwrap();
    assert_eq!(dg2.download().unwrap(), dg.download().unwrap());
    assert_eq!(du2.download().unwrap(), du.download().unwrap());
    // gate and up of different types, and bf16 inputs to the f32-operand GEMM, are refused
    let mixed = Epilogue::SwiGluBackward { gate: (&gate16).into(), up: (&up32).into(), d_up: (&mut du2).into() };
    assert!(matches!(ops.gemm_bf16(&g, &a16, &b16, (&mut dg2).into(), mixed), Err(Error::Config(_))));
    let (a32, b32) = (dev.alloc::<f32>(m * k).unwrap(), dev.alloc::<f32>(k * n).unwrap());
    let mut c = dev.alloc::<f32>(m * n).unwrap();
    let mut h32 = dev.alloc::<f32>(m * n).unwrap();
    let ep = Epilogue::SwiGlu { gate: (&gate16).into(), h: (&mut h32).into() };
    assert!(matches!(ops.gemm_with(&g.bf16(), &a32, &b32, &mut c, ep), Err(Error::Config(_))));
}

#[test]
fn to_bf16_block_writes_rounded_rows_into_a_wider_matrix() {
    let Some(ops) = ops(Needs::GemmBf16) else { return };
    let dev = ops.device();
    let (rows, cols, ld, offset) = (5, 24, 72, 32);
    let x = rand(rows * cols, 1);
    let mut y = dev.upload(&vec![Bf16(0x7777); rows * ld]).unwrap();
    ops.to_bf16_block(&dev.upload(&x).unwrap(), cols, &mut y, ld, offset).unwrap();
    let y = y.download().unwrap();
    for r in 0..rows {
        for c in 0..ld {
            let want = if (offset..offset + cols).contains(&c) { Bf16::from_f32(x[r * cols + c - offset]) } else { Bf16(0x7777) };
            assert_eq!(y[r * ld + c], want, "row {r}, column {c}");
        }
    }
    let mut y = dev.alloc::<Bf16>(rows * ld).unwrap();
    let x = dev.upload(&x).unwrap();
    assert!(matches!(ops.to_bf16_block(&x, cols, &mut y, ld, ld - cols + 1), Err(Error::Config(_)))); // past the end
    assert!(matches!(ops.to_bf16_block(&x, cols, &mut y, cols - 1, 0), Err(Error::Config(_)))); // ld < cols
    assert!(matches!(ops.to_bf16_block(&x, 7, &mut y, ld, 0), Err(Error::Config(_)))); // 120 % 7 ≠ 0
}

#[test]
fn packed_flash_attention_gives_the_bits_of_separate_buffers() {
    let Some(ops) = ops(Needs::Attention) else { return };
    let dev = ops.device();
    let hd = rust_cuda::FLASH_HEAD_DIM;
    let ([b, t, h], p, seed) = ([2, 75, 3], 0.1f32, 4u64);
    let (n, d) = (b * t * h * hd, h * hd);
    let scale = 1.0 / (hd as f32).sqrt();
    let parts: Vec<Vec<f32>> = (0..3).map(|j| rounded(&rand(n, seed + j))).collect();
    let d_o = rounded(&rand(n, seed + 3));
    // qkv rows [q | k | v]
    let packed: Vec<f32> = (0..b * t).flat_map(|r| (0..3).flat_map(|j| parts[j][r * d..(r + 1) * d].to_vec()).collect::<Vec<_>>()).collect();
    let rope = Rope::<f32>::new(hd, t, 10_000.0).unwrap();
    let tables = ops.rope_tables(rope.cos().as_slice(), rope.sin().as_slice(), hd / 2).unwrap();
    let unpack = |x: &[Bf16], j: usize| (0..b * t).flat_map(|r| x[r * 3 * d + j * d..r * 3 * d + (j + 1) * d].to_vec()).collect::<Vec<_>>();
    let up16 = |x: &[f32]| dev.upload(&to16(x)).unwrap();
    let (q, k, v) = (up16(&parts[0]), up16(&parts[1]), up16(&parts[2]));
    let (mut o, mut lse) = (dev.alloc::<Bf16>(n).unwrap(), dev.alloc::<f32>(b * h * t).unwrap());
    ops.flash_attention(&q, &k, &v, &mut o, &mut lse, [b, t, h], scale, p, seed).unwrap();
    let qkv = up16(&packed);
    let (mut o2, mut lse2) = (dev.alloc::<Bf16>(n).unwrap(), dev.alloc::<f32>(b * h * t).unwrap());
    ops.flash_attention_packed(&qkv, &mut o2, &mut lse2, [b, t, h], scale, p, seed).unwrap();
    assert_eq!(o2.download().unwrap(), o.download().unwrap());
    assert_eq!(bits(&lse2.download().unwrap()), bits(&lse.download().unwrap()));

    let d_o = up16(&d_o);
    let mut delta = dev.alloc::<f32>(b * h * t).unwrap();
    let (mut dq, mut dk, mut dv) = (dev.alloc::<Bf16>(n).unwrap(), dev.alloc::<Bf16>(n).unwrap(), dev.alloc::<Bf16>(n).unwrap());
    ops.flash_attention_backward(&q, &k, &v, &o, &d_o, &lse, &mut delta, [&mut dq, &mut dk, &mut dv], [b, t, h], scale, p, seed, Some(&tables)).unwrap();
    let mut dqkv = dev.alloc::<Bf16>(3 * n).unwrap();
    ops.flash_attention_backward_packed(&qkv, &o2, &d_o, &lse2, &mut delta, &mut dqkv, [b, t, h], scale, p, seed, Some(&tables)).unwrap();
    let dqkv = dqkv.download().unwrap();
    assert_eq!(unpack(&dqkv, 0), dq.download().unwrap(), "dq");
    assert_eq!(unpack(&dqkv, 1), dk.download().unwrap(), "dk");
    assert_eq!(unpack(&dqkv, 2), dv.download().unwrap(), "dv");
    // a packed buffer of the wrong length is refused
    let short = dev.alloc::<Bf16>(3 * n - d).unwrap();
    assert!(matches!(ops.flash_attention_packed(&short, &mut o2, &mut lse2, [b, t, h], scale, p, seed), Err(Error::Config(_))));
}

#[test]
fn gemm_rms_backward_gives_the_bits_of_the_separate_ops() {
    let Some(ops) = ops(Needs::GemmBf16) else { return };
    let dev = ops.device();
    // (rows, d, k): split over K (slices summed in the norm's kernel), unsplit, a row width
    // without the one-pass kernel (d not a multiple of 4)
    for (case, &(rows, d, k)) in [(64, 96, 4096), (256, 512, 64), (40, 10, 1024), (16, 576, 2048)].iter().enumerate() {
        let a = to16(&rand(rows * k, 1));
        let b = to16(&rand(d * k, 2));
        let (a16, b16) = (dev.upload(&a).unwrap(), dev.upload(&b).unwrap());
        let x = rand(rows * d, 3);
        let w: Vec<f32> = rand(d, 4).iter().map(|v| 1.0 + 0.5 * v).collect();
        let (x, w) = (dev.upload(&x).unwrap(), dev.upload(&w).unwrap());
        let (mut y, mut rstd) = (dev.alloc::<f32>(rows * d).unwrap(), dev.alloc::<f32>(rows).unwrap());
        ops.rms_norm(&x, &w, &mut y, &mut rstd, 1e-5).unwrap();
        let (dy0, dx0, dw0) = (rand(rows * d, 5), rand(rows * d, 6), rand(d, 7));
        for (g, add, p, z16) in [
            (Gemm::new(rows, d, k).trans_b(), false, 0.0, true),
            (Gemm::new(rows, d, k).trans_b().accumulate().scale(0.5, 1.0), true, 0.25, true),
            (Gemm::new(rows, d, k).trans_b().accumulate(), true, 0.1, false),
        ] {
            if case == 0 {
                assert!(ops.gemm_splits(&g.bf16()) > 1, "{g:?}");
            }
            if case == 1 {
                assert_eq!(ops.gemm_splits(&g.bf16()), 1, "{g:?}");
            }
            let seed = 99;
            // separate: product, backward pass, dropout
            let (mut dy, mut dx, mut dw) = (dev.upload(&dy0).unwrap(), dev.upload(&dx0).unwrap(), dev.upload(&dw0).unwrap());
            ops.gemm_bf16(&g, &a16, &b16, (&mut dy).into(), Epilogue::Plain).unwrap();
            if add {
                ops.rms_norm_backward_add(&x, &w, &rstd, &dy, &mut dx, &mut dw).unwrap();
            } else {
                ops.rms_norm_backward(&x, &w, &rstd, &dy, &mut dx, &mut dw).unwrap();
            }
            let (mut z_a16, mut z_a32) = (dev.alloc::<Bf16>(rows * d).unwrap(), dev.alloc::<f32>(rows * d).unwrap());
            if z16 {
                ops.dropout(&dx, &mut z_a16, p, seed).unwrap();
            } else {
                ops.dropout(&dx, &mut z_a32, p, seed).unwrap();
            }
            // fused
            let (mut dy2, mut dx2, mut dw2) = (dev.upload(&dy0).unwrap(), dev.upload(&dx0).unwrap(), dev.upload(&dw0).unwrap());
            let (mut z_b16, mut z_b32) = (dev.alloc::<Bf16>(rows * d).unwrap(), dev.alloc::<f32>(rows * d).unwrap());
            let z: Output<'_> = if z16 { (&mut z_b16).into() } else { (&mut z_b32).into() };
            let norm = RmsBackward { x: &x, w: &w, rstd: &rstd, dx: &mut dx2, dw: &mut dw2, add, dropout: Some((z, p, seed)) };
            ops.gemm_bf16_rms_backward(&g, &a16, &b16, &mut dy2, norm).unwrap();
            let what = format!("{rows}×{d}×{k} {g:?}");
            assert_eq!(bits(&dx2.download().unwrap()), bits(&dx.download().unwrap()), "dx {what}");
            assert_eq!(bits(&dw2.download().unwrap()), bits(&dw.download().unwrap()), "dw {what}");
            if z16 {
                assert_eq!(z_b16.download().unwrap(), z_a16.download().unwrap(), "z {what}");
            } else {
                assert_eq!(bits(&z_b32.download().unwrap()), bits(&z_a32.download().unwrap()), "z {what}");
            }
            // without dropout
            let (mut dy3, mut dx3, mut dw3) = (dev.upload(&dy0).unwrap(), dev.upload(&dx0).unwrap(), dev.upload(&dw0).unwrap());
            let norm = RmsBackward { x: &x, w: &w, rstd: &rstd, dx: &mut dx3, dw: &mut dw3, add, dropout: None };
            ops.gemm_bf16_rms_backward(&g, &a16, &b16, &mut dy3, norm).unwrap();
            assert_eq!(bits(&dx3.download().unwrap()), bits(&dx.download().unwrap()), "dx without dropout {what}");
        }
    }
}

#[test]
fn gemm_rms_backward_rejects_bad_arguments() {
    let Some(ops) = ops(Needs::GemmBf16) else { return };
    let dev = ops.device();
    let (rows, d, k) = (8, 16, 32);
    let (a16, b16) = (dev.upload(&to16(&rand(rows * k, 1))).unwrap(), dev.upload(&to16(&rand(d * k, 2))).unwrap());
    let (x, w, rstd) = (dev.upload(&rand(rows * d, 3)).unwrap(), dev.upload(&rand(d, 4)).unwrap(), dev.upload(&rand(rows, 5)).unwrap());
    let dx0 = rand(rows * d, 6);
    let mut dy = dev.alloc::<f32>(rows * d).unwrap();
    let mut z = dev.alloc::<Bf16>(rows * d).unwrap();
    let mut short = dev.alloc::<Bf16>(rows * d - 1).unwrap();
    let cases: [(Gemm, Option<f32>, bool); 5] = [
        (Gemm::new(rows + 8, d, k).trans_b(), None, false),  // rows differ from x
        (Gemm::new(rows, d, k).trans_b().batched(2), None, false),
        (Gemm::new(rows, d, k).trans_b().leading(k, k, d + 4), None, false),
        (Gemm::new(rows, d, k).trans_b(), Some(1.0), false), // dropout probability
        (Gemm::new(rows, d, k).trans_b(), Some(0.1), true),  // dropout output too short
    ];
    for (g, p, use_short) in cases {
        let (mut dx, mut dw) = (dev.upload(&dx0).unwrap(), dev.alloc::<f32>(d).unwrap());
        let dropout = p.map(|p| (if use_short { (&mut short).into() } else { (&mut z).into() }, p, 1));
        let norm = RmsBackward { x: &x, w: &w, rstd: &rstd, dx: &mut dx, dw: &mut dw, add: true, dropout };
        assert!(matches!(ops.gemm_bf16_rms_backward(&g, &a16, &b16, &mut dy, norm), Err(Error::Config(_))), "{g:?}");
        assert_eq!(dx.download().unwrap(), dx0, "nothing runs: {g:?}");
    }
}
