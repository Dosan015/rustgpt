//! The SILK decoder of RFC 6716 §4.2 in integer arithmetic, after libopus 1.5.2 (BSD licence: `LICENSE-opus`): its
//! output equals libopus's sample for sample (`tests/opus_test.rs`). Of a stereo stream only the middle channel is
//! synthesised, which is libopus's mono output.
//!
//! Damaged streams must not panic, so sums that libopus lets overflow wrap here too.

use super::range::RangeDecoder;
use super::tables as t;

const MAX_ORDER: usize = 16;
const MAX_FRAME: usize = 320;
const VOICED: usize = 2;

/// `a + (b · c₁₆ >> 16)`.
fn mla_wb(a: i32, b: i32, c: i32) -> i32 {
    a.wrapping_add(mul_wb(b, c))
}

fn mul_wb(a: i32, b: i32) -> i32 {
    ((i64::from(a) * i64::from(b as i16)) >> 16) as i32
}

fn mul_ww(a: i32, b: i32) -> i32 {
    ((i64::from(a) * i64::from(b)) >> 16) as i32
}

fn mul_high(a: i32, b: i32) -> i32 {
    ((i64::from(a) * i64::from(b)) >> 32) as i32
}

fn round(a: i32, shift: u32) -> i32 {
    if shift == 1 { (a >> 1).wrapping_add(a & 1) } else { (a >> (shift - 1)).wrapping_add(1) >> 1 }
}

fn round64(a: i64, shift: u32) -> i64 {
    ((a >> (shift - 1)) + 1) >> 1
}

fn sat16(a: i32) -> i16 {
    a.clamp(-32768, 32767) as i16
}

fn shl_sat(a: i32, shift: u32) -> i32 {
    a.clamp(i32::MIN >> shift, i32::MAX >> shift) << shift
}

/// Leading zero bits of `|a|` less the sign bit (`a ≠ 0`).
fn headroom(a: i32) -> i32 {
    a.wrapping_abs().leading_zeros() as i32 - 1
}

fn to_q(result: i32, shift: i32) -> i32 {
    match shift {
        i32::MIN..=0 => shl_sat(result, (-shift).min(31) as u32),
        1..=31 => result >> shift,
        _ => 0,
    }
}

/// ≈ `(a << q) / b`.
fn div_q(a: i32, b: i32, q: i32) -> i32 {
    let (ha, hb) = (headroom(a), headroom(b));
    let (an, bn) = (a.wrapping_shl(ha as u32), b.wrapping_shl(hb as u32));
    let inverse = (i32::MAX >> 2) / (bn >> 16);
    let first = mul_wb(an, inverse);
    let rest = an.wrapping_sub(mul_high(bn, first).wrapping_shl(3));
    to_q(mla_wb(first, rest, inverse), 29 + ha - hb - q)
}

/// ≈ `(1 << q) / b`.
fn inverse_q(b: i32, q: i32) -> i32 {
    let hb = headroom(b);
    let bn = b.wrapping_shl(hb as u32);
    let inverse = (i32::MAX >> 2) / (bn >> 16);
    let error = (1i32 << 29).wrapping_sub(mul_wb(bn, inverse)).wrapping_shl(3);
    to_q((inverse << 16).wrapping_add(mul_ww(error, inverse)), 61 - hb - q)
}

/// ≈ `2^(log / 128)`.
fn from_log(log: i32) -> i32 {
    if log < 0 {
        return 0;
    }
    if log >= 3967 {
        return i32::MAX;
    }
    let (out, f) = (1i32 << (log >> 7), log & 127);
    let curve = mla_wb(f, f * (128 - f), -174);
    if log < 2048 { out + ((out * curve) >> 7) } else { out + (out >> 7) * curve }
}

/// The line-spectral codebook of a bandwidth.
struct Codebook {
    order: usize,
    step: i32,
    first: &'static [u8],
    weights: &'static [i16],
    first_table: &'static [u8],
    predictors: &'static [u8],
    select: &'static [u8],
    tables: &'static [u8],
    min_gaps: &'static [i16],
}

static NARROW: Codebook = Codebook {
    order: 10,
    step: 11796, // 0.18
    first: &t::NLSF_CB1_NB_MB_Q8,
    weights: &t::NLSF_CB1_WGHT_Q9,
    first_table: &t::NLSF_CB1_ICDF_NB_MB,
    predictors: &t::NLSF_PRED_NB_MB_Q8,
    select: &t::NLSF_CB2_SELECT_NB_MB,
    tables: &t::NLSF_CB2_ICDF_NB_MB,
    min_gaps: &t::NLSF_DELTA_MIN_NB_MB_Q15,
};

static WIDE: Codebook = Codebook {
    order: 16,
    step: 9830, // 0.15
    first: &t::NLSF_CB1_WB_Q8,
    weights: &t::NLSF_CB1_WB_WGHT_Q9,
    first_table: &t::NLSF_CB1_ICDF_WB,
    predictors: &t::NLSF_PRED_WB_Q8,
    select: &t::NLSF_CB2_SELECT_WB,
    tables: &t::NLSF_CB2_ICDF_WB,
    min_gaps: &t::NLSF_DELTA_MIN_WB_Q15,
};

impl Codebook {
    /// For each coefficient: where its table starts, and its predictor.
    fn unpack(&self, index: usize) -> ([usize; MAX_ORDER], [i32; MAX_ORDER]) {
        let (mut table, mut predictor) = ([0; MAX_ORDER], [0; MAX_ORDER]);
        for i in 0..self.order {
            let entry = usize::from(self.select[(index * self.order + i) / 2]) >> (4 * (i % 2));
            table[i] = (entry >> 1 & 7) * 9;
            predictor[i] = i32::from(self.predictors[i + (entry & 1) * (self.order - 1)]);
        }
        (table, predictor)
    }

    fn decode(&self, indices: &[i8; MAX_ORDER + 1]) -> [i16; MAX_ORDER] {
        let first = indices[0] as usize;
        let (_, predictor) = self.unpack(first);
        let mut out = [0i16; MAX_ORDER];
        let mut residual = 0i32;
        for i in (0..self.order).rev() {
            let predicted = (i32::from(residual as i16) * predictor[i]) >> 8;
            let index = i32::from(indices[i + 1]);
            residual = (index << 10) - index.signum() * 102;
            residual = predicted.wrapping_add(mul_ww(residual, self.step));
            let k = first * self.order + i;
            let value = (i32::from(residual as i16) << 14) / i32::from(self.weights[k]) + (i32::from(self.first[k]) << 7);
            out[i] = value.clamp(0, 32767) as i16;
        }
        self.stabilize(&mut out);
        out
    }

    /// Moves the frequencies apart to at least their minimal gaps.
    fn stabilize(&self, f: &mut [i16; MAX_ORDER]) {
        let n = self.order;
        let gap = |i: usize| i32::from(self.min_gaps[i]);
        for _ in 0..20 {
            let (mut worst, mut at) = (i32::from(f[0]) - gap(0), 0);
            for i in 1..=n {
                let upper = if i == n { 1 << 15 } else { i32::from(f[i]) };
                let d = upper - (i32::from(f[i - 1]) + gap(i));
                if d < worst {
                    (worst, at) = (d, i);
                }
            }
            if worst >= 0 {
                return;
            }
            if at == 0 {
                f[0] = gap(0) as i16;
            } else if at == n {
                f[n - 1] = ((1 << 15) - gap(n)) as i16;
            } else {
                let half = gap(at) >> 1;
                let low = (0..at).map(gap).sum::<i32>() + half;
                let high = (1 << 15) - (at + 1..=n).map(gap).sum::<i32>() - half;
                let center = round(i32::from(f[at - 1]) + i32::from(f[at]), 1).clamp(low, high);
                f[at - 1] = (center - half) as i16;
                f[at] = (i32::from(f[at - 1]) + gap(at)) as i16;
            }
        }
        f[..n].sort_unstable();
        f[0] = i32::from(f[0]).max(gap(0)) as i16;
        for i in 1..n {
            f[i] = f[i].max(sat16(i32::from(f[i - 1]) + gap(i)));
        }
        f[n - 1] = i32::from(f[n - 1]).min((1 << 15) - gap(n)) as i16;
        for i in (0..n - 1).rev() {
            f[i] = i32::from(f[i]).min(i32::from(f[i + 1]) - gap(i + 1)) as i16;
        }
    }
}

/// Multiplies coefficient `i` by `chirp^(i + 1)`.
fn expand(a: &mut [i32], mut chirp: i32) {
    let step = chirp - 65536;
    for v in a {
        *v = mul_ww(chirp, *v);
        chirp += round(chirp.wrapping_mul(step), 16);
    }
}

/// Is the synthesis filter of these Q12 coefficients stable (and its gain not extreme)?
fn is_stable(a: &[i16]) -> bool {
    const LIMIT: i32 = 16_773_022; // 0.99975 in Q24
    const MIN_INVERSE_GAIN: i32 = 107_374; // 1e-4 in Q30
    if a.iter().map(|&v| i32::from(v)).sum::<i32>() >= 4096 {
        return false;
    }
    let mut q = [0i32; MAX_ORDER];
    for (q, &v) in q.iter_mut().zip(a) {
        *q = i32::from(v) << 12;
    }
    let mut inverse_gain = 1i32 << 30;
    for k in (0..a.len()).rev() {
        if q[k].abs() > LIMIT {
            return false;
        }
        let reflection = -(q[k] << 7);
        let rest = (1 << 30) - mul_high(reflection, reflection);
        inverse_gain = mul_high(inverse_gain, rest) << 2;
        if inverse_gain < MIN_INVERSE_GAIN {
            return false;
        }
        if k == 0 {
            break;
        }
        let shift = 32 - rest.leading_zeros();
        let scale = i64::from(inverse_q(rest, shift as i32 + 30));
        let step = |x: i32, y: i32| {
            let product = round64(i64::from(y) * i64::from(reflection), 31) as i32;
            i32::try_from(round64(i64::from(x.saturating_sub(product)) * scale, shift)).ok()
        };
        for n in 0..k.div_ceil(2) {
            let (x, y) = (q[n], q[k - n - 1]);
            let (Some(first), Some(second)) = (step(x, y), step(y, x)) else { return false };
            q[n] = first;
            q[k - n - 1] = second;
        }
    }
    true
}

/// Line-spectral frequencies → prediction coefficients in Q12.
fn to_coefficients(f: &[i16]) -> [i16; MAX_ORDER] {
    const ORDER_16: [usize; 16] = [0, 15, 8, 7, 4, 11, 12, 3, 2, 13, 10, 5, 6, 9, 14, 1];
    const ORDER_10: [usize; 10] = [0, 9, 6, 3, 4, 5, 8, 1, 2, 7];
    let d = f.len();
    let mut cos = [0i32; MAX_ORDER];
    for (k, &v) in f.iter().enumerate() {
        let (whole, part) = (usize::from(v as u16 >> 8), i32::from(v) & 255);
        let (a, b) = (i32::from(t::LSFCOSTAB_FIX_Q12[whole]), i32::from(t::LSFCOSTAB_FIX_Q12[whole + 1]));
        cos[if d == 16 { ORDER_16[k] } else { ORDER_10[k] }] = round((a << 8) + (b - a) * part, 4);
    }
    let half = d / 2;
    let polynomial = |start: usize| {
        let mut out = [0i32; MAX_ORDER / 2 + 1];
        let times = |a: i32, b: i32| round64(i64::from(a) * i64::from(b), 16) as i32;
        out[0] = 1 << 16;
        out[1] = -cos[start];
        for k in 1..half {
            let c = cos[start + 2 * k];
            out[k + 1] = (out[k - 1] << 1).wrapping_sub(times(c, out[k]));
            for n in (2..=k).rev() {
                out[n] = out[n].wrapping_add(out[n - 2].wrapping_sub(times(c, out[n - 1])));
            }
            out[1] = out[1].wrapping_sub(c);
        }
        out
    };
    let (p, q) = (polynomial(0), polynomial(1));
    let mut a = [0i32; MAX_ORDER];
    for k in 0..half {
        let (sum, difference) = (p[k + 1].wrapping_add(p[k]), q[k + 1].wrapping_sub(q[k]));
        a[k] = 0i32.wrapping_sub(difference).wrapping_sub(sum);
        a[d - k - 1] = difference.wrapping_sub(sum);
    }
    let a = &mut a[..d];
    // make them fit 16 bits
    let mut out = [0i16; MAX_ORDER];
    let mut fits = false;
    for _ in 0..10 {
        let (mut largest, mut at) = (0, 0);
        for (k, v) in a.iter().enumerate() {
            if v.wrapping_abs() > largest {
                (largest, at) = (v.wrapping_abs(), k);
            }
        }
        let largest = round(largest, 5).min(163_838);
        if largest <= 32767 {
            fits = true;
            break;
        }
        expand(a, 65470 - ((largest - 32767) << 14) / ((largest * (at as i32 + 1)) >> 2));
    }
    for (o, v) in out.iter_mut().zip(a.iter_mut()) {
        if fits {
            *o = round(*v, 5) as i16;
        } else {
            *o = sat16(round(*v, 5));
            *v = i32::from(*o) << 5;
        }
    }
    for i in 0..16 {
        if is_stable(&out[..d]) {
            break;
        }
        expand(a, 65536 - (2 << i));
        for (o, v) in out.iter_mut().zip(a.iter()) {
            *o = round(*v, 5) as i16;
        }
    }
    out
}

/// How a frame's parameters may refer to the previous frame's.
#[derive(Clone, Copy, PartialEq)]
enum Coding {
    Independent,
    IndependentNoScaling,
    Conditional,
}

/// The transmitted parameters of a frame.
#[derive(Clone, Default)]
struct Indices {
    signal: usize,
    offset: usize,
    gains: [i32; 4],
    nlsf: [i8; MAX_ORDER + 1],
    interpolation: i32,
    lag: i32,
    contour: usize,
    period: usize,
    ltp: [usize; 4],
    scale: usize,
    seed: i32,
}

/// One channel (middle or side).
struct Channel {
    khz: usize,
    subframes: usize,
    voice: [bool; 3],
    redundant: [bool; 3],
    /// Signal type and lag index last read (also of redundant frames).
    read_signal: usize,
    read_lag: i32,
    after_reset: bool,
    gain_index: i32,
    gain: i32,
    nlsf: [i16; MAX_ORDER],
    /// The last 20 ms of output, with room for half a frame.
    history: [i16; MAX_FRAME + MAX_FRAME / 2],
    filter: [i32; MAX_ORDER],
}

impl Channel {
    fn new() -> Self {
        Self {
            khz: 0,
            subframes: 4,
            voice: [false; 3],
            redundant: [false; 3],
            read_signal: 0,
            read_lag: 0,
            after_reset: true,
            gain_index: 0,
            gain: 65536,
            nlsf: [0; MAX_ORDER],
            history: [0; MAX_FRAME + MAX_FRAME / 2],
            filter: [0; MAX_ORDER],
        }
    }

    fn set_rate(&mut self, khz: usize, subframes: usize) {
        self.subframes = subframes;
        if self.khz != khz {
            self.khz = khz;
            self.forget();
        }
    }

    fn forget(&mut self) {
        self.after_reset = true;
        self.gain_index = 10;
        self.history.fill(0);
        self.filter.fill(0);
    }

    fn frame(&self) -> usize {
        5 * self.khz * self.subframes
    }

    fn codebook(&self) -> &'static Codebook {
        if self.khz == 16 { &WIDE } else { &NARROW }
    }

    fn read_indices(&mut self, r: &mut RangeDecoder, voice: bool, coding: Coding) -> Indices {
        let mut x = Indices::default();
        let kind = if voice { r.symbol(&t::TYPE_OFFSET_VAD_ICDF) + 2 } else { r.symbol(&t::TYPE_OFFSET_NO_VAD_ICDF) };
        (x.signal, x.offset) = (kind >> 1, kind & 1);
        x.gains[0] = if coding == Coding::Conditional {
            r.symbol(&t::DELTA_GAIN_ICDF) as i32
        } else {
            let high = r.symbol(&t::GAIN_ICDF[x.signal]) << 3;
            (high + r.symbol(&t::UNIFORM8_ICDF)) as i32
        };
        for g in &mut x.gains[1..self.subframes] {
            *g = r.symbol(&t::DELTA_GAIN_ICDF) as i32;
        }
        let book = self.codebook();
        let first = r.symbol(&book.first_table[(x.signal >> 1) * 32..]);
        x.nlsf[0] = first as i8;
        let (tables, _) = book.unpack(first);
        for (i, &table) in tables[..book.order].iter().enumerate() {
            let mut v = r.symbol(&book.tables[table..]) as i32;
            if v == 0 {
                v -= r.symbol(&t::NLSF_EXT_ICDF) as i32;
            } else if v == 8 {
                v += r.symbol(&t::NLSF_EXT_ICDF) as i32;
            }
            x.nlsf[i + 1] = (v - 4) as i8;
        }
        x.interpolation = if self.subframes == 4 { r.symbol(&t::NLSF_INTERPOLATION_FACTOR_ICDF) as i32 } else { 4 };
        if x.signal == VOICED {
            let delta = if coding == Coding::Conditional && self.read_signal == VOICED { r.symbol(&t::PITCH_DELTA_ICDF) as i32 } else { 0 };
            x.lag = if delta > 0 {
                i32::from((self.read_lag + delta - 9) as i16)
            } else {
                let low: &[u8] = match self.khz {
                    8 => &t::UNIFORM4_ICDF,
                    12 => &t::UNIFORM6_ICDF,
                    _ => &t::UNIFORM8_ICDF,
                };
                let high = r.symbol(&t::PITCH_LAG_ICDF) * (self.khz / 2);
                (high + r.symbol(low)) as i32
            };
            self.read_lag = x.lag;
            x.contour = r.symbol(match (self.khz == 8, self.subframes == 4) {
                (true, true) => &t::PITCH_CONTOUR_NB_ICDF,
                (true, false) => &t::PITCH_CONTOUR_10_MS_NB_ICDF,
                (false, true) => &t::PITCH_CONTOUR_ICDF,
                (false, false) => &t::PITCH_CONTOUR_10_MS_ICDF,
            });
            x.period = r.symbol(&t::LTP_PER_INDEX_ICDF);
            let table: &[u8] = [&t::LTP_GAIN_ICDF_0[..], &t::LTP_GAIN_ICDF_1, &t::LTP_GAIN_ICDF_2][x.period];
            for l in &mut x.ltp[..self.subframes] {
                *l = r.symbol(table);
            }
            if coding == Coding::Independent {
                x.scale = r.symbol(&t::LTPSCALE_ICDF);
            }
        }
        self.read_signal = x.signal;
        x.seed = r.symbol(&t::UNIFORM4_ICDF) as i32;
        x
    }

    /// Reads a frame's parameters and excitation without synthesising it.
    fn skip(&mut self, r: &mut RangeDecoder, voice: bool, coding: Coding) {
        let x = self.read_indices(r, voice, coding);
        read_pulses(r, &x, self.frame());
    }

    /// Decodes a frame into `out` (as many samples as [`frame`](Self::frame)).
    fn decode(&mut self, r: &mut RangeDecoder, voice: bool, coding: Coding, out: &mut [i16]) {
        let x = self.read_indices(r, voice, coding);
        let pulses = read_pulses(r, &x, self.frame());
        let gains = self.gains(&x, coding);
        let order = self.codebook().order;
        let nlsf = self.codebook().decode(&x.nlsf);
        let second = to_coefficients(&nlsf[..order]);
        let interpolation = if self.after_reset { 4 } else { x.interpolation };
        let first = if interpolation < 4 {
            let mut between = self.nlsf;
            for (b, &n) in between[..order].iter_mut().zip(&nlsf) {
                *b += ((interpolation * (i32::from(n) - i32::from(*b))) >> 2) as i16;
            }
            to_coefficients(&between[..order])
        } else {
            second
        };
        self.nlsf = nlsf;
        self.synthesise(&x, &pulses, &gains, [&first[..order], &second[..order]], interpolation < 4, out);
        self.remember(out);
        self.after_reset = false;
    }

    /// A frame that did not arrive: silence.
    fn lose(&mut self) {
        let frame = self.frame();
        self.remember(&[0; MAX_FRAME][..frame]);
        self.filter.fill(0);
        self.gain_index = 10;
    }

    fn remember(&mut self, out: &[i16]) {
        let memory = 20 * self.khz;
        self.history.copy_within(out.len()..memory, 0);
        self.history[memory - out.len()..memory].copy_from_slice(out);
    }

    fn gains(&mut self, x: &Indices, coding: Coding) -> [i32; 4] {
        const OFFSET: i32 = 2 * 128 / 6 + 16 * 128;
        const SCALE: i32 = 65536 * (86 * 128 / 6) / 63;
        let mut out = [0; 4];
        for (k, o) in out[..self.subframes].iter_mut().enumerate() {
            let previous = self.gain_index;
            let next = if k == 0 && coding != Coding::Conditional {
                x.gains[0].max(previous - 16)
            } else {
                let (delta, threshold) = (x.gains[k] - 4, 8 + previous);
                previous + if delta > threshold { 2 * delta - threshold } else { delta }
            };
            self.gain_index = next.clamp(0, 63);
            *o = from_log((mla_wb(OFFSET, SCALE, self.gain_index)).min(3967));
        }
        out
    }

    fn lags(&self, x: &Indices) -> [usize; 4] {
        let khz = self.khz as i32;
        let mut out = [0; 4];
        for (k, o) in out[..self.subframes].iter_mut().enumerate() {
            let shift = match (self.khz == 8, self.subframes == 4) {
                (true, true) => t::CB_LAGS_STAGE2[k][x.contour],
                (true, false) => t::CB_LAGS_STAGE2_10_MS[k][x.contour],
                (false, true) => t::CB_LAGS_STAGE3[k][x.contour],
                (false, false) => t::CB_LAGS_STAGE3_10_MS[k][x.contour],
            };
            *o = (2 * khz + x.lag + i32::from(shift)).clamp(2 * khz, 18 * khz) as usize;
        }
        out
    }

    fn synthesise(&mut self, x: &Indices, pulses: &[i16; MAX_FRAME], gains: &[i32; 4], filters: [&[i16]; 2], interpolated: bool, out: &mut [i16]) {
        let (sub, memory, order) = (5 * self.khz, 20 * self.khz, filters[0].len());
        let offset = [[100, 240], [32, 100]][x.signal >> 1][x.offset] << 4;
        let mut excitation = [0i32; MAX_FRAME];
        let mut seed = x.seed;
        for (e, &p) in excitation.iter_mut().zip(&pulses[..out.len()]) {
            seed = 907_633_515i32.wrapping_add(seed.wrapping_mul(196_314_165));
            let p = i32::from(p);
            let v = (p << 14) - p.signum() * (80 << 4) + offset;
            *e = if seed < 0 { -v } else { v };
            seed = seed.wrapping_add(p);
        }
        let lags = if x.signal == VOICED { self.lags(x) } else { [0; 4] };
        let mut past = [0i32; 2 * MAX_FRAME]; // the whitened signal the pitch filter looks back at, Q15
        let mut state = [0i32; MAX_ORDER + 80];
        state[..MAX_ORDER].copy_from_slice(&self.filter);
        for k in 0..self.subframes {
            let a = filters[k >> 1];
            let gain = gains[k];
            let mut inverse = inverse_q(gain, 47);
            let mut adjust = 1 << 16;
            if gain != self.gain {
                adjust = div_q(self.gain, gain, 16);
                for s in &mut state[..MAX_ORDER] {
                    *s = mul_ww(adjust, *s);
                }
            }
            self.gain = gain;
            let start = k * sub;
            let residual = &mut excitation[start..start + sub];
            if x.signal == VOICED {
                let (lag, end) = (lags[k], memory + start);
                if k == 0 || (k == 2 && interpolated) {
                    let from = memory - lag - order - 2;
                    if k == 2 {
                        self.history[memory..memory + 2 * sub].copy_from_slice(&out[..2 * sub]);
                    } else {
                        inverse = mul_wb(inverse, i32::from(t::LTPSCALES_TABLE_Q14[x.scale])) << 2;
                    }
                    let signal = &self.history[start + from..start + memory];
                    for (i, w) in signal.windows(order + 1).enumerate() {
                        let predicted = a.iter().zip(w[..order].iter().rev()).fold(0i32, |s, (&c, &v)| s.wrapping_add(i32::from(c) * i32::from(v)));
                        let white = sat16(round((i32::from(w[order]) << 12).wrapping_sub(predicted), 12));
                        past[start + from + order + i] = mul_wb(inverse, i32::from(white));
                    }
                } else if adjust != 1 << 16 {
                    for p in &mut past[end - lag - 2..end] {
                        *p = mul_ww(adjust, *p);
                    }
                }
                let book: &[[i8; 5]] = [&t::LTP_GAIN_VQ_0[..], &t::LTP_GAIN_VQ_1, &t::LTP_GAIN_VQ_2][x.period];
                let taps = book[x.ltp[k]].map(|v| i32::from(v) << 7);
                for (i, e) in residual.iter_mut().enumerate() {
                    let at = end + i - lag + 2;
                    let predicted = taps.iter().enumerate().fold(2, |s, (j, &b)| mla_wb(s, past[at - j], b));
                    *e = e.wrapping_add(predicted.wrapping_shl(1));
                    past[end + i] = e.wrapping_shl(1);
                }
            }
            let gain = gain >> 6;
            for (i, (&e, o)) in residual.iter().zip(&mut out[start..start + sub]).enumerate() {
                let predicted = a.iter().zip(state[MAX_ORDER + i - order..MAX_ORDER + i].iter().rev()).fold(order as i32 / 2, |s, (&c, &v)| mla_wb(s, v, i32::from(c)));
                let v = e.saturating_add(shl_sat(predicted, 4));
                state[MAX_ORDER + i] = v;
                *o = sat16(round(mul_ww(v, gain), 8));
            }
            state.copy_within(sub..sub + MAX_ORDER, 0);
        }
        self.filter.copy_from_slice(&state[..MAX_ORDER]);
    }
}

/// Shares `count` pulses among the 2ⁿ places of `out`, half by half.
fn share(r: &mut RangeDecoder, count: usize, out: &mut [i16]) {
    if count == 0 || out.len() == 1 {
        out.fill(count as i16);
        return;
    }
    let table: &[u8] = match out.len() {
        2 => &t::SHELL_CODE_TABLE0,
        4 => &t::SHELL_CODE_TABLE1,
        8 => &t::SHELL_CODE_TABLE2,
        _ => &t::SHELL_CODE_TABLE3,
    };
    let left = r.symbol(&table[usize::from(t::SHELL_CODE_TABLE_OFFSETS[count])..]);
    let (a, b) = out.split_at_mut(out.len() / 2);
    share(r, left, a);
    share(r, count.saturating_sub(left), b);
}

fn read_pulses(r: &mut RangeDecoder, x: &Indices, frame: usize) -> [i16; MAX_FRAME] {
    let mut pulses = [0i16; MAX_FRAME];
    let blocks = frame.div_ceil(16);
    let level = r.symbol(&t::RATE_LEVELS_ICDF[x.signal >> 1]);
    let (mut counts, mut low_bits) = ([0usize; MAX_FRAME / 16], [0u32; MAX_FRAME / 16]);
    for (count, low) in counts[..blocks].iter_mut().zip(&mut low_bits) {
        *count = r.symbol(&t::PULSES_PER_BLOCK_ICDF[level]);
        while *count == 17 {
            *low += 1;
            *count = r.symbol(&t::PULSES_PER_BLOCK_ICDF[9][usize::from(*low == 10)..]);
        }
    }
    for (block, &count) in pulses.chunks_exact_mut(16).zip(&counts[..blocks]) {
        share(r, count, block);
    }
    for (block, &low) in pulses.chunks_exact_mut(16).zip(&low_bits[..blocks]) {
        if low > 0 {
            for p in block {
                for _ in 0..low {
                    *p = (*p << 1) + r.symbol(&t::LSB_ICDF) as i16;
                }
            }
        }
    }
    let signs = &t::SIGN_ICDF[7 * (x.offset + 2 * x.signal)..];
    for ((block, &count), &low) in pulses.chunks_exact_mut(16).zip(&counts[..blocks]).zip(&low_bits) {
        if count > 0 || low > 0 {
            let table = [signs[count.min(6)], 0];
            for p in block.iter_mut().filter(|p| **p > 0) {
                if r.symbol(&table) == 0 {
                    *p = -*p;
                }
            }
        }
    }
    pulses
}

/// 8, 12 or 16 kHz → 16 kHz, with the delays libopus uses to keep the bandwidths in step.
struct ToWide {
    khz: usize,
    delay: Vec<i16>,
    filter: [i32; 6],
    tail: [i16; 8],
}

impl ToWide {
    fn new(khz: usize) -> Self {
        let delay = match khz {
            8 => 2,
            12 => 4,
            _ => 12,
        };
        Self { khz, delay: vec![0; delay], filter: [0; 6], tail: [0; 8] }
    }

    fn run(&mut self, input: &[i16], out: &mut Vec<i16>) {
        self.delay.extend_from_slice(input);
        let delayed = std::mem::take(&mut self.delay);
        let (now, later) = delayed.split_at(input.len());
        self.delay = later.to_vec();
        match self.khz {
            16 => out.extend_from_slice(now),
            8 => self.double(now, out),
            _ => {
                let mut buffer = self.tail.to_vec();
                self.double(now, &mut buffer);
                // every 1.5th of the doubled samples
                for i in 0..now.len() * 4 / 3 {
                    let (at, part) = (i * 3 / 2, (i % 2) * 6);
                    let (a, b) = (&t::RESAMPLER_FRAC_FIR_12[part], &t::RESAMPLER_FRAC_FIR_12[11 - part]);
                    let sum: i32 = a.iter().chain(b.iter().rev()).zip(&buffer[at..]).fold(0, |s, (&c, &v)| s.wrapping_add(i32::from(c) * i32::from(v)));
                    out.push(sat16(round(sum, 15)));
                }
                self.tail.copy_from_slice(&buffer[buffer.len() - 8..]);
            }
        }
    }

    /// Two chains of three all-pass sections, one per output phase.
    fn double(&mut self, input: &[i16], out: &mut Vec<i16>) {
        const PHASES: [[i32; 3]; 2] = [[1746, 14986, 39083 - 65536], [6854, 25769, 55542 - 65536]];
        for &v in input {
            for (coefficients, state) in PHASES.iter().zip(self.filter.chunks_exact_mut(3)) {
                let mut signal = i32::from(v) << 10;
                for (k, (&c, s)) in coefficients.iter().zip(state).enumerate() {
                    let y = signal.wrapping_sub(*s);
                    let x = if k == 2 { mla_wb(y, y, c) } else { mul_wb(y, c) };
                    (signal, *s) = (s.wrapping_add(x), signal.wrapping_add(x));
                }
                out.push(sat16(round(signal, 10)));
            }
        }
    }
}

/// The decoder of the SILK part of a stream: 16 kHz mono output.
pub(super) struct Silk {
    middle: Channel,
    side: Channel,
    channels: usize,
    side_was_absent: bool,
    /// The output runs one sample late, as libopus's does.
    last: i16,
    to_wide: ToWide,
}

impl Silk {
    pub(super) fn new() -> Self {
        Self { middle: Channel::new(), side: Channel::new(), channels: 0, side_was_absent: false, last: 0, to_wide: ToWide::new(0) }
    }

    /// Decodes an Opus frame of `ms` (10, 20, 40, 60) milliseconds; `None` for one that was lost or not sent.
    pub(super) fn decode(&mut self, data: Option<&[u8]>, khz: usize, ms: usize, stereo: bool, out: &mut Vec<i16>) {
        let channels = 1 + usize::from(stereo);
        if channels > self.channels {
            self.side = Channel::new();
        }
        self.channels = channels;
        let (frames, subframes) = (ms.div_ceil(20), if ms == 10 { 2 } else { 4 });
        if self.to_wide.khz != khz {
            self.to_wide = ToWide::new(khz);
        }
        self.middle.set_rate(khz, subframes);
        self.side.set_rate(khz, subframes);
        let length = self.middle.frame();
        let mut pcm = [0i16; MAX_FRAME + 1];
        let Some(data) = data else {
            for _ in 0..frames {
                pcm[0] = self.last;
                self.last = 0;
                self.middle.lose();
                self.side.lose();
                self.to_wide.run(&pcm[..length], out);
                pcm.fill(0);
            }
            return;
        };
        let r = &mut RangeDecoder::new(data);
        self.headers(r, frames, stereo);
        for i in 0..frames {
            let mut middle_only = false;
            if stereo {
                skip_stereo_prediction(r);
                middle_only = !self.side.voice[i] && r.symbol(&t::STEREO_ONLY_CODE_MID_ICDF) == 1;
                if !middle_only && self.side_was_absent {
                    self.side.forget();
                }
            }
            let coding = if i == 0 { Coding::Independent } else { Coding::Conditional };
            pcm[0] = self.last;
            self.middle.decode(r, self.middle.voice[i], coding, &mut pcm[1..=length]);
            self.last = pcm[length];
            if stereo && !middle_only {
                let coding = match i {
                    0 => Coding::Independent,
                    _ if self.side_was_absent => Coding::IndependentNoScaling,
                    _ => Coding::Conditional,
                };
                self.side.skip(r, self.side.voice[i], coding);
            }
            self.side_was_absent = middle_only;
            self.to_wide.run(&pcm[..length], out);
        }
    }

    /// Voice flags, then the redundant copies of earlier frames, which are read past.
    fn headers(&mut self, r: &mut RangeDecoder, frames: usize, stereo: bool) {
        let mut any = [false; 2];
        for (n, any) in any.iter_mut().enumerate().take(1 + usize::from(stereo)) {
            let c = if n == 0 { &mut self.middle } else { &mut self.side };
            for v in &mut c.voice[..frames] {
                *v = r.flag();
            }
            *any = r.flag();
        }
        for (n, any) in any.into_iter().enumerate() {
            let c = if n == 0 { &mut self.middle } else { &mut self.side };
            c.redundant = [false; 3];
            if any {
                let bits = match frames {
                    1 => 1,
                    2 => r.symbol(&t::LBRR_FLAGS_2_ICDF) + 1,
                    _ => r.symbol(&t::LBRR_FLAGS_3_ICDF) + 1,
                };
                for (i, f) in c.redundant[..frames].iter_mut().enumerate() {
                    *f = bits >> i & 1 == 1;
                }
            }
        }
        for i in 0..frames {
            for n in 0..1 + usize::from(stereo) {
                if n == 0 && stereo && self.middle.redundant[i] {
                    skip_stereo_prediction(r);
                    if !self.side.redundant[i] {
                        r.symbol(&t::STEREO_ONLY_CODE_MID_ICDF);
                    }
                }
                let c = if n == 0 { &mut self.middle } else { &mut self.side };
                if c.redundant[i] {
                    let coding = if i > 0 && c.redundant[i - 1] { Coding::Conditional } else { Coding::Independent };
                    c.skip(r, true, coding);
                }
            }
        }
    }
}

fn skip_stereo_prediction(r: &mut RangeDecoder) {
    r.symbol(&t::STEREO_PRED_JOINT_ICDF);
    for _ in 0..2 {
        r.symbol(&t::UNIFORM3_ICDF);
        r.symbol(&t::UNIFORM5_ICDF);
    }
}
