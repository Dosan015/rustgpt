"""Independent reference for rust_cuda::fp8 (stdlib only, exact rationals).

Writes fp8_cases.txt: every code's value, and f32 inputs with the code that
cvt.rn.satfinite gives (nearest value, ties to the even code, saturation at the largest
finite value, sign kept). Run: python3 -I gen_fp8_fixtures.py > fp8_cases.txt
"""
import random
import struct
from fractions import Fraction

FORMATS = {"e4m3": (4, 3, 7), "e5m2": (5, 2, 15)}


def value(fmt, code):
    """Exact value of a code as a Fraction, or 'nan' / 'inf' / '-inf'."""
    eb, mb, bias = FORMATS[fmt]
    sign = -1 if code & 0x80 else 1
    e = (code >> mb) & ((1 << eb) - 1)
    m = code & ((1 << mb) - 1)
    if fmt == "e4m3" and e == 15 and m == 7:
        return "nan"
    if fmt == "e5m2" and e == 31:
        return "nan" if m else ("inf" if sign > 0 else "-inf")
    if e == 0:
        v = Fraction(m, 1 << mb) * Fraction(2) ** (1 - bias)
    else:
        v = (1 + Fraction(m, 1 << mb)) * Fraction(2) ** (e - bias)
    return sign * v


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_of_bits(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


def exact(b):
    """Exact value of f32 bits (finite)."""
    s = -1 if b >> 31 else 1
    e = (b >> 23) & 0xFF
    m = b & 0x7FFFFF
    if e == 0:
        return s * Fraction(m, 1 << 23) * Fraction(2) ** -126
    return s * (1 + Fraction(m, 1 << 23)) * Fraction(2) ** (e - 127)


def finite_positive(fmt):
    return [(c, value(fmt, c)) for c in range(0x80) if value(fmt, c) not in ("nan", "inf", "-inf")]


def encode(fmt, b):
    e = (b >> 23) & 0xFF
    if e == 0xFF and b & 0x7FFFFF:
        return 0x7F
    sign = 0x80 if b >> 31 else 0
    table = finite_positive(fmt)
    top_code, top = table[-1]
    if e == 0xFF:
        return sign | top_code
    a = abs(exact(b))
    if a >= top:
        return sign | top_code
    best = min(table, key=lambda cv: (abs(cv[1] - a), cv[0] & 1))
    return sign | best[0]


def main():
    rng = random.Random(7)
    for fmt in FORMATS:
        for code in range(256):
            v = value(fmt, code)
            text = v if isinstance(v, str) else f"{f32_bits(float(v)) | (code & 0x80) << 24:08x}"  # -0 keeps its sign
            print(f"decode {fmt} {code} {text}")
        inputs = set()
        table = finite_positive(fmt)
        for (_, lo), (_, hi) in zip(table, table[1:]):
            mid = float((lo + hi) / 2)  # exact in f32 for these formats
            mb = f32_bits(mid)
            for b in (mb - 1, mb, mb + 1, f32_bits(float(lo))):
                inputs.update((b, b | 0x80000000))
        top = float(table[-1][1])
        for x in (0.0, top, top * 1.01, top * 1000.0, 3.0e38, float("inf"), 1e-30, 1e-45):
            inputs.update((f32_bits(x), f32_bits(x) | 0x80000000))
        for _ in range(3000):
            x = rng.uniform(-1, 1) * 2.0 ** rng.randint(-20, 18)
            inputs.add(f32_bits(x))
        for b in sorted(inputs):
            print(f"encode {fmt} {b:08x} {encode(fmt, b)}")
        inputs_nan = 0x7FC00000
        print(f"encode {fmt} {inputs_nan:08x} {encode(fmt, inputs_nan)}")


main()
