"""Independent reference data for tests/unicode_test.rs, from Python's unicodedata.

Run from this directory: python3 -I gen_unicode_fixtures.py
Python's unicodedata.unidata_version must equal src/unicode UNICODE_VERSION.
"""
import random
import unicodedata as u

assert u.unidata_version == "16.0.0", u.unidata_version


def ranges(pred):
    out, start = [], None
    for cp in range(0x110001):
        inside = cp <= 0x10FFFF and pred(cp)
        if inside and start is None:
            start = cp
        elif not inside and start is not None:
            out.append((start, cp - 1))
            start = None
    return out


def hexs(s):
    return " ".join(f"{ord(c):X}" for c in s)


def is_scalar(cp):
    return not 0xD800 <= cp <= 0xDFFF


with open("letters.txt", "w") as f:
    for lo, hi in ranges(lambda cp: is_scalar(cp) and u.category(chr(cp)).startswith("L")):
        f.write(f"{lo:X} {hi:X}\n")
with open("numbers.txt", "w") as f:
    for lo, hi in ranges(lambda cp: is_scalar(cp) and u.category(chr(cp)).startswith("N")):
        f.write(f"{lo:X} {hi:X}\n")
with open("combining.txt", "w") as f:
    for cp in range(0x110000):
        if is_scalar(cp) and u.combining(chr(cp)):
            f.write(f"{cp:X} {u.combining(chr(cp))}\n")

cases = []
# every single code point that NFC changes
for cp in range(0x110000):
    if is_scalar(cp):
        c = chr(cp)
        n = u.normalize("NFC", c)
        if n != c:
            cases.append(c)
# every decomposed form, also with its marks in reverse order (Hangul is algorithmic:
# every 97th syllable is enough)
for cp in range(0x110000):
    if is_scalar(cp) and not (0xAC00 <= cp <= 0xD7A3 and cp % 97):
        d = u.normalize("NFD", chr(cp))
        if len(d) > 1:
            cases.append(d)
            cases.append(d[0] + d[:0:-1])
# random mixtures of starters, marks, Hangul jamo and syllables
rng = random.Random(42)
pool = [chr(c) for c in list(range(0x41, 0x7B)) + list(range(0x300, 0x370)) + list(range(0x410, 0x450))
        + [0x1100, 0x1161, 0x11A8, 0xAC00, 0xAC01, 0x0F71, 0x0F72, 0x0F80, 0x05B0, 0x05C1, 0x0928, 0x093C, 0x1E36, 0x0323]]
for _ in range(3000):
    cases.append("".join(rng.choice(pool) for _ in range(rng.randint(1, 8))))
with open("nfc.txt", "w") as f:
    for s in cases:
        f.write(f"{hexs(s)};{hexs(u.normalize('NFC', s))}\n")
print(len(cases), "NFC cases")
