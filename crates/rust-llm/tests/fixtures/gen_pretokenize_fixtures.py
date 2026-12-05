"""Independent reference splits for tests/pretokenize_test.rs, using Python's `re` engine:
pretokenize.jsonl (Qwen), pretokenize_llama3.jsonl (Llama 3, digits in threes) and
pretokenize_qwen35.jsonl (Qwen3.5, marks count as letters; with extra mark-heavy samples).

The patterns need \\p{L}, \\p{M} and \\p{N}, which `re` lacks, so they are spelled out as
character classes built from unicodedata; \\s is the White_Space property.
Run from this directory: python3 -I gen_pretokenize_fixtures.py
"""
import json
import random

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen_pattern import LLAMA3_PATTERN, PATTERN, QWEN35_PATTERN  # noqa: E402


samples = [
    "", " ", "\n", "x", "  ", "1 2", "Hello world", "Hello  world", "Hello   world",
    "I'm here. They'll go, we've won; it's 'quoted' text", "DON'T SHOUT", "I'D", "rock'n'roll",
    "'s'S'\u017f", "''", "' s", "'hello", "Қазақстан Республикасы — 1991 жылы тәуелсіздік алды!",
    "Привет, мир!", "Абай Құнанбайұлы (1845–1904) — ақын.", "12345 3.14 1,000,000 ²³ Ⅻ",
    "a\tb", "line1\nline2", "a\r\n\r\nb", "  leading", "trailing  ", "x \n y", "\n\n\n", "a \n\n b",
    "tab\t\n", " \t \n \t x", "Hello!!! ...", "a+b=c", "foo()\n", "x == y\n\n", "<html>", "--- ",
    "a,b", "!!\n\n", "fn main() {\n    println!(\"hi\");\n}\n", "你好世界",
    "emoji \U0001F600\U0001F44D test", "e\u0301 café", "क\u093fत\u093eब",
    "a\u00a0b", "a\u3000b", "a\u2003 b", " 's", "x\r\ny", "end.\r\n", "    indented\n        more",
    "<|im_start|>user", "100%", "$5.00", "C++ / C#", "\u02bc\u02bc", "½", "a\u200bb",
    "1234567", "12 345", "x1234y", "٣٤٥٦", "²³⁴⁵", "1²3",
]
rng = random.Random(7)
pool = ["a", "Z", "Қ", "1", "٣", " ", " ", "\t", "\n", "\r", "'", "s", "S", "t", "l", "e", "!", ".",
        "é", "\u0301", "\U0001F600", "\u00a0", "五", "\u017f", "-", "\u2003", "²"]
for _ in range(3000):
    samples.append("".join(rng.choice(pool) for _ in range(rng.randint(1, 12))))

# marks (Mn, Mc, Me) in every position a pattern cares about
marks = [
    "\u0301", "a\u0301", "\u0301a", " \u0301", " \u0301a", "!\u0301", "!\u0301a", "1\u0301", "\u0301\u0301 x",
    "\n\u0301a", "\u0301\n", "x \u0301\u0301!", "Қаза\u0306қ", "и\u0306 й", "क\u093fत\u093eब", "\u20dd(x)\u20dd",
    "'\u0301s", "a'\u0301", "\u0483\u0489 Привет", "e\u0301\u0327 ...\u0301", "\t\u0301\t",
]
rng35 = random.Random(8)
pool35 = pool + ["\u093f", "\u20dd", "\u0306", "й", "\u0483"]
extra = ["".join(rng35.choice(pool35) for _ in range(rng35.randint(1, 12))) for _ in range(3000)]
outputs = (("pretokenize.jsonl", PATTERN, samples), ("pretokenize_llama3.jsonl", LLAMA3_PATTERN, samples),
           ("pretokenize_qwen35.jsonl", QWEN35_PATTERN, samples + marks + extra))
for name, pattern, texts in outputs:
    with open(name, "w", encoding="utf-8") as f:
        for s in texts:
            pieces = pattern.findall(s)
            assert "".join(pieces) == s, (s, pieces)  # the pattern matches every character
            f.write(json.dumps([s] + pieces, ensure_ascii=True) + "\n")
print(len(samples), "samples")
