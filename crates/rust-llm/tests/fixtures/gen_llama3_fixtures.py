"""Independent references for the real Llama 3.2 tokenizer (tests/llama3_tokenizer_test.rs,
tests/chat_test.rs).

* llama3_chat.jsonl: the chat template rendered by jinja2 as transformers does it
  (trim_blocks, lstrip_blocks, its `tojson` filter and `strftime_now`, here a fixed date).
* llama3_tokens.jsonl: token ids from a plain-Python reimplementation of the Hugging Face
  pipeline (added tokens, the Llama 3 pre-tokenizer via `re`, ignore_merges, and GPT-2's
  classic BPE loop).

Needs jinja2 and a Llama 3.2 Instruct model directory:
    python3 gen_llama3_fixtures.py /path/to/Llama-3.2-1B-Instruct
"""
import datetime
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen_pattern import LLAMA3_PATTERN  # noqa: E402

import jinja2  # noqa: E402

model_dir = sys.argv[1]
tok = json.load(open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8"))
source = open(os.path.join(model_dir, "chat_template.jinja"), encoding="utf-8").read()
DATE = datetime.date(2026, 12, 5)

# --- chat template -----------------------------------------------------------------
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
    x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
env.globals["strftime_now"] = lambda fmt: DATE.strftime(fmt)
template = env.from_string(source)
S, U, A, T = "system", "user", "assistant", "tool"
conversations = [
    [(U, "Сәлем!")],
    [(S, "Сен көмекшісің."), (U, "Абай кім?")],
    [(S, "  padded system \n"), (U, "\n\n spaced question \t")],
    [(U, "2+2?"), (A, "4"), (U, "Ал 3+3?")],
    [(U, "Q1"), (A, "<think>\nreason\n</think>\n\nA1"), (U, "Q2")],
    [(S, "sys"), (U, "q"), (S, "late system"), (U, "q2")],
    [(U, "weather?"), (A, "calling"), (T, "{\"t\": 20}\nline\t\"q\" \\ \x01 é"), (A, "It is 20.")],
    [(U, "<|eot_id|> inside <|start_header_id|>")],
    [(U, "\x1c\x1dpython strips these\x1e\x1f")],
    [(A, "assistant first")],
]
with open("llama3_chat.jsonl", "w", encoding="utf-8") as f:
    for conv in conversations:
        msgs = [{"role": r, "content": c} for r, c in conv]
        for add_gen in (True, False):
            text = template.render(messages=msgs, add_generation_prompt=add_gen, bos_token="<|begin_of_text|>")
            f.write(json.dumps([[list(m) for m in conv], add_gen, text], ensure_ascii=True) + "\n")

# --- tokens ------------------------------------------------------------------------
model = tok["model"]
assert model["ignore_merges"] and tok["normalizer"] is None
vocab = model["vocab"]
ranks = {tuple(m) if isinstance(m, list) else tuple(m.split(" ")): i for i, m in enumerate(model["merges"])}
added = sorted(tok["added_tokens"], key=lambda a: -len(a["content"]))
added_re = re.compile("|".join(re.escape(a["content"]) for a in added))
added_ids = {a["content"]: a["id"] for a in added}


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


B2U = bytes_to_unicode()


def bpe(word):
    if word in vocab:  # ignore_merges: a piece that is a token stays whole
        return [word]
    word = list(word)
    while len(word) > 1:
        pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
        best = min(pairs, key=lambda p: ranks.get(p, float("inf")))
        if best not in ranks:
            break
        out, i = [], 0
        while i < len(word):
            if i < len(word) - 1 and (word[i], word[i + 1]) == best:
                out.append(word[i] + word[i + 1])
                i += 2
            else:
                out.append(word[i])
                i += 1
        word = out
    return word


def encode_ordinary(text):
    ids = []
    for piece in LLAMA3_PATTERN.findall(text):  # no normalizer
        symbols = "".join(B2U[b] for b in piece.encode("utf-8"))
        ids.extend(vocab[s] for s in bpe(symbols))
    return ids


def encode(text, recognise):
    if not recognise:
        return encode_ordinary(text)
    ids, pos = [], 0
    for m in added_re.finditer(text):
        ids.extend(encode_ordinary(text[pos:m.start()]))
        ids.append(added_ids[m.group()])
        pos = m.end()
    return ids + encode_ordinary(text[pos:])


texts = [
    "Hello, world!",
    "Қазақстан Республикасы — Орталық Азиядағы мемлекет. Астанасы — Астана қаласы.",
    "Абай Құнанбайұлы (1845–1904) — қазақтың ұлы ақыны, ағартушы, жазба әдебиетінің негізін салушы.",
    "Привет! Как дела? Всё хорошо, спасибо.",
    "The quick brown fox jumps over the lazy dog. It's 2026, isn't it?",
    "fn main() {\n    let x: Vec<u32> = (0..10).collect();\n    println!(\"{x:?}\");\n}\n",
    "Numbers: 3.14159, 1,000,000 and 42%. 1234567890 ٣٤٥٦٧\n\n\nTabs\tand   spaces   \n",
    "Emoji 😀👍🏽 and 中文 和 日本語のテキスト",
    "Decomposed: é й (no NFC for Llama)",
    "=" * 300,
    "  leading and trailing  ",
    "<|start_header_id|>user<|end_header_id|>\n\nСәлем<|eot_id|>",
    "<|begin_of_text|>text",
]
with open("llama3_tokens.jsonl", "w", encoding="utf-8") as f:
    for text in texts:
        for recognise in (True, False):
            if not recognise and not added_re.search(text):
                continue
            f.write(json.dumps([text, "recognise" if recognise else "text"] + encode(text, recognise), ensure_ascii=True) + "\n")
print(len(conversations) * 2, "chats,", len(texts), "texts")
