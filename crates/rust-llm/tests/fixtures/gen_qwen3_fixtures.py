"""Independent references for the real Qwen3 tokenizer (tests/qwen3_tokenizer_test.rs,
tests/chat_test.rs).

* qwen3_chat.jsonl: the chat template rendered by jinja2 from tokenizer_config.json.
* qwen3_tokens.jsonl: token ids from a plain-Python reimplementation of the Hugging Face
  pipeline (added tokens, NFC, the pre-tokenizer via `re`, and GPT-2's classic BPE loop,
  a different algorithm from the Rust heap-based one).

Needs jinja2 (pip install jinja2) and a Qwen3 model directory:
    python3 gen_qwen3_fixtures.py /path/to/Qwen3-0.6B
"""
import json
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen_pattern import PATTERN  # noqa: E402

import jinja2  # noqa: E402

model_dir = sys.argv[1]
tok = json.load(open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8"))
config = json.load(open(os.path.join(model_dir, "tokenizer_config.json"), encoding="utf-8"))

# --- chat template -----------------------------------------------------------------
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)  # as transformers does
template = env.from_string(config["chat_template"])
S = "system"
U = "user"
A = "assistant"
T = "tool"
conversations = [
    [(U, "Сәлем!")],
    [(S, "Сен көмекшісің."), (U, "Абай кім?")],
    [(U, "2+2?"), (A, "4"), (U, "Ал 3+3?")],
    [(U, "Q1"), (A, "<think>\nreason one\n</think>\n\nA1"), (U, "Q2"), (A, "<think>r2</think>A2")],
    [(U, "Q"), (A, "\n\n<think>\n\nthinking\n\n</think>\n\n\nanswer")],
    [(S, "sys"), (U, "q"), (S, "late system"), (U, "q2")],
    [(U, "weather?"), (A, "calling"), (T, "{\"t\": 20}"), (T, "{\"t\": 21}"), (A, "It is 20.")],
    [(U, "<tool_response>x</tool_response>")],
    [(U, "a"), (A, "b <think>no close")],
    [(A, "<think>only</think>assistant first")],
]
with open("qwen3_chat.jsonl", "w", encoding="utf-8") as f:
    for conv in conversations:
        msgs = [{"role": r, "content": c} for r, c in conv]
        for add_gen, thinking in [(True, True), (True, False), (False, True)]:
            kwargs = {"messages": msgs, "add_generation_prompt": add_gen}
            if not thinking:
                kwargs["enable_thinking"] = False
            text = template.render(**kwargs)
            f.write(json.dumps([[list(m) for m in conv], add_gen, thinking, text], ensure_ascii=True) + "\n")

# --- tokens ------------------------------------------------------------------------
vocab = tok["model"]["vocab"]
ranks = {tuple(m) if isinstance(m, list) else tuple(m.split(" ")): i for i, m in enumerate(tok["model"]["merges"])}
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
    for piece in PATTERN.findall(unicodedata.normalize("NFC", text)):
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
    "Numbers: 3.14159, 1,000,000 and 42%.\n\n\nTabs\tand   spaces   \n",
    "Emoji 😀👍🏽 and 中文 和 日本語のテキスト",
    "Decomposed: é й (NFC makes them é й)",
    "=" * 300,
    "  leading and trailing  ",
    "<|im_start|>user\nСәлем<|im_end|>\n<|im_start|>assistant\n",
    "text with <think> inside and <tool_call> too",
]
with open("qwen3_tokens.jsonl", "w", encoding="utf-8") as f:
    for text in texts:
        for recognise in (True, False):
            if not recognise and not added_re.search(text):
                continue
            f.write(json.dumps([text, "recognise" if recognise else "text"] + encode(text, recognise), ensure_ascii=True) + "\n")
print(len(conversations) * 3, "chats,", len(texts), "texts")
