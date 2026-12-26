"""Independent references for Phi-3's tokenizer and chat template (SPEC §5i E4.3;
tests/phi3_tokenizer_test.rs, tests/chat_test.rs).

* phi3_chat.jsonl: [messages, rendered] with the template (phi3.jinja, copied from
  microsoft/Phi-3-mini-4k-instruct's tokenizer_config.json; MIT) rendered by jinja2 as
  transformers does it (trim_blocks, lstrip_blocks).
* phi3_tokens.jsonl (needs the model directory): [text, "recognise" | "as_text", ids...] for plain
  texts and ["chat", index, ids...] for the rendered conversations (tokenized as transformers
  tokenizes a rendered chat: control tokens recognised), from a plain-Python reimplementation of
  Hugging Face's pipeline for this tokenizer: added tokens cut out first (recognise: all; as_text:
  only the non-special ones, such as "</s>"), each match taking the whitespace before it (lstrip)
  or after it (rstrip: "<|user|>", "<|end|>", ...) along; then per piece "▁" + text with spaces as
  "▁", characters (or their <0xXX> byte tokens) and GPT-2's classic BPE loop. With --check, also
  compares with the `tokenizers` package (not a project dependency; < 1: version 1.0 has no
  `Tokenizer.encode`).

    python3 gen_phi3_fixtures.py                                       (phi3_chat.jsonl only)
    python3 gen_phi3_fixtures.py /path/to/Phi-3-mini-4k-instruct [--check]
"""
import json
import os
import sys

import jinja2

HERE = os.path.dirname(os.path.abspath(__file__))
source = open(os.path.join(HERE, "phi3.jinja"), encoding="utf-8").read()
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
template = env.from_string(source)
S, U, A = "system", "user", "assistant"
CONVERSATIONS = [
    [(U, "Hello!")],
    [(S, "You are a helpful assistant."), (U, "What is the capital of France?")],
    [(U, "2+2?"), (A, "4"), (U, "And 3+3?")],
    [(S, "Answer in Kazakh."), (U, "Сәлем!"), (A, "  Сәлеметсіз бе!  \n"), (U, "Абай кім?")],
    [(U, "  padded question \n"), (A, "answer"), (U, "\tnext")],
    [(U, "a </s> inside and <|end|> as text"), (A, "ok")],
    [(S, "sys"), (U, "one"), (A, "two"), (U, "three"), (A, "four"), (U, "five")],
]
rendered = []
with open(os.path.join(HERE, "phi3_chat.jsonl"), "w", encoding="utf-8") as f:
    for conv in CONVERSATIONS:
        messages = [{"role": r, "content": c} for r, c in conv]
        text = template.render(messages=messages, bos_token="<s>", eos_token="<|endoftext|>", add_generation_prompt=True)
        rendered.append(text)
        f.write(json.dumps([messages, text], ensure_ascii=False) + "\n")
    # without the generation prompt the template ends with the eos token
    messages = [{"role": U, "content": "Hi"}, {"role": A, "content": "Hello"}]
    text = template.render(messages=messages, bos_token="<s>", eos_token="<|endoftext|>", add_generation_prompt=False)
    f.write(json.dumps([messages, text], ensure_ascii=False) + "\n")
print("wrote phi3_chat.jsonl")
if len(sys.argv) < 2:
    sys.exit(0)

model_dir = sys.argv[1]
tok = json.load(open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8"))
model = tok["model"]
assert model["type"] == "BPE" and model["byte_fallback"] and tok["pre_tokenizer"] is None
vocab = model["vocab"]
ranks = {tuple(m) if isinstance(m, list) else tuple(m.split(" ")): i for i, m in enumerate(model["merges"])}
added = tok["added_tokens"]


def bpe(symbols):
    while len(symbols) > 1:
        pairs = {(symbols[i], symbols[i + 1]) for i in range(len(symbols) - 1)}
        best = min(pairs, key=lambda p: ranks.get(p, float("inf")))
        if best not in ranks:
            break
        out, i = [], 0
        while i < len(symbols):
            if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == best:
                out.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        symbols = out
    return symbols


def encode_piece(text):
    if not text:
        return []
    text = "▁" + text.replace(" ", "▁")
    symbols = []
    for c in text:
        if c in vocab:
            symbols.append(c)
        else:
            symbols.extend("<0x%02X>" % b for b in c.encode("utf-8"))
    return [vocab[s] for s in bpe(symbols)]


def encode(text, recognise):
    """Leftmost, then longest added token; its lstrip/rstrip take the whitespace around it."""
    usable = [a for a in added if recognise or not a["special"]]
    ids, pos = [], 0
    while True:
        best = None
        for start in range(pos, len(text)):
            for a in usable:
                if text.startswith(a["content"], start) and (best is None or len(a["content"]) > len(best[1]["content"])):
                    best = (start, a)
            if best:
                break
        if best is None:
            return ids + encode_piece(text[pos:])
        start, a = best
        end = start + len(a["content"])
        cut = start
        if a["lstrip"]:
            while cut > pos and text[cut - 1].isspace():
                cut -= 1
        if a["rstrip"]:
            while end < len(text) and text[end].isspace():
                end += 1
        ids += encode_piece(text[pos:cut])
        ids.append(a["id"])
        pos = end


TEXTS = [
    "Hello world! Сәлем, қалайсың?",
    "  two leading spaces and  two inside  ",
    "Tabs\tand\r\nwindows lines\n\n\nthree newlines",
    "Қазақстанның астанасы — Астана. Ғ, қ, ң, ө, ұ, ү, һ, і.",
    "emoji 🙂🚀 and 中文。",
    "a </s>  b",
    "a</s>\n\n b",
    "<|user|>\nHello<|end|>\n<|assistant|>\n",
    "<|user|> \t\n hi",
    "<|end|><|end|>\n\n\nx",
    "end<|endoftext|> after",
    "x <|placeholder1|>   y",
    "\u00a0nbsp\u00a0",
    "▁already marked▁",
]

with open(os.path.join(HERE, "phi3_tokens.jsonl"), "w", encoding="utf-8") as f:
    for text in TEXTS:
        for mode in ("recognise", "as_text"):
            f.write(json.dumps([text, mode] + encode(text, mode == "recognise"), ensure_ascii=True) + "\n")
    for i, text in enumerate(rendered):
        f.write(json.dumps(["chat", i] + encode(text, True)) + "\n")
print("wrote phi3_tokens.jsonl")

if "--check" in sys.argv[2:]:
    try:
        from tokenizers import Tokenizer
        hf = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        for text in TEXTS + rendered:
            for plain in (False, True):
                hf.encode_special_tokens = plain
                got = hf.encode(text, add_special_tokens=False).ids
                assert got == encode(text, not plain), (text, plain, got, encode(text, not plain))
        print("tokenizers: all equal")
    except ImportError:
        print("tokenizers: not installed")
