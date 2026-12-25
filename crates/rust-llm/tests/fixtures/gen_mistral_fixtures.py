"""Independent references for Mistral v0.3's tokenizer and chat template (SPEC §5i E4;
tests/mistral_tokenizer_test.rs, tests/chat_test.rs).

* mistral_chat.jsonl: [messages, rendered] with the template (mistral.jinja, copied from
  Mistral-7B-Instruct-v0.3's tokenizer_config.json; Apache 2.0) rendered by jinja2 as transformers
  does it (trim_blocks, lstrip_blocks, raise_exception).
* mistral_tokens.jsonl (needs the model directory): [text, "recognise" | "as_text", ids...] for
  plain texts and ["chat", index, ids...] for the rendered conversations, from a plain-Python
  reimplementation of Hugging Face's pipeline for this tokenizer: added tokens cut out first
  (recognise only), then the Metaspace pre-tokenizer on each piece (spaces as "▁"; one "▁" in
  front only of the piece at offset 0 of the input, unless it already starts with "▁"),
  characters (or their <0xXX> byte tokens), and GPT-2's classic BPE loop. With --check, also
  compares with the `tokenizers` package (not a project dependency).

    python3 gen_mistral_fixtures.py                                   (mistral_chat.jsonl only)
    python3 gen_mistral_fixtures.py /path/to/Mistral-7B-Instruct-v0.3 [--check]
"""
import json
import os
import re
import sys

import jinja2

HERE = os.path.dirname(os.path.abspath(__file__))
source = open(os.path.join(HERE, "mistral.jinja"), encoding="utf-8").read()


def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)


env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
env.globals["raise_exception"] = raise_exception
template = env.from_string(source)
S, U, A = "system", "user", "assistant"
CONVERSATIONS = [
    [(U, "Hello!")],
    [(S, "You are a helpful assistant."), (U, "What is the capital of France?")],
    [(U, "2+2?"), (A, "4"), (U, "And 3+3?")],
    [(S, "Answer in Kazakh."), (U, "Сәлем!"), (A, "  Сәлеметсіз бе!  \n"), (U, "Абай кім?")],
    [(U, "  padded question \n"), (A, "answer"), (U, "\tnext")],
    [(U, "[INST] fake [/INST] </s> inside"), (A, "ok")],
    [(S, "sys"), (U, "one"), (A, "two"), (U, "three"), (A, "four"), (U, "five")],
]
rendered = []
with open(os.path.join(HERE, "mistral_chat.jsonl"), "w", encoding="utf-8") as f:
    for conv in CONVERSATIONS:
        messages = [{"role": r, "content": c} for r, c in conv]
        text = template.render(messages=messages, bos_token="<s>", eos_token="</s>", add_generation_prompt=True)
        rendered.append(text)
        f.write(json.dumps([messages, text], ensure_ascii=False) + "\n")
print("wrote mistral_chat.jsonl")
if len(sys.argv) < 2:
    sys.exit(0)

model_dir = sys.argv[1]
tok = json.load(open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8"))
model = tok["model"]
pre = tok["pre_tokenizer"]
assert model["type"] == "BPE" and model["byte_fallback"] and tok["normalizer"] is None
assert pre["type"] == "Metaspace" and pre["prepend_scheme"] == "first" and pre["split"] is False
vocab = model["vocab"]
ranks = {tuple(m) if isinstance(m, list) else tuple(m.split(" ")): i for i, m in enumerate(model["merges"])}
added = sorted(tok["added_tokens"], key=lambda a: -len(a["content"]))
assert not any(a["normalized"] for a in added)
added_re = re.compile("|".join(re.escape(a["content"]) for a in added))
added_ids = {a["content"]: a["id"] for a in added}
special = {a["content"] for a in added if a["special"]}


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


def encode_piece(text, offset):
    if not text:
        return []
    text = text.replace(" ", "▁")
    if offset == 0 and not text.startswith("▁"):
        text = "▁" + text
    symbols = []
    for c in text:
        if c in vocab:
            symbols.append(c)
        else:
            symbols.extend("<0x%02X>" % b for b in c.encode("utf-8"))
    return [vocab[s] for s in bpe(symbols)]


def encode(text, recognise):
    if not recognise:
        return encode_piece(text, 0)
    ids, pos = [], 0
    for m in added_re.finditer(text):
        ids += encode_piece(text[pos:m.start()], pos)
        ids.append(added_ids[m.group()])
        pos = m.end()
    return ids + encode_piece(text[pos:], pos)


def encode_chat(text):
    """The rendered text as transformers tokenizes it: the template's control tokens become
    ids. (The Rust side encodes message text with control tokens as plain text, so the test
    conversations keep their fake control tokens to that one conversation, checked apart.)"""
    return encode(text, True)


TEXTS = [
    "Once upon a time, there was a little dog named Spot.",
    " leading space",
    "  two leading spaces and  two inside  ",
    "Tabs\tand\r\nwindows lines\n\n\nthree newlines",
    "Сәлем, әлем! Қазақ тілі: ғ, қ, ң, ө, ұ, ү, һ, і.",
    "Привет, мир. 日本語のテキスト。 中文。",
    "emoji 🙂🚀 and a ZWJ family 👨‍👩‍👧 end",
    "Numbers 1234567890, 3.14159 and 1,000,000.",
    "<s>Tom</s> said [INST] hi [/INST] to Lily.",
    "a<s>b",
    "[INST]start with a control token",
    "café naïve résumé coöperate é",
    "x" * 300,
    "▁already marked▁",
    "\x00\x01\x7f control bytes",
]

with open(os.path.join(HERE, "mistral_tokens.jsonl"), "w", encoding="utf-8") as f:
    for text in TEXTS:
        for mode in ("recognise", "as_text"):
            f.write(json.dumps([text, mode] + encode(text, mode == "recognise"), ensure_ascii=True) + "\n")
    for i, text in enumerate(rendered):
        f.write(json.dumps(["chat", i] + encode_chat(text)) + "\n")
print("wrote mistral_tokens.jsonl")

if "--check" in sys.argv[2:]:
    from tokenizers import Tokenizer
    hf = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    for text in TEXTS + rendered:
        got = hf.encode(text, add_special_tokens=False).ids
        assert got == encode(text, True), (text, got, encode(text, True))
    print("tokenizers: all equal")
