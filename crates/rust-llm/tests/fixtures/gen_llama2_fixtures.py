"""Independent token ids for the real Llama 2 (SentencePiece) tokenizer, as Hugging Face
converts it (tests/llama2_tokenizer_test.rs).

llama2_tokens.jsonl: [text, "recognise" | "as_text", ids...] from a plain-Python
reimplementation: added tokens cut out first (recognise only), then per piece "▁" + text with
spaces as "▁", characters (or their <0xXX> byte tokens when not in the vocabulary), and
GPT-2's classic BPE loop. With --check, also compares with the `tokenizers` and
`sentencepiece` packages when they are installed (not project dependencies; `tokenizers` < 1:
version 1.0 has no `Tokenizer.encode`).

    python3 gen_llama2_fixtures.py /path/to/llama2.c-stories15M [--check]
"""
import json
import os
import re
import sys

model_dir = sys.argv[1]
tok = json.load(open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8"))
model = tok["model"]
assert model["type"] == "BPE" and model["byte_fallback"] and tok["pre_tokenizer"] is None
vocab = model["vocab"]
ranks = {tuple(m) if isinstance(m, list) else tuple(m.split(" ")): i for i, m in enumerate(model["merges"])}
added = sorted(tok["added_tokens"], key=lambda a: -len(a["content"]))
added_re = re.compile("|".join(re.escape(a["content"]) for a in added))
added_ids = {a["content"]: a["id"] for a in added}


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
    if not recognise:
        return encode_piece(text)
    ids, pos = [], 0
    for m in added_re.finditer(text):
        ids += encode_piece(text[pos:m.start()])
        ids.append(added_ids[m.group()])
        pos = m.end()
    return ids + encode_piece(text[pos:])


TEXTS = [
    "Once upon a time, there was a little dog named Spot.",
    "Spot loved to play with his ball every day.\nOne day, he saw a big tree.",
    "  two leading spaces and  two inside  ",
    "Tabs\tand\r\nwindows lines\n\n\nthree newlines",
    "Сәлем, әлем! Қазақ тілі: ғ, қ, ң, ө, ұ, ү, һ, і.",
    "Привет, мир. 日本語のテキスト。 中文。",
    "emoji 🙂🚀 and a ZWJ family 👨‍👩‍👧 end",
    "Numbers 1234567890, 3.14159 and 1,000,000.",
    "<s>Tom</s> said <unk> to Lily.",
    "a<s>b",
    "\"Yes!\" she said. 'No,' he replied - maybe; (or not).",
    "café naïve résumé coöperate é",
    "x" * 300,
    "▁already marked▁",
    "\x00\x01\x7f control bytes",
]

with open("llama2_tokens.jsonl", "w", encoding="utf-8") as f:
    for text in TEXTS:
        for mode in ("recognise", "as_text"):
            f.write(json.dumps([text, mode] + encode(text, mode == "recognise"), ensure_ascii=True) + "\n")

if "--check" in sys.argv[2:]:
    try:
        from tokenizers import Tokenizer
        hf = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        for text in TEXTS:
            got = hf.encode(text, add_special_tokens=False).ids
            assert got == encode(text, True), (text, got, encode(text, True))
            # as in llama2_tokenizer_test.rs: a piece after an added token gets its own "▁", and a
            # "▁" in the text decodes as a space, so only other texts come back unchanged
            if not added_re.search(text) and "▁" not in text:
                assert hf.decode(got, skip_special_tokens=False) == text, text
        print("tokenizers: all equal")
    except ImportError:
        print("tokenizers: not installed")
    try:
        import sentencepiece
        sp = sentencepiece.SentencePieceProcessor(model_file=os.path.join(model_dir, "tokenizer.model"))
        for text in TEXTS:
            if added_re.search(text):
                continue  # SentencePiece itself never recognises added tokens in text
            got = sp.encode(text)
            print("sentencepiece:", "equal" if got == encode(text, False) else f"DIFFERS {text!r}")
    except ImportError:
        print("sentencepiece: not installed")
