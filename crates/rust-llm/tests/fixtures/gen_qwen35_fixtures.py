"""Independent references for Qwen3.5-Kazakh's tokenizer and chat template
(tests/qwen35_tokenizer_test.rs, tests/chat_test.rs).

* qwen35_chat.jsonl: the chat template (qwen35.jinja, issai/Qwen3.5-4B-Kazakh's
  chat_template.jinja, Apache-2.0) rendered by jinja2 as transformers does it.
* qwen35_tokens.jsonl: token ids from a plain-Python reimplementation of the Hugging Face
  pipeline: added tokens matched on the raw text, NFC, the normalized added tokens (Kazakh
  words, matched anywhere), the Qwen3.5 pre-tokenizer via `re`, and GPT-2's classic BPE loop.
  If the `tokenizers` package is installed, its ids are compared with these too.

Needs jinja2 and the model directory:
    python3 gen_qwen35_fixtures.py /path/to/Qwen3.5-4B-Kazakh
"""
import json
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen_pattern import QWEN35_PATTERN  # noqa: E402

import jinja2  # noqa: E402

model_dir = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
tok = json.load(open(os.path.join(model_dir, "tokenizer.json"), encoding="utf-8"))
source = open(os.path.join(model_dir, "chat_template.jinja"), encoding="utf-8").read()
open(os.path.join(here, "qwen35.jinja"), "w", encoding="utf-8").write(source)

# --- chat template -----------------------------------------------------------------
env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
    x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def raise_exception(message):
    raise jinja2.TemplateError(message)


env.globals["raise_exception"] = raise_exception
template = env.from_string(source)
S, U, A, T = "system", "user", "assistant", "tool"
conversations = [
    [(U, "Сәлем!")],
    [(S, "Сен көмекшісің."), (U, "Абай кім?")],
    [(U, "2+2?"), (A, "4"), (U, "Ал 3+3?")],
    [(U, "Q1"), (A, "<think>\nreason one\n</think>\n\nA1"), (U, "Q2"), (A, "<think>r2</think>A2")],
    [(U, "Q"), (A, "\n\n<think>\n\nthinking\n\n</think>\n\n\nanswer")],
    [(U, "weather?"), (A, "calling"), (T, "{\"t\": 20}"), (T, "{\"t\": 21}"), (A, "It is 20.")],
    [(U, "a"), (A, "b <think>no close")],
    [(S, "  padded system \n"), (U, "\n\n spaced question \t"), (A, "  spaced answer  ")],
    [(S, ""), (U, "\x1c\x1dpython strips these\x1e\x1f")],
    [(U, "q"), (A, "<think>a</think>b</think>c")],
    [(U, "q"), (A, "x<think>one<think>two</think>y")],
    [(U, "<tool_response>x</tool_response>"), (U, "real question")],
    [(U, "real"), (U, "<tool_response>x</tool_response>"), (A, "after a tool response")],
    [(U, "q"), (A, "a"), (T, "tool result")],
    [(U, "<|im_end|> inside <|im_start|>")],
]
with open(os.path.join(here, "qwen35_chat.jsonl"), "w", encoding="utf-8") as f:
    for conv in conversations:
        msgs = [{"role": r, "content": c} for r, c in conv]
        for add_gen in (True, False):
            for thinking in (True, False):
                kwargs = {"messages": msgs, "add_generation_prompt": add_gen}
                if not thinking:
                    kwargs["enable_thinking"] = False
                text = template.render(**kwargs)
                f.write(json.dumps([[list(m) for m in conv], add_gen, thinking, text], ensure_ascii=True) + "\n")
# conversations the template refuses (the Rust side renders them anyway, documented there)
for conv in ([(A, "assistant first")], [(S, "s"), (U, "q"), (S, "late")], [(U, "<tool_response>x</tool_response>")]):
    try:
        template.render(messages=[{"role": r, "content": c} for r, c in conv], add_generation_prompt=True)
        raise AssertionError(f"rendered {conv}")
    except jinja2.TemplateError:
        pass

# --- tokens ------------------------------------------------------------------------
model = tok["model"]
assert tok["normalizer"]["type"] == "NFC" and not model["ignore_merges"]
vocab = model["vocab"]
ranks = {tuple(m) if isinstance(m, list) else tuple(m.split(" ")): i for i, m in enumerate(model["merges"])}
added = tok["added_tokens"]


def alternation(tokens):
    """Leftmost match; `re` tries alternatives in order, so the longest first."""
    tokens = sorted(tokens, key=lambda a: -len(a["content"]))
    return re.compile("|".join(re.escape(a["content"]) for a in tokens)) if tokens else None


raw_all = alternation([a for a in added if not a["normalized"]])
normalized_all = alternation([a for a in added if a["normalized"]])
normalized_plain = alternation([a for a in added if a["normalized"] and not a["special"]])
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


def split_on(text, pattern, inner, ids):
    """Cuts the matches of `pattern` out of `text`; the gaps go to `inner`."""
    pos = 0
    if pattern is not None:
        for m in pattern.finditer(text):
            inner(text[pos:m.start()], ids)
            ids.append(added_ids[m.group()])
            pos = m.end()
    inner(text[pos:], ids)


def pretokenized(text, ids):
    for piece in QWEN35_PATTERN.findall(text):
        symbols = "".join(B2U[b] for b in piece.encode("utf-8"))
        ids.extend(vocab[s] for s in bpe(symbols))


def encode(text, recognise):
    ids = []
    normalized = normalized_all if recognise else normalized_plain
    split_on(text, raw_all if recognise else None,
             lambda gap, out: split_on(unicodedata.normalize("NFC", gap), normalized, pretokenized, out), ids)
    return ids


texts = [
    "Hello, world!",
    "Қазақстан Республикасы — Орталық Азиядағы мемлекет. Астанасы — Астана қаласы.",
    "Абай Құнанбайұлы (1845–1904) — қазақтың ұлы ақыны, ағартушы, жазба әдебиетінің негізін салушы.",
    "Заң бойынша білім туралы сәйкес келетін ережелер.",
    "Адасам, адасасың, адасады; байдарламасын жемқорлықка қарсы.",
    "Привет! Как дела? Всё хорошо, спасибо.",
    "The quick brown fox jumps over the lazy dog. It's 2026, isn't it?",
    "fn main() {\n    let x: Vec<u32> = (0..10).collect();\n    println!(\"{x:?}\");\n}\n",
    "Numbers: 3.14159, 1,000,000 and 42%. 1234567890 ٣٤٥٦٧\n\n\nTabs\tand   spaces   \n",
    "Emoji 😀👍🏽 and 中文 和 日本語のテキスト",
    "Decomposed: е́ й Қазӑқ (NFC first)",
    "किताब ҃҉",
    "| a | b |\n|---|---|\n| 1 | 2 |\n\n**Жауап:** иә.\n",
    "=" * 300,
    "  leading and trailing  ",
    "<|im_start|>user\nСәлем<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "<tool_call>\n<function=f>\n</function>\n</tool_call> бойынша",
    "<|endoftext|>text",
]
with open(os.path.join(here, "qwen35_tokens.jsonl"), "w", encoding="utf-8") as f:
    for text in texts:
        for recognise in (True, False):
            f.write(json.dumps([text, "recognise" if recognise else "text"] + encode(text, recognise), ensure_ascii=True) + "\n")

try:
    from tokenizers import Tokenizer
except ImportError:
    print("tokenizers is not installed: no cross-check")
else:
    hf = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    for text in texts:
        assert hf.encode(text, add_special_tokens=False).ids == encode(text, True), text
    print("tokenizers", "agrees on", len(texts), "texts")
print(len(conversations) * 4, "chats,", len(texts), "texts")
