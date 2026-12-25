#!/usr/bin/env python3
"""Plain text from a Kazakh Wikipedia dump (Python standard library only).

    curl -O https://dumps.wikimedia.org/kkwiki/20261201/kkwiki-20261201-pages-articles.xml.bz2
    python3 scripts/kkwiki_extract.py data/raw/kkwiki-20261201-pages-articles.xml.bz2 data/

Writes:
  data/kkwiki_full.jsonl   one article per line: {"title": ..., "text": ...}
  data/kazakh_full.txt     the same texts, articles separated by a blank line
  data/small.txt           about 1% of the articles (a fixed sample), for quick runs
Only main-namespace articles, no redirects. Templates, tables, files, categories, references,
HTML tags and the trailing reference sections are removed; links keep their label. Articles
shorter than --min-chars (after cleaning) are skipped, and so are exact duplicates.

With --infobox the named fields of the infoboxes before the article's first prose line
(`{{Мемлекет |Астанасы = [[Париж]] ...}}`) go in front of the text as one line of
"Field: value." sentences (images, maps, coordinates, file names, links and empty fields are
left out), so that retrieval finds facts that only the infobox states. Articles are selected
by their prose alone, so both runs keep the same articles. Write such a run to another
directory: the default output is the training corpus.

Bots wrote tens of thousands of articles from one sentence pattern (French communes, US towns,
galaxies: 18% of the text). Only the first --max-per-template articles of each pattern (the
first line with names and numbers masked) are kept, so the model does not learn them by heart.
"""

import argparse
import bz2
import html
import json
import re
import sys
import xml.etree.ElementTree as ET

# Sections after which an article holds only references and links.
END_SECTIONS = {
    "дереккөздер", "сілтемелер", "тағы қараңыз", "әдебиет", "әдебиеттер", "пайдаланылған әдебиеттер",
    "сыртқы сілтемелер", "ескертпелер", "түсіндірмелер", "дерекнамалар", "қосымша сілтемелер",
    "derekközder", "сілтеме", "дереккөз",
}
# Link prefixes (namespaces) whose links are dropped entirely.
DROP_LINK = re.compile(r"^\s*:?\s*(файл|сурет|file|image|санат|category|медиа|media|уикипедия|wikipedia|үлгі|template|[a-z]{2,3}(-[a-z]+)?)\s*:", re.I)
DROP_TAGS = ("ref", "math", "gallery", "timeline", "score", "syntaxhighlight", "source", "code", "chem", "mapframe", "graph", "templatedata", "imagemap", "hiero")

RE_COMMENT = re.compile(r"<!--.*?-->", re.S)
RE_DROP_TAG = re.compile(r"<(%s)\b[^>]*?(/>|>.*?</\1\s*>)" % "|".join(DROP_TAGS), re.S | re.I)
RE_TAG = re.compile(r"</?[a-zA-Z][^>]*?/?>")
RE_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
RE_TABLE = re.compile(r"\{\|(?:(?!\{\|).)*?\|\}", re.S)
RE_LINK = re.compile(r"\[\[([^\[\]]*)\]\]")
RE_EXT_LABEL = re.compile(r"\[(?:https?:)?//[^\s\]]+\s+([^\]]*)\]")
RE_EXT_BARE = re.compile(r"\[(?:https?:)?//[^\]]*\]|https?://\S+")
RE_HEADING = re.compile(r"^(=+)\s*(.*?)\s*\1\s*$")
RE_QUOTES = re.compile(r"'{2,}")
RE_MAGIC = re.compile(r"__[A-ZА-Я_]+__")
RE_CONVERT = re.compile(r"-\{(?:[^{}|]*\|)?([^{}]*)\}-")
RE_SPACES = re.compile(r"[ \t ]+")
RE_LETTER = re.compile(r"[^\W\d_]")
RE_EMPTY_PARENS = re.compile(r"\s*\(\s*[,;:–—-]*\s*\)")
RE_BRACKETS = re.compile(r"\[\[|\]\]")
RE_SKEL_NAME = re.compile(r"\b[A-ZА-ЯӘҒҚҢӨҰҮҺІЁ][\w\-]*")
RE_SKEL_NUM = re.compile(r"\d[\d\s.,]*")
# Latin letters that look Cyrillic, found in headings ("Сыртқы cілтемелер").
LOOKALIKE = str.maketrans("aceopxyi", "асеорхуі")


def skeleton(text):
    """The first line with parentheses, names and numbers masked: the bot template."""
    s = re.sub(r"\([^)]*\)", "", text.split("\n", 1)[0])
    return RE_SKEL_NUM.sub("0", RE_SKEL_NAME.sub("X", s))[:120]


def repeat(regex, repl, text):
    while True:
        new = regex.sub(repl, text)
        if new == text:
            return text
        text = new


def link(m):
    inner = m.group(1)
    if DROP_LINK.match(inner):
        return ""
    return inner.split("|")[-1] if "|" in inner else inner


def clean(wikitext):
    t = RE_COMMENT.sub("", wikitext)
    t = RE_DROP_TAG.sub("", t)
    t = repeat(RE_TEMPLATE, "", t)
    t = repeat(RE_TABLE, "", t)
    t = repeat(RE_LINK, link, t)
    t = RE_BRACKETS.sub("", t)
    t = RE_EXT_LABEL.sub(r"\1", t)
    t = RE_EXT_BARE.sub("", t)
    t = RE_TAG.sub("", t)
    t = RE_CONVERT.sub(r"\1", t)
    t = RE_MAGIC.sub("", t)
    t = RE_QUOTES.sub("", t)
    t = html.unescape(t)
    t = RE_EMPTY_PARENS.sub("", t)
    lines = []
    for raw in t.split("\n"):
        line = raw.strip()
        h = RE_HEADING.match(line)
        if h:
            title = h.group(2).strip()
            if title.lower().translate(LOOKALIKE).strip(" :") in END_SECTIONS:
                break
            line = title
        else:
            line = line.lstrip("*#:;").strip()
        # leftovers of templates/tables split over lines, and lines without letters
        if line.startswith(("{", "}", "|", "!")) or not RE_LETTER.search(line):
            continue
        line = RE_SPACES.sub(" ", line).strip()
        # drop headings with no text under them
        if h and lines and lines[-1][1]:
            lines.pop()
        lines.append((line, bool(h)))
    while lines and lines[-1][1]:
        lines.pop()
    return "\n".join(l for l, _ in lines)


# Infobox fields that hold pictures, maps, coordinates or layout, never facts.
IB_SKIP = re.compile(
    r"(сурет|image|img|елтаңба|байрақ|туы|flag|логотип|logo|аудио|audio|карта|map|^lat|^lon|^long|region|coordscale|"
    r"координат|coord|ені|биіктігі\s*px|width|size|caption|атауы\s*сурет|commons|сайты|website|url|iso|үйшігі|телефон коды|"
    r"түсі|color|style|stylo|позициялық)", re.I)
RE_LANG_TEMPLATE = re.compile(r"\{\{\s*lang-[a-z-]+\s*\|([^{}|]*)\}\}", re.I)
RE_BR = re.compile(r"<br\s*/?>", re.I)
RE_FILE_VALUE = re.compile(r"\.(svg|png|jpe?g|gif|ogg|oga|webm|tiff?)\b", re.I)


def top_templates(wikitext):
    """(start, body) of every top-level {{...}} template, braces balanced."""
    out, depth, start, i = [], 0, 0, 0
    while i < len(wikitext) - 1:
        two = wikitext[i:i + 2]
        if two == "{{":
            if depth == 0:
                start = i
            depth += 1
            i += 2
        elif two == "}}" and depth:
            depth -= 1
            i += 2
            if depth == 0:
                out.append((start, wikitext[start + 2:i - 2]))
        else:
            i += 1
    return out


def split_params(body):
    """The template's parts at top level (pipes inside {{ }} and [[ ]] do not split)."""
    parts, depth, cur, i = [], 0, [], 0
    while i < len(body):
        two = body[i:i + 2]
        if two in ("{{", "[["):
            depth += 1
            cur.append(two)
            i += 2
        elif two in ("}}", "]]") and depth:
            depth -= 1
            cur.append(two)
            i += 2
        elif body[i] == "|" and depth == 0:
            parts.append("".join(cur))
            cur = []
            i += 1
        else:
            cur.append(body[i])
            i += 1
    parts.append("".join(cur))
    return parts


def clean_value(value):
    v = RE_COMMENT.sub("", value)
    v = RE_DROP_TAG.sub("", v)
    v = RE_BR.sub("\x00", v)
    v = RE_LANG_TEMPLATE.sub(r"\1", v)
    v = repeat(RE_TEMPLATE, "", v)
    v = repeat(RE_LINK, link, v)
    v = RE_BRACKETS.sub("", v)
    v = RE_EXT_LABEL.sub(r"\1", v)
    v = RE_EXT_BARE.sub("", v)
    v = RE_TAG.sub("", v)
    v = RE_QUOTES.sub("", v)
    v = html.unescape(v).replace("\n", " ")
    v = re.sub(r"\s*\x00[\s\x00,]*", ", ", v)
    v = re.sub(r"\s+,", ",", RE_SPACES.sub(" ", v)).strip(" ,;")
    return v


def infobox(wikitext):
    """'Field: value.' sentences from the infoboxes before the first prose line, or ''."""
    t = RE_COMMENT.sub("", wikitext)
    prose = re.search(r"^(?![{|}!\s*#:;=\[]).*" + RE_LETTER.pattern, t, re.M)
    end = prose.start() if prose else len(t)
    sentences, seen = [], set()
    for start, body in top_templates(t[:end] if prose else t):
        params = split_params(body)[1:]
        named = [p.split("=", 1) for p in params if "=" in p]
        if len(named) < 3:
            continue
        for key, value in named:
            key = RE_SPACES.sub(" ", key.replace("_", " ")).strip()
            # a real field name is short and plain (broken markup can make a "key" of text)
            if not key or key.isdigit() or len(key) > 40 or re.search(r"[\n\[\]{}<>*'=|:]", key) or IB_SKIP.search(key):
                continue
            v = clean_value(value)
            if not v or len(v) > 300 or not re.search(r"\w", v) or RE_FILE_VALUE.search(v):
                continue
            k = key[0].upper() + key[1:]
            if (k, v) in seen:
                continue
            seen.add((k, v))
            sentences.append(f"{k}: {v.rstrip('.')}.".replace("\n", " "))
    return " ".join(sentences)


def pages(path):
    with bz2.open(path, "rb") as f:
        ns = None
        for _, el in ET.iterparse(f, events=("end",)):
            tag = el.tag.rsplit("}", 1)[-1]
            if tag != "page":
                continue
            if ns is None:
                ns = el.tag[: -len("page")]
            title = el.findtext(f"{ns}title") or ""
            namespace = el.findtext(f"{ns}ns")
            redirect = el.find(f"{ns}redirect") is not None
            text = el.findtext(f"{ns}revision/{ns}text") or ""
            el.clear()
            if namespace == "0" and not redirect:
                yield title, text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump")
    ap.add_argument("outdir")
    ap.add_argument("--min-chars", type=int, default=200)
    ap.add_argument("--max-per-template", type=int, default=20)
    ap.add_argument("--infobox", action="store_true", help="put the infobox fields in front of each text")
    args = ap.parse_args()
    seen = kept = chars = short = dups = templated = with_box = 0
    templates = {}
    hashes = set()
    out = args.outdir
    with open(f"{out}/kkwiki_full.jsonl", "w", encoding="utf-8") as js, open(f"{out}/kazakh_full.txt", "w", encoding="utf-8") as txt, open(f"{out}/small.txt", "w", encoding="utf-8") as small:
        small_kept = 0
        for title, wikitext in pages(args.dump):
            seen += 1
            text = clean(wikitext)
            if len(text) < args.min_chars:
                short += 1
                continue
            h = hash(text)
            if h in hashes:
                dups += 1
                continue
            hashes.add(h)
            skel = skeleton(text)
            templates[skel] = templates.get(skel, 0) + 1
            if templates[skel] > args.max_per_template:
                templated += 1
                continue
            if args.infobox:
                box = infobox(wikitext)
                if box:
                    text = box + "\n" + text
                    with_box += 1
            if kept:
                txt.write("\n\n")
            txt.write(text)
            if kept % 100 == 0:
                if small_kept:
                    small.write("\n\n")
                small.write(text)
                small_kept += 1
            js.write(json.dumps({"title": title, "text": text}, ensure_ascii=False) + "\n")
            kept += 1
            chars += len(text)
            if seen % 20000 == 0:
                print(f"{seen} pages, {kept} kept, {chars / 1e6:.1f}M chars", file=sys.stderr)
    print(f"{seen} articles: {short} shorter than {args.min_chars} chars, {dups} duplicates, {templated} beyond "
          f"{args.max_per_template} per template; {kept} kept, {chars / 1e6:.1f}M chars ({small_kept} in small.txt)"
          + (f"; {with_box} with infobox fields" if args.infobox else ""), file=sys.stderr)


if __name__ == "__main__":
    main()
