#!/usr/bin/env python3
"""Readable Kazakh Wikipedia articles (standard library only).

    python3 scripts/wiki_readable.py kkwiki_full.jsonl OUTDIR

Input: {"title", "text"} lines of scripts/kkwiki_extract.py. Every kept article starts with its title,
names its subject in the first sentence and reads as plain text: notes in brackets that lost their
words, headings and cut-off lines are removed; articles that are lists, full of abbreviations, have
holes where formulas stood, are about one person or one small place (dates, posts, coordinates), or use
many numbers, long sentences or rare words are left out; the reasons are counted. Only the beginning of
an article is kept (MAX_CHARS, whole paragraphs or sentences): it explains the subject.
Writes wiki.jsonl ({"source": "wiki", "title", "text"}, the plainest articles first), wiki-clean.jsonl
(every article without defects, persons, places and hard texts included) and sample.txt, 20 random articles for reading. Deterministic.
"""
import json
import os
import random
import re
import sys
from collections import Counter

MIN_CHARS = 250
MAX_CHARS = 1500
NUMBER_SHARE = 0.04  # numbers per word, at most
SENTENCE_WORDS = 15.0  # mean length of a sentence, at most
RARE_SHARE = 0.08  # share of words outside the COMMON most frequent ones, at most
COMMON = 30_000

WORD = re.compile(r"[^\W\d_]+")
ABBREVIATION = re.compile(r"\b(?:ғ|км|обл|ауд|солт|оңт|шығ|бат|өз|биікт|диам|ұз|аум|экспед|жетек|археол|оңт|басқ|мем|ун-т|ин-т|қ|б|к|а|М|Қ|А|Б|С|Т|К)\.(?=-|\s+[а-яәіңғүұқөһ])|\b(?:а|өз|қ|ғ|ж)\.?-(?:ның|нің|нан|нен|нда|нде|да|де|на|не|сы|дың|дің|ға|ге)\b")
CUT_WORD = re.compile(r"\b[а-яәіңғүұқөһ]{2,10}\.,? (?=[а-яәіңғүұқөһ])|\bМыс\.|\b(?:[а-яәіңғүұқөһ]\. ){2}")  # "генетик. топқа", "к. д. с."
HOLE = re.compile(r"(?<=\w) [,.;:](?=\s|$)|[,;:] [,.;:]|= ?[,.;]|\( ?\)")
BRACKETS = re.compile(r"\s*\(([^()]*)\)")
MARKUP = re.compile(r"\{\{|\}\}|\[\[|\|\w+\s*=|thumb|\d+px|</?\w+|style=")
PERSON = re.compile(r"\((?:[^()]*\b(?:1[0-9]|20)\d\d\b[^()]*|[^()]*\b(?:туған|т\.)[^()]*)\)\s*[–—-]|\b(?:туған|дүниеге кел|қайраткер|актёр|актер|ақын|жазушы|ғалым|футболшы|палуан|боксшы|генерал|батыр|бий|хан|әнші|композитор|суретші|режиссёр|академик|профессор|ұлы|қызы|руы|тайпа)")
PLACE = re.compile(r"\b(?:ауыл|ауданы|округ|коммуна|муниципалитет|кент|қала|елді мекен|бұлақ|станция|облыс|кен орны|кеніш|алап|алабы|шатқал|мекен|қорым|мешіт|көше|провинция|штат|өзен|көл|арал|жота|қорық)")
END = re.compile(r"[.!?»”\")…]$")


def bracket(m):
    """Cleans one note in brackets: drops what is left of removed templates."""
    inner = re.sub(r"^[\s,;:–—-]+|[\s,;:–—-]+$", "", re.sub(r"\s*[,;]\s*(?=[,;])", "", m.group(1)))
    return f" ({inner})" if WORD.search(inner) or re.search(r"\d", inner) else ""


def clean(text):
    text = BRACKETS.sub(bracket, text.replace("\u00a0", " "))
    text = re.sub(r"\bт\.\s?б\.", "тағы басқа", re.sub(r"\bт\.\s?с\.\s?с\.", "тағы сол сияқты", text))
    lines = [re.sub(r" {2,}", " ", line).strip() for line in text.split("\n")]
    lines = [l for l in lines if END.search(l)]  # headings, table rows, cut-off lines
    if lines:  # the first sentence: no foreign name in brackets after the subject
        lines[0] = re.sub(r"^([^.()]{2,80}?) \([^()\d]*\)(?=\s*[–—-])", r"\1", lines[0])
    return beginning("\n".join(lines))


def beginning(text):
    """The first paragraphs, or the first sentences of a long paragraph, of at most MAX_CHARS."""
    if len(text) <= MAX_CHARS:
        return text
    cut = text.rfind("\n", MIN_CHARS, MAX_CHARS)
    if cut < 0:
        ends = [m.end() for m in re.finditer(r"[а-яәіңғүұқөһ»)][.!?](?= [А-ЯӘІҢҒҮҰҚӨҺ«])", text[:MAX_CHARS])]
        cut = ends[-1] if ends else 0
    return text[:cut]


def names_subject(title, text):
    words = [w for w in WORD.findall(re.sub(r"\(.*?\)", "", title).lower()) if len(w) > 2]
    start = text[:200].lower()
    return not words or any(w[: max(4, len(w) - 2)] in start for w in words)


def own_abbreviation(title, text):
    """Whether the article shortens its own subject ("Е.т.-нің" for "Ешкі терісінің")."""
    initials = [w[0] for w in WORD.findall(re.sub(r"\(.*?\)", "", title))]
    short = r"\s?".join(re.escape(c) + r"\." for c in initials)
    return bool(initials) and len(re.findall(rf"(?:^|\s){short}(?=-|\s+[а-яәіңғүұқөһ])", text, re.I)) > 0


def record(title, text):
    return json.dumps({"source": "wiki", "title": title, "text": f"{title}\n{text}"}, ensure_ascii=False) + "\n"


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    clean_file = []  # without defects, but not always plain
    reasons, chars, kept, frequency = Counter(), Counter(), [], Counter()
    with open(sys.argv[1], encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            raw = d["text"].split("\n")
            text = clean(d["text"])
            words = WORD.findall(text.lower())
            frequency.update(words)
            why = None
            if MARKUP.search(text):
                why = "markup"
            elif len(raw) > 5 and sum(len(l) < 60 for l in raw) > 0.6 * len(raw):
                why = "list"
            elif len(text) < MIN_CHARS:
                why = "short"
            elif not names_subject(d["title"], text) or text[0].islower() or text[0] in "-–—,;":
                why = "subject not named"
            elif own_abbreviation(d["title"], text) or CUT_WORD.search(text) or len(ABBREVIATION.findall(text)) > max(1, len(words) / 150):
                why = "abbreviations"
            elif HOLE.search(text):
                why = "holes"
            else:
                clean_file.append((d["title"], text))
                if PERSON.search(text[:250]):
                    why = "person"
                elif PLACE.search(text[:250]):
                    why = "place"
                elif len(re.findall(r"\d+", text)) > NUMBER_SHARE * len(words) or len(re.findall(r"\bжж?\.", text)) > 1:
                    why = "numbers"
            if why:
                reasons[why] += 1
                chars[why] += len(d["text"])
            else:
                kept.append((d["title"], text))
    common = {w for w, _ in frequency.most_common(COMMON)}
    plain = []
    for title, text in kept:
        words = WORD.findall(text.lower())
        length = len(words) / max(1, len(re.findall(r"[.!?…]+(?=\s|$|[»”\"])", text)))
        rare = sum(w not in common for w in words) / len(words)
        if length > SENTENCE_WORDS or rare > RARE_SHARE:
            why = "long sentences" if length > SENTENCE_WORDS else "rare words"
            reasons[why] += 1
            chars[why] += len(text)
        else:
            plain.append((length / SENTENCE_WORDS + rare / RARE_SHARE, title, text))
    plain.sort()
    out = sys.argv[2]
    os.makedirs(out, exist_ok=True)
    with open(f"{out}/wiki.jsonl", "w", encoding="utf-8") as f:
        for _, title, text in plain:
            f.write(record(title, text))
    with open(f"{out}/wiki-clean.jsonl", "w", encoding="utf-8") as f:
        for title, text in clean_file:
            f.write(record(title, text))
    with open(f"{out}/sample.txt", "w", encoding="utf-8") as f:
        for _, title, text in random.Random(1).sample(plain, min(20, len(plain))):
            f.write(f"{title}\n{text}\n\n{'-' * 40}\n\n")
    for why, n in reasons.most_common():
        print(f"left out, {why}: {n} articles, {chars[why] / 1e6:.1f}M chars")
    print(f"clean: {len(clean_file)} articles, {sum(len(t) for _, t in clean_file) / 1e6:.1f}M chars")
    print(f"plain: {len(plain)} articles, {sum(len(t) for _, _, t in plain) / 1e6:.1f}M chars")


if __name__ == "__main__":
    main()
