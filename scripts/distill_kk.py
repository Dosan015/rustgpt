#!/usr/bin/env python3
"""Question-answer pairs for LoRA fine-tuning, written by a teacher model from Wikipedia passages (SPEC §5h P2-6).

  distill_kk.py select  WIKI.jsonl OUT.jsonl [--count 3000]        the best-known articles, with the start of their text
  distill_kk.py prompts PASSAGES.jsonl [--from N] [--count N]      input for `rustllm chat` (one conversation per passage)
  distill_kk.py parse   PASSAGES.jsonl REPLIES.txt OUT.jsonl --test TEST.jsonl... [--from N] [--rejected FILE]
                                                                   checked pairs as {"instruction", "output", "title"}

A pair is kept only if its answer is supported by the passage, the question makes sense without it, and it is not a
question of the test files, nor the same fact asked in other words."""
import argparse, collections, json, random, re

WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*|\d+(?:[.,]\d+)*")
ASK = """Төмендегі мәтін бойынша қазақша дәл 3 сұрақ пен 3 жауап жаз.
Ережелер:
1. Әр сұрақ бір ғана нәрсені сұрасын. Екі сұрақты «және» деп біріктірме.
2. Сұрақ мәтінді көрмеген адамға түсінікті болсын: кім не не туралы екенін атымен айт. «Мәтінде», «бұл», «ол» деме.
3. Ең негізгі, көпшілік білетін фактіні сұра: бұл не, кім, қайда, неге керек. Ұсақ күндер мен сирек атауларды сұрама.
4. Жауап бір толық сөйлем болсын, сұралған нәрсенің атын айтсын және тек мәтіндегі дерекке сүйенсін.
Пішімі дәл осындай:
С: сұрақ
Ж: жауап
С: сұрақ
Ж: жауап
С: сұрақ
Ж: жауап
Мәтін: """
VAGUE = re.compile(r"\b(мәтін\w*|үзінді\w*|мақала\w*|жоғарыда\w*|бұл|осы|аталған)\b", re.I)
PRONOUN = re.compile(r"\b(ол|оның|оны|оған|онда|одан)\b", re.I)
ASKS = re.compile(r"\b(қай|қайсы|қандай|қанша|неше|кім\w*|не|нені|неден|неге|неліктен|қашан|қайда|қайдан|қалай)\b", re.I)
# what the first sentence must call the subject: plain vocabulary and abstract nouns make poor questions
KIND = re.compile(r"\b(мемлекет|ел|республика|қала|астана|аста|құрлық|материк|арал|түбек|өзен|көл|теңіз|мұхит|тау|шөл|дала|облыс|планета|жұлдыз|серік|галактика|"
                  r"элемент|металл|газ|зат|қосылыс|минерал|жануар|құс|балық|өсімдік|ағаш|жеміс|дақыл|сүтқоректі|жәндік|ауру|мүше|ағза|жасуша|дәрумен|"
                  r"ғылым|сала|тіл|халық|ұлт|дін|мереке|аспап|құрал|құрылғы|ойын|спорт|тағам|сусын|ақын|жазушы|ғалым|хан|батыр|композитор|әнші|суретші|"
                  r"философ|физик|химик|математик|қайраткер|патша|император|президент|қолбасшы|шешен|жырау|күйші|ұйым|компания|соғыс|шайқас|"
                  r"хандық|империя|роман|эпос|дастан|шығарма|трагедия|поэма|өлшем|бірлік|заң|құбылыс|күш|энергия)\w{0,4}\b", re.I)
STOP = set("құрайды адам қандай қанша неше кім кімнің не нені неден қашан қайда қайдан неліктен қалай болып болған болады табылады деп үшін және мен бен пен жылы туралы бар".split())

# common words that are also titles
SKIP = set("""туралы бір бұл алып үлкен бас қатар пайда берді жатыр тәрізді тән орта ұзақ жас аға әсер тұңғыш жете қабыл шығыс батыс солтүстік оңтүстік
топ мәліметтер жағдай құрмет жақсы жаңа көп аз ескі биік төмен жоғары кіші""".split())


def stems(text):
    return {w.lower()[:5] for w in WORD.findall(text)} - {w[:5] for w in STOP}


def plain(text):
    """One spelling for the abbreviations and Latin letters that passages use."""
    for a, b in ((r"\bмлн\b\.?", "миллион"), (r"\bмлрд\b\.?", "миллиард"), (r"\bғ\.", "ғасыр"), ("i", "і"),
                 (r"\bшаршы (км|шақырым)\b|\bкм²|\bкм2\b", "шаршы километр"), (r"\bкм\b\.?|\bшақырым", "километр")):
        text = re.sub(a, b, text)
    return text


def names(text, title):
    """Whether the text uses the title, also inflected (Су: судың, Жер: жердегі)."""
    if stems(text) & stems(title):
        return True
    low = [t.lower() for t in WORD.findall(title)]
    return any(w.lower().startswith(t) for w in WORD.findall(text) for t in low if len(t) < 5)


def support(text):
    return {w.lower()[:4] for w in WORD.findall(plain(text))} - {w[:4] for w in STOP}


def lead(text, limit=700):
    text = re.sub(r"\s+", " ", re.sub(r"\([^()]*\)", "", text)).strip()
    if len(text) <= limit:
        return text
    cut = max(text.rfind(p, 0, limit) for p in (". ", "! ", "? "))
    return text[: cut + 1] if cut > 200 else ""


def select(a):
    docs = {}
    for line in open(a.wiki):
        d = json.loads(line)
        docs.setdefault(d["title"], d["text"])
    names = {t.lower() for t in docs if 1 <= len(t.split()) <= 3}
    # articles that mention a title inside a sentence, with a capital letter (names) and without (concepts)
    capital, small = collections.Counter(), collections.Counter()
    for text in docs.values():
        found = (set(), set())
        for sentence in re.split(r"[.!?:;\n«»()]+", text):
            w = re.findall(r"[^\W_]+(?:-[^\W_]+)*", sentence)
            low = [x.lower() for x in w]
            for n in (1, 2, 3):
                for k in range(1, len(w) - n + 1):
                    t = " ".join(low[k : k + n])
                    if t in names:
                        found[w[k][0].islower()].add(t)
        capital.update(found[0])
        small.update(found[1])
    out = []
    for title, text in docs.items():
        passage = lead(text)
        first = passage[:160].lower()
        if len(passage) < 200 or not title[:1].isalpha() or re.search(r"\d{3,4}|айрық|тізімі", title.lower()):
            continue
        # the text must introduce its subject, and not be a list of meanings
        if title.lower()[:5] not in first or re.search(r"мынадай мағына|мағыналары|мағынасы болуы|мына(лар|дай)", first):
            continue
        if not KIND.search(re.sub(re.escape(title), "", passage[:220], flags=re.I)):
            continue
        t = title.lower()
        if len(t) < 3 and t not in ("су", "ай", "от") or t in SKIP:
            continue
        name = capital[t] > small[t]
        if not name and (re.search(r"(?<=\w\w\w)[ую]$", t) or not re.search(r" [–—-] ", passage[:200])):
            continue  # verbs, texts that do not start with a definition
        out.append({"title": title, "kind": "name" if name else "concept", "seen": capital[t] if name else small[t], "text": passage})
    out.sort(key=lambda d: (-d["seen"], d["title"]))
    # two names for every concept, best known first
    ranked = {k: [d for d in out if d["kind"] == k] for k in ("name", "concept")}
    out = [d for i in range(len(out)) for d in ranked["name"][2 * i : 2 * i + 2] + ranked["concept"][i : i + 1]]
    with open(a.out, "w") as f:
        for d in out[: a.count]:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"{len(docs)} articles, {len(out)} usable, {min(a.count, len(out))} written")


def passages(path):
    return [json.loads(line) for line in open(path)]


def prompts(a):
    end = None if a.count is None else a.start + a.count
    for d in passages(a.passages)[a.start : end]:
        print((ASK + d["text"]).replace("\n", "\\\n"))
        print("/clear")


def known(paths):
    out = []
    for p in paths:
        for line in open(p):
            q = json.loads(line)
            out.append((stems(q["question"]), q["answers"]))
    return out


def leaks(question, answer, tests):
    s = stems(question)
    for t, answers in tests:
        both = len(s & t)
        if both >= 0.6 * max(1, min(len(s), len(t))) and both >= 2:
            return True
        if both >= 1 and any(re.search(r"\b" + re.escape(x.lower()), answer.lower()) for x in answers) and both >= 0.4 * len(t):
            return True
    return False


def fault(q, a, d, tests):
    """Why a pair is not used, or None."""
    if not q.endswith("?") or len(q) > 200 or len(a) > 300 or len(a.split()) < 3:
        return "form"
    pronoun = PRONOUN.search(q)  # clear only after the subject's name
    if re.search(r"ауылдық округ|\bауданы\w* .{0,60}\bауыл|атаулар?ы?\b.{0,30}ауыл", d["text"][:300]):
        return "a village"
    if VAGUE.search(q) or pronoun and not names(q[: pronoun.start()], d["title"]):
        return "vague question"
    if not names(q, d["title"]):
        return "subject not named"
    if len(ASKS.findall(q)) > 1:
        return "two questions"
    source = support(d["text"]) | support(d["title"])
    numbers = set(re.findall(r"\d+", a)) - set(re.findall(r"\d+", d["text"] + q))
    if numbers:
        return "number not in the text"
    if re.search(r"\bҚара тең", a) and not re.search(r"\bҚара (?:\w+ )?тең|\bҚара,", d["text"]):
        return "Kara Sea taken for the Black Sea"
    new = support(a) - source - support(q)
    if len(new) > 0.2 * len(support(a)):
        return "not supported by the text"
    if not stems(a) - stems(q):
        return "says nothing new"
    if leaks(q, a, tests):
        return "in the test"
    return None


def parse(a):
    tests = known(a.test)
    # `rustllm chat` prints "> " before a reply and "> (new conversation)" after each /clear; an unfinished last reply is left out
    blocks = [b.removeprefix("> ") for b in open(a.replies).read().split("> (new conversation)\n")[:-1]]
    if len(blocks) > len(passages(a.passages)) - a.start:
        raise SystemExit("more replies than passages: wrong --from or PASSAGES")
    kept, why, asked = [], collections.Counter(), set()
    bad = open(a.rejected, "w") if a.rejected else None
    for d, block in zip(passages(a.passages)[a.start :], blocks):
        pairs = re.findall(r"^\s*С:\s*(.+?)\s*\n+\s*Ж:\s*(.+?)\s*$", block, re.M)
        why["pairs"] += len(pairs)
        for q, r in pairs:
            f = fault(q, r, d, tests) or ("repeated" if q.lower() in asked else None)
            asked.add(q.lower())
            if f is None:
                kept.append({"instruction": q, "output": r, "title": d["title"]})
            else:
                why[f] += 1
                if bad:
                    bad.write(f"{f}\t{d['title']}\t{q}\t{r}\n")
    with open(a.out, "w") as f:
        for k in kept:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
    print(f"{len(blocks)} replies, kept {len(kept)};", dict(why))


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = p.add_subparsers(required=True)
c = sub.add_parser("select"); c.add_argument("wiki"); c.add_argument("out"); c.add_argument("--count", type=int, default=3000); c.set_defaults(run=select)
c = sub.add_parser("prompts"); c.add_argument("passages"); c.add_argument("--from", dest="start", type=int, default=0); c.add_argument("--count", type=int); c.set_defaults(run=prompts)
c = sub.add_parser("parse"); c.add_argument("passages"); c.add_argument("replies"); c.add_argument("out"); c.add_argument("--test", nargs="+", required=True)
c.add_argument("--from", dest="start", type=int, default=0); c.add_argument("--rejected"); c.set_defaults(run=parse)
if __name__ == "__main__":
    a = p.parse_args()
    a.run(a)
