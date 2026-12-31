#!/usr/bin/env python3
"""Builds docs/ai/index.html (Kazakh) and docs/ai/en.html (English) from kk.md / en.md.

    python3 docs/ai/src/build.py

Edit kk.md (the original) and en.md (its translation) together, then run this. Reuses the CSS of docs/guide/index.html. Charts are static inline SVG coloured through CSS variables.
"""
import html
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

LANG = {
    "kk": {
        "md": "kk.md", "out": "index.html", "other": "en.html", "other_label": "English",
        "title": "Жасанды интеллект және RustGPT: қарапайым тілмен",
        "brand": "ЖИ қарапайым тілмен",
        "lead": "Тіл модельдері қалай жұмыс істейді және RustGPT оларды нөлден қалай жасайды: ЖИ туралы ештеңе білмейтін оқырманға.",
        "toc": "Мазмұн", "theme": "Тақырыпты ауыстыру", "top": "↑ Жоғары",
        "chips": ["2026-12-18", "RustGPT", "Қазақша түпнұсқа"],
        "footer": "RustGPT · бұл бет репозиторийдегі <code>docs/ai/</code> ішінде. Оқыту нұсқаулығы: <a href=\"../guide/index.html\">docs/guide</a>.",
        "loss": {"title": "Оқыту кезінде қате 8.4-тен 5.1-ге дейін түсті",
                 "sub": "Nano моделі, Уики + веб қоспасы, телефонда 70 минут. Төмен болса — жақсы.",
                 "x": "оқыту қадамы", "chance": "кездейсоқ болжау деңгейі (4096 токеннің бірі)", "train": "оқыту", "val": "val",
                 "cap": "Нақты оқыту журналы: <code>data/kk/exp/nano-mix-ug4096-s1.log</code>, 800 қадам, 2026-12-18."},
        "crates": {"title": "Әр қабат астындағысына сүйенеді, бәрінің негізі — rust-math",
                   "sub": "Көрсеткі «пайдаланады» дегенді білдіреді. Жоғарғы екеуі — видеокартаға арналған.",
                   "cuda": ["NVIDIA видеокартасында оқыту (CUDA)", "rustgpt-gpu бағдарламасы"],
                   "vulkan": ["Кез келген GPU: Intel, телефонның Adreno-сы", "оқыту; модельдер граф арқылы: Qwen3.5, Gemma"],
                   "gpt": ["Өз модельдеріміз: токенизатор, трансформер,", "оқыту, чат; rustgpt бағдарламасы"],
                   "llm": ["Дайын модельдер: Qwen3, Llama, Qwen3.5", "сығу (Q8/Q4), LoRA; rustllm бағдарламасы"],
                   "grad": ["Автоматты градиент: қате азаюы үшін әр салмақты қай жаққа бұрау керектігін есептейді",
                            "қабаттар (Linear, Embedding, RMSNorm), loss, оптимизаторлар (AdamW, Muon)"],
                   "math": ["Матрицалар мен оларды көбейту — барлық есептеудің негізі",
                            "телефон (NEON) мен компьютер (AVX2) процессорларына жылдам ядролар, бірнеше ағын"],
                   "cap": "RustGPT крейттері: 6 бөлік, 4 қабат."},
        "scaling": {"title": "Бірдей есептеуде кіші модельді қайталап оқыту үлкен модельден жақсы",
                    "sub": "Бейтаныс Уики мәтініндегі қате (nats/char), 12.3 млн токендік бір корпус. Төмен болса — жақсы.",
                    "x": "оқыту есептеуі (амал саны, 6 × параметр × токен)", "sizes": "1 эпоха, модель үлкейеді",
                    "s2": "1.8M модель, эпоха", "s4": "9.9M модель, эпоха",
                    "cap": "<code>scripts/scaling.sh</code>, Colab T4, 2026-12-31: 23 жүгіріс (lr іздеуі қоса), бір seed (екі өлшемде екі seed: айырма ≤ 0.003). S1–S5 — модель өлшемдері, 2×, 4× — эпоха саны."},
        "compare": {"title": "Қоспа моделі екі мәтінде де жақсы, ал таза модельдер тек өз мәтінінде",
                    "sub": "Бейтаныс мәтінді болжау қатесі, nats/char. Нүкте солға қарай болса — жақсы.",
                    "models": ["Уики моделі", "Веб моделі", "Қоспа моделі"], "tests": ["Уики мәтіні", "Веб мәтіні"],
                    "avg": "орташа", "x": "nats/char (төмен — жақсы)",
                    "cap": "<code>data/kk/exp/results.tsv</code> және <code>rustgpt eval</code>: Nano 6.9M, 800 қадам, seed 1, 2026-12-17/18."},
    },
    "en": {
        "md": "en.md", "out": "en.html", "other": "index.html", "other_label": "Қазақша",
        "title": "Artificial intelligence and RustGPT in plain words",
        "brand": "AI in plain words",
        "lead": "How language models work, and how RustGPT builds them from scratch: for readers who know nothing about AI.",
        "toc": "Contents", "theme": "Switch theme", "top": "↑ Top",
        "chips": ["2026-12-18", "RustGPT", "Translated from Kazakh"],
        "footer": "RustGPT · this page lives in the repository under <code>docs/ai/</code>. The Kazakh original: <a href=\"index.html\">index.html</a>.",
        "loss": {"title": "During training the error fell from 8.4 to 5.1",
                 "sub": "Nano model, Wikipedia + web mix, 70 minutes on the phone. Lower is better.",
                 "x": "training step", "chance": "random-guess level (one of 4096 tokens)", "train": "training", "val": "val",
                 "cap": "Real training log: <code>data/kk/exp/nano-mix-ug4096-s1.log</code>, 800 steps, 2026-12-18."},
        "crates": {"title": "Each layer rests on the one below; rust-math is the foundation",
                   "sub": "An arrow means “uses”. The top two are for graphics cards.",
                   "cuda": ["Training on NVIDIA graphics cards (CUDA)", "the rustgpt-gpu program"],
                   "vulkan": ["Any GPU: Intel, the phone's Adreno", "training; models via the graph: Qwen3.5, Gemma"],
                   "gpt": ["Our own models: tokenizer, transformer,", "training, chat; the rustgpt program"],
                   "llm": ["Existing models: Qwen3, Llama, Qwen3.5", "compression (Q8/Q4), LoRA; the rustllm program"],
                   "grad": ["Automatic gradients: which way to turn each weight so the error goes down",
                            "layers (Linear, Embedding, RMSNorm), loss, optimisers (AdamW, Muon)"],
                   "math": ["Matrices and their multiplication: the basis of all computation",
                            "fast kernels for phone (NEON) and PC (AVX2) processors, several threads"],
                   "cap": "RustGPT's crates: 6 parts, 4 layers."},
        "scaling": {"title": "At equal compute, a small model trained repeatedly beats a big one",
                    "sub": "Error on unseen Wikipedia text (nats/char), one 12.3M-token corpus. Lower is better.",
                    "x": "training compute (operations, 6 × parameters × tokens)", "sizes": "1 epoch, model grows",
                    "s2": "1.8M model, epochs", "s4": "9.9M model, epochs",
                    "cap": "<code>scripts/scaling.sh</code>, Colab T4, 2026-12-31: 23 runs (with the lr search), one seed (two seeds for two sizes: difference ≤ 0.003). S1–S5 are model sizes, 2×, 4× the number of epochs."},
        "compare": {"title": "The mix model does well on both texts; pure models only on their own",
                    "sub": "Error predicting unseen text, nats/char. Further left is better.",
                    "models": ["Wiki model", "Web model", "Mix model"], "tests": ["Wikipedia text", "Web text"],
                    "avg": "average", "x": "nats/char (lower is better)",
                    "cap": "<code>data/kk/exp/results.tsv</code> and <code>rustgpt eval</code>: Nano 6.9M, 800 steps, seed 1, 2026-12-17/18."},
    },
}

LOSS = [(0, 8.3715), (50, 6.9460), (100, 6.4817), (150, 6.3577), (200, 6.2587), (250, 5.5606), (300, 5.8047),
        (350, 5.7347), (400, 5.4780), (450, 5.3021), (500, 5.2753), (550, 5.4059), (600, 4.9599), (650, 5.2595),
        (700, 5.0935), (750, 5.0436), (799, 5.2853)]
VAL = (799, 5.1014)
CHANCE = math.log(4096)
# nats/char: [model][test], models wiki/web/mix, tests wiki/web
NPC = [[1.493, 1.634], [1.747, 1.581], [1.552, 1.561]]


def esc(s):
    return html.escape(s, quote=True)


def t(x, y, s, cls="ink", size=12, anchor="start", weight=None):
    w = f' font-weight="{weight}"' if weight else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" class="{cls}"{w}>{esc(s)}</text>'


def loss_svg(L):
    x0, x1, y0, y1 = 72, 700, 84, 300
    X = lambda s: x0 + s / 800 * (x1 - x0)
    Y = lambda v: y1 - (v - 4) / 5 * (y1 - y0)
    out = [f'<svg class="chart" viewBox="0 0 760 360" role="img" aria-label="{esc(L["title"])}">',
           t(24, 30, L["title"], size=15, weight=600), t(24, 50, L["sub"], "quiet", 11.5)]
    for v in range(4, 10):
        out.append(f'<line x1="{x0}" x2="{x1}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="gridl"/>')
        out.append(t(x0 - 10, Y(v) + 4, str(v), "quiet", 11.5, "end"))
    out.append(t(x0 - 10, y0 - 14, "loss", "quiet", 11.5, "end"))
    for s in (0, 200, 400, 600, 800):
        out.append(t(X(s), y1 + 20, str(s), "quiet", 11.5, "middle"))
    out.append(t((x0 + x1) / 2, y1 + 42, L["x"], "quiet", 11.5, "middle"))
    out.append(f'<line x1="{x0}" x2="{x1}" y1="{Y(CHANCE):.1f}" y2="{Y(CHANCE):.1f}" class="refl" stroke-dasharray="4 4"/>')
    out.append(t(x1, Y(CHANCE) - 8, L["chance"], "quiet", 11.5, "end"))
    d = "".join(f'{"M" if i == 0 else "L"}{X(s):.1f} {Y(v):.1f}' for i, (s, v) in enumerate(LOSS))
    out.append(f'<path d="{d}" class="accl" fill="none" stroke-width="2"/>')
    for s, v in LOSS:
        out.append(f'<circle cx="{X(s):.1f}" cy="{Y(v):.1f}" r="2.5" class="accf"><title>{s}: {v}</title></circle>')
    s0, v0 = LOSS[0]
    sN, vN = LOSS[-1]
    out.append(t(X(s0) + 10, Y(v0) + 16, f"{v0:.2f}", size=12, weight=600))
    out.append(t(X(sN) - 8, Y(vN) - 10, f'{L["train"]} {vN:.2f}', size=12, anchor="end"))
    out.append(f'<circle cx="{X(VAL[0]):.1f}" cy="{Y(VAL[1]):.1f}" r="5" fill="none" class="inks" stroke-width="1.5"/>')
    out.append(t(X(VAL[0]) - 8, Y(VAL[1]) + 20, f'{L["val"]} {VAL[1]:.2f}', size=12, anchor="end", weight=600))
    out.append("</svg>")
    return "\n".join(out)


def crates_svg(C):
    Lx, Rx, W, FW, H = 24, 396, 340, 712, 76
    r1, r2, r3, r4 = 72, 192, 312, 420
    out = [f'<svg class="chart" viewBox="0 0 760 524" role="img" aria-label="{esc(C["title"])}">',
           '<defs><marker id="crate-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
           'orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" class="axisf"/></marker></defs>',
           t(Lx, 30, C["title"], size=15, weight=600), t(Lx, 50, C["sub"], "quiet", 11.5)]
    arrows = [(Lx + W / 2, r1 + H, Lx + W / 2, r2), (Rx + W / 2, r1 + H, Rx + W / 2, r2), (Rx + 40, r1 + H, Lx + W - 40, r2),
              (Rx, r2 + H / 2, Lx + W, r2 + H / 2), (Lx + W / 2, r2 + H, Lx + W / 2, r3), (Rx + W / 2, r2 + H, Rx + W / 2, r3),
              (Lx + FW / 2, r3 + H, Lx + FW / 2, r4)]
    for a, b, c, d in arrows:
        out.append(f'<path d="M{a} {b}L{c} {d}" class="axisl" fill="none" stroke-width="1.25" marker-end="url(#crate-arrow)"/>')

    def box(x, y, w, name, lines, main=False):
        cls = "boxacc" if main else "box"
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{H}" rx="8" class="{cls}" stroke-width="{2 if main else 1.25}"/>')
        out.append(t(x + 16, y + 24, name, size=13, weight=600))
        out.append(t(x + 16, y + 44, lines[0], size=11.5))
        out.append(t(x + 16, y + 60, lines[1], "quiet", 11.5))

    box(Lx, r1, W, "rust-cuda", C["cuda"])
    box(Rx, r1, W, "rust-vulkan", C["vulkan"])
    box(Lx, r2, W, "rust-gpt", C["gpt"])
    box(Rx, r2, W, "rust-llm", C["llm"])
    box(Lx, r3, FW, "rust-grad", C["grad"])
    box(Lx, r4, FW, "rust-math", C["math"], True)
    out.append("</svg>")
    return "\n".join(out)

# scaling study (scripts/scaling.sh, 2026-12-31, T4): (label, total params, embd, tokens, wiki nats/char)
SCALE_N = [("S1", 1450624, 128, 12279808, 1.2715), ("S2", 3344064, 192, 12279808, 1.2070), ("S3", 6917376, 256, 12279808, 1.1668),
           ("S4", 12539200, 320, 12279808, 1.1329), ("S5", 23174592, 448, 12279808, 1.1265)]
SCALE_S2 = [(0.125, 1536000, 1.5302), (0.25, 3072000, 1.4017), (0.5, 6139904, 1.2980), (1, 12279808, 1.2070),
            (2, 24559616, 1.1324), (4, 49119232, 1.0632)]
SCALE_S4 = [(1, 12279808, 1.1329), (2, 24559616, 1.0361), (4, 49119232, 0.9903)]


def scaling_svg(P):
    x0, x1, y0, y1 = 72, 600, 96, 300
    X = lambda c: x0 + (math.log10(c) - 13) / 3 * (x1 - x0)
    Y = lambda v: y1 - (v - 0.95) / 0.6 * (y1 - y0)
    flops = lambda total, embd, d: 6 * (total - 2 * 4096 * embd) * d
    out = [f'<svg class="chart" viewBox="0 0 760 360" role="img" aria-label="{esc(P["title"])}">',
           t(24, 30, P["title"], size=15, weight=600), t(24, 50, P["sub"], "quiet", 11.5)]
    for v in (1.0, 1.1, 1.2, 1.3, 1.4, 1.5):
        out.append(f'<line x1="{x0}" x2="{x1}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" class="gridl"/>')
        out.append(t(x0 - 10, Y(v) + 4, f"{v:.1f}", "quiet", 11.5, "end"))
    for e, lab in ((13, "10¹³"), (14, "10¹⁴"), (15, "10¹⁵"), (16, "10¹⁶")):
        out.append(t(X(10 ** e), y1 + 20, lab, "quiet", 11.5, "middle"))
    out.append(t((x0 + x1) / 2, y1 + 42, P["x"], "quiet", 11.5, "middle"))
    s2 = [(flops(3344064, 192, d), v, f"{e:g}") for e, d, v in SCALE_S2]
    s4 = [(flops(12539200, 320, d), v, f"{e:g}") for e, d, v in SCALE_S4]
    sz = [(flops(p, w, d), v, n) for n, p, w, d, v in SCALE_N]
    series = [(sz, "refl", "mut1", P["sizes"]), (s2, "accl", "accf", P["s2"]), (s4, "inks", "ink", P["s4"])]
    for k, (pts, line, fill, name) in enumerate(series):
        d = "".join(f'{"M" if i == 0 else "L"}{X(c):.1f} {Y(v):.1f}' for i, (c, v, _) in enumerate(pts))
        out.append(f'<path d="{d}" class="{line}" fill="none" stroke-width="2"/>')
        for c, v, lab in pts:
            out.append(f'<circle cx="{X(c):.1f}" cy="{Y(v):.1f}" r="4" class="{fill}"><title>{esc(name)} {lab}: {v}</title></circle>')
            dy = -10 if k != 1 else 18
            out.append(t(X(c), Y(v) + dy, lab if k == 0 else f"{lab}×", "quiet", 10.5, "middle"))
        lx = 32 + k * 240
        out.append(f'<line x1="{lx - 10}" x2="{lx + 10}" y1="72" y2="72" class="{line}" stroke-width="2"/>')
        out.append(f'<circle cx="{lx}" cy="72" r="4" class="{fill}"/>')
        out.append(t(lx + 18, 76, name, "ink", 12))
    out.append("</svg>")
    return "\n".join(out)


def compare_svg(P):
    lo, hi, xa, xb = 1.45, 1.8, 200, 700
    X = lambda v: xa + (v - lo) / (hi - lo) * (xb - xa)
    Y = lambda i: 160 + 84 * i
    fills = ["mut1", "mut2", "accf"]
    out = [f'<svg class="chart" viewBox="0 0 760 340" role="img" aria-label="{esc(P["title"])}">',
           t(24, 30, P["title"], size=15, weight=600), t(24, 50, P["sub"], "quiet", 11.5)]
    for m, name in enumerate(P["models"]):
        avg = sum(NPC[m]) / 2
        out.append(f'<circle cx="{32 + m * 230}" cy="84" r="6" class="{fills[m]}"/>')
        out.append(t(44 + m * 230, 88, f'{name} ({P["avg"]} {avg:.3f})', size=12, weight=600 if m == 2 else None))
    for v in (1.5, 1.6, 1.7, 1.8):
        out.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="120" y2="280" class="gridl"/>')
        out.append(t(X(v), 300, f"{v:.1f}", "quiet", 11.5, "middle"))
    out.append(t(xb, 322, P["x"], "quiet", 11.5, "end"))
    for i, name in enumerate(P["tests"]):
        out.append(f'<line x1="{xa}" x2="{xb}" y1="{Y(i)}" y2="{Y(i)}" class="gridl"/>')
        out.append(t(24, Y(i) + 4, name, size=13))
    for m in range(3):
        for i in range(2):
            v = NPC[m][i]
            out.append(f'<circle cx="{X(v):.1f}" cy="{Y(i)}" r="{8 if m == 2 else 7}" class="{fills[m]}"><title>{esc(P["models"][m])}, {esc(P["tests"][i])}: {v}</title></circle>')
            up = m != 1
            out.append(t(X(v), Y(i) - 14 if up else Y(i) + 24, f"{v:.3f}", "ink" if m == 2 else "quiet", 11.5, "middle", 600 if m == 2 else None))
    out.append("</svg>")
    return "\n".join(out)


def inline(s):
    s = esc(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![*\w])\*([^*]+)\*(?![*\w])", r"<em>\1</em>", s)
    return s


def convert(md, charts):
    blocks = [b.strip("\n") for b in re.split(r"\n\s*\n", md) if b.strip()]
    body, toc, n, open_section = [], [], 0, False
    for b in blocks:
        lines = b.split("\n")
        m = re.match(r"^## (.+?) \{#([\w-]+)\}$", lines[0])
        if m:
            if open_section:
                body.append("</section>")
            n += 1
            title, sid = m.group(1), m.group(2)
            toc.append(f'<li><a href="#{sid}">{inline(title)}</a></li>')
            body.append(f'<section id="{sid}">\n<h2><span class="num">{n}</span>{inline(title)}</h2>')
            open_section = True
            continue
        if lines[0].startswith("```"):
            code = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:])
            body.append(f'<div class="code"><pre>{esc(code)}</pre></div>')
            continue
        m = re.match(r"^:::(why|tip|warn) (.+)$", lines[0])
        if m:
            text = " ".join(lines[1:])
            body.append(f'<div class="note {m.group(1)}"><strong>{inline(m.group(2))}</strong>\n{inline(text)}</div>')
            continue
        if lines[0].startswith("### "):
            body.append(f"<h3>{inline(lines[0][4:])}</h3>")
            continue
        m = re.match(r"^@@chart:(\w+)@@$", lines[0])
        if m:
            svg, cap = charts[m.group(1)]
            body.append(f'<figure class="figure">\n{svg}\n<figcaption>{cap}</figcaption>\n</figure>')
            continue
        if lines[0].startswith("| "):
            rows = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines]
            head, data = rows[0], rows[2:]
            th = "".join(f"<th>{inline(c)}</th>" for c in head)
            trs = "\n".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in data)
            body.append(f'<div class="table-wrap"><table>\n<thead><tr>{th}</tr></thead>\n<tbody>\n{trs}\n</tbody>\n</table></div>')
            continue
        if lines[0].startswith("- "):
            body.append("<ul>\n" + "\n".join(f"<li>{inline(l[2:])}</li>" for l in lines) + "\n</ul>")
            continue
        if re.match(r"^\d+\. ", lines[0]):
            items = [re.sub(r"^\d+\. ", "", l) for l in lines]
            body.append("<ol>\n" + "\n".join(f"<li>{inline(i)}</li>" for i in items) + "\n</ol>")
            continue
        body.append(f"<p>{inline(' '.join(lines))}</p>")
    if open_section:
        body.append("</section>")
    return "\n".join(body), "\n".join(toc)


EXTRA_CSS = """
/* docs/ai */
.lang { text-decoration: none; font-size: 14px; display: inline-flex; align-items: center; }
svg .ink { fill: var(--text); } svg .quiet { fill: var(--muted); }
svg .gridl { stroke: var(--grid); } svg .refl { stroke: var(--muted); }
svg .axisl { stroke: var(--muted); } svg .axisf { fill: var(--muted); }
svg .accl { stroke: var(--accent); } svg .accf { fill: var(--accent); }
svg .inks { stroke: var(--text); }
svg .mut1 { fill: var(--muted); fill-opacity: 0.8; } svg .mut2 { fill: var(--muted); fill-opacity: 0.35; }
svg .box { fill: none; stroke: var(--muted); }
svg .boxacc { fill: var(--accent-soft); stroke: var(--accent); }
"""

SCRIPT = """<script>
(function () {
  "use strict";
  var root = document.documentElement;
  try { var saved = localStorage.getItem("rgpt-theme"); if (saved) root.setAttribute("data-theme", saved); } catch (e) {}
  document.getElementById("themeBtn").addEventListener("click", function () {
    var dark = root.getAttribute("data-theme") ? root.getAttribute("data-theme") === "dark"
      : window.matchMedia("(prefers-color-scheme: dark)").matches;
    var next = dark ? "light" : "dark";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem("rgpt-theme", next); } catch (e) {}
  });
  var menuBtn = document.getElementById("menuBtn");
  function setNav(open) { document.body.classList.toggle("nav-open", open); menuBtn.setAttribute("aria-expanded", open); }
  menuBtn.addEventListener("click", function () { setNav(!document.body.classList.contains("nav-open")); });
  document.getElementById("scrim").addEventListener("click", function () { setNav(false); });
  document.querySelectorAll("nav.toc a").forEach(function (a) { a.addEventListener("click", function () { setNav(false); }); });
  var links = Array.prototype.slice.call(document.querySelectorAll("nav.toc a"));
  var sections = links.map(function (a) { return document.querySelector(a.getAttribute("href")); });
  var progress = document.getElementById("progress"), backTop = document.getElementById("backTop");
  function onScroll() {
    var y = window.scrollY, h = document.documentElement.scrollHeight - window.innerHeight;
    progress.style.width = (h > 0 ? (y / h) * 100 : 0) + "%";
    backTop.classList.toggle("show", y > 800);
    var current = 0;
    sections.forEach(function (s, i) { if (s && s.getBoundingClientRect().top < 120) current = i; });
    links.forEach(function (a, i) { a.classList.toggle("active", i === current); });
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  backTop.addEventListener("click", function () { window.scrollTo({ top: 0 }); });
  onScroll();
})();
</script>"""


def page(lang, css):
    S = LANG[lang]
    with open(os.path.join(HERE, S["md"]), encoding="utf-8") as f:
        md = f.read()
    charts = {"loss": (loss_svg(S["loss"]), S["loss"]["cap"]),
              "crates": (crates_svg(S["crates"]), S["crates"]["cap"]),
              "compare": (compare_svg(S["compare"]), S["compare"]["cap"]),
              "scaling": (scaling_svg(S["scaling"]), S["scaling"]["cap"])}
    body, toc = convert(md, charts)
    chips = "\n".join(f'    <span class="chip">{esc(c)}</span>' for c in S["chips"])
    return f"""<!doctype html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(S["title"])}</title>
<link rel="alternate" hreflang="{'en' if lang == 'kk' else 'kk'}" href="{S["other"]}">
<style>
{css}
{EXTRA_CSS}
</style>
</head>
<body>
<div class="topbar">
  <button class="icon-btn menu-btn" id="menuBtn" aria-label="{esc(S["toc"])}" aria-expanded="false">☰ {esc(S["toc"])}</button>
  <a class="brand" href="#top">Rust<span>GPT</span> · {esc(S["brand"])}</a>
  <div class="spacer"></div>
  <a class="icon-btn lang" href="{S["other"]}" hreflang="{'en' if lang == 'kk' else 'kk'}">{esc(S["other_label"])}</a>
  <button class="icon-btn" id="themeBtn" aria-label="{esc(S["theme"])}" title="{esc(S["theme"])}">◐</button>
  <div class="progress" id="progress"></div>
</div>
<div class="scrim" id="scrim"></div>

<div class="layout">
<nav class="toc" id="toc" aria-label="{esc(S["toc"])}">
  <div class="toc-title">{esc(S["toc"])}</div>
  <ol>
{toc}
  </ol>
</nav>

<main id="top">
<div class="content">

<header class="hero">
  <h1>{esc(S["title"])}</h1>
  <p>{esc(S["lead"])}</p>
  <div class="meta">
{chips}
  </div>
</header>

{body}

<footer>{S["footer"]}</footer>
</div>
</main>
</div>
<button class="icon-btn backtop" id="backTop" aria-label="{esc(S["top"])}">{esc(S["top"])}</button>

{SCRIPT}
</body>
</html>
"""


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "..")
    with open(os.path.join(root, "docs/guide/index.html"), encoding="utf-8") as f:
        guide = f.read()
    css = guide[guide.index("<style>") + len("<style>"):guide.index("</style>")].strip("\n")
    out_dir = os.path.join(root, "docs/ai")
    os.makedirs(out_dir, exist_ok=True)
    for lang in ("kk", "en"):
        path = os.path.join(out_dir, LANG[lang]["out"])
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            f.write(page(lang, css))
        os.replace(path + ".tmp", path)
        print(path)


if __name__ == "__main__":
    main()
