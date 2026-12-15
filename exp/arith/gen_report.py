"""Builds README.md and index.html of the addition experiment from results/ (logs and evaluations)."""
import html, json, math, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
RUNS = [  # key, label, log, test evaluation
    ("plain", "Қалыпты, 4000 қадам", "train-plain.log", "eval-plain.txt"),
    ("plain16k", "Қалыпты, 16 000 қадам", "train-plain16k.log", "eval-plain16k.txt"),
    ("rev", "Жауабы кері, 4000 қадам", "train-rev.log", "eval-rev.txt"),
]


def read_log(name):
    text = open(os.path.join(R, name)).read()
    val = [(int(m[0]) + 1, float(m[1])) for m in re.findall(r"step\s+(\d+)\s+loss \S+\s+val (\S+)", text)]
    done = re.search(r"done in ([\d.]+)s: final loss ([\d.]+), val ([\d.]+)", text)
    corpus = re.search(r"(\d+) chars → (\d+) tokens \(vocab (\d+)\), model: (\d+) parameters, GPU: (.*)", text)
    tps = [float(x) for x in re.findall(r"(\d+) tok/s", text)][1:]
    return {"val": val, "secs": float(done[1]), "loss": float(done[2]), "final_val": float(done[3]),
            "chars": int(corpus[1]), "vocab": int(corpus[3]), "params": int(corpus[4]), "gpu": corpus[5].strip(),
            "tps": sorted(tps)[len(tps) // 2]}


def read_eval(name):
    d, errors = {}, []
    for line in open(os.path.join(R, name)):
        k, rest = line.rstrip("\n").split(" ", 1)
        if k == "error":
            errors.append(rest)
        else:
            right, n, pct = rest.split()
            d[k] = (int(right), int(n), float(pct))
    return d, errors


F32 = [  # the same runs with --precision f32 (the cp.async f32 GEMM of rust-cuda v0.18.0)
    ("plain-f32", "Қалыпты, 4000 қадам, f32", "train-plain-f32.log", "eval-plain-f32.txt"),
    ("plain16k-f32", "Қалыпты, 16 000 қадам, f32", "train-plain16k-f32.log", "eval-plain16k-f32.txt"),
    ("rev-f32", "Жауабы кері, 4000 қадам, f32", "train-rev-f32.log", "eval-rev-f32.txt"),
]
ALL = [(k, l + ", bf16", g, e) for k, l, g, e in RUNS] + F32
logs = {k: read_log(log) for k, _, log, _ in ALL}
evals = {k: read_eval(ev) for k, _, _, ev in ALL}
train_sample = read_eval("eval-plain-train.txt")[0]["total"]
base = logs["plain"]
lines = 998000
floor = 2 * math.log(1000) / (base["chars"] / lines)  # a and b uniform over 1000 values; the sum is determined

r = lambda k: evals[k][0]["total"][2]
PRECISION = (f"\n**bf16 пен f32.** Салмақтары, дерегі және seed-і бірдей, тек `--precision` әртүрлі. "
             f"f32 жолында жаңартылған cp.async f32 GEMM (`rust-cuda` v0.18.0) жұмыс істейді, attention біріктірілмеген. "
             f"f32 {logs['plain-f32']['secs'] / logs['plain']['secs']:.1f}× баяу ({logs['plain']['secs']:.1f} с → {logs['plain-f32']['secs']:.1f} с; "
             f"16 000 қадам {logs['plain16k']['secs']:.1f} → {logs['plain16k-f32']['secs']:.1f} с). L8-дегі 4× айырмадан аз, себебі модель кішкентай. "
             f"Дәлдік: 4000 қадам {r('plain'):.2f}% / {r('plain-f32'):.2f}%, 16 000 қадам {r('plain16k'):.2f}% / {r('plain16k-f32'):.2f}%. "
             f"Кері нұсқа f32-де 4000 қадамда {r('rev-f32'):.2f}%. Оның val loss-ы 1.56-да ұзақ тоқтап тұрды да, тек ≈ 3250-қадамнан кейін түсе бастады (1.448). "
             f"bf16-да бұл секіріс ≈ 2000-қадамда болды. Болжамым, өлшенбеді: бұл f32 қатесі емес, себебі f32 жолы тестте CPU моделімен салыстырылады және қалыпты нұсқалар f32-де де жақсы үйренеді. "
             f"Мүмкін, ең бастағы дөңгелектеу айырмасы плато мен секірістің уақытын жылжытады, ал 4000 қадам шектің дәл шетінде. Әр нұсқа бір seed-пен ғана жүргізілді.\n")

# ---------- README.md ----------
md = []
md.append("# Нөлден арифметика: rustgpt қосу амалын үйренеді\n")
md.append("Кішкентай Llama-GPT нөлден, кездейсоқ салмақтардан бастап үйретілді. Ол `a+b=` көріп, қосындыны таңбалап жазуды үйренеді. "
          "Оқыту `rustgpt-gpu` арқылы жүрді, бағалау `rust-gpt`-тің CPU декодерімен жасалды. Код тек std-мен жазылған, PyTorch пайдаланылған жоқ.\n")
md.append("Кестелер мен графиктер `index.html` файлында. Барлығын қайта жасау үшін: `exp/arith/run.sh ~/arith`.\n")
md.append("## Дерек\n")
md.append("- Барлық жұптар: `a + b`, мұнда 0 ≤ a, b ≤ 999, яғни 1 000 000 мысал. Әр жолда бір мысал, мысалы `435+123=558`.\n"
          "- 2000 жұп (`random.Random(0)`) тестке бөлініп, оқытуға **мүлде кірмеді**. Қалған 998 000 жол араластырылды.\n"
          "- Токенизатор таңбалық: 13 таңба (0–9, `+`, `=`, жаңа жол).\n"
          "- «Кері» нұсқада жауаптың цифрлары кері ретпен жазылады: `435+123=855`.\n")
md.append("## Модель және оқыту\n")
md.append(f"- Llama архитектурасы: RoPE, RMSNorm, SwiGLU. 4 қабат, D 256, 4 head, контекст 64, dropout 0. **{base['params']:,} параметр.**\n"
          f"- Batch 64 × 64 токен. AdamW, lr 1e-3, warm-up 200 қадам, cosine бойынша 1e-4-ке дейін. clip 1.0, seed 1.\n"
          f"- GPU: {base['gpu']}, bf16. Жылдамдық ≈ {base['tps'] / 1e6:.2f}M токен/с.\n")
md.append("## Нәтиже: жасырын 2000 тест мысалында, greedy, толық сәйкестік\n")
md.append("| нұсқа | оқыту уақыты | соңғы val loss | тест дәлдігі | қате саны |\n|---|---|---|---|---|")
for k, label, _, _ in ALL:
    t = evals[k][0]["total"]
    md.append(f"| {label} | {logs[k]['secs']:.1f} с | {logs[k]['final_val']:.4f} | **{t[2]:.2f}%** | {t[1] - t[0]} / {t[1]} |")
md.append(PRECISION)
md.append(f"\nСалыстыру үшін, 4000 қадамдық модель оқыту деректерінің алғашқы 2000 мысалында {train_sample[2]:.2f}% көрсетті "
          f"(тестте {evals['plain'][0]['total'][2]:.2f}%). Тест пен оқыту дәлдігі бірдей, яғни модель жаттап алмай, алгоритмді үйренген.\n")
md.append(f"Loss-тың теориялық төменгі шегі ≈ {floor:.3f} nat/таңба. Себебі `a` мен `b` кездейсоқ (әрқайсысы ln 1000 nat), ал қосынды толық анықталған. "
          f"Бұл сан ойдан алынбаған: ол 2·ln 1000-ды бір жолдағы таңбалардың орташа санына ({base['chars'] / lines:.2f}) бөлгенде шығады.\n")
md.append("### Тасымал санына қарай дәлдік\n")
md.append("| тасымал | " + " | ".join(l for _, l, _, _ in RUNS) + " |\n|---|" + "---|" * len(RUNS))
for c in range(4):
    key = f"carries{c}"
    md.append(f"| {c} | " + " | ".join(f"{evals[k][0][key][2]:.2f}% ({evals[k][0][key][0]}/{evals[k][0][key][1]})" for k, _, _, _ in RUNS) + " |")
md.append("\n### Жауаптың ұзындығына қарай дәлдік\n")
md.append("| цифр саны | " + " | ".join(l for _, l, _, _ in RUNS) + " |\n|---|" + "---|" * len(RUNS))
for n in (2, 3, 4):
    key = f"length{n}"
    md.append(f"| {n} | " + " | ".join(f"{evals[k][0][key][2]:.2f}% ({evals[k][0][key][0]}/{evals[k][0][key][1]})" for k, _, _, _ in RUNS) + " |")
md.append("\n### Цифр позициясына қарай дәлдік (бірліктен бастап)\n")
md.append("| позиция | " + " | ".join(l for _, l, _, _ in RUNS) + " |\n|---|" + "---|" * len(RUNS))
for i, name in enumerate(["бірлік", "ондық", "жүздік", "мыңдық"]):
    key = f"digit{i}"
    md.append(f"| {name} | " + " | ".join(f"{evals[k][0][key][2]:.2f}%" for k, _, _, _ in RUNS) + " |")
md.append("\n### Қателердің мысалдары\n")
for k, label, _, _ in RUNS:
    md.append(f"- **{label}:** " + "; ".join(f"`{e}`" for e in evals[k][1][:6]))
md.append("\n## Қорытынды\n")
md.append(f"- 3.2M параметрлі модель {logs['plain']['secs']:.0f} секундта жасырын мысалдардың {evals['plain'][0]['total'][2]:.1f}%-ін, "
          f"{logs['plain16k']['secs']:.0f} секундта {evals['plain16k'][0]['total'][2]:.1f}%-ін дұрыс қосты.\n"
          "- Тасымал қатені көбейтпейді, керісінше ең нашар нәтиже тасымалсыз мысалдарда. Бұл мысалдардың көбі қысқа сандар (`360+1`, `34+55`), "
          "ал біркелкі таралған жұптарда қысқа сандар сирек кездеседі. Қателердің көбі бір цифрдың ауысуы.\n"
          f"- Кері жазылған жауап **көмектеспеді**: {evals['rev'][0]['total'][2]:.2f}%. Бірлік цифры 100% дұрыс, бірақ ондық цифр нашарлады. "
          "Болжам, өлшенбеді: сандар нөлмен толтырылмағандықтан (`34`, `034` емес), операндтардың цифрлары бір-бірімен тураланбайды.\n"
          "- Тек бір seed жүргізілді, сондықтан нұсқалардың аз айырмасы (≈ 1%) шу болуы мүмкін.\n")
open(os.path.join(HERE, "README.md"), "w").write("\n".join(md) + "\n")

# ---------- index.html ----------
SHORT = {"plain": "4000 қадам", "plain16k": "16 000 қадам", "rev": "кері"}
series = [{"key": k, "label": l, "short": SHORT[k], "points": logs[k]["val"]} for k, l, _, _ in RUNS]
def tile(label, value, note):
    return f'<div class="tile"><div class="tlabel">{html.escape(label)}</div><div class="tvalue">{value}</div><div class="tnote">{html.escape(note)}</div></div>'
tiles = "".join([
    tile("Тест дәлдігі, 16 000 қадам", f"{evals['plain16k'][0]['total'][2]:.1f}%", f"{logs['plain16k']['secs']:.0f} с оқыту"),
    tile("Тест дәлдігі, 4000 қадам", f"{evals['plain'][0]['total'][2]:.1f}%", f"{logs['plain']['secs']:.0f} с оқыту"),
    tile("Параметр", f"{base['params'] / 1e6:.2f}M", "4 қабат, D 256"),
    tile("Жылдамдық", f"{base['tps'] / 1e6:.2f}M", "токен/с, " + base["gpu"].replace("NVIDIA ", "")),
])
def table(title, prefix, keys, names):
    rows = "".join(f"<tr><th scope='row'>{n}</th>" + "".join(
        f"<td>{evals[k][0][p][2]:.2f}%<span class='n'> {evals[k][0][p][0]}/{evals[k][0][p][1]}</span></td>" for k, _, _, _ in RUNS) + "</tr>"
        for p, n in zip([prefix + str(x) for x in keys], names))
    head = "".join(f"<th scope='col'>{html.escape(l)}</th>" for _, l, _, _ in RUNS)
    return f"<h3>{title}</h3><table><thead><tr><th></th>{head}</tr></thead><tbody>{rows}</tbody></table>"
main_rows = "".join(
    f"<tr><th scope='row'>{html.escape(l)}</th><td>{logs[k]['secs']:.1f} с</td><td>{logs[k]['final_val']:.4f}</td>"
    f"<td><b>{evals[k][0]['total'][2]:.2f}%</b></td><td>{evals[k][0]['total'][1] - evals[k][0]['total'][0]}</td></tr>" for k, l, _, _ in ALL)
loss_rows = "".join(f"<tr><th scope='row'>{s}</th>" + "".join(
    f"<td>{dict(logs[k]['val']).get(s, ''):{'.4f' if s in dict(logs[k]['val']) else ''}}</td>" for k, _, _, _ in RUNS) + "</tr>"
    for s in sorted({s for k in logs for s, _ in logs[k]["val"]}))
errors = "".join(f"<li><b>{html.escape(l)}:</b> " + ", ".join(f"<code>{html.escape(e)}</code>" for e in evals[k][1][:6]) + "</li>" for k, l, _, _ in RUNS)
page = open(os.path.join(HERE, "report_template.html")).read()
for key, value in {
    "TILES": tiles, "MAIN_ROWS": main_rows, "SERIES": json.dumps(series), "FLOOR": f"{floor:.4f}",
    "FLOOR_TEXT": f"{floor:.3f}", "CHARS_PER_LINE": f"{base['chars'] / lines:.2f}",
    "CARRY": table("Тасымал санына қарай", "carries", range(4), ["0", "1", "2", "3"]),
    "LENGTH": table("Жауаптың ұзындығына қарай", "length", (2, 3, 4), ["2 цифр", "3 цифр", "4 цифр"]),
    "DIGIT": table("Цифр позициясына қарай", "digit", range(4), ["бірлік", "ондық", "жүздік", "мыңдық"]),
    "LOSS_ROWS": loss_rows, "LOSS_HEAD": "".join(f"<th scope='col'>{html.escape(l)}</th>" for _, l, _, _ in RUNS),
    "ERRORS": errors, "PRECISION": html.escape(PRECISION.strip()).replace("**", ""), "TRAIN_SAMPLE": f"{train_sample[2]:.2f}", "TEST_PLAIN": f"{evals['plain'][0]['total'][2]:.2f}",
    "PARAMS": f"{base['params']:,}".replace(",", " "), "GPU": html.escape(base["gpu"]),
}.items():
    page = page.replace("{{" + key + "}}", value)
open(os.path.join(HERE, "index.html"), "w").write(page)
print("README.md and index.html written")
