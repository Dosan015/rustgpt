# rust-asr

Сөйлеуді тану (ASR) таза Rust-та, тек std (SPEC §5j). Мақсаты: TinyASR-дің қазақ-қырғыз моделін (Zapformer transducer,
GPL-3.0 салмақтары жүктеледі, репоға кірмейді) өз қозғалтқышымызда іске қосу. Олардың коды оқылмайды («таза бөлме»):
архитектура checkpoint-тан, ашық лицензиялы icefall Zipformer2-ден және олардың бинарының кіріс/шығысынан қалпына келтіріледі.

Зерттеу журналы (S4, encoder-ді қалпына келтіру): [`RESEARCH.md`](RESEARCH.md), скрипттер `research/` ішінде.

## v0.8.0 (S6, 2026-12-30): Telegram мен WhatsApp дауыстық хабарлары

- `rustllm asr` WAV-пен қатар Ogg/Opus файлдарын (`.ogg`, `.opus`) тікелей ашады: `ogg` (беттер, checksum), `opus` (пакеттер, SILK), `audio` (форматты мазмұнынан таниды). Сыртқы бағдарлама не crate жоқ.
- SILK бөлігі бірден 16 кГц моно болып ашылады. Hybrid режимнің 8 кГц-тен жоғарғы бөлігі (CELT) декодталмайды: модель оны бәрібір естімейді.
- Дәлдігі: libopus 1.5.2-нің 16 кГц моно шығысымен бит-бітімен бірдей (ресми сынақ ағындары 02–06, екі нақты хабар, NB/MB/WB × 10–60 мс, FEC, стерео). Екі айырмасы бар: жолақ ауысқандағы ≈ 7 мс тегістелмейді, жіберілмеген (DTX) кадрлар таза үнсіздік болады, содан кейінгі ≈ 0.5 с аздап өзгеше.
- Жылдамдығы (телефон, 1 ағын): 30.6 с аудио ≈ 75 мс.
- Оқылмайды: таза CELT пакеттері (музыка), Vorbis, mp3, m4a: түсінікті қате шығады.
- SILK коды мен кестелері libopus-тан (BSD, [`LICENSE-opus`](LICENSE-opus)) алынған. Фикстуралар: `tests/fixtures/gen_opus_fixtures.py`, `gen_silk_tables.py`.
- `examples/to_wav IN OUT.wav`: оқылатын кез келген файлды WAV-қа айналдырады.

## v0.7.0 (S6, 2026-12-30): `rustllm asr` әдепкіде Q8

- `--weights q8|f32`, әдепкісі `q8`: encoder 8 битте, жады екі есеге жуық аз (телефонда 194 МБ, f32 357 МБ). `--weights f32` салмақтарды сақталған күйінде жүргізеді: numpy-мен салыстыратын эталон.
- Кітапханада бәрі бұрынғыдай: `Model::load` f32 береді, Q8 `Model::load_with(dir, true)` арқылы.
- Dev-50 командамен: әдепкі мәтіндер v0.6.0-дің Q8 мәтіндерімен, `--weights f32` f32 мәтіндерімен 50/50 бірдей.

## v0.6.0 (S6, 2026-12-30): encoder 8 битте (таңдау бойынша)

- `Model::load_with(dir, true)` (`examples/transcribe`-та `RUST_ASR_Q8=1`): encoder-дің сызықтық қабаттары Q8, қалғаны f32.
- Телефон, dev-50, 4 ағын: WER beam 4 7.82% (f32 7.95%), RTF 0.167 (0.185), жад 198 МБ (365 МБ); `RESEARCH.md` 3.23.

## v0.5.0 (S6, 2026-12-30): `rustllm asr`

```sh
cargo build --release -p rust-asr --bin rustasr && cargo build --release -p rust-llm --bin rustllm
target/release/rustllm asr --model MODEL_DIR --threads 4 FILE.wav          # не target/release/rustasr …
```

- `--lang kk|ky`, `--beam N` (әдепкісі 4) не `--greedy`, `--weights q8|f32` (v0.7.0), `--times` (әр бөліктің уақыты), бірнеше файл. Мәтін stdout-қа, уақыты stderr-ге шығады.
  WAV (16 бит PCM не f32) кез келген жиілікте, v0.8.0-ден Ogg/Opus те; mp3 сияқтыларды алдымен ауыстыру керек.
- `rustllm` қасындағы `rustasr`-ды іске қосады: `rust-asr` `rust-llm`-ге тәуелді, сондықтан керісінше тәуелділік мүмкін емес.
- 30 с-тан ұзын аудио ең тыныш жерлерінен кесіледі (`segment::split`). Бұл VAD емес: үзіліссіз сөйлеуде кесік сөздің ортасына түсуі мүмкін.
- Телефон, салқын, 4 ағын, dev-50: RTF greedy 0.17, beam 4 0.20 (`RESEARCH.md` 3.22).

## v0.4.2 (S6, 2026-12-30): сызықтық қабаттар панельмен

- `nn::Linear` матрицасы 16 бағандық үзіліссіз блоктармен сақталады, көбейтуде қайта оралмайды. Шығысы бит-бит бұрынғыдай, encoder 4 ағында
  1.2–1.4× жылдам (кезектесіп өлшенді; `RESEARCH.md` 3.21).

## v0.4.1 (S6, 2026-12-30): beam іздеуі

- Бір раундтың гипотезалары joiner-ден бірге өтеді, оның 6.4 МБ матрицасы 16 бағандық панельдермен бір рет оқылады.
- Телефон, dev-50, 4 ағын, beam 4: іздеу 87 → 26 с, RTF 0.34 → 0.25; id-лер numpy-мен 50/50. Бір файлдарда TinyASR бинары 0.25, біз 0.23 (`RESEARCH.md` 3.19).

## v0.4.0 (S6 басталды, 2026-12-30): encoder ағындармен

- Encoder бұрын `RUST_ASR_THREADS`-ке қарамай бір ағында жүрген. Енді көбейтулер, attention бастары, embed және элементтік циклдер бөлінеді;
  шығыс ағын санына тәуелсіз, бит-бит бірдей. `exp` векторлық.
- Телефон, dev-50, 4 ағын: encoder 403 → 150.5 с (701 с аудио), RTF greedy 0.59 → 0.23, beam 4 0.69 → 0.34; id-лер numpy-мен 50/50.
  TinyASR бинары бір файлдарда: greedy 0.22 (біз 0.21), beam 4 0.25 (біз 0.32); `RESEARCH.md` 3.18.

```sh
cargo run -p rust-asr --release --example encoder_profile -- MODEL_DIR kk 1,2,4 3 FILE.wav   # модуль бойынша уақыт
```

## v0.3.1 (2026-12-30): тілдің таңбалары

- `config.json`-дағы `text_config.lang.N.own` (`ModelConfig::characters`) тізімінен тыс таңбасы бар токендер мәтінге жазылмайды
  (`Vocabulary::text_within`); `Transcript::tokens` өзгермейді. Тізім жоқ болса, мәтін толық қалады.
- Dev-50, beam 4: артық соңғы `"` 29 → 0, бинармен дәл бірдей мәтін 12 → 33/50, WER 8.0% өзгермеді (`RESEARCH.md` 3.17).

## v0.3.0 (S5 бітті, 2026-12-30): дыбыстан мәтінге

- `decoder` (соңғы 6 токенге тәуелді күй), `joiner` (токен мен ұзақтық, TDT), `search` (`Search::Greedy`, `Search::Beam(n)`: тең
  мәтіндер біріктіріледі), `vocabulary` (`tokens.json`), `Model::transcribe`.
- FLEURS kk dev-50: мәтін де, токен id-лері де numpy эталонымен 50/50 бірдей. WER greedy 8.5%, beam 4 8.0% (TinyASR бинары 8.0%, 6.7%).
- Телефон, beam 4: RTF 0.70 (encoder іс жүзінде бір ағында).

```sh
cargo run -p rust-asr --release --example transcribe -- MODEL_DIR kk 4 FILE.wav   # 0: greedy; "0,4": екеуі де
```

## v0.2.0 (S5, 2026-12-29): encoder

- `weights`: `model.safetensors` тензорлары, пішіні мен мәндері тексеріледі; `model`: `config.json`, аудио → encoder шығысы
  (`Model::encode`), бір сегмент ≤ 30 с (толық контекст attention-ы ұзындыққа квадрат өседі), ұзынына қате.
- `nn`, `embed`, `encoder`: f32, жинақталған қосындылар f64-те. Numpy f64 портымен (`research/`) әр модульдің шығысы салыстырылады:
  нақты checkpoint-та ≤ 4.0e-6. Формула бинармен толық бірдей екені дәлелденбеген (`RESEARCH.md` 3.15).

Нақты модельдің тесті checkpoint жоқта өткізіледі (`ignored, needs the checkpoint`). Іске қосу:

```sh
ASR_MODEL=DIR python3 tests/fixtures/gen_asr_fixture.py real FILE.wav OUT.safetensors 3
RUST_ASR_MODEL=DIR RUST_ASR_FIXTURE=OUT.safetensors cargo test -p rust-asr --release -- --ignored --nocapture
```

`tests/fixtures/tiny_asr/`: кездейсоқ салмақты кішкентай модель мен оның аралық мәндері (`gen_asr_fixture.py tiny`).

## v0.1.0 (S3, 2026-12-28): аудио кірісі

- `wav`: RIFF/WAVE оқу — 16-бит PCM және 32-бит float, `WAVE_FORMAT_EXTENSIBLE` те; арналар орташаланып моно болады
  (ffmpeg жазған 1/2/3 арналы файлдарда тексерілген); `encode_pcm16`.
- `fft`: радикс-2 комплекс FFT (f64), тікелей DFT-мен тексерілген.
- `resample`: терезелі sinc (Hann, ±16 нөл, кесу 0.945), фазалар кестесі (44.1 → 16 кГц, 15 с аудио 1.47 с → 0.16 с).
- `fbank`: Kaldi fbank (Povey терезесі, pre-emphasis 0.97, DC алу, mel 1127·ln(1 + f/700), 80 bin, `snip_edges` екі түрі).
  torchaudio `compliance.kaldi.fbank`-тан ≤ 8.1e-5 (оның ішкі f32 қадамдары), тәуелсіз numpy f64 эталонынан f32 дөңгелектеуінше.
  Телефонда 15 с аудиоға ≈ 45–90 мс.

TinyASR-дің кірісі 80 bin: `encoder_embed.out` ені 2432 = 128 · 19, ал icefall-дың Conv2dSubsampling формуласы
((80 − 1) / 2 − 1) / 2 = 19 береді. Қалғаны: `snip_edges=False`, `high_freq=−400`, масштаб 1.

```sh
cargo run -p rust-asr --release --example features -- FILE.wav   # 16 кГц-ке түрлендіріп, fbank есептейді
cargo test -p rust-asr
```

Фикстуралар: `tests/fixtures/gen_fbank_fixtures.py` (torch + torchaudio, Colab-та жүргізілді), `gen_fbank_f64.py` (numpy),
WAV файлдары ffmpeg-тің `aevalsrc`-ынан (`*.raw` — сол үлгілер өңделмеген түрде).
