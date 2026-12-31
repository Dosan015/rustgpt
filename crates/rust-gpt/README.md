# rust-gpt

GPT нөлден жазылған. Ол `rust-math` пен `rust-grad` үстіне құрылған және **тек Rust Standard Library** қолданады.

## v0.24.0 — `rustgpt chat`-та қайталау айыбы

`sampling::Penalties` (rust-llm-нің ережелері): `--repeat-penalty F` (1 = жоқ; жауаптың соңғы `--repeat-window N` (256) токеніндегі әр токеннің оң logit-і F-ке бөлінеді,
қалғаны көбейтіледі) және `--presence-penalty F` (**әдепкі 1**, 0 = жоқ; жауапта бар әр токеннің logit-інен бір рет шегеріледі). `chat::reply_penalized`;
`reply_with` = `Penalties::NONE`, биттері бұрынғыдай. `examples/reply_repetition.rs`: 12.5M чат моделі (SPEC §5f), 100 бейтаныс сұрақ, T 0.7, top-p 0.9 —
қайталанған сөз 3-грамы penalty-сіз 0.094, presence 0.5 / 1.0 / 1.5 0.028 / 0.018 / 0.002, repeat 1.1 / 1.3 0.013 / 0.000 (1.3-те оғаш сөздер шығады).

## v0.23.0 — деректер тазалығы: `rustgpt clean` (SPEC §5h P1-7)

`rustgpt clean --data FILE --out FILE [--threshold 0.8] [--exclude FILE,…] [--ngram 13] [--val FILE [--val-fraction 0.02]]` (`dataset::hygiene`):

- **Жақын көшірмелер:** MinHash (128 хэш, 5 сөздік shingle, кіші әріппен, тыныс белгісіз) және LSH жолақтары. Жолақтағы жол саны шекке қарай таңдалады: шекте тұрған жұп ≥ 0.99 ықтималдықпен табылады (0.8 → 4, 0.9 → 8, 0.5 → 2; 16×8 жолақ 0.8 жұпты тек 0.947 ықтималдықпен табатын). Бұрын сақталған құжатқа ұқсастығы ≥ шек болса, құжат алынып тасталады; сөздері дәл бірдей болса, ол да алынады.
- **Қиылысу (decontamination):** `--exclude` мәтіндерінің (`.txt` құжаттары, `.jsonl` жолының әр жолдық мәні, `.tsv` әр өрісі) кез келген 13 сөздік тізбегі бар құжат алынады. 8–12 сөздік қысқа мәтін тұтас тізбек ретінде тыйым салынады, 8 сөзден қысқасы қолданылмайды (санағы шығады).
- **Тұрақты val:** сақталған құжаттардың үлесі сөздерінің хэшімен таңдалады, сондықтан бір құжат қай файлда болса да бір жаққа түседі. Val-дағы диалогтың сұрағы train-дегі сұраққа ұқсас болса (≥ 0.6, `QUESTION_THRESHOLD`), диалог train-ге қайтарылады. Жақын көшірмелер екі жақтан да алынады.
- `.jsonl` жолдары өзгеріссіз, бастапқы ретімен жазылады. Нәтиже детерминді, кездейсоқ seed жоқ.

Телефон, 4 ағын: `data/kk/chat/chat.jsonl` (61 691 диалог, 128 МБ) 37–42 с. 0.8 шегінде 2 жақын көшірме табылды (көбейту кестелері), 0.5-те 28. Тек сұрақтардың өзі салыстырылғанда: 0.8-де 67 дәл қайталау және 42 жақын көшірме, 0.6-да 59 және 304 («Кибербуллинг деген не…» / «Аға, кибербуллинг деген не…»). `--val-fraction 0.03` → `chat-train.jsonl` 59 816, `chat-val.jsonl` 1873 диалог (22-сі train-ге қайтарылды; 647-сі `chat_gain --all` сүзгісінен өтеді). Веб `train-20m.txt` (5713 құжат): 0 жақын көшірме (FineWeb-2 өзі MinHash-пен тазаланған), 6-сы val-мен қиылысады. Уики `train-20m.txt` (12 058): 1 жақын көшірме, 871-і `data/kk/val.txt`-пен 13 сөздік тізбекпен қиылысады (үлгі бойынша жазылған мақалалар).

## v0.22.0 — SFT replay (SPEC §5h P0-5)

`rustgpt sft … --replay FILE [--replay-ratio F] [--cache DIR|off]`: оқыту терезелерінің F үлесі (әдепкі 0.25) базалық корпустан (мысалы, модель алдын ала оқыған мәтін) алынады, оның барлық токені оқылады. Мақсаты: SFT кезінде модель базалық білімін ұмытпасын (kk-25m SFT-ден кейін wiki 1.143 → 1.381 nats/char). `TokenDataset::with_replay`: `random_batch` әр терезеде алдымен `next_f64() < ratio` тартады; replay жоқта кездейсоқ тартулар бұрынғыдай. `split` replay-ді тек оқу бөлігіне береді: val бұрынғыдай таза чат. Replay токендері мен үлесі `fingerprint`-ке кіреді (`--resume`-ге сол флагтарды қайта беру керек; replay-сіз жиынтықтардың fingerprint-і өзгермеген). `rustgpt-vk sft`, `rustgpt-gpu` да осы жиынтықты қолданады. Үзілген оқыту бит-бітімен жалғасады (`resumed_replay_runs_are_bit_identical`). Сапа салыстыруы (wiki/web nats/char, `chat_gain`, ≥ 2 seed) әлі жасалған жоқ.

## v0.21.0 — сэмплер қысқа контексте де жылдам

Қысқа контексте max − 40·T аралығына сөздіктің бәрі дерлік түседі (Qwen3-1.7B, 9 үлгінің 4-еуінде 142–152 мың токен), сақталатыны тек 1–70 токен. Сондықтан уақыттың көбін салыстырып сұрыптау алатын (≈ 23–29 мс). Енді f32 logits-тің реттік кілті мен id бір `u64`-ке жиналып, қарапайым сандар сұрыпталады (`sort_descending`; басқа мәндер бұрынғы жолмен): 150 мың элемент ≈ 6–8 мс. LSD radix сұрыптауы телефонда жылдамырақ болмады (20–25 мс). Биттер `probabilities_reference`-пен бірдей (`full_precision_logits_equal_the_reference` бұрынғы жолды тексереді). Телефон, нағыз 1.7B logits, T 0.7, top-p 0.8, бір процесс ішінде: 34–37 → 19–21 мс/токен. Енді ең үлкен бөлік — exp (8–10 мс).

## v0.20.0 — жылдам сэмплинг

`Sampler::probabilities`/`sample` бүкіл сөздікті сұрыптамайды: ең үлкен logit-тен 40·T-дан төмендерінің салмағы 2⁻⁵³-тен кіші, ол ≥ 1 қосындыны өзгертпейді, сондықтан тек жоғарғылары сұрыпталады. Top-p массасы солардың ішінде жетпесе, анықтамалық алгоритм іске қосылады. Нәтиже `Sampler::probabilities_reference`-пен бит-бітімен бірдей (`sampling_test`). Qwen3 (151 936 токен), T 0.7, top-p 0.8, телефон: 45.9 → 4.5 мс/токен.

## v0.17.0

SFT терезелері диалогтың басынан басталады (`TokenDataset::with_starts`, `chat_dataset` өзі қояды). Бұрын терезе кез келген жерден алынып, үйренілетін жауап токендерінің 84%-ында сұрақ толық көрінбейтін (T 256). v0.16.0-де басталған, аяқталмаған SFT жүгірісі `--resume`-мен жалғаспайды, қайта бастау керек.

`cli::{prepare_sft, SftRun, fingerprint}` ашық: `rustgpt-vk sft` (rust-vulkan v0.11.0) осы дайындықты қолданады, екі бағдарлама бір-бірінің SFT жүгірісін жалғастыра алады.

## v0.16.0 — чат (C1): `rustgpt sft` және `rustgpt chat`

```sh
python3 scripts/chat_kk.py data/kk/chat     # 61 691 диалог (Apache-2.0 + MIT), 70M таңба
rustgpt sft  --model MODEL --data data/kk/chat/chat.jsonl --out MODEL-chat --steps 800
rustgpt chat --model MODEL-chat              # бір жол — бір хабар; /clear, /exit
```

- `AnyTokenizer::Chat`: кез келген токенизатор + `<|user|>`, `<|assistant|>`, `<|end|>` (`CHAT_TOKENS`, id-лері негізгі сөздіктен кейін). Мәтін оларға ешқашан айналмайды (control-token injection жоқ); `vocab.json`-да `{"type":"chat","base":{…}}`, ескі файлдар өзгермейді.
- `Gpt::with_vocab_size`: сөздікті кеңейтеді, жаңа embedding жолдары мен шығыс бағандары — бардың орташасы; қалған салмақтар көшіріледі.
- `chat` модулі: `<|user|> … <|end|> <|assistant|> … <|end|>` пішімі, `encode_conversation` (маска: тек ассистент мәтіні мен оның `<|end|>`-і оқытылады), `chat_dataset` (диалогтар қатар, ағындарда кодталады), `reply` (`<|end|>`-те тоқтайды).
- `TokenDataset::with_mask`, `dataset::IGNORE`: маскаланған позициялардың мақсаты `IGNORE`, `Gpt::loss` оларды өткізеді (`cross_entropy_ignoring`). Маскасыз деректер үшін биттер мен `train_state.bin` fingerprint-і бұрынғыдай.
- `rustgpt sft --model DIR | --resume DIR`, `rustgpt chat` (тарих контекстке сыймаса, ескі сұрақ-жауап жұптары тасталады).

## v0.15.1 — біріккен attention softmax және SwiGLU

Attention `split_heads`/`merge_heads` пен `causal_softmax`-ты, Llama MLP мен MoE эксперттері `swiglu`-ды (rust-grad v0.15.0) пайдаланады. Нәтиже биттері өзгермейді. Телефон, Nano Llama (6L D256 T256 B8 V4096), бір процесс емес, кезектесіп іске қосылған екі бинарник: 2 ағын +7…9% (255 → 276 токен/с), 4 ағын +4…37% (медиана ≈ +25%, 355 → 445).

## v0.15.0 — ортақ эксперт (SPEC §5e A3.5, 3-қадам)

```sh
rustgpt train ... --experts 8 --aux-loss 0 --expert-bias-rate 0.001 --expert-hidden 512 --shared-expert 512
```

- `MoeConfig::shared` (`--shared-expert N`, 0 = жоқ): әр токен өтетін, ені N болатын SwiGLU эксперт (салмағы 1). Оның шығысы маршрутталған эксперттердің қосындысынан кейін қосылады; параметрлері (`gate`, `up`, `proj`) маршрутталған эксперттерден кейін тұрады. `config.json`-ға `"shared"` тек N > 0 болса жазылады, сондықтан бұрынғы модельдер өзгермейді. Декодер мен KV cache да қолдайды.

## v0.14.0 — Unigram және бас әріп белгісі (SPEC §5f K3)

```sh
scripts/tok_exp.sh ug4096-case --tokenizer unigram --vocab-size 4096 --pretokenizer words --case marker
rustgpt tokenize --data data/kk/train-20m.txt --tokenizer unigram --vocab-size 4096 --pretokenizer words --case marker --text "ҚАЗАҚ тілі"
```

- `--tokenizer unigram`: байт деңгейіндегі Unigram LM (SentencePiece сияқты EM + қысқарту, тұқымы byte-BPE), `UnigramTokenizer`.
- `--case marker` (`--pretokenizer words` керек; byte-BPE мен Unigram): `Қазақ`/`ҚАЗАҚ` → белгі токені + ` қазақ`. Декодтау бас әріпті қалпына келтіреді (`tokenizer::case`).

## v0.13.0 — `--pretokenizer words` және `eval --text` (SPEC §5f K1)

```sh
python3 scripts/kkwiki_extract.py data/raw/kkwiki-20261201-pages-articles.xml.bz2 data/kk/
python3 scripts/kk_split.py data/kk/kkwiki_full.jsonl data/kk/        # train-20m.txt, val.txt
scripts/tok_exp.sh bb2k-words --tokenizer byte-bpe --vocab-size 2048 --pretokenizer words
scripts/tok_exp.sh show
```

- `Pretokenizer` (`--pretokenizer space|words`): `space` — бұрынғы ереже (бос орыннан кейін жаңа бөлік); `words` — әріптер, жеке цифрлар және басқа таңбалар бөлек бөлік, алдында ең көбі бір бос орын. `vocab.json`-да `"pretokenizer":"words"` жазылады; `space` үшін файл өзгермеген.
- `rustgpt eval --model DIR --text FILE [--key NAME]`: бөлек құжаттардағы nats/таңба мен таңба/токен (`.txt` бос жолдармен бөлінеді). Әр түрлі токенизаторы бар модельдерді осымен салыстыру керек.
- `scripts/kk_split.py` (тұрақты train/val бөлу), `scripts/tok_exp.sh` (кішкентай модельмен бір тәжірибе → `data/kk/exp/results.tsv`).

## v0.12.0 — эксперт жүктемесі және aux-loss-сыз теңгеру (SPEC §5e A3.5)

```sh
rustgpt train ... --experts 8 --aux-loss 0 --expert-bias-rate 0.001
```

- Оқыту журналы `experts max/mean` көрсетеді: ең көп жүктелген эксперттің үлесі × эксперт саны, барлық қабаттың ең үлкені (1 — тең бөлінген). Ол `StepLog::expert_imbalance`-тан алынады.
- `--expert-bias-rate γ` (DeepSeek-V3): әр эксперттің ығысуы тек top-k таңдауына қосылады, әр қадамнан кейін тепе-теңдікке қарай γ-ға жылжиды. Ығысулар `weights.bin` v2-де сақталады (тек MoE модельдері үшін; dense модельдер мен v1 файлдары өзгермейді).

## v0.11.0 — Mixture of Experts (CPU, SPEC §5e A3.1)

```sh
rustgpt train --data data/small.txt --arch llama --embd 128 --layers 4 --heads 4 \
    --experts 8 [--expert-top-k 2] [--expert-hidden H] [--aux-loss 0.01]
```

- `GptConfig::moe` (`MoeConfig`), `transformer::{MixtureOfExperts, Mlp, top_k}`: роутер → softmax → top-k → қайта нормаланған салмақтар → SwiGLU эксперттер. Әр эксперт тек өзіне келген токендерде есептейді (`Var::scatter_rows`). Switch жүктеме теңгерімі тек training режимінде жазылады; `Gpt::aux_loss`-ты тренер дифференциалдайды, бірақ журналға жазбайды.
- `--expert-hidden`-нің әдепкі мәні `ffn_hidden / top_k`: токенге dense MLP-мен бірдей есептеу, MLP параметрлері `experts / top_k` есе көп.
- Decoder пен KV cache MoE-ні қолдайды. config.json-да `"moe"` болмаса, модель dense (бұрынғы файлдар мен dense модельдер өзгерген жоқ).
- `rustgpt-gpu` (rust-cuda v0.12.0, A3.2) MoE-ні де оқытады.



```sh
rustgpt train --data data/kazakh_full.txt --arch llama ... --optimizer muon [--muon-momentum 0.95]
```

- `TrainConfig::optimizer` (`OptimizerKind::AdamW | Muon { momentum }`). Muon блоктардың матрицаларына қолданылады (`trainer::orthogonal_parameters`: q, k, v, o, MLP). Embedding, `lm_head`, нормалар мен bias-тар AdamW-да қалады. lr, wd және кесте ортақ.
- `train_state.bin` v3: оптимизатор, momentum, әр параметрдің күйі (0 жоқ, 1 AdamW m/v, 2 Muon momentum). v1 және v2 файлдары AdamW болып жүктеледі. Muon-мен resume f32-де де, f64-те де бит-бітімен бірдей.
- `TrainState::optimizer` енді `rust_grad::optim::OptimizerState`. Басқа оптимизатордың күйінен жалғастыру `Error::Config` қайтарады.

## v0.9.0 — бағалау (`rustgpt eval`)

```sh
rustgpt eval --model models/kk --belebele data/eval/belebele_kaz_Cyrl.jsonl \
    --sib200 data/eval/sib200_kaz_Cyrl_test.tsv --threads 24 [--limit 100]
```

- Логит бойынша zero-shot бағалау (`rust_gpt::eval`): Belebele `kaz_Cyrl` (оқып түсіну, 900 сұрақ), SIB-200 `kaz_Cyrl` (тақырып, 204 сөйлем) және Belebele үзінділеріндегі nat/таңба. Промпттар қазақша, төрт ереже (`sum`, `per token`, `per char`, `pmi`). Әр ереженің жанында 95% сенім аралығы мен әр класқа неше рет жауап бергені шығады: бір класқа жабысқан ереже сенімсіз.
- Belebele: HF `facebook/belebele`, `kaz_Cyrl.jsonl`. SIB-200: `Davlan/sib200`, `kaz_Cyrl/test.tsv` (бағандар `index_id`, `category`, `text`).
- Тәуелсіз transformers эталонымен сандары дәл бірдей. Qwen2.5-0.5B `sum`-мен SozKZ мақаласының сандарын береді (30.3/19.6 және 30.0/19.1).
- sozkz50-wiki (50.7M, kkwiki): nat/таңба 0.977, Belebele 28.4% (кездейсоқ деңгей), SIB-200 45.6% (SozKZ-50M: 27.0/25.5, Qwen2.5-0.5B: 30.3/19.6).

## v0.8.0 — параллель кодтау және корпус кэші

- Үлкен мәтіндерде (≥ 8 МБ) кодтау, таңба жиыны және BPE бөліктерін санау барлық ядрода жүреді (`tokenizer::encode_parallel`). Мәтін тек жаңа бөлік басталатын жерде (бос орыннан бұрын бос емес таңба) бөлінеді, сондықтан нәтиже ағын санына қарамай бір ағындағымен бірдей.
- `token_cache`: үйретілген токенизатор (`<мәтін хэші>-<түрі>.json`) мен токендер (`<мәтін хэші>-<токенизатор хэші>.tokens`, u32) кэште сақталады. Әдепкі орны — корпус жанындағы `ФАЙЛ.cache`, `--cache ҚАЛТА|off`. Оқылған жазба мәтінге, токенизаторға және сөздік өлшеміне тексеріледі. Сәйкес келмесе не бүлінсе, қайта жасалады. Жазу мүмкін болмаса, ескерту шығады, оқыту тоқтамайды.
- 212M таңбалық қазақ корпусы (BPE 16K, 24 ядро): бірінші рет 41 → 27 с (қалғаны — BPE біріктірулерін үйрену, ол тізбекті), кэштен 4.5 с.

```sh
rustgpt train --data data/kk.txt --tokenizer bpe --vocab-size 16384 ...   # data/kk.txt.cache/ жасалады
rustgpt train --data data/kk.txt --tokenizer bpe --vocab-size 16384 ...   # "tokenizer and tokens from the cache"
rustgpt train --data data/kk.txt --cache /tmp/kk-cache ...                # басқа қалта
rustgpt train --data data/kk.txt --cache off ...                          # кэшсіз
```

## v0.7.0 — Llama архитектурасы

```sh
rustgpt train --data kk.txt --arch llama --tokenizer bpe --vocab-size 8192 --layers 12 --heads 8 --embd 512 --block 512 \
    --batch 2 --grad-accum 8 --threads 2
```

- `--arch gpt2|llama` (`GptConfig::arch`, `Architecture`; әдепкі `gpt2`). Llama: позиция кестесінің орнына RoPE (θ = 10 000, Q мен K-ға), RMSNorm, bias жоқ, SwiGLU MLP (`proj(silu(gate(x)) ⊙ up(x))`, ені `GptConfig::ffn_hidden` = 8D/3 32-ге дейін дөңгелектенген: параметр саны GPT-2-мен шамалас), тек pre-norm.
- `config.json`-да `"arch"`; ол жоқ ескі файлдар — GPT-2. GPT-2 жолы бит-бітімен бұрынғыдай (бұрынғы commit пен жаңа нұсқаның `weights.bin`-і бірдей). `weights.bin` форматы өзгерген жоқ.
- `Decoder` пен KV cache Llama-ны да жүргізеді (толық forward-пен f64-те 1e-12).
- Fedora, 12 қабат D=512 T=512 B=1, 2 ағын: оқыту GPT-2 246–279, Llama 265–266 токен/с; жад 1.18 → 1.11 ГБ.
- Қазақша (4 қабат D=128, 4K BPE, 2.7M таңба, 2000 қадам, бір seed, ≈ 1.85M параметр): val loss GPT-2 **5.531**, Llama **5.171** (−0.36), уақыты 852 → 799 с. (Бұл өлшеу Xavier инициализациясымен жасалған.)
- Инициализация: Llama салмақтары N(0, 0.02²), residual проекциялары 0.02/√(2L) (`INIT_STD`, `GptConfig::residual_init_std`). Xavier-мен 12 қабатты модель unigram деңгейінде тұрып қалды (`small.txt`, 300 қадам: val 7.03, жаңасы 5.76).

## v0.6.0 — градиент жинақтау

```sh
rustgpt train --data kk.txt --tokenizer bpe --vocab-size 8192 --layers 12 --heads 8 --embd 512 --block 512 \
    --batch 2 --grad-accum 8 --threads 2
```

- `--grad-accum N` (`TrainConfig::grad_accum`): бір қадамда N батчтың градиенттері қосылады (әрқайсысы `1/N`-ге масштабталып), сосын бір рет AdamW. Қадам `--batch × N` тізбекті көреді, ал жадта бір батчтың графы ғана тұрады. `N = 1` (әдепкі) бұрынғымен бит-бітімен бірдей.
- `train_state.bin` v2 (жинақтау санын сақтайды); v1 файлдары `grad_accum = 1` болып жүктеледі. `--resume` жинақтаумен де бит-бітімен бірдей.
- Тексеру: 3 × B=2 бір B=6 қадаммен f64-те 1e-12 дәлдікпен сәйкес. Fedora, 46.5M модель (12 қабат, D=512, T=512): B=2 3.13 ГБ, B=2 × 4 3.32 ГБ (B=8 ≈ 9 ГБ болар еді).

## v0.5.2 — жылдам top-k

- `Sampler` top-k кезінде бүкіл сөздікті сұрыптамайды (`select_nth_unstable`), таңдалған жиын бұрынғыдай.

## v0.5.1 — жылдам BPE

- Үйрету: жұп санақтары қайта есептелмей, жаңартылып отырады (heap + қай сөзде кездесетінінің индексі). Encode: әр бірегей бөлік бір-ақ рет кодталады.
- 29 МБ қазақша корпус, vocab 1024: үйрету 3 мин 10 с → 3.7 с (≈50×). 8192 токен — 5.1 с. Нәтижесі бұрынғымен бірдей.

## v0.5.0 — checkpoint және resume

```sh
rustgpt train --data corpus.txt --out model --steps 20000 --save-interval 500   # әр 500 қадамда сақтайды (әдепкі)
rustgpt train --resume model --data corpus.txt                                  # үзілген жерден жалғастырады
```

- `train_state.bin`: салмақтар, AdamW моменттері, batch және dropout RNG, конфигурация, токенизатор, корпус ізі (fingerprint), checksum. Файл атомды түрде жазылады (temp + rename).
- Жалғастырылған оқыту сол машинада үзілмеген оқытумен **бит-ке дейін бірдей**. Корпус басқа болса, `Error::Data`.
- Оқыту аяқталғанда файл өшіріледі. Аяқталмаған оқыту бар каталогқа жаңа `train` іске қосылмайды.
- Жалғастырғанда BPE қайта үйретілмейді. Гиперпараметрлерді (оның ішінде `--steps`) өзгертуге болмайды.
- API: `trainer::train_resumable`, `checkpoint::{save_training, load_training}`.

## v0.4.0 — `Decoder`: жеңіл, жад бөлмейтін inference

`inference::Decoder` генерация кезінде модельді бір-бір токеннен slice-тармен есептейді. Мұнда `Var` пен граф құрылмайды.
KV cache `[қабаттар][H × block × d]` мен барлық аралық векторлар `Decoder::new` кезінде бір рет қана бөлінеді.
Әр қадамда салмақтар модельдің өзінен оқылады, сондықтан `Decoder` әрдайым ағымдағы параметрлерді қолданады.

- Есептеу ережелері модельдікімен бірдей: LayerNorm мен softmax статистикалары `f64`-те есептеледі, bias matmul-дан кейін қосылады.
  Сондықтан logits `Gpt::forward`-пен **f64-те 1e-12 дәлдікпен** сәйкес келеді (Pre/Post), ал генерация `generate_naive`-пен токенге дейін бірдей.
- `generate` енді `Decoder`-ді қолданады. `Gpt::forward_cached` + `KvCache` batched prefill үшін бұрынғыдай қолжетімді.

| Генерация (телефонда) | `forward_cached` | `Decoder` |
|---|---|---|
| 4 қабат, D=128 | 902 токен/с | **1410 токен/с** |
| 2 қабат, D=64 | ≈1530 токен/с | **13 221 токен/с** |

## Өнімділік (rust-math v0.8.0 NEON + rust-grad v0.6.0 кейін; `rustgpt benchmark` SIMD backend-ін көрсетеді)

| 4 қабат, D=128, T=128, B=4 (телефонда) | Бұрын | Қазір |
|---|---|---|
| forward | ≈500 мс | 246 мс |
| forward + backward | ≈1410 мс | 661 мс (774 токен/с) |
| генерация | 412 токен/с | 1410 токен/с (`Decoder`) |

`cargo run -p rust-gpt --release --example profile_ops` оқытудағы әр операцияның уақытын бөлек көрсетеді.
`--example profile_generation` бір генерация қадамындағы операциялардың уақытын бөлек көрсетеді.
`train --special on` құрылымды JSONL корпусты оқиды (`<|doc|>`, дерек көзі, чат рөлдері бастапқыдан токен болады), `--phrases N` сөздіктің N орнын
жиі тіркестерге береді (v0.19.0). `--example answer_eval -- MODEL FILE.jsonl…` сұрақтарға дәл жауаптардың санын шығарады (`scripts/own_corpus.py`).

`--example chat_gain -- FILE.jsonl 400 MODEL…` чат моделі сұрақты қаншалық пайдаланатынын өлшейді (жауаптың loss-ы өз және бөтен сұрақпен).

v0.3.3-те KV cache жаңа токенді қосқанда бір рет қана көшіріледі (cache `Var` ретінде сақталады), ал бір токен үшін маска құрылмайды.

## v0.3.0 — KV cache, Byte-level BPE, `--threads`

**KV cache.** `Gpt::forward_cached(ids, batch, &mut KvCache)` тек жаңа позицияларды есептейді. Әр қабат өткен позициялардың K және V мәндерін
`KvCache` ішінде сақтайды. `generate` енді cache қолданады, ал бұрынғы нұсқасы `generate_naive` деген атпен эталон ретінде қалды.

| Модель (телефонда) | cache-сіз | KV cache | Жылдамдау |
|---|---|---|---|
| 2 қабат, D=64, T=64 | 136 токен/с | 1529 токен/с | 11× |
| 4 қабат, D=128, T=128 | 25 токен/с | 412 токен/с | 16× |

- Нәтижесі толық forward-пен бірдей (тестте дәлдік < 1e-10): Pre/Post, бір-бірлеп немесе бөліктермен беру, batch.
- `block_size` ішінде генерация `generate_naive`-пен токенге дейін бірдей.
- Cache толса, ол соңғы `block_size / 2` токеннен қайта құрылады.

**Byte-level BPE** (`ByteBpeTokenizer`, `--tokenizer byte-bpe`). Негізгі сөздік — 256 байт, сондықтан кез келген мәтінді кодтауға болады
(`你好 👋` та кодталады, `UnknownToken` қатесі болмайды). `Tokenizer::decode_bytes` бар, ал `Utf8Stream` генерацияны шыққан бойда шығарғанда бөлініп кеткен
UTF-8 таңбаларды қайта жинайды. `vocab.json` форматы: `{"type":"byte_bpe","merges":[…]}`.

**`--threads N`** параметрі барлық командада бар (`rust-math` v0.5.0, әдепкі 1).

## v0.2.0 — Training, Inference, Sampling, Save/Load, CLI (16–20-этаптар)

| Модуль | Мазмұны |
|---|---|
| `trainer` | `TrainConfig` (warmup + cosine LR, `grad_clip`, `weight_decay`, `eval_interval`), `train(gpt, train, val, cfg, on_step)` → `Vec<StepLog>`, `evaluate` |
| `sampling` | `Sampler { temperature, top_k, top_p }`: `greedy()`, `temperature(t)`, `top_k(k, t)`, `top_p(p, t)`. Бұлар бір-бірімен біріктіріле алады. `temperature = 0` болса, greedy режимі қолданылады. |
| `inference` | `generate` / `generate_with` (әр токенді шыққан бойда береді). Контекст терезесі `block_size`, eval режимі, KV cache жоқ. |
| `checkpoint` | `save(dir, gpt, tokenizer)` / `load::<T>(dir)` → `config.json` + `vocab.json` + `weights.bin` (`RGPT` бинарлық форматы, f32/f64) |
| `cli` | `rustgpt train / generate / tokenize / benchmark / help` |

```sh
cargo build --release -p rust-gpt
./target/release/rustgpt train --data corpus.txt --out model --steps 2000 --block 64 --layers 4 --embd 128
./target/release/rustgpt generate --model model --prompt "Бір күні " --tokens 300 --temperature 0.8 --top-k 40
./target/release/rustgpt tokenize --model model --text "Сәлем, GPT!"
./target/release/rustgpt benchmark --layers 2 --embd 64 --block 64
./target/release/rustgpt help
```

Корпус `.txt`, `.jsonl` (`--key text`) немесе `.csv` (`--key <баған>`) форматында болуы мүмкін.
Токенизатор: `--tokenizer char` (әдепкі), `--tokenizer bpe --vocab-size 512` немесе `--tokenizer byte-bpe --vocab-size 512` (кез келген мәтінді кодтай алады).

Телефондағы өлшеулер (release режимі, бір ағын, 2 қабат, D=64, T=64): forward + backward шамамен 2000 токен/с, генерация шамамен 350 токен/с.

## v0.1.0 — Tokenizer, Dataset, Model (6–15-этаптар)

| Модуль | Мазмұны |
|---|---|
| `tokenizer` | `Tokenizer` trait-і (`encode`, `decode`, `vocab_size`), `Vocab`, `CharTokenizer`, `BpeTokenizer::train(text, vocab_size)` |
| `dataset` | `load_txt`, `load_jsonl(path, field)`, `load_csv(path, column)`, `load_corpus` (кеңейтуі бойынша таңдайды). Өз JSON және CSV парсерлері бар. `TokenDataset`: `split`, `random_batch`, `epoch` (араластыру мүмкіндігімен) |
| `attention` | `CausalSelfAttention`: бөлек Q/K/V проекциялары, бастарға бөлу, `QKᵀ/√d`, causal mask, softmax, `·V`, бастарды біріктіру, шығыс проекциясы |
| `transformer` | `FeedForward` (Linear → GELU → Linear), `Block` (residual + LayerNorm) |
| `model` | `GptConfig` (`tiny(vocab, block)`, `validate`), `NormPosition::{Pre, Post}`, `Gpt` (`forward → [B, T, V]`, `loss`, `set_training`) |

```rust
let tok = CharTokenizer::from_text(&text);
let data = TokenDataset::new(tok.encode(&text)?);
let gpt = Gpt::<f32>::new(GptConfig::tiny(tok.vocab_size(), 32))?;
let mut opt = AdamW::new(gpt.parameters(), 3e-3)?;

let b = data.random_batch(16, 32, &mut rng)?;
let loss = gpt.loss(&b.inputs, &b.targets, b.batch_size)?;
loss.backward()?;
opt.step()?;
opt.zero_grad();
```

### Шешімдер

- **Pre-norm әдепкі бойынша қолданылады** (GPT-2 сияқты): `x + Attn(LN(x))`, соңында қосымша LayerNorm бар. SPEC-тегі
  post-norm нұсқасы да бар: `NormPosition::Post`.
- **Q, K, V — бөлек Linear қабаттары.** SPEC бойынша олар `query`/`key`/`value` болып бөлінген. Біріктірілген QKV проекциясы жоқ, себебі `Var`-да әлі `split` операциясы жоқ.
- **BPE** таңбалар деңгейінде жұмыс істейді. Мәтін алдымен GPT-2 сияқты бос орын шекаралары бойынша бөліктерге бөлінеді (`" cat"`), сондықтан біріктірулер сөз шекарасынан аспайды. Тең жиіліктер болса, ең кіші id-ге басымдық беріледі, сондықтан оқыту детерминирленген.

### Тексерілгені

- **Causality:** кейінгі токен өзгергенде, оған дейінгі позициялардың logits-і өзгермейді (Pre және Post нұсқаларында да).
- **Градиенттер:** әр параметрдің градиенті сандық айырымдармен тексерілген (Pre/Post, f64, қате < 1e-5).
- **Batch тәуелсіздігі:** batch ішіндегі тізбектер бір-біріне әсер етпейді.
- **Overfit:** шағын GPT бір мәтінді толық жаттап алады. «hello » мәтінін greedy түрде дұрыс жалғастырады.

```sh
cargo test -p rust-gpt
cargo run -p rust-gpt --release --example tiny_gpt [corpus.txt|.jsonl|.csv]
cargo run -p rust-gpt --release --bin rustgpt -- help
cargo bench -p rust-gpt
```
