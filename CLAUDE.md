# CLAUDE.md

Guidance for Claude Code in this repository. Read `SPEC.md` first: it holds the goal,
the roadmap and the design rules. This file covers how to work here.

## Communication

- The user writes in **Kazakh**. Reply in Kazakh. Code identifiers and RustDoc are in English.
- **The user commits by themselves.** Do not run `git commit`/`git push`. At the end of a
  milestone, give a short commit message (2–3 lines) for them to copy.
- **Keep the plain-language explainer current** (user, 2026-12-18: «әр жұмыс жасалған кезде код жаңарған кезде осы
  құжатты жаңартып отыруды ұмытпа»). After every piece of work that changes code or gives a new result, update
  `docs/ai/src/kk.md` (original) and `docs/ai/src/en.md` (its translation) together, run `python3 docs/ai/src/build.py`
  (rebuilds `docs/ai/index.html`, `en.html`; chart data lives in `build.py`), and apply the same change to the Claude Docs
  copy (https://claude.ai/artifact/NbtLMp1XiQFJv3h2awuYhQ). At least: a row at the top of the «Жобаның жолы» table, and
  any section the change makes wrong. Same audience: no jargon without explanation, numbers only from real runs.

## Project in one paragraph

RustGPT: a GPT written from scratch in Rust, **std only**. Never add ML or math crates
(`ndarray`, `nalgebra`, `tch`, `burn`, `candle`, …) and never add any external dependency,
including `criterion`. Cargo workspace layout: `crates/rust-math`, `crates/rust-grad` and
`crates/rust-gpt` (plus `rust-llm`, `rust-cuda`, `rust-vulkan`). Each crate has its own version. The work proceeds in milestones that the user defines. Implement
what the current milestone asks for and nothing from later milestones. For example,
v0.1.0 deliberately had no arithmetic.

## Current status

- `rust-math` v0.27.0 is done (v0.27.0: `blas::gemm_acc_parallel`; v0.26.0: `store`; v0.25.1: NEON `simd::rows_dot_quant_multi`; v0.25.0: `Q8Matrix`/`Q4Matrix::matvec_rows_multi`, AVX2 `simd::rows_dot_quant_multi`, bits of `matvec_rows` per vector; v0.24.1: AVX2 `simd::row_product_bf16`; v0.24.0: `bf16` module and `blas::row_product_bf16`, NEON kernel, bits of `row_product` on the widened matrix; v0.23.0: NEON `simd::row_product` and `blas::row_product`, one-row products split into column blocks across threads, same bits; v0.22.1: row bands of ≥ 64 rows (`parallel::MIN_BAND_ROWS`), same bits; v0.22.0: `Q8Matrix::quants`/`scales`; v0.21.0: `DEFAULT_THREADS` = 2; v0.20.2: automatic mode measures the MAC rate; v0.20.1: transpose tile 16; v0.20.0: `select_rows`; v0.19.0: `quant::quantize_q4_weighted`; v0.18.0: the AVX2 Q8/Q4 kernel; v0.16.0: a persistent spin/park worker pool for matmul; v0.15.0: `Rng::state`; v0.14.0: shared-matrix products, `matmul_tn_sum`; v0.13.0: `vmath::exp_slice`; v0.12.0: ragged columns on SIMD tiles; v0.11.0: the x86_64 AVX2+FMA kernel, detected at run time; v0.9.0: 1×16 NEON GEMV tiles and allocation-free `Shape`
  helpers; v0.10.0: `blas::gemm_acc` on slices) (v0.5.0: the `parallel` module, single-threaded by default;
  v0.6.0: the register-blocked gemm; v0.7.0: transpose-free `matmul_nt`/`matmul_tn`
  through strided `View`s; v0.8.0: the NEON FMA `f32` micro-kernel in `simd.rs`): the data model, element-wise ops with broadcasting,
  dot/matmul (including batched), transpose/permute/reshape/broadcast_to, the `Float` trait,
  reductions, exp/ln/sqrt/powf/tanh/abs, a deterministic `Rng` with initialisers, and
  concat/stack/narrow/split/chunk.
- `rust-grad` v0.11.0 is done (v0.11.0: `Var::custom`; v0.10.0: `AdamW`/`Dropout` state; v0.9.0: one-product weight gradients; v0.8.0: GELU/softmax on `exp_slice`, `gelu_slice`; v0.7.0 adds `gelu_scalar` and `LayerNorm::eps`) (stages 2–5, plus `set_grad`, `clip_grad_norm`, `no_grad`, fused
  softmax/log_softmax/`layer_norm`, an exp-based GELU, `matmul_nt`, and a transpose-free
  matmul backward): autograd `Var` + `gradcheck`; nn (`Module`,
  `Linear`, `Embedding`, `LayerNorm`, `Dropout`, `Activation`, `causal_mask`,
  `nn::functional`); loss (`cross_entropy`, `mse`); optim (`Sgd`, `AdamW`); and the ops
  log_softmax/softmax/index_select/pick/masked_fill. The `bigram` example trains a
  character-level LM.
- `rust-gpt` v0.1.0 is done (stages 6–15): Char/BPE tokenizers, txt/jsonl/csv loading
  (hand-written JSON/CSV parsers), `TokenDataset` batches, `CausalSelfAttention`,
  `FeedForward`, `Block`, `GptConfig`/`NormPosition`, and `Gpt` (forward, loss). The
  `tiny_gpt` example trains a char-level GPT and samples from it.
- `rust-gpt` v0.2.0 is done (stages 16–20): `trainer` (warm-up + cosine, clipping,
  validation), `sampling::Sampler` (greedy/temperature/top-k/top-p), `inference::generate`,
  `checkpoint` (config.json + vocab.json + weights.bin), and the `rustgpt` CLI
  (`cli` module + `src/bin/rustgpt.rs`). **All 20 SPEC stages are complete.**
- `rust-gpt` v0.3.0 adds a KV cache (`KvCache`, `Gpt::forward_cached`; `generate` uses
  it, and `generate_naive` is the reference), `ByteBpeTokenizer` + `Utf8Stream`, and a
  `--threads` option.
- `rust-gpt` v0.4.0: `inference::Decoder` is an allocation-free, slice-based generation
  path, and `generate` uses it. Its logits must match `Gpt::forward` (in f64 to 1e-12);
  `tests/decoder_test.rs` checks this.
- A 2.2M-parameter model was trained on Kazakh Wikipedia on Fedora (val 2.98, SPEC §5b).
  `data/` and `models/` are git-ignored and exist only on that machine.
- `rust-gpt` v0.5.0 (with `rust-math` v0.15.0 `RngState`, `rust-grad` v0.10.0 `AdamWState`):
  mid-run checkpoints and `train --resume`.
- `rust-gpt` v0.6.0: `--grad-accum N` (`TrainConfig::grad_accum`), `train_state.bin` v2 (v1 loads with 1).
  46.5M model: B=2 × 4 needs 3.3 GB on Fedora (B=8 ≈ 9 GB). Needed for L8 (SPEC «L8 сынағы»).
- `rust-gpt` v0.7.0 / `rust-grad` v0.12.0 (`rms_norm`, `silu`, `rope`, `nn::RmsNorm`/`Rope`, slice forms):
  `--arch llama` (`GptConfig::arch`: RoPE, RMSNorm, SwiGLU of `ffn_hidden` = 8D/3 → ×32, no biases, pre-norm only).
  `config.json` without `"arch"` is GPT-2; the GPT-2 path is bit-identical to before. Same speed at 50M; Kazakh
  4L D128 val 5.171 vs GPT-2 5.531. Model tests and the decoder/KV-cache tests run all three variants.
  Llama weights start from N(0, 0.02²), residual projections 0.02/√(2L) (`INIT_STD`, `residual_init_std`,
  `rust-grad` `Linear::normal`): with Xavier, 12 layers stayed at the unigram loss (L8 run 1, 380 steps at 8.2).
  `scripts/train_l8.sh` (start/stop/log/status/install) trains L8 in daily sittings; `docs/guide` documents it. Since 2026-12-15
  `BACKEND=vk` (default) runs `rustgpt-vk` on the iGPU and `stop` uses the STOP file; `BACKEND=cpu` runs `rustgpt`. The CPU run
  `models/l8-llama-50m` (step 500, val 5.476) was continued on the iGPU on 2026-12-15.
- L8 finished 2026-12-20 (`models/l8-llama-50m`, 10 800 steps): unseen text (documents sharing 13 words with its training part removed: 103 of the 268 in `data/kk/val.txt`, so
  never score L8 on that whole file) wiki 1.0835 / web 1.1048 nats/char; kk-25m 1.1630 / 1.1327, nano-mix 1.2431 / 1.2920 on the same texts. Its BPE alphabet lacks "—" (`unknown token`).
- `rust-gpt` v0.8.0: `tokenizer::encode_parallel` (texts ≥ 8 MB split only where a new pre-tokenizer piece starts, so ids equal the
  single-threaded ones for any thread count; also piece counting and the character set) and `token_cache` (`--cache DIR|off`,
  default `<corpus>.cache`: trained tokenizer + u32 tokens keyed by a text hash; entries are validated and rebuilt if damaged,
  failed writes only warn). Both `rustgpt` and `rustgpt-gpu` use it. 212M chars, BPE 16K: start-up 41 s → 27 s, cached 4.5 s.
- `rust-gpt` v0.9.0: `eval` + `rustgpt eval` (zero-shot log-likelihood: Belebele/SIB-200 `kaz_Cyrl` with Kazakh prompts, rules
  sum/per token/per char/pmi, 95% CI, majority baseline, predicted-class counts; nats/char on the FLORES passages). Matches an
  independent transformers reference (scratchpad `tools/eval_ref.py`) exactly; Qwen2.5-0.5B `sum` gives 30.3/19.6 (SozKZ paper 30.0/19.1).
  sozkz50-wiki: Belebele 28.4 (chance), SIB-200 45.6 (SozKZ-50M 27.0/25.5; its SozKZ models are gated `manual`). Always read
  the predicted-class counts: per token/per char collapse to one class on SIB. Data in `data/eval/` (git-ignored).
- `rust-gpt` v0.5.1: incremental BPE training (≈50×) and cached encoding. Merges must stay
  identical to `learn_merges_reference` in `bpe.rs`: saved vocabularies depend on it.
- `rust-llm` v0.1.0 (L1) is done: `safetensors`, `checkpoint` (shards), `dtype`
  (bf16/f16/f32), the `.rglm` v1 format and streaming `convert`, `rustllm convert | inspect`.
- `rust-llm` v0.2.0 (L2) is done: `unicode` (UCD 16.0.0 tables), `tokenizer` (HF
  byte-level BPE, the hand-written Qwen pre-tokenizer, added tokens, NFC), `tokenizer::chat`
  (Qwen3 ChatML), `rustllm tokenize`.
- `rust-llm` v0.3.0 (L3) is done: `qwen3` (decoder, KV cache, bf16/f32 weights, f32 maths),
  `rustllm generate`. Matches a numpy f64 reference to 1.3e-5 on Qwen3-0.6B.
- `rust-llm` v0.4.0 (L4) / `rust-math` v0.17.0: `parallel::for_each_chunk`, `quant` (Q8_0,
  Q4_0, NEON kernels), `--threads`, GEMM prefill, `convert --dtype q8|q4`, `perplexity`.
  Qwen3-0.6B Q8 on the phone: ≈ 10 tokens/s with 4 threads (memory-bound at ≈ 5.5 GB/s).
- `rust-llm` v0.5.0 (L5, code complete) / `rust-math` v0.18.0 (AVX2 Q8/Q4 kernel) / `rust-gpt`
  v0.5.2 (top-k without a full sort): `session::ChatSession`, `generation`, `ChatTemplate`,
  `rustllm chat`. Fedora, 4 threads: Qwen3-1.7B Q8 12 tokens/s. **Open:** farabi-1.7b is gated
  (`manual`), so it is untested until the user gets access. The phone ran v0.6.0 on 2026-12-04:
  tests pass; 1.7B Q8 ≈ 4, Q4 ≈ 5.5 tokens/s (4 threads), and the `kk-1.7b` adapter lowers Kazakh
  PPL there too (Q8 5.14 → 4.57, Q4 6.30 → 5.37). Odd chat output (Persian after "city") was
  the model and its history, not a bug: use full questions, a system prompt, and `/clear`.
- `rust-llm` v0.6.0 (L7) / `rust-grad` v0.11.0 (`Var::custom`): `finetune` (LoRA on frozen Q8
  weights), `rustllm finetune [--resume]`, `--adapter`. 0.6B, 100 steps: Kazakh val loss
  2.356 → 1.976. 1.7B, 300 steps (5.1 h): 2.511 → 1.549, Kazakh wiki PPL 7.50 → 6.32; most of
  the gain came in the first 50 steps, facts and translation stay unreliable, and answers
  still loop at T=0.7. Training: 0.6B 40–47, 1.7B ≈ 16 tokens/s on Fedora with 2 threads.
  Next: better (untranslated) Kazakh data, a repetition penalty, farabi (L5), or L6.
- `rust-llm` v0.7.0: `eval` (answers/reject words at a word start, Kazakh-letter language check)
  and `rustllm eval`, `examples/kk_eval.jsonl` (41 questions). Phone, 1.7B Q8: base 19/41, with
  the `kk-1.7b` LoRA 14/41 (it breaks facts: Paris → Berlin). Compare models with `eval` first.
- `rust-llm` v0.8.0: `mix::Selection`, `convert --dtype mixed --q4 SEL`, `rustllm mix` (byte copy
  from Q8 + Q4 files; equal bytes to `--dtype mixed`). Phone, 1.7B: `all:4-23` 1.44 GB, Kazakh PPL
  +6.6% vs Q8 (Q4 +20.8%); `down` and the outer layers are the most sensitive. Not yet checked on
  an independent text. `eval` (41 questions) is too small to rank quantisations: use PPL.
- `rust-llm` v0.9.0 / `rust-math` v0.19.0: `calibrate` (`ActivationStats`, `Qwen3::forward_stats`),
  `rustllm calibrate | quantize --stats` (weighted Q4_0 scales, same format). Phone, 1.7B, held-out
  wiki text: Q4 +15.0% → calibrated +8.5%; calibrated `all:4-23` +0.4% vs Q8 at 1.44 GB.
  Re-quantising from Q8 equals Q4 from bf16, so the phone needs no original checkpoint.
- `rust-llm` v0.10.0 / `rust-math` v0.20.0 (`select_rows`): `vocab` (`TokenCounts`, `choose`,
  `OutputVocab`), `Qwen3::set_output_vocab`, `rustllm vocab`, `--vocab FILE`. Single-byte and control
  tokens are always kept (since v0.12.1 normalized added *words* compete by frequency). Phone: Kazakh wiki uses only 1684 token ids; generation +20–23%. Russian
  and English need their own corpus (47% outside).
- Fedora ran v0.10.0 on 2026-12-05: all checks clean (also the ignored real-model tests). A mixed
  vocabulary (kk wiki + kk-instruct + ru/en wiki, `data/mix/`, `data/extract_lang.py`) at
  `--coverage 0.999` keeps 31K tokens: generation +15%, `eval` unchanged 51/141. A Kazakh-wiki-only
  vocabulary drops `eval` to 37/141 (no markdown tokens such as `**`): build vocabularies from text
  in the model's own reply style. `train --threads 2` is best on Fedora (1.1–1.4×; 4 HT threads are
  slower), weights bit-identical.
- `rust-llm` v0.11.0: Llama architecture (`Architecture::Llama`, Llama 3 RoPE scaling, Llama 3
  pre-tokenizer, BOS via `Tokenizer::bos_token`/`encode_document`, `ChatTemplate::Llama3` with today's
  date). Llama-3.2-1B-Instruct (`models/hf/`, from the ungated `unsloth/` mirror) matches numpy f64 to
  2.3e-5. It is better than Qwen3 in English but weaker than Qwen3-0.6B in Kazakh (per-character NLL).
- `rust-llm` v0.12.0 (L6), v0.12.1 (`--vocab` for it): Qwen3.5 hybrid (`Architecture::Qwen35`: Gated DeltaNet + gated attention,
  partial RoPE), state-saving `KvCache`, normalized added tokens, `ChatTemplate::Qwen35`.
  `issai/Qwen3.5-4B-Kazakh` (`models/hf/`, `models/qwen3.5-4b-{q8,q4}.rglm`, slice `models/qwen3.5-slice8.rglm`)
  matches numpy f64 (8 layers bf16: 1.4e-5). Fedora: Kazakh NLL/char 0.595 (Qwen3-1.7B 1.244), `eval`
  130/141 (Q4 126), 3.9/4.8 tokens/s Q8/Q4 = 18/21 chars/s. The best Kazakh model so far; Fedora only.
  `--vocab` (`data/mix/vocab_q35_0.999.json`, 60 863 of 264 077): Q4 +16%, Q8 +13%, `eval` Q4 127/141.
  v0.12.1 `--presence-penalty` (vLLM semantics; the authors use 1.5 at T = 1): stops chat loops.
  `eval` sampling grid (Q4 + vocab, 2 seeds): greedy 127 (p1.5: 130), T 0.7 ≈ 126.5 with or without
  presence 1, T 1 ≈ 123. Recommended chat: `--temperature 0.7 --top-p 0.8`; `chat` defaults to presence 1 (eval stays 0).
- `rust-llm` v0.13.2: `is_number` uses a generated `NUMBERS` table (UCD 16.0.0); `char::is_numeric`
  follows the toolchain's Unicode (Rust 1.100 = Unicode 17, 336 more numbers). Never use std's Unicode
  predicates for tokenizer properties except `is_whitespace` (White_Space is stable).
- `rust-llm` v0.13.0 / `rust-math` v0.20.1 (transpose tile 16): `calibrate` for Qwen3.5 (`mix::MatrixKind` adds
  the DeltaNet kinds `qkv,z,b,a,out`; `MatrixInput::width(c, layer)`). Fedora, 4000-token held-out texts,
  Q4 → calibrated Q4 vs Q8 PPL: kk wiki +7.1 → +6.4%, kk chat +6.1 → +3.9%, ru +6.6 → +5.2%, en +7.3 → +5.3%.
  `eval` (Q4cal + vocab) 130/141 (Q4 127, Q8 130). Use calibrated Q4 on Fedora. Same 3.0 GB file: it does not solve the phone.
- `examples/kk_eval_test.jsonl` (141, the first 41 = `kk_eval.jsonl`; measure only) and
  `kk_eval_dev.jsonl` (48; for training). Phone, 1.7B Q8: test 51/141, Kazakh 122/122. The user is
  checking the facts of the 148 new questions.
- `rust-cuda` v0.1.0 (G1, SPEC §5d): `Device`/`DeviceInfo`, `DeviceBuffer<T: DeviceCopy>`, `Device::compile`
  (NVRTC → cubin) → `Module` → `Kernel::launch(LaunchConfig, &[KernelArg])`, `Event`. libcuda/libnvrtc are
  `dlopen`ed, so the crate builds everywhere and tests skip without CUDA (`RUST_CUDA_REQUIRED=1` makes that fail).
  A10G: device copy 475 GB/s (peak 600), host↔device 10–13 GB/s.
- `rust-cuda` v0.2.0 (G2): `Ops` (CUDA C in `src/kernels/{gemm,ops}.cu`): `gemm` (`Gemm` builder, split-K when tiles <
  2×SMs), `embedding[_backward]` (`Tokens` with a CSR index), `rms_norm[_backward]`, `rope` (`RopeTables`, layout
  `[b,t,h,hd]`), `permute_heads`, `silu_mul[_backward]`, `causal_softmax`/`softmax_backward`, `cross_entropy`, `dropout`,
  `adamw` (bit-identical to `rust_grad::AdamW` f32), `sum_squares`. GEMM 13–17 TFLOP/s on L8 shapes (4096³: 17.4).
- `rust-cuda` v0.3.0 (G3): `GpuModel` (`src/model.rs`), the Llama `Gpt` on the GPU by hand: forward, cross-entropy,
  backward into `+=` gradients (`forward_backward(ids, targets, batch, grad_scale, seed)`), `copy_to(&gpt)`.
  Matches the CPU f64 model (gradients < 2e-4). L8 shape: 28K tokens/s, 8 GB at B=16 (Fedora CPU: 215).
- `rust-cuda` v0.4.0 (G4) / `rust-gpt` v0.7.1 (`cli::build_tokenizer` public): `train::train_resumable` (the CPU loop on the GPU:
  same `Rng` batches, schedule, f32-rounded clipping, `GpuAdamW`), `rustgpt-gpu train [--resume] [--device N]` (`src/cli.rs`,
  `src/bin/rustgpt-gpu.rs`; Llama only). `train_state.bin` unchanged: dropout[0] holds the GPU's mask-seed generator, so both
  binaries can continue each other's runs (bit-identical only on the device that saved). L8 shape 29K tokens/s.
- `rust-cuda` v0.5.0 (G5): `Gemm::bf16()` (`kernels/gemm_bf16.cu`, mma.sync m16n8k16, f32 memory, bf16 staging), `Ops::flash_attention[_backward]`
  (`kernels/attention.cu`, hd 64, `[b,t,h,64]`, deterministic two-kernel backward), f32 row reductions, `GpuModel::set_bf16`/`uses_flash`,
  `rustgpt-gpu --precision bf16|f32` (default bf16 on cc ≥ 8). L8 B=16: 74K tokens/s training (G4 29K), 4.6 GB. bf16 trains as well as f32
  (1500 steps: val 4.83 vs 4.95). Next (after v0.6.0): GEMM pipeline / bf16 activations.
- `rust-cuda` v0.6.0 (G5 continued): `Ops::gemm_with` + `Epilogue` (`Residual` x + dropout, `SwiGlu`, `SwiGluBackward`, `Rope`; same bits as the
  separate ops), the bf16 epilogue staged through shared memory (float4 rows), inverse RoPE in `flash_attention_backward(…, Some(&rope))`,
  `rms_norm_backward_add`. L8 B=16: 99.1 ms, `rustgpt-gpu train` 84K (B=32 92K) tokens/s. GEMM is now 72% of the step.
- `rust-cuda` v0.7.0 (G6): `DataParallel` (`src/parallel.rs`): a replica per GPU, micro-batch `j` on replica `j % n` (`grad_accum` must be a
  multiple of the GPU count), gradients summed while the backward pass runs (per-bucket events → `send` stream DtoH into `PinnedHost` →
  `recv` stream HtoD + `add` on every other GPU), fixed order `((g₀+g₁)+g₂)…` so replicas stay bit-identical; `train::train_data_parallel`,
  `rustgpt-gpu --device 0,1`. 2 × L40S, L8: B=16×2 322K, B=32×2 368K tokens/s (1 GPU 172K/191K). Never free device memory in the
  training loop: `cuMemFree` waits for the whole device and stalls the host feeding the other GPUs (`Ops::refill_tokens` reuses `Tokens`).
- L8 trained on the GPU (2026-12-09): `models/l8-gpu` (Brev only), 46.3M, 28 000 steps × 8192 tokens ≈ 4 epochs of the 63.5M-token
  kkwiki corpus, 58 min, val 2.779 (≈ 0.83 nat/char). Fluent Wikipedia-style Kazakh, invented facts.
- SozKZ-50M shape on Kazakh Wikipedia (2026-12-09, 2 × L40S): `models/sozkz50-wiki` (Brev only), 8 layers, D 576, 9 heads (hd 64 for
  the fused attention), T 1024, BPE 16K (49.6M tokens), 50.7M parameters, 10 000 steps × 32K tokens ≈ 7.3 epochs, 16.5 min, val 3.49
  (≈ 0.81 nat/char); val stalls after ≈ 6 epochs. `data/` was rebuilt on this machine (same 212.1M chars). Not yet evaluated like SozKZ
  (Belebele/SIB-200).
- GPU training vs PyTorch (2026-12-09, sozkz50 shape, SPEC §5d): rustgpt-gpu v0.7.0 1 GPU 190K / 2 GPUs 358K tokens/s, 7.6 GB; PyTorch eager
  204K / 370K; `torch.compile` 327K / 556K, 4.6 GB (bf16 activations, fused Triton ops). Same quality after 10 000 steps (val 3.481 vs 3.466).
- `rust-cuda` v0.8.0 (G7): bf16 activations. `Ops::gemm_bf16` (`kernels/gemm_bf16_cp.cu`: `Bf16` operands, cp.async 3-stage pipeline, XOR-swizzled
  shared tiles, f32 or bf16 C, same epilogues; rows/ld/strides multiples of 8), `Activation` (f32 | `Bf16`) for `rms_norm`, `dropout`,
  `cross_entropy`, `flash_attention[_backward]`, `to_bf16`. `GpuModel::uses_bf16_activations` (flash + V, FFN % 8): every product operand bf16,
  weights rounded to bf16 copies when parameters change. L8: 1 GPU 245K/271K, 2 GPUs 445K/505K tokens/s; sozkz50 281K/505K, 5.6 GB; same val (3.485).
- `rust-cuda` v0.9.0 (G7 continued): one packed q/k/v GEMM (`Epilogue::Rope { columns }`, `Gemm::offsets`, `to_bf16_block`) read in place by
  `Ops::flash_attention[_backward]_packed`; SwiGLU inputs g/u in bf16 (`Input`); `DataParallel::set_bf16_gradients` / `--grad-exchange bf16`
  (opt-in, +1–3%). L8: 1 GPU 267K/294K, 2 GPUs 472K/553K tokens/s; sozkz50 297K/538K, 4.9 GB (torch.compile 327K/556K, 4.6 GB).
- `rust-grad` v0.13.0 / `rust-gpt` v0.10.0 / `rust-cuda` v0.10.0 (A1, SPEC §5e, 2026-12-10): Muon (`optim::Muon`, `newton_schulz`,
  `OptimizerState`; Moonshot's 0.2·√max(r, c) scale, so lr/wd are shared with AdamW), `TrainConfig::optimizer`, `--optimizer muon
  [--muon-momentum F]`, `train_state.bin` v3, `train::GpuMuon` (f32 GEMMs and existing ops, no new kernel). Muon takes the block
  matrices (`trainer::orthogonal_parameters`); embeddings, `lm_head`, norms stay AdamW. CPU checked against numpy f64 (scratchpad
  `muon/ref.py`); GPU tests pass (2026-12-10, see v0.12.0). Next: the sozkz50 A/B on a rented GPU server (plan in SPEC §5e), then A2 FP8.
  `GpuMuon` must stay equal to `rust_grad::optim::Muon` to rounding (`gpu_muon_follows_the_cpu_trainer`).
- `rust-cuda` v0.11.0 (A2.1, SPEC §5e): `fp8::Fp8Format` (host reference, `cvt.rn.satfinite`; checked against the exact-rational
  `tests/fixtures/gen_fp8_fixtures.py`), `Ops::{fp8_scale, fp8_cast, gemm_fp8}` (`kernels/gemm_fp8.cu`: the bf16 cp.async A·Bᵀ tile on bytes,
  `mma m16n8k32` e4m3/e5m2; both operands K-major), `examples/fp8_bench.rs`. Not in the model yet: A2.2 (`--precision fp8`) only if
  the bench shows ≥ 1.3× over bf16 on the L40S (it does: see v0.12.0).
- `rust-grad` v0.14.0 (`Var::scatter_rows`) / `rust-gpt` v0.11.0 (A3.1, SPEC §5e): mixture of experts on the CPU (`GptConfig::moe`,
  `MoeConfig`, `transformer::{MixtureOfExperts, Mlp, top_k}`, `Gpt::aux_loss`, decoder + KV cache, `--experts N --expert-top-k K
  --expert-hidden H --aux-loss F`; Llama only). Routing: softmax → top-k (ties: lower index) → weights p/Σp; experts run only on their
  tokens and their outputs are added in ascending expert order (the decoder repeats that order). The balancing loss is trained but not
  reported. Config without `"moe"` is dense and unchanged. `tests/moe_test.rs` checks the layer against a dense f64 reference; keep it.
- `rust-cuda` v0.12.0 (A3.2 / A2.1 checked, 2026-12-10, 1 × L40S): MoE on the GPU (`Ops::moe_*`, `MoeRouting`, `kernels/moe.cu`;
  f32-activation path only, `uses_bf16_activations()` is false for MoE), checked against the CPU f64 model and the CPU trainer.
  FP8: one sm_89 FP8 `mma` keeps only 13 fraction bits of its largest term (C included, truncated), so `gemm_fp8` promotes to f32
  once per K tile of 64 (two chained mma from zero, then `__fadd_rn`); per-mma promotion cost 30%. FP8 1.5–1.85× bf16 (sozkz),
  1.7–2.95× (8B). Muon GPU tests pass; the 2-GPU tests skip on a 1-GPU machine.
- `rust-cuda` v0.13.0 (A2.2 steps 1–3, 2026-12-10): FP8 in the model with **1×64 group scales** (the user's choice). `Ops::fp8_quantize_groups`,
  `Fp8Scale::Groups`, `GroupScales` (power-of-two factors as one exponent byte, ordered so a product thread reads its 8 rows in one `uint2`),
  `gemm_fp8` with every epilogue, `gemm_fp8_rms_backward`; kernel variants {plain, epi} × {no groups, groups} (a runtime group test cost 15%).
  FP8 kernels compile lazily on first use (≈ 20 s NVRTC). `GpuModel::set_fp8` / `uses_fp8`, `--precision fp8`: block forward and dx products
  in e4m3 (weights per-tensor, two copies `Wᵀ`/`W` from the bf16 copies); dW, attention, lm_head stay bf16. Error vs CPU f64 ≈ 12× bf16's.
  Speed: L8 +1.5%, D 576 +0.5% only (small K, memory-bound SwiGLU epilogues, standalone quantisation 1.4 ms/step). **A2 closed (user, 2026-12-10)**:
  fusing quantisation into the producers (≤ 6%) is not done; revisit only for models with D ≥ 2048.
- `rust-cuda` v0.14.0 (A3.3, 2026-12-10): MoE on the bf16-activation path (experts' hidden width % 8). Experts are bf16 cp.async GEMMs on
  their row blocks; the SwiGLU epilogues accept `offset_c` (same-shaped matrices read/written at that offset; RoPE/residual still refuse
  it). The router stays f32 on an f32 copy of xn2. `moe_gather`/`moe_combine_backward` take bf16, `Ops::rms_backward` (no product).
  No FP8 for MoE. Discrete routing flips near-tied tokens under bf16 noise, so CPU comparisons use `top_k = experts`; `top_k < experts`
  compares the loss only. L8 MoE (8 experts, top-2) 58.9 → 42.2 ms; dense 25 ms: per-expert GEMMs fill only ≈ 1/3 of the GPU.
  The grouped expert GEMM followed in v0.15.0.
- `rust-cuda` v0.15.0 (A3.4, 2026-12-10): grouped expert GEMMs (`GROUPED` in `gemm_bf16_cp.cu`): `Ops::gemm_bf16_experts` (tiles
  `(expert, first, end row)` from `MoeRouting`'s table, B at `e · stride_b`; plain/SwiGLU epilogues) and `Ops::gemm_bf16_expert_grads` (batch
  `e` sums its rows into its own gradient buffer, whose addresses a `set_pointers` kernel writes into a device table: no host copy, no wait).
  Each tile keeps the unsplit `gemm_bf16` order: bits equal per-expert unsplit products. The bf16 expert copies are packed per kind in expert
  0's `weights16` entry. Router kernels (`moe_router_logits`, `moe_router_weight_grad`, `moe_scatter_router`) replace the f32 GEMMs on the
  bf16 path. `moe_route` no longer waits: `moe_plan` builds offsets + tiles on the device (grid sized for the most tiles, empty tiles return),
  `Ops::moe_aux` the balancing factors; `MoeRouting::counts()`/`blocks()` download (f32 path, tests). L8 MoE 42.2 → 31.7 ms (dense 25).
- `rust-gpt` v0.12.0 / `rust-cuda` v0.16.0 (A3.5 steps 1–2, 2026-12-10): expert load statistics (`MixtureOfExperts::take_step_load`,
  `Gpt::balance_experts`, `StepLog::expert_imbalance` = max over layers of max/mean, logged as `experts max/mean`) and DeepSeek-V3's
  loss-free balancing (`MoeConfig::bias_rate`, `--expert-bias-rate`; `f32` biases only in the top-k choice, `top_k_biased`; `update_bias`
  after every optimiser step with an exact integer comparison). Biases are not parameters: `weights.bin` v2 (MoE models only) stores them;
  v1 MoE files load zero biases. GPU: `moe_route_biased`, `moe_add_load`, `GpuModel::{take_expert_loads, set_expert_biases}`; the GPU
  trainer sums the replicas' loads and sets the same biases everywhere. GPU routing equals the CPU f32 model bit for bit; against f64 a few
  near-tied tokens move (fresh routers give p ≈ 1/E), so load comparisons use the f32 model.
- MoE A/B (2026-12-10, 1 × L40S, sozkz50 shape, 4000 steps × 32K tokens, seed 1, `models/ab/`, guide §14): full val (all 4843 val
  windows) dense 3.691, dense at equal time (4850 steps) 3.632, MoE 8×top-2 + aux 0.01 3.616, **+ bias 0.001 (aux 0) 3.599**, unbalanced
  3.622 (collapses to max/mean ≈ 3.8). MoE ≈ 20% slower per step (245K vs 293K tokens/s). Recommend `--aux-loss 0 --expert-bias-rate 0.001`.
  One seed: only the bias vs dense gap is clearly above noise. Next: a shared expert (A3.5 step 3).
- `rust-gpt` v0.13.0 (K1, SPEC §5f, 2026-12-11): `tokenizer::Pretokenizer` (`--pretokenizer space|words`; `vocab.json` gets
  `"pretokenizer"` only for `words`, so old files and cache names are unchanged), `eval --text FILE` (held-out nats/char, chars/token;
  `dataset::load_documents`), `scripts/kk_split.py` (sha256-of-title split: `data/kk/train-20m.txt`, `val.txt`), `scripts/tok_exp.sh`
  (tiny Llama 4L D128 T128 B16, 600 steps, ≈ 20 min on the phone → `data/kk/exp/results.tsv`). Compare tokenizers only by `eval --text`
  nats/char and with ≥ 2 seeds: at B8 the unigram plateau gave 0.25 seed noise; at B16 0.01–0.02. B16: space 1.601/1.610, words 1.603/1.580. Vocab (words): 1024 1.628, 2048 1.592, 4096 1.542, 8192 1.539 (flat; 1.45× slower), so 4096 for this model (more chars per step and params too).
- `rust-gpt` v0.14.0 (K3, SPEC §5f): `tokenizer::case` (`--case marker`, words pre-tokenizer only: CAP/ALL/ESC private-use markers before
  the word's leading space; `unfold(fold(s)) == s`; decode whole sequences, `generate` re-decodes its output) and `UnigramTokenizer`
  (`--tokenizer unigram`: byte-level, BPE seeds ×4, EM over 64 fixed parts, 25% pruning; JSON type `unigram`). Saved files without
  `"case"`/`"pretokenizer"` are unchanged. Phone, V 4096 words, 2 seeds: byte-BPE 1.542, + case 1.573, unigram 1.531 (3% fewer
  tokens), unigram + case 1.539: case markers do not help the tiny model.
- `rust-cuda` v0.17.0 (2026-12-11): `rustgpt-gpu train` checks `<out>/STOP` after every step but the last; if present it saves
  `train_state.bin`, removes STOP and exits (`train::{train_resumable_until, train_data_parallel_until}`, `cli::STOP_FILE`).
  GPU tests `an_early_stop_saves_the_state_and_resumes_bit_identically` and the CLI test pass (1 × L40S, 2026-12-15).
- `rust-cuda` v0.18.0 (2026-12-15): f32 products on the cp.async kernel `kernels/gemm_pipe.cu` (float4 stores, NT/TT keep B in the NN
  column layout) behind `Ops::f32_plan`: 64×64 tiles below ¼ of the SMs, 256×128 (one block per SM) for one wave of ¾–all SMs, else
  128×128. `gemm.cu` stays the fallback (`Ops::set_f32_pipeline(false)`; same bits for the same K splits). L40S L8 f32 step 121.0 →
  105.4 ms; bf16 unchanged. The f32 kernels hit the 350 W power cap: compare tiles at a locked clock (`nvidia-smi -lgc`). Experiment log:
  `exp/cuda-oxide/BENCH.md` on branch `exp/cuda-oxide` (also the PyTorch comparison: tuned PyTorch bf16 23.8 vs rustgpt 26.0 ms).
  Merged into `main` (`00daf84`, pushed 2026-12-15); test (606 passed) / clippy / doc clean with `RUST_CUDA_REQUIRED=1` on 1 × L40S.
  Experiments (`exp/cuda-oxide/`, `exp/torch-bench/`, `exp/arith/`) live only on branch `exp/cuda-oxide`.
- Kernel work on the GPU GEMMs is closed (user, 2026-12-15: "Persistent бағыты жабылды. Kernel-ге енді тиіспе."): stages 11–16 of
  `exp/cuda-oxide` (persistent kernels, next-tile prefetch, 128-thread tiles) were measured and not adopted. Do not change kernels
  unless the user asks again.
- rustgpt vs PyTorch on the same L8 model (2026-12-15, 1 × L40S, `exp/torch-bench/`, summary at the top of `exp/cuda-oxide/BENCH.md`):
  `bench.py` is an exact PyTorch replica (46 346 752 parameters; rustgpt weights loaded from `rust-step dump`: loss equal to 3e-9,
  grad norm 7e-9). Linear weights are `[in, out]` in rustgpt (transpose for `nn.Linear`); RoPE pairs (i, i + hd/2), theta 1e4; RMSNorm
  eps 1e-5. Full step (fwd+bwd, clip 1.0, AdamW, zero_grad), ms: f32 rustgpt main 121.0, current 105.4; PyTorch eager 167.7,
  compile+SDPA 99.0 (f32 attention: rustgpt has no flash on the f32 path, 32.6 vs 11.6 ms). bf16 rustgpt 26.0; PyTorch autocast 29.9,
  + fused AdamW 26.2, + max-autotune **23.8 (PyTorch 9% faster)**. PyTorch's AdamW default is foreach (not fused). Its gain: GEMM +
  elementwise 1.6 ms (Triton templates with fused epilogues), flash 0.9 ms (FA2 one-kernel backward); optimizer equal. rustgpt bf16
  step: GEMM 16.0 ms (63%), flash+CE 3.2, optimizer 2.9, rms backward 1.8. bf16 quality equal to f32 (1000 steps, val 0.903 / 0.912 /
  PyTorch 0.904). PyTorch lives in `~/torch-bench/venv` (made with `uv venv`; `python3 -m venv` has no ensurepip here), never in the repo.
- Profiling on this machine: `nsys` is `/opt/nvidia/nsight-systems/2026.5.2/bin/nsys` and needs `NSYS_TMPDIR=~/torch-bench/nsystmp`
  (it cannot write /tmp); CUDA graphs need `--cuda-graph-trace=node`. `ncu` is blocked by the dcgm-exporter pod (do not touch it).
  Screenshots: no Playwright/Chromium here, use `firefox --headless --screenshot FILE URL`.
- Arithmetic from scratch (2026-12-15, `exp/arith/`, README.md + index.html report from `gen_report.py`, `run.sh` reproduces):
  char Llama 4L D256 hd64, 3.22M params, all a+b with a, b ≤ 999 minus 2000 held-out pairs, `rustgpt-gpu` + `arith-eval` (greedy
  exact match on the CPU decoder). bf16: 4000 steps 14 s → 98.30%, 16000 steps 56 s → 99.40%, reversed answers 91.25% (no zero
  padding, so reversing does not align digits). f32 1.6× slower: 95.65%, 99.35%, reversed 6.80% (stuck on a plateau until ≈ 3250
  steps). Errors are mostly short operands (rare under uniform pairs). One seed each.
- Time estimates given to the user (2026-12-15, extrapolated, not measured): ≈ 87 TFLOP/s effective (6·N·tokens/s at L8's 315K tok/s),
  20 tokens/param: 125M ≈ 6 h, 350M ≈ 2 days, 1B ≈ 16 days on 1 L40S bf16; 2 GPUs ≈ 1.8×. The limit is Kazakh data (≈ 50–64M
  tokens of wiki; sozkz50's val stalls after ≈ 6 epochs), not the GPU. rustgpt-gpu is untested above ≈ 50M parameters.
- `rust-gpt` v0.15.0 / `rust-cuda` v0.19.0 (A3.5 step 3, 2026-12-15): shared expert (`MoeConfig::shared`, `--shared-expert N`; added after the
  routed sum, parameters after the routed experts, `"shared"` in config.json only when > 0). GPU uses existing gemm/SwiGLU epilogues (no new
  kernel; bf16 needs N % 8). Tests pass on 1 × L40S. Quality A/B not run (server shut down): plan in SPEC §5e A3.5.
- Muon A/B (A1, 2026-12-15, sozkz50, unfinished): AdamW 10k full val 3.475 (0.797 nat/char, 300K tok/s); Muon ≈ 221K tok/s, stopped at
  step 2591 (log val at 2499: Muon 3.860 vs AdamW 3.885). The rest not measured; models were on the server only.
- `rust-cuda` v0.21.0 (2026-12-23, phone; Colab T4 run 2026-12-23: 81 passed, 29 skipped, see «Colab T4»): Colab Tesla T4 (sm_75) in f32. NVRTC gets `sm_XY` from the device's cc
  (`DeviceInfo::arch_option`/`sm`); `Ops::new` compiles only `gemm.cu` and `ops.cu`+`moe.cu` below cc 8 (`gemm_pipe`, `gemm_bf16*`, `attention`
  only on cc ≥ 8; FP8 lazily, cc ≥ 8.9). NVRTC 13.0 for sm_75: those two compile, the others fail (`cp.async`, `cvt.bf16x2`), so keep the
  gates. `DeviceInfo::require` gives "X requires sm_80+ (this GPU: sm_75)"; the CLI logs `device: … (sm_XX), precision, GEMM, attention`
  (`GpuModel::gemm_kernel`/`attention_kernel`). `scripts/colab_t4.sh` (env, build, GPU tests, 200-step f32 run on the repo's own text, bf16
  refusal). On the phone NVRTC runs through a glibc C program built with Termux clang against `$PREFIX/glibc` (`ld.lld`, run with
  `env -u LD_PRELOAD`); Python ctypes cannot load the glibc wheel.
- `rust-cuda` v0.22.0 (2026-12-24, Fedora code, Colab T4 tests: 89 passed, 30 skipped): `rustgpt-gpu sft --model|--resume` (`--replay`, STOP, `--precision`,
  `--device 0,1`). The cross-entropy kernel skips rows whose target is `u32::MAX` (loss 0, zero gradient; other rows keep their bits); `Ops::targets` /
  `refill_targets` upload targets with `IGNORE` (no embedding index: `Ops::embedding[_backward]` refuse them); `GpuModel` averages over the kept targets;
  the trainer gives micro-batch `j` the scale `v_j / total` (with equal counts exactly the old `1 / grad_accum`, so unmasked runs keep their bits), skips
  steps without a trained target, and keeps the MoE balancing loss at `1 / grad_accum` whatever the mask (`queue_forward_backward(…, grad_scale, aux_scale, …)`,
  as the CPU trainer). Masked bf16 and 2-GPU tests are written but ran only where skipped (T4): run them on Brev.
- `rust-cuda` v0.23.0 (2026-12-25, code on the phone, tests on Colab T4: `llm_test` 6/6): `llm` module + `rustllm-gpu generate|chat|eval|bench|devices`
  (`src/llm.rs`, `kernels/llm.cu`): `GpuQwen3::load` (Qwen3/Llama, layer matrices and head Q8 or Q4, mixed files; embedding on the host),
  `GpuDecoder` (one token per step, f32 KV cache), `Gpu: rust_llm::session::Backend`; rust-llm v0.24.0 `cli::eval_with(backend)`. Products keep
  the CPU one-token bits (`__dp4a` block sums, the 4-lane chains); logits within 3e-7 of the CPU on tiny Q8/Q4 models. T4, Qwen3-1.7B Q8: decode
  ≈ 92 tok/s (ctx 0), 68 (1024), prompt ≈ 100 tok/s token by token. `Error::Llm`. When `qwen3.rs` maths changes, change `llm.cu` too.
  41 questions (`kk_eval.jsonl`, Q8, greedy): no docs 19, `--docs --title-boost 0` 22 (answer in passages 18), default boost 26 (24); 6.8 min.
- `rust-cuda` v0.30.0 (2026-12-28, phone): `rustgpt-gpu eval` (`rust_gpt::cli::run_eval` with `eval::GpuScorer`: `GpuModel::logits` on padded batches,
  lengths rounded up to 64 (≤ block), log-softmax on the host in f64; Llama only, one GPU; `--weights`/`--kv-cache`/fp8 refused). `tests/eval_test.rs`
  (f32 vs CPU `GptScorer` 1e-4, bf16 5e-2, CLI nats/char vs CPU): Colab T4 2/2 (f32 only; the bf16 case skips below sm_80, untested).
- Kernels can be compile-checked without a GPU, also on the phone: `scripts/nvrtc_check.py` with libnvrtc from NVIDIA's pip wheel
  (instructions in the script). Run it on every `.cu` change before going to the GPU machine (ptxas registers/spills too).
- `rust-vulkan` v0.1.0 (V1, SPEC §5g, 2026-12-15): Vulkan compute for GPUs without CUDA, first the Fedora laptop's Intel UHD (TGL GT2,
  Mesa ANV). `libvulkan.so.1` + `libshaderc_shared.so.1` (GLSL → SPIR-V at run time, the NVRTC analogue; Fedora package `libshaderc`)
  are `dlopen`ed. `Device::list/new/best`, `Buffer<T>` (f32/u32/i32, host-visible: on the iGPU plain copies), `Device::compile` →
  `Kernel` (interface read from the SPIR-V by `spirv.rs`; every dispatch checked against it), `Commands` (barrier between dispatches,
  `submit` waits, returns GPU timestamp time), `Ops::gemm` (64×64 tiles, 128 threads; equals the sequential `mul_add` loop bit for bit,
  and rust-math's AVX2 gemm on every shape measured). Intel UHD: GPU alone ≈ 490–520 GFLOP/s, interleaved with the CPU 340–490 (shared
  12–28 W budget); CPU 2 threads 140–170. Tests also pass on lavapipe (`VK_LOADER_DRIVERS_SELECT='*lvp*'`). V2–V4 (kernels, model,
  `rustgpt-vk train`) are a proposal the user has not confirmed yet.
- `rust-vulkan` v0.2.0 (V2, 2026-12-15, the user said "V2-ні бастайық"): training kernels on `Ops` (`Gemm` builder NN/NT/TN/TT + batch/strides/
  leading/offsets/accumulate, add/axpy/scale, SwiGLU, `Tokens` + embedding, RMSNorm, `RopeTables` + rope, permute_heads, causal softmax,
  cross-entropy, `AdamWStep` + adamw, sum_squares; no dropout). Bit-exact vs CPU: gemm, add/axpy/scale, embedding, rope, permute, AdamW
  moments; the rest vs f64 to 1e-6…1e-5 (no f64 on Intel, inexact division/sqrt/log). Vectorised GEMM also transposed: NN 524, NT 506,
  TN 456 GFLOP/s. `DeviceInfo::float64`.
- `rust-vulkan` v0.3.0 (V3, 2026-12-15, user: "иә баста"): `GpuModel` (`src/model.rs`, rust-cuda's f32 dense Llama path without fused epilogues
  or dropout; one `Commands` batch per step; `Ops::refill_tokens`). Matches the CPU f64 `Gpt` (logits/loss < 1e-5, gradients < 2e-4).
  `vk_train_bench` (fwd + bwd, CPU 2 threads interleaved): 4L D128 7.8×, 8L D256 7.5×, L8 46.3M 1168 vs 222 tokens/s (5.2×).
- `rust-vulkan` v0.4.0 (V4, 2026-12-15): `train` (rust-cuda's single-GPU loop, `GpuAdamW`; AdamW only, no MoE), `rustgpt-vk train [--resume]
  [--device N] | devices` (`src/cli.rs`, STOP file; `sft` since v0.11.0), `Error::Gpt`, `Ops::dropout` (rust-cuda's splitmix64 mask in `uvec2` arithmetic, same
  `site_seed`s and sites; `GpuModel::forward_backward(…, seed)`). `train_state.bin` unchanged: all three binaries continue each other's runs.
  Fedora `train`: 4L D256 6.3× the CPU (9.0 vs 57.0 s), L8 46.3M ≈ 1095 tokens/s (CPU ≈ 222).
- `rust-vulkan` v0.5.0 (2026-12-15): Vulkan 1.1 / SPIR-V 1.3 so the phone's Adreno 512 runs it (`RUST_VULKAN_LIBRARY=/system/lib64/libvulkan.so`,
  `--test-threads=1`), `examples/vk_bandwidth`. Fedora: 44/44 tests on Intel UHD and lavapipe, GEMM speed unchanged (2048³ ≈ 515), read
  bandwidth GPU 44.5–47.2 vs CPU 8.9 (1 thread) / 22.0 GB/s (4); phone GPU 8.1–9.1 vs CPU 4.4–6.3.
- `rust-vulkan` v0.5.1 (2026-12-15): Adreno 512 rounds GLSL `fma` twice (`a·b` then `+ c`; `examples/vk_float_probe`), so its GEMM equals
  the `a * b + acc` loop, not `mul_add`. `Device::fused_fma()` measures it once (cached); GEMM tests pick the matching reference. Phone:
  Adreno 45/45, lavapipe 45/45, clippy/doc clean. Fedora (2026-12-16): Intel UHD 45/45 (`fused_fma` true), lavapipe 45/45, clippy/doc clean.
- `rust-vulkan` v0.5.2 (2026-12-16): `examples/vk_q8_gemv` (Q8_0 GEMV, Qwen3-1.7B shapes, vs `Q8Matrix::matvec_rows` 1/T threads; GPU bits equal
  the CPU's, checked every run: per-lane ordered chains, no FMA; float block sums are exact too). Adreno 512: best 3.5–3.7 GB/s vs streaming
  read 10.4–12.5; one 1.7B token's products GPU 450 ms vs CPU 4 threads 294–296 ms: no gain on the phone. Time GPU kernels in batches (Adreno
  clocks up only under sustained work; it throttles 647 → 266 MHz, so compare variants within one run). Time CPU products in back-to-back
  batches too: a lone product after a pause > `pool::SPIN` starts without the sleeping workers (the first version measured 4 threads as ≈ 1). Fedora (2026-12-16, Intel UHD): tiled 64/4 reaches 45–50 GB/s on
  14 MB matrices (read 70); one token's products GPU 37 ms vs CPU 2 threads 70 / 4 threads 55 ms (1.5–1.9×), but one submit per product
  costs 75–86 ms: a gain needs the whole token in one `Commands` batch. The table's first shape runs before the iGPU clocks up.
- `rust-vulkan` v0.6.0 (2026-12-16, user: "Ops::q8_matvec-тен баста"): `Ops::q8_weights` → `Q8Weights` (tiled on the host), `Ops::q8_vector` → `Q8Vector::upload`,
  `Ops::q8_matvec(cmd, w, x, out)` (`src/kernels/q8.comp` = the example's 64/4ft kernel), bits equal `Q8Matrix::matvec_rows` on every device (exact float
  block sums, `precise` terms; independent of `fused_fma`). Phone: Adreno 48/48, lavapipe 48/48, clippy/doc clean; `vk_q8_gemv` has an `Ops` column.
  Fedora (2026-12-16): Intel UHD and lavapipe 56/56; the `Ops` column equals 64/4ft, the tiled order is fastest there for the head too.
- Fma rounding (user, 2026-12-16: "1-жолды қалдырамыз"): keep per-device references (`Device::fused_fma`); no fma emulation, no unfused GEMM.
- `rust-vulkan` v0.7.0 (D1, 2026-12-16, user: "GPU декодерді баста") / `rust-llm` v0.14.0 / `rust-math` v0.22.0: `GpuDecoder<'m>` (`src/decode.rs`,
  `kernels/decode.comp`: KV_STORE, ATTN_SCORES with rust-llm's 8-lane `dot` bits, ATTN_SOFTMAX, ATTN_VALUES): Qwen3/Llama, Q8 layer matrices and head,
  one token per `forward`, every layer in one `Commands` batch (≈ 24 dispatches per layer), f32 KV cache for `context` positions, embedding row read on
  the host, limited output vocabulary supported; no Q4, LoRA, Qwen3.5 or prefill. `Ops::q8_quantize` (`quantize_q8` on the device; its divisions are the
  device's). rust-llm exposes read-only weights (`Qwen3::attention_layer` → `AttentionLayer`, `embedding`, `final_norm`, `output_head`, `inv_freq`,
  `has_adapter`, `Matrix::row`); rust-math `Q8Matrix::quants`/`scales`. rust-vulkan now depends on rust-llm (never the reverse). `tests/decode_test.rs`:
  logits vs CPU `Qwen3::forward` ≈ 3e-7 per step, at most a tenth of the steps up to 3e-2 (an activation quant at a rounding boundary moves by one:
  RMSNorm is f64 on the CPU, f32 on the GPU); Adreno and lavapipe pass. `examples/vk_decode_bench` (GPU vs CPU tokens/s, interleaved). The CPU model
  stays loaded next to the device copy (≈ 2 × the file): 1.7B Q8 was not run on the phone (2.7 GB free). **Open:** Fedora run of `vk_decode_bench`;
  next steps (user's decision): Q4, fewer dispatches/barriers, reusing the command buffer, GEMM prefill. Fedora (2026-12-16, interleaved with the CPU at
  4 threads): 0.6B 29.4 vs 13.2, Llama 1B 21.6 vs 8.7, 1.7B 14.7 vs 6.5 tokens/s (GPU alone 15.7). On real models the logits differ by ≈ 2e-2 on
  *every* step (one boundary flip decorrelates the later quantisation noise); GPU and CPU are equally far from the f32 path and Kazakh NLL is equal
  (2.1293/2.1236, 1.1895/1.1927): noise, not a bug.
- `rust-vulkan` v0.8.0 (D2, 2026-12-16, user: "D2 CLI-ды баста") / `rust-llm` v0.15.0: `rustllm-vk generate | chat [--device N] | devices` (`src/llm.rs`,
  `src/bin/rustllm-vk.rs`; rustllm's flags, `--adapter` refused). rust-llm `session::{Engine, CpuEngine, Backend, Cpu}`, `ChatSession::with_engine`,
  `cli::{run_with, chat_with}`; `rustllm` output unchanged. `impl Engine for GpuDecoder` (tokens one by one; device errors → `rust_llm::Error::Io`,
  argument errors → `Config`), `Error::Llm`. The CPU's batched prompt (f32 GEMM on dequantised weights) differs from its own token-by-token Q8 path
  by ≈ 2e-2 of the logits; the GPU equals the token-by-token path (≈ 2e-7), so `tests/llm_test.rs` compares against a one-by-one CPU backend.
  Adreno and lavapipe 3/3. `Q8Weights` is split into row parts of ≤ `max_buffer_bytes` (128 MiB on lavapipe/Adreno; the 1.7B head is 311 MB),
  `q8_matvec` dispatches each with a `row0` offset, same bits (`Ops::q8_weights_with_limit`). Fedora 1.7B Q8: 15.6 vs `rustllm` 10.3 tokens/s, but start-up is
  slower: `Ops::new` compiled all 29 kernels (4.6 s); fixed in v0.9.0 (on the phone the Adreno heap is 1859 MB).
- `rust-vulkan` v0.9.0 / `rust-llm` v0.15.1 (2026-12-16, user: "kernel-дерді жалқау компиляциялауды баста"): `Ops` kernels are `Lazy` (compiled on first
  dispatch; `Ops::new` only checks shaderc), `Ops::compile_all`/`compiled`. `GpuModel::new` and the benchmarks call `compile_all` (no compile inside a
  timing); `GpuDecoder::new` compiles its six (`Ops::compile_decoder`, keep it in step with the ops `decode.rs` dispatches: `decode_test` checks that
  tokens compile nothing). `generate`'s "loaded in" now includes `Backend::engine`. Fedora 1.7B `rustllm-vk generate` wall 20.1 → 12.6–12.9 s.
- `rust-vulkan` v0.10.0 (D3a, 2026-12-16, user: "CPU көшірмесінсіз жүктеуді баста") / `rust-llm` v0.16.0: weights in `GpuQwen3<'o>` (`load(ops, file, vocab)`
  reads one tensor at a time from the `.rglm`, Q8 bytes packed part by part by `Ops::q8_weights_from_bytes`; only the embedding table stays on the host;
  `from_model` copies a loaded `Qwen3`, same bits), `GpuDecoder::new(&GpuQwen3, context)` holds only the cache and scratch. rust-llm: `session::Model`
  (`config`, `engine(context)`; `Qwen3` implements it), `Backend::load(file, adapter, vocab) -> Box<dyn Model>`, `session::load_qwen3`,
  `ChatSession::with_engine(&Qwen3Config, …)`, `qwen3::{read_matrix, read_vector}`, `Qwen3Config::from_rglm`. Phone: 1.7B Q8 now runs on Adreno
  (peak RSS 2.64 GB; 1.65 vs CPU 4.14 tokens/s). Build rust-llm's tests with `-j1` on the phone (`-j2` links ran out of memory).
  Fedora (2026-12-17): speed unchanged (1.7B 14.5 vs CPU 6.5 tokens/s), `rustllm-vk` 1.7B wall 12.7 → 10.8 s, RSS 450 MB but system
  `used` ≈ 2.4 GB (ANV device memory is not in RSS; CPU `rustllm` ≈ 1.9 GB). Workspace test/clippy/doc clean there after C1 (AVX2 path).
- Phone CPU training profile (2026-12-17, SPEC «Телефонда CPU-мен оқыту профилі», Nano Llama 6L D256 T256 B8 V4096): `rust-math` v0.22.1
  (`MIN_BAND_ROWS` = 64: thin bands repacked B, `Xᵀ·dY` at 4 threads 7 → 24 GFLOP/s), `rust-grad` v0.15.0 (`Var::causal_softmax(scale)`, `Var::swiglu(up)`,
  `Var::split_heads`/`merge_heads` (one copy instead of reshape + transpose: `Tensor::reshape` copies its data),
  a fused `loss::cross_entropy`: bit-identical to scale→masked_fill→softmax, silu·mul and log_softmax→pick→mean→neg, forward and backward, split across
  threads by whole rows; `tests/fused_test.rs`), `rust-gpt`
  v0.15.1 uses them (same bits). Step at 4 threads 293–305 → ≈ 480 tokens/s. Bigger NEON tiles (+6% in L1) and MC/NC blocking (loses at 2–4 threads)
  were measured and rejected. Threaded `rms_norm` (∂weight by columns, rows in order) and `rope` keep the bits but gained only 0–2% per step; threading `add` gained nothing
  (its backward copies are bound by page faults) and was reverted. NEON `exp_slice` (`simd::exp_neon`, 4 vectors per
  iteration, no FMA) equals the scalar `exp_f32` on all 2³² inputs; 8.8 → 4.1 ns/value on the A73 (≈ 2× is the limit: one 128-bit op per cycle), step ≈ +1%.
- `rust-grad` v0.16.0 / `rust-gpt` v0.16.0 (C1, chat, 2026-12-17): `loss::cross_entropy_ignoring` (bits of `cross_entropy` on the kept rows),
  `TokenDataset::with_mask` + `dataset::IGNORE` (`Gpt::loss` skips them; unmasked data keeps its bits and fingerprint), `AnyTokenizer::Chat`
  (`CHAT_TOKENS` after the base vocabulary; text never encodes to them; `vocab.json` `{"type":"chat","base":…}`), `Gpt::with_vocab_size`
  (new rows/columns = mean), `chat` module, `rustgpt sft --model|--resume`, `rustgpt chat`. Data: `scripts/chat_kk.py` (61 691 conversations,
  `data/kk/chat/`). Phone: Nano wiki base + 800 SFT steps (81 min), reply val 3.95 → 3.41; follows the chat format, content weak. A further 600 steps from it (`nano-chat-s2`, lr 3e-4 → 5e-5, 63 min): val 3.26, but `val` is 8 random batches (noise ≈ ±0.1) and replies show no clear gain; a fixed chat val set is still missing.
  Nano base on the Fedora iGPU (2026-12-18, `models/nano-mix`, `data/kk/mix/train-40m.txt`, recipe in `data/kk/mix/RUN.txt`): 5600 steps, 21 min, 9.2K
  tokens/s, held-out wiki 1.251 / web 1.289 nats/char (phone, 800 steps: 1.552 / 1.561).
  `scripts/fineweb_kk.py`: FineWeb-2 kaz_Cyrl streamed and filtered, `data/kk/web/train.txt` 500M chars (needs pyarrow).
- `rust-vulkan` v0.11.0 / `rust-gpt` v0.17.0 (2026-12-18, user: "SFT-ті iGPU-да жүргізуді баста"): `rustgpt-vk sft --model | --resume` (STOP file too),
  `Ops::{targets, refill_targets, cross_entropy_ignoring}` + `Targets` (row target `u32::MAX` = skipped; kept rows keep their bits), `GpuModel` skips `IGNORE`
  and averages over the kept targets; `rust_gpt::cli::{prepare_sft, SftRun, fingerprint}` are shared. Workspace test (694) / clippy / doc clean on Fedora.
  v0.17.0 fixes a C1 bug (the user suspected it): SFT windows started anywhere in the packed stream, so only 16% of the trained reply tokens had their question
  in the 256-token window. `TokenDataset::with_starts` (set by `chat_dataset`, part of `fingerprint`) starts every SFT window at a conversation; keep it so.
  10 000 steps (41 min, 8.2K tokens/s): own-question gain on 400 held-out conversations 0.083 (`nano-mix-chat`, old) → 0.209 nats/token (`nano-mix-chat-v2`), own loss
  3.395 → 3.133. Replies fit the kind of question better; facts stay wrong. Judge chat models by this own-vs-other-question loss, not by the logged val alone.
- 23M base on the iGPU (started 2026-12-18, user: "иә, 25M базаны iGPU-да оқытуды баста"): `scripts/train_25m.sh start|stop|log|status` (wraps `train_l8.sh`, which gained
  `TOKENIZER`, `PRETOKENIZER` and `BATTERY_STOP`, a clean stop on low battery) → `models/kk-25m`, 8L D448 T512, `data/kk/mix/train-130m.txt` (36.67M tokens, recipe in
  `data/kk/mix/RUN-130m.txt`, `scripts/clean_corpus.py`). 8000 steps ≈ 3.3 h. Done 2026-12-19: wiki 1.143 / web 1.131 nats/char (nano-mix 1.251 / 1.289); facts still invented.
  SFT started 2026-12-19: `rustgpt-vk sft --model models/kk-25m --out models/kk-25m-chat --steps 5000 --batch 8 --lr 5e-4 --min-lr 5e-5 --warmup 100 --seed 1` (2.2 h): `chat_gain`
  0.375 ± 0.019 nats/token (own 1.031 nats/char; nano v2 0.317, 1.104), but it forgets the base (wiki 1.381, web 1.319) and its answers stay wrong. Forgetting is fixed by `sft --replay` (P0-5, 2026-12-24).
- `rust-gpt` v0.19.0 / `rust-vulkan` v0.12.0 / `rust-cuda` v0.20.0 (K4, SPEC §5f, 2026-12-19): `train --special on` (`tokenizer/special.rs`, `dataset/corpus.rs`: JSONL corpus, `<|doc|>`,
  source, chat roles; only `encode_corpus` makes them, never plain text), `--phrases N` (`tokenizer/phrases.rs`; phrase tokenizers split text for threads only at line ends). Phrases did not
  reduce the token count on 50M chars. The 5-way A/B (`scripts/vocab_ab.sh`, `data/kk/v2`) was stopped by the user: they read the corpus and found it unintelligible (in Fedora's old
  `data/kazakh_full.txt` many articles lost their first paragraph: 11% of the v2 wiki texts do not name their subject; do not use that file again). Redone 2026-12-20: fresh dump `data/kk/v3/raw`,
  `kkwiki_extract.py` → `data/kk/v3/full`, `scripts/wiki_readable.py` → `data/kk/v3/wiki/wiki-clean.jsonl` (88 545 articles, 69.6M chars, title first, beginnings ≤ 1500 chars; `{"source","title","text"}`);
  the strict plain-language filter leaves only 653 articles. Not trained on yet. **Corpora must be readable: show the user samples before training.**
  Own corpus: `scripts/own_corpus.py` → `data/kk/own` (211K chars), judged by `--example answer_eval` (`seen.jsonl`, `test.jsonl`). From scratch 4L D256, 800 steps, 2 min: seen 261/286,
  test 218/286 (definitions, plurals, opposites 144/145; why/how 6/18, greetings 2/10, new sums 5/38). SFT of
  `models/kk-25m` on it (300 steps B8 T512, 8 min, `models/kk-25m-own`): seen 224, test 193/286, no better (why/how 6/18 again), but it had not learnt the corpus fully. 10–15 wordings per
  answer (`scripts/own_corpus_more.txt` → `data/kk/own2`, no sums, `models/own2-1800`, equal steps): why/how 6/18 → 15/18, small talk 4/10 → 9/10, but 49/136 on `test-new.jsonl`, the
  cleaner test (the extra questions were written with the old test known). SFT of `models/kk-25m` on own2 (2026-12-20, 900 steps, 24 min, `models/kk-25m-own2`):
  test-new 60/136 (from scratch 49), test without sums 224/248 (231), seen 245/248; wrong answers are memorised answers to other questions; it forgets the base (wiki 1.163 → 1.503). One seed. Next: not decided.
- `rust-llm` v0.17.0 (2026-12-20, user: "SentencePiece жасап … тексеріп көрейік"): SentencePiece BPE in Hugging Face's form (Llama 2: `Prepend`+`Replace` `▁`
  normaliser, no pre-tokenizer, characters with `<0xXX>` byte fallback, decoder strips one space and gives one U+FFFD per bad byte token;
  `Tokenizer::is_sentencepiece`), checked on the real vocabulary against `tests/fixtures/gen_llama2_fixtures.py` (`RUSTLLM_LLAMA2_DIR`, `--check` also compares
  `tokenizers`/`sentencepiece` when installed: all equal on 2026-12-20, needs `tokenizers` < 1). `convert` stores PyTorch's deduplicated tensors (`__metadata__` `"removed": "kept"`) under both names.
  `rustllm perplexity --documents`: documents after BOS, pieces of context/2, nats/char as `rustgpt eval --text`. Phone: `Xenova/llama2.c-stories15M` (f32) on the
  TinyStories V2 val (`english_corpus.py`, 507 stories, md5 97ca2597…) 1.060 nats/token (Karpathy: 1.072), **0.281 nats/char** vs `nano-en-stories` 0.608; 21 min at 4 threads.
- English corpora on the iGPU (2026-12-20): `scripts/english_corpus.py` → `data/en/{stories,simplewiki}` (TinyStories V2, Simple English Wikipedia, 40M chars each), nano-mix's settings, 21 min
  each: `models/nano-en-stories` 0.608 nats/char on its own val (2.545 on the other), `models/nano-en-simplewiki` 1.221 (1.351). The stories model writes correct sentences with muddled plots;
  the wiki one invents facts like `nano-mix`. Do not compare nats/char across languages. One seed.
- `models/wiki25-30m` (2026-12-23, Colab T4, SPEC «23M v3 Уикиде»): kk-25m's shape on `data/kk/v3/wiki/wiki-clean.jsonl`, 6000 steps. Held-out sets both
  models never saw are in `data/kk/eval/` (`wiki-unseen-v3`, `wiki-tail-v3`, `web-unseen-v3`; 13-word filter): use them to compare v3-trained models with older ones.
  nats/char kk-25m / wiki25-30m: 1.2445 / 1.2540, 1.0866 / 1.0180, 1.1308 / 1.3080. Same 6000 steps on Fedora: iGPU ≈ 2.5 h, CPU (2 threads, 8 s/step) ≈ 13.4 h.
- Scaling study (2026-12-31, Colab T4 f32, SPEC §5f «Масштаб заңы»): `scripts/scaling.sh` (stages `trial|lr|n|d|nd`, rows in `results.tsv`) and
  `scripts/scaling_fit.py`; Llama T256 B16 on `train-40m.txt` (12.28M tokens, unigram 4096 words), scored on `data/kk/val.txt` / `web/val.txt`. One epoch, non-embedding
  0.4/1.8/4.8/9.9/19.5M: wiki 1.272/1.207/1.167/1.133/1.127 (seed spread ≤ 0.0034). Repetition wins at equal compute: 1.8M 4 epochs 1.063, 9.9M 2/4 epochs 1.036/**0.990**
  (web 1.051). Best lr: 1.8M 2e-3, 9.9M 1e-3, 19.5M 5e-4…1e-3. 1.8M 8/16 epochs 1.031/1.019; 9.9M 8 epochs 0.997 (memorises), with **dropout 0.1
  0.957 / 1.018** (4 epochs: 0.9905, no change): use dropout when repeating data. Results in `~/colab-runs/{scaling,dropout}/out/` (phone).
  New base `~/colab-runs/dropout/out/do-S4-e8-p0.1` (12.5M, T256). Chat: `scripts/base_chat.sh` (`rustgpt-gpu sft --replay` 0.25, B16, lr 5e-4 → 5e-5) →
  `~/colab-runs/basechat/out/chat-10000`: `chat_gain --all chat-val.jsonl 400` 0.821 ± 0.035 nats/token, own reply 0.804 nats/char (kk-25m replay 0.995),
  base wiki/web 0.981/1.027. Fitting replies, wrong facts. Plan for model growth: SPEC §5f (not started).
- `rust-gpt` v0.24.0 (2026-12-31, phone): `sampling::Penalties` (rust-llm's repetition/presence rules), `chat::reply_penalized` (`reply_with` = `Penalties::NONE`, same bits),
  `rustgpt chat --repeat-penalty F --repeat-window N --presence-penalty F`, default presence 1 (`cli::CHAT_PRESENCE`, user's choice). `examples/reply_repetition.rs` (100 questions of
  `chat-val.jsonl`, `chat-10000`): repeated word 3-grams 0.094 → 0.018 (presence 1); repeat 1.3 reaches 0 but breaks words (suffix tokens get penalised).
- `crates/rust-gpt/examples/chat_gain.rs` (2026-12-19): reply loss after the own vs another question on 400 held-out conversations; use it to judge chat models. `nano-mix-chat` gain
  0.130, `-v2` 0.317 nats/token (a different selection from the earlier 0.083/0.209: do not mix them).
- **Audit plan (2026-12-22): SPEC §5h** (work list P0–P3, user: "Spec ішіне сақтап қой істелген жұмысты белгілеп отырасың"). Start an item only when the user says so; when one starts, finishes or is dropped, update its row in §5h (status, date, machine: phone / Fedora / Brev, measured result). On a new machine read §5h first to see where the work stands.
- `rust-llm` v0.18.0 / `rust-gpt` v0.20.0 / `rust-vulkan` v0.13.0 (SPEC §5h phase 0–1, 2026-12-22, phone): `bench` module + `rustllm bench` / `rustllm-vk bench` (prefill/TTFT, decode after C cached tokens, sampler time, VmHWM, KV bytes, temperature, clocks; thread counts interleaved). Compare binaries interleaved (`base, new, base, new`) and only within one round: the phone flips between two speed states (1 thread, context 512: 609 vs 910 ms); the sampler column is a CPU-state indicator. `Qwen3::attention` runs one query head per task (`attend_heads`, `MIN_PARALLEL_ATTENTION`, scratch in `KvCache::work`; same bits for any thread count, `threaded_attention_keeps_the_bits`): 1.7B, 4 threads, context 512 378 → 238 ms/token. `Sampler::kept` sorts only logits within 40·T of the max (a weight < 2⁻⁵³ cannot change a sum ≥ 1), falls back to `probabilities_reference` when top-p is not reached there; bits equal the reference (`probabilities_and_draws_equal_the_reference`): 45.9 → 4.5 ms/token at context 512. `KvCache::reserve` (`CpuEngine::with_context`), `KvPrecision::Bf16` (opt-in experiment: `bench`/`perplexity --kv-cache bf16`; `Model::set_kv_precision` refuses it on the GPU). `Matrix::matmul` gives NaN for a non-finite input instead of panicking. `GpuDecoder::advance` (no head, no read-back) for prompt tokens: Adreno 32-token prompt 19.96 → 15.28 s. Prefill on the phone (dequant + f32 GEMM) is slower than decode for short prompts (16 tokens 3.1 tok/s at 4 threads): P1-1 next.
- `rust-llm` v0.19.0 / `rust-math` v0.25.0 (SPEC §5h P1-1, 2026-12-22, Fedora): `Matrix::matmul` runs prompts of ≤ 12 tokens on Q8 (`Q8_TOKENS`),
  ≤ 24 on Q4 (`Q4_TOKENS`) through `matvec_rows_multi` (8-bit activations, each weight row read once): logits equal token-by-token bit for bit
  (`short_quantized_prompts_equal_token_by_token`; keep it). Limits measured on Fedora (Q8 GEMM wins at 16, Q4 at ≈ 28–32). Fedora 1.7B, 2 threads:
  Q8 2 tokens 4.4 → 17.1 tok/s, 8 tokens 17.4 → 30.8; the multi path is compute-bound at ≈ 30–32. The phone: v0.20.1 below.
- `rust-llm` v0.20.1 / `rust-math` v0.25.1 (SPEC §5h P1-1 finished, 2026-12-23, phone): NEON multi-vector kernel (products summed in i16: four per lane on Q4,
  two on Q8 when no vector value is −128, else the wider path; `examples/quant_multi`). On aarch64 `Matrix::matmul` never uses GEMM for Q8/Q4: groups of
  `QUANT_GROUP` = 8 tokens (16, 32 and all at once were slower, GEMM too up to 384 tokens), so whole prompts have the token-by-token bits there; x86 keeps 12/24.
  1.7B mixed, 4 threads, prefill tok/s: 2 tokens 0.42 → 9.25, 8 1.64 → 13.45, 32 5.02 → 12.54, 128 7.70 → 11.98, 512 6.10 → 8.28; decode unchanged (≈ 5.5).
  Phone `perplexity` on Q8/Q4 now uses 8-bit activations (5.880 → 5.868 on 2000 tokens): do not compare closely with older phone numbers. `--draft 4` gains
  little on the phone (rewrite 1.06–1.27×, `eval` 41 questions 1.11×; `--draft 8` 0.81–1.07×), replies identical; the cause is not profiled (guess: attention
  and sampling are paid per token).
- `rust-llm` v0.20.0 (SPEC §5h P1-2 step 1, 2026-12-22, Fedora): `speculative` (`PromptLookup`: latest earlier match of the last 3, else 2 tokens; `decode`,
  the one loop of `chat`/`generate`/`eval`), `--draft N` (≤ `MAX_DRAFT` = 11 so a verifying call stays ≤ 12 tokens), `Engine::forward_all` (default one
  by one), `ChatOptions::draft`, `Reply::drafts`. Each verified row is *sampled* as plain decoding would (same penalties, same rng draws in order) and a draft
  token is kept only if equal: on Q8/Q4 the output equals plain decoding for any sampler (`speculative_test`; mutations of the cut-back are caught). Keep it so.
  DeltaNet (Qwen3.5) refused. Fedora 1.7B Q8, 2 threads: kk rewrite 8.5 → 16.2 tok/s (d4) / 17.5 (d8), en 9.0 → 14.6, `eval` 41 questions 1.22× (61% kept),
  all replies identical. Off by default (bf16/f32 weights are not bit-exact).
  Draft model (same day): `Drafter` trait, `ModelDraft` (greedy drafts; its cache follows the context by common prefix, a DeltaNet draft refeeds from its saved
  state), `ChatSession::set_draft_engine`, `--draft-model FILE` (CPU, same `tokenizer.json` required, default `--draft 4`). Text still identical, but on Fedora
  1.7B Q8 + 0.6B Q8 gains nothing: kk rewrite 8.07 → 8.09 tok/s, en 8.65 → 8.94, 41 questions 208 → 247 s (0.6B alone 23.8 vs 9.0 tok/s; its output table is
  a large share; verification is compute-bound here; the draft model re-reads the prompt, 275 tokens 3.5 s). A 36K draft vocabulary barely helped (not added).
  Recommend prompt lookup (`--draft 4`) on Fedora; a model draft on the phone is not measured.
- `rust-llm` v0.21.0 (SPEC §5h P2-1, 2026-12-23, phone): one-token decode quantises each layer input once and runs q|k|v and gate|up in one
  pool round each (`Matrix::matvec_stack`, 7 → 4 rounds per layer); buffers live in `KvCache` (`Scratch`; multi-token calls use their own and
  free them). Same bits (`stacked_products_keep_each_matrix_bits`). Phone 1.7B mixed: decode speed unchanged (noise; memory-bound). The sampler
  still takes ≈ 34 ms/token at context 0 (≈ 20% of a token): the next place to look.
- `rust-gpt` v0.21.0 (2026-12-23, phone): short contexts put almost the whole vocabulary within 40·T of the max (1.7B: 142–152K of 151 936 in
  4 of 9 samples) while top-p keeps 1–70, so the closure-key sort dominated. `sampling::sort_descending` packs the ordered f32 key and the id into
  one `u64` (when every value has zero low 29 `f64` bits and ids < 2²⁹; else the old sort): 150K in ≈ 6–8 ms instead of 23–29; an LSD radix sort was
  no faster on the phone (20–25 ms). Same bits; `full_precision_logits_equal_the_reference` covers the fallback (the f32 tests did not catch a first
  version that silently always fell back: time it). Real 1.7B logits 34–37 → 19–21 ms/token; exp (8–10 ms) is now the largest part.
- `rust-gpt` v0.22.0 (SPEC §5h P0-5, 2026-12-24, code on the phone, tests on a Colab CPU VM): `sft --replay FILE [--replay-ratio F (0.25)]
  [--cache DIR|off]` mixes base-corpus windows into SFT batches (`TokenDataset::with_replay`: each window draws `next_f64() < ratio` first,
  replay windows train every token; without replay the draws are unchanged). `split` gives the replay to the training part only (val stays chat);
  replay tokens + ratio are in `fingerprint` (give the same flags with `--resume`). `rustgpt-vk` uses it unchanged, `rustgpt-gpu` since rust-cuda v0.22.0.
  Quality A/B (2026-12-24, Colab T4, `scripts/replay_ab.sh`, kk-25m-chat recipe on `chat-train.jsonl`, 2 seeds each): unseen wiki base 1.245 → no replay 1.534 →
  replay 0.25 1.266 nats/char (web 1.131 → 1.320 → 1.136); cost: own reply 0.973 → 0.995 nats/char, `chat_gain` 0.41 → 0.37 nats/token; seeds within 0.005.
  Use `--replay` for chat SFT. Models in `~/colab-runs/replayab/out/` (Fedora).
- `rust-gpt` v0.23.0 (SPEC §5h P1-7, 2026-12-24, phone): `rustgpt clean` (`dataset::hygiene`): MinHash (128 hashes, word 5-shingles, LSH rows
  chosen per threshold so a pair at the threshold is found with p ≥ 0.99), `--exclude` 13-word overlap (8–12-word texts banned whole), `--val`
  fixed split by a hash of the words, conversations whose question is ≥ 0.6 similar to a training question stay in training. Fixed chat
  sets: `data/kk/chat/chat-train.jsonl` (59 816) / `chat-val.jsonl` (1873, `--val-fraction 0.03`, md5 ea398ca9…/dc509f53…; rebuild the same
  way elsewhere, it is deterministic). Train new chat models on `chat-train.jsonl` and judge them with `chat_gain --all chat-val.jsonl`;
  older chat models saw the whole `chat.jsonl`. Belebele/SIB overlap (2026-12-24, Fedora): 0 with 13- and 8-word runs in `chat-train.jsonl`,
  `train-130m.txt`, `v3/wiki/wiki-clean.jsonl` (planted passages are caught). `data/eval/` was missing on Fedora and was downloaded again from HF
  (`facebook/belebele` `data/kaz_Cyrl.jsonl`, `Davlan/sib200` `data/kaz_Cyrl/{train,dev,test}.tsv`).
- `rust-llm` v0.22.0 (SPEC §5h P1-6, 2026-12-24, phone): `retrieve` (BM25 k1 1.2, b 0.75; terms = lowercase alphanumeric runs cut to 5 chars,
  `--prefix`; ≤ 500-char sentence groups with the title line; `.bm25` v1 validated on open, postings/text read on demand), `rustllm index | search`,
  `chat`/`eval --docs FILE.bm25 [--docs-top N]` (passages before the question, `retrieve::with_passages`). `data/kk/rag/kkwiki.bm25` from
  `data/kk/kkwiki_full.jsonl`: 538 739 passages, 557 MB, ≈ 62 s. Prefix length and `--title-weight` (default 1) changed nothing (answer in top 3
  ≈ 78/141 test, 21/48 dev): the extract lost the infoboxes (France's article never says Paris is the capital). Qwen3-1.7B mixed, 41 questions,
  phone: 15 → 20/41 with `--docs`, but 467 → 5997 s (long prompts). One run. Infobox fields (2026-12-25, `kkwiki_extract.py --infobox` →
  `data/kk/rag/ib/`, `kkwiki-ib.bm25`; default output unchanged byte for byte): answer in top 3 test 78 → 74, dev 21 → 23: no gain, the facts
  are in the corpus but BM25 ranks generic-word passages first.
  `rust-llm` v0.24.0 (same day): `.bm25` v2 stores each document's passage range and whole lower-case title words (v1 opens, no boost); a document
  is named when each title word begins a query word, and its passages get `TITLE_BOOST` (2, chosen on dev) × the title terms' idf sum
  (`Index::set_title_boost`, `search --title-boost F`). Answer in top 3: test 78 → 81, dev 21 → 27 (5-char prefix matching instead gave test 74:
  «астанасы» named «Астана», «қалай» «Қалайы»; keep whole words). `data/kk/rag/kkwiki.bm25` rebuilt as v2. On all 141 questions (2026-12-31, T4,
  `rustllm-gpu eval --engine graph --docs`, greedy, `~/colab-runs/rag141b/out/`): Qwen3-1.7B Q8 51 → **86** (42 fixed, 7 broken), Qwen3.5-4B-Kazakh Q4 127 → 132 (12 / 7, maybe noise); 3–4× slower. The
  answer is in the passages for 81; most broken answers come from irrelevant passages. `rust-llm` v0.35.0 (same day): `Hit::matched` (idf share of the question's terms a passage holds) and
  `--docs-min F` (`Index::set_min_match`, dropped passages are not refilled) did not fix that: on `kk_eval_dev` (48) no docs / 0 / 0.3 / 0.4 / 0.5 / 0.6 / 0.7 gave 1.7B 17/23/23/23/20/21/19, 4B
  41/45/45/45/43/42/42 (`~/colab-runs/minsweep/out/`). Default 0; not run on the 141 questions. Lexical match does not measure relevance (translation questions match unrelated passages at 0.82).
- `rust-llm` v0.23.0 (SPEC §5h P2-8, 2026-12-25, phone): `tools` (Hermes tool calls: `Tool::Calculator`, `calculate` on exact `i128` fractions,
  `≈` f64 only for irrational/overflow; `parse_tool_calls` as vLLM's Hermes parser; `py_json` = `json.dumps`), `Message::tool_calls`,
  `ChatTemplate::{render,encode}_with_tools` (Qwen3/farabi only; checked against jinja2, `tests/fixtures/gen_qwen3_tool_fixtures.py` with
  transformers' `tojson`), `ChatOptions::tools`, `ChatSession` tool rounds (≤ `MAX_TOOL_ROUNDS` = 4), `chat|eval --tools calc`.
  `examples/kk_calc_eval.jsonl` (32, `examples/gen_kk_calc_eval.py`). Qwen3-1.7B mixed, greedy, no thinking: no tools 13/32, Kazakh instruction
  17/32 (7 calls), English instruction 26/32 (31 calls) → default `tools::SYSTEM` when no `--system`. Without an instruction the model rarely calls.
- `rust-llm` v0.24.1 (SPEC §5h P2-4 closed, 2026-12-25, phone + Colab CPU): the DeltaNet recurrence runs one value head per task (`for_each_chunk` over
  `(state, outputs)` pairs, state in place); same bits as before (tiny-model fingerprint unchanged) and for any thread count
  (`delta_net_bits_do_not_depend_on_threads`). The recurrence was 17% of a 64-token Qwen3.5-4B Q4 prefill on the phone (2.6 of 15.3 s); Colab CPU
  (8 cores) prompt 64 tokens ≈ +10%, 256 tokens and decode within noise. The chunked WY form was not done (changes bits, ≤ 17% on the CPU);
  revisit when Qwen3.5 moves to the GPU. Qwen3.5-4B Q4 does not fit the phone's free memory (it swaps): measure it on a Colab CPU session.
- `rust-llm` v0.33.0 / `rust-math` v0.26.0 (SPEC §5h P2-5, 2026-12-28, phone): `--load mmap|read` (default read; `cli::split_load`, `rglm::set_mapping`,
  `Rglm::open_mapped`, `Rglm::mapped` verifies the checksum). `read_matrix` builds `rust_math::store::Store` views of the mapping (Q8/Q4/bf16/f32;
  `Matrix::Bf16/F32` `data` is a `Store`, `Matrix: PartialEq`, `is_shared`). Same bits (`tests/mmap_test.rs`). Phone, 4 threads: 1.7B mixed load 7.8 → 5.5 s,
  anonymous memory 1.7 GB → 88 MB, decode unchanged; Qwen3.5-4B Q4cal 24.3 → 14.5 s, 3.40 GB → 179 MB, 2.7 tok/s both. Fedora (2026-12-31, 2 threads): 1.7B Q8 load 7.0 → 5.0 s, anonymous 2.0 GB → 108 MB; 4B Q4cal 3.4–3.6 GB → 216 MB, but load with a warm cache read 5.9 vs mmap 8.4 s; decode within noise. On kernel 4.4 `/proc/PID/status` has no
  RssAnon: use `statm` (resident − shared). Only `rustllm` takes `--load`.
- P2-6 distillation (2026-12-30…31, closed: no gain): `scripts/distill_kk.py select|prompts|parse`; teacher Qwen3.5-4B-Kazakh Q4 on a T4 (`rustllm-gpu chat --engine graph`, greedy, 480 passages in
  30 min; the phone took 43 min for 12) → `data/kk/distill/pairs.jsonl` (978 of 1509 pairs; `{"instruction","output","title"}`; questions close to `kk_eval_test`/`_dev` removed). 40 pairs read
  against their passages: 3 inaccurate, ≈ 6 of little use. LoRA (`rustllm finetune`, CPU only) of Qwen3-1.7B Q8, defaults (q,v, r8, lr 2e-4), 114 steps × 8 = one
  pass, one seed (`~/colab-runs/kd2/out/`): held-out pairs' loss 2.243 → 1.191, Kazakh PPL 11.03 → 8.32, but `kk_eval_test` 51 → **41/141** (16 answers broken, 6 fixed; Paris → Berlin). As with
  `kk-1.7b`, LoRA teaches style and fluency and breaks facts: a falling loss or PPL says nothing about facts, always run the 141 questions.
  On the phone `cargo test` of rust-cuda can fail with `LLVM ERROR: out of memory`: test crate by crate with `-j1`, rust-cuda on the T4 (2026-12-30: 135 passed, bf16/FP8 cases skip there).
- **Graph engine (SPEC §5i, user 2026-12-25: «кез келген модельге жарайтын GPU қозғалтқышы керек»).** `rust-llm` v0.25.0 (E1, phone + Colab CPU): `graph`
  module (`Op` nodes on `t × width` f32 values, `Weight`s, `Graph::load` for Qwen3/Llama, `run_cpu` + `CpuState`, `GraphModel`/`GraphEngine`/`GraphCpu`),
  `rustllm --engine graph` (`cli::split_engine`/`run_on`). The CPU executor calls `qwen3.rs`'s own functions (`rms_norm`, `rope`, `silu`, `Matrix::matmul`,
  `attend_into`, now shared by `Qwen3::attention`), so logits equal `Qwen3::forward` bit for bit (`graph_test`, every stored type, x86 GEMM prompts too;
  Qwen3-1.7B `eval` 41 identical). Speed: decode −3%, 256-token prompt −11% (fresh buffers per node, input copies, no stacked q|k|v): open. Next stages
  E2–E6 in §5i, each only when the user says so. Keep `graph_test` passing whenever `qwen3.rs` changes; new architectures go in as graph builders.
  `rust-cuda` v0.24.0 (E2, phone + Colab T4) / `rust-math` v0.25.2 (`Q4Matrix::packed`/`scales`): `graph` module (`GpuGraph` weights on the device,
  embedding tables on the host; `GpuGraphEngine` one token per step, a buffer per node, `LastRow` aliases its input, a product's input quantised once
  per step), `rustllm-gpu --engine graph` (`Gpu::with_engine`). `llm_rope` takes `rot` (partial RoPE), new `llm_add_out`. Graph logits equal
  `GpuDecoder`'s bit for bit (`tests/graph_test.rs`, every launch the decoder's, in its order; keep it so); Qwen3-1.7B Q8 `eval` 41 identical,
  same speed (decode ≈ 92 tok/s).
  E3 (same day, `rust-llm` v0.26.0 / `rust-cuda` v0.25.0): Qwen3.5 in the graph (`Op::{Deinterleave, SigmoidMul, GatedRmsNorm, CausalConvSilu, DeltaRule}`,
  recurrent state slots saved after multi-token calls, truncation as `KvCache`); `qwen3.rs` `causal_conv_silu`/`delta_rule` are shared with the old path
  (tiny-model fingerprint unchanged). CUDA kernels for them (+ `llm_f32_matvec`/`llm_bf16_matvec` with `dot`'s 8 lanes: the GPU graph runs float matrices
  too). CPU graph = old Qwen3.5 path bit for bit; GPU graph vs CPU ≤ 6.5e-6. **Qwen3.5-4B-Kazakh Q4 on a T4**: `kk_eval_test` 127/141 (Fedora CPU 127),
  decode ≈ 57 tok/s, prompt ≈ 64 tok/s. Measure Qwen3.5 on the GPU, not the phone (it does not fit its memory).
  E4.1 Mistral (2026-12-25, `rust-llm` v0.27.0 / `rust-cuda` v0.26.0 / `rust-vulkan` v0.13.1): `Architecture::Mistral` (sliding window
  `Qwen3Config::windows`, missing `sliding_window` = 4096 as transformers), `Architecture::graph_only` families run only on the graph (the
  CPU/GPU backends pick it themselves; `Qwen3::load` and the decoders refuse), `Op::Attention { scale, window }`. Mistral v0.3's tokenizer is
  HF's `Metaspace` (`prepend_scheme: "first"`: `▁` only at offset 0 of the input; chat pieces use `Tokenizer::encode_continued`),
  `ChatTemplate::Mistral`. New families get a tiny fixture (`gen_*_tiny.py`, numpy reference checked against transformers in the scratchpad
  venv: transformers' f32 RoPE angles leave ≈ 5e-6) and a test in `families_test.rs`. Mistral-7B-Instruct-v0.3 on T4: Q4 ≈ 44, Q8 ≈ 28.5 tok/s; `kk_eval_test` 25/141 (weak in Kazakh).
  E4.2 Gemma 3 (2026-12-25, `rust-llm` v0.28.0 / `rust-cuda` v0.27.0): `Architecture::Gemma3` (`GemmaConfig`: two RoPE bases as
  `Graph::rope_tables` + `Op::Rope { table }`, `1 + w` norms, `Op::{Scale, GeluMul}`; multimodal `gemma3` → `language_model.model.`,
  convert with `--skip vision_tower. --skip multi_modal_projector.`). Tokenizer: `AsText` also cuts out non-special added tokens that
  are BPE entries under their id (Gemma's `<table>`…; none in Qwen/Llama/Mistral files); `Tokenizer::check_embeddings` (special tokens
  may lie past the table). Gemma's template is not in the repo (licence): `gen_gemma3_fixtures.py MODEL_DIR`. T4 `kk_eval_test`:
  1B Q8 25, 4B Q4 87, 4B Q8 79 of 141; 4B Q4 decode ≈ 59 tok/s.
  E4.3 Phi-3 (2026-12-26, `rust-llm` v0.31.0): `Architecture::Phi3` (graph only); fused `qkv_proj`/`gate_up_proj` are split by rows when loaded
  (gate first), so the graph is Llama/Mistral's (window from `sliding_window`, none without it; `partial_rotary_factor`); LongRoPE refused. Tokenizer:
  Llama 2 SentencePiece without BOS; added tokens' `lstrip`/`rstrip` as HF (a match takes the white space around it; `<|user|>\n` is one token), also in
  chat encoding (`encode_parts` trims the text next to such a control token). `ChatTemplate::Phi3` (`phi3.jinja`, MIT). Phi-3-mini-4k on T4: Q4 73, Q8 50 tok/s;
  `kk_eval_test` 10/141. `tokenizers` for the Python references must be < 1 (1.x has no `Tokenizer.encode`); the scratchpad venv needs `UV_NO_CONFIG=1`.
  E4.4a MoE (2026-12-26, `rust-llm` v0.32.0 / `rust-cuda` v0.29.0 / `rust-vulkan` v0.19.1): `Architecture::{Qwen3Moe, Mixtral}` (graph only),
  `Qwen3Config::moe` (`MoeConfig`), `Op::Moe` + `graph::route` (softmax in f64, top-k ties to the lower index, experts added in ascending order).
  CUDA routes on the host (router logits read back, one sync per MoE layer; `llm_gather_rows`/`llm_scatter_add_rows`).
  E4.4c (`rust-vulkan` v0.20.0): `VkGraph` the same way (submit + wait after the router, then a new `Commands`; `MOE_GATHER`/`MOE_SCATTER`,
  expert products through `record_product[_rows]`). Intel UHD Q8/Q4: one activation-quant flip moves a token to another expert (≤ 7e-2,
  cascades through the KV cache), so the test runs three sequences, one must stay close (`ROUTE_FLIP` 0.2); lavapipe ≤ 2e-6; prompts = token by token.
  Tiny `qwen3moe_tiny`/`mixtral_tiny` reference vs transformers f64 ≤ 1.9e-6 (needs `experts_implementation="eager"` for f64); T4 GPU = CPU graph
  ≤ 3e-7, prompt = token by token bit for bit. Real Qwen3-30B-A3B (Q4 ≈ 17 GB) needs an L4 (503 on 2026-12-26): untested.
  E5 (2026-12-25, `rust-cuda` v0.28.0 / `rust-llm` v0.29.0 `Op::inputs`): `GpuGraphEngine` runs a call's tokens in passes of
  `PREFILL_CHUNK` = 128 rows with each token's one-step arithmetic, so prompts equal token by token **bit for bit** (keep
  `a_prompt_in_one_call_gives_the_bits_of_token_by_token`; any new multi-token kernel must keep the per-token order). Products:
  `llm_q[48]_matmul` (dp4a, lane = (row, class c) adding blocks c, c+4, … in order, x tile in shared memory). T4 1.7B Q8 prompt
  128 tokens 106 → 1243 tok/s, 2048 78 → 603. Tensor-core and other tilings measured no faster (SPEC §5i E5). Time T4
  microbenchmarks only after a warm-up (the clock stays low for short runs).
  E6 (2026-12-26, Fedora, `rust-vulkan` v0.14.0): `graph` module (`VkGraph`, `VkGraphEngine`, `kernels/graph.comp`), `rustllm-vk --engine graph`
  (Mistral/Gemma 3 go to the graph by themselves) and `rustllm-vk eval`. Qwen3/Llama ops are `GpuDecoder`'s dispatches in its order
  (shared `decode::record_attention`), so Q8 graphs give the decoder's bits (`tests/graph_test.rs`; keep it so); Q4/bf16/f32, Qwen3.5, Mistral,
  Gemma 3 vs the CPU graph within rounding (DeltaNet decay in f32: no f64 on Intel). Node buffers in a liveness pool (per-node buffers were 5–7%
  slower than the decoder, the pool 2–3%). Intel UHD: Qwen3.5-4B-Kazakh Q4 decode ≈ 9.7 tok/s vs CPU 4.4, RSS 2.7 GB, `kk_eval_test` 126/141 in 14.3 min (CPU Q4 126). Phone (2026-12-26, Adreno 512): all
  rust-vulkan tests pass; 1.7B Q8 graph = decoder text and speed (≈ 1.65 tok/s), Q4 graph 1.13 (slower than Q8 there). Q4 activation-quant flips
  cascade through the KV cache, so `every_stored_type_runs_on_the_device` runs three sequences and needs one fully close.
  P2-3 (2026-12-26, Fedora, `rust-vulkan` v0.15.0): `VkGraphEngine::forward_all` runs prompts in passes of `PREFILL_CHUNK` = 32 rows (nodes before
  `LastRow` hold a row per token; `LastRow` is now a `ROW_COPY`), each token with its one-step arithmetic, so logits, caches and states equal token by
  token **bit for bit** (keep `a_prompt_in_one_call_gives_the_bits_of_token_by_token`; any new multi-row kernel must keep the per-token order).
  `Q8_MATMUL`/`Q4_MATMUL` (4 rows × 4 tokens per invocation, x quants as exact floats; 8 tokens 43, 16 spilled to 8, 2 gave 42 tok/s), `FLOAT_MATMUL`,
  `ATTN_*_ROWS`; recurrent ops go row by row. Intel UHD prefill: 1.7B Q8 18.5 → 51, Qwen3.5-4B Q4 11.8 → 21.6 tok/s; decode unchanged.
  `rust-vulkan` v0.16.0 (same day, Fedora): int8 dot products. The FFI layer enables `VK_KHR_shader_integer_dot_product` when present
  (`DeviceInfo::integer_dot_{product,accelerated}`; a module with a `DotProduct*` capability is refused on other devices), `Ops::set_integer_dot_product`
  (default on where accelerated), `rustllm-vk --int-dot on|off`. `Q8_MATMUL`/`Q4_MATMUL` with `INT_DOT` read packed x quants and sum blocks with
  `dotPacked4x8EXT` (Q4: Σ dot(nibbles, x) − 8·Σx), so bits equal the float path (the prompt test runs both). 4 rows × 8 tokens. Intel UHD prefill 128 tokens:
  1.7B Q8 51 → 133, Q4 55 → 152, Qwen3.5-4B Q4 22 → 60 tok/s; decode unchanged. lavapipe emulates it; Adreno 512 lacks it (float path).
  `rust-vulkan` v0.16.1 (same day): prompt attention reads each key/value once for several queries (`ATTN_SCORES_ROWS` 2 keys × 4 queries of one kv
  head, `ATTN_VALUES_ROWS` 4 columns × 4 queries), `precise vec4` accumulators (scalar `acc[]` arrays spilled to scratch on ANV: vec4 alone 94 → 116 tok/s);
  same bits; head_dim must be a multiple of 4. 1.7B Q8 prefill 1024 tokens 60 → 134, 2048 35 → 113 tok/s; Qwen3.5-4B 1024 46 → 60. On ANV, check
  register arrays in kernels: vec4 accumulators beat dynamically indexed float arrays.
  `rust-vulkan` v0.16.2 (same day): one-token `ATTN_SCORES` with vec4 loads/`precise vec4` chains and SG = 2 heads of one kv head per invocation
  (key read once), `ATTN_VALUES` chain unchanged but loads 16 positions ahead; same bits (the prompt test compares them with the row kernels).
  1.7B Q8 decode at context 2048 8.2 → 13.3 tok/s (attention ≈ 64 → 15 ms/token), now bound by reading the f32 KV cache (≈ 470 MB/token).
  Find out which kernel is slow by skipping its dispatch (timing only), and check ANV's ISA with `MESA_SHADER_CACHE_DISABLE=true INTEL_DEBUG=cs`.
  `rust-vulkan` v0.16.3 (same day): int8 prompt products load x tiles (8 tokens × `Q8_X_CHUNK`/`INT_DOT_X_CHUNK` = 24 blocks; Q4 also stores 8·Σx)
  into shared memory, in one `uint` array with the final-sum lanes (never live together). On the Intel UHD more than ≈ 8 KB of shared memory per
  workgroup drops the speed sharply (fewer resident workgroups): keep kernels under it. Same bits (chunks a multiple of 4, `const` assert);
  `graph_test`'s `Kind::Wide` (50-block width) is the case that exercises several tiles: tiny widths missed a chunk mutation. Prefill 128 tokens:
  1.7B Q8 155 → 189, Q4 183 → 245, Qwen3.5-4B Q4 61 → 84 tok/s. A quad-swap final sum was slower (not kept).
  `rust-vulkan` v0.17.0 / `rust-llm` v0.30.0 (same day): opt-in bf16 KV cache on the Vulkan graph (`VkGraph::set_kv_precision`, `Model::set_kv_precision`;
  `KV_BF16` kernels compiled when first asked for; store = `bf16::from_f32` RNE, two a word; reads widen exactly), `GpuDecoder` refuses it (points to
  `--engine graph`); rust-llm `generate|chat|eval --kv-cache f32|bf16` (new `kv` field in the arg structs). GPU bf16 follows the CPU `Qwen3` bf16
  cache within rounding (a one-ulp k difference can cross a bf16 boundary: up to 5e-3 on a step); prompts keep token-by-token bits.
  1.7B Q8: cache 229 → 115 KB/position, decode at 2048 +4% (bf16 `ATTN_VALUES` takes two columns an invocation: one column each was slower than f32).
  `rust-vulkan` v0.18.0 (SPEC §5h P1-4, same day): `Device::set_profiling`/`take_profile` (a timestamp after every dispatch) and `examples/vk_decode_profile`
  (`SEQUENCE=1` prints one token's dispatches). 1.7B Q8 decode: Q8 matvec 92% of the GPU time (k/v with 1024 rows only ≈ 20 GB/s: 4 lane chains per row cap
  the parallelism), a dispatch + barrier ≈ 3 µs. `Recorder` now puts a barrier only before a dispatch that reads a buffer written since the last barrier or
  writes one read/written since (access from the kernels' `readonly`/`writeonly`, read by `spirv.rs`; undecorated = read + write; always in a profiled batch):
  declare kernel buffers `readonly`/`writeonly` wherever true. Inference RMSNorm on rows ≥ 512 uses 256 invocations (`rms_norm_inference`, graph and decoder
  together; training keeps 32). Decode 16.1 → 18.7 (graph), 16.45 → 19.1 tok/s (decoder); training unchanged.
  One dispatch for q|k|v and gate|up (`Q8_MULTI`) was measured the same day and dropped: no gain once barriers follow dependencies (q, k, v already
  run together). `graph_test`'s `Kind::Wide` is now 256 wide: at 64 wide a row has 2 blocks, lane chains 3–4 are empty and lane-order mutations pass.
  `rust-vulkan` v0.19.0 (same day): `Commands::flush` submits what is recorded without waiting and goes on recording (barrier scopes and the final fence
  cover earlier submissions); while a flushed batch runs, host copies of any buffer are `Error::Config` (context counter), a recorder dropped after a flush
  waits for the device, profiling makes it a no-op. Graph and decoder flush after 32, then every 128 dispatches: recording (≈ 2 ms/token, mostly Mesa,
  ≈ 3 µs a dispatch) now overlaps the GPU; 1.7B Q8 decode 18.7 → 19.2 (graph), 19.0 → 19.5 (decoder). The recorder keeps pipelines/buffers in maps.
  `rust-vulkan` v0.20.1 (2026-12-27, phone): Adreno 512 and lavapipe run all 80 tests (v0.15–v0.20 first time there), but real 1.7B Q8 graph prompts of 25+ tokens hung
  forever (24 fine): the fence signals, the first command buffer's timestamp never becomes available, `vkGetQueryPoolResults` with `WAIT_BIT` spins in the driver
  (gdb; presumably it drops a command buffer running ≳ 2 s and goes on with the next). Prompt passes now flush every `FLUSH_ROWS` (1024) / rows dispatches
  (one token still 128); timestamps are read without `WAIT` after the fence, `VK_NOT_READY` → device lost + `Error::Vulkan`; fence wait capped (`FENCE_TIMEOUT_NS`
  120 s). A dropped *middle* batch is not detected: keep batches short. Adreno prefill decoder → graph 2.1 → 2.7 tok/s (no int8 dot), decode ≈ 1.6 unchanged.
  The new flush interval is not yet measured on the Intel UHD.
  `rust-vulkan` v0.20.2 (SPEC §5h P1-5, 2026-12-27, phone): Adreno Q4 decode was bound by loads, not unpacking (`examples/vk_q4_gemv`: float sums, tiled weights,
  exponent-bit conversion and even a no-unpack diagnostic were no faster). `Q4_MATVEC` now loads each x block once as two uvec4, unpacks it to floats once and
  reuses it for 4 rows (`q4_matvec_rows`, 2 on Intel since v0.20.4) (2: slower, 8: spills, tiled: slower); same bits. 1.7B Q4 decode 1.10 → 1.74–1.77 tok/s (Q8 1.56–1.57): Q4 is now
  faster than Q8 on Adreno; the Q8 output head is ≈ 27% of a Q4 token (next target). Not yet measured on the Intel UHD.
  `rust-vulkan` v0.20.3 (same day, phone): in the tiled Q8 order a row group's next block is `groups · 64` bytes away (≈ 2.4 MB in the 151 936-row head), so every
  read hits another page. `Q8_PART_BYTES` = 16 MiB caps `Ops::q8_weights` parts (layers stay one part, the head becomes 19); same bits. `vk_q8_gemv` (`Ops 16M`
  column) 75 968 × 2048 64.6 → 48.9 ms; real 1.7B head 146 → 98 ms, decode Q4 1.78 → 1.98, Q8 1.63 → 1.78 (graph and `GpuDecoder`). Intel UHD not measured.
  Phone GPU work paused (user, 2026-12-27: «телефондағы GPU жұмысын осы жерде тоқтатайық, жақсы идея келсе тағы жасаймыз»): Adreno 1.7B ≈ 2 tok/s vs CPU
  4–5.5. Do not start more Adreno tuning unless the user brings a new idea. Left open: Q4 layers ≈ 385 ms/token (≈ 2 GB/s of 10–12), Q8 layers ≈ 3.7 GB/s.
  `rust-vulkan` v0.20.4 (2026-12-27, Fedora): v0.20.1–v0.20.3 checked on the Intel UHD (80 + 80 with lavapipe). v0.20.0 vs v0.20.3 interleaved, 1.7B graph:
  Q8 decode +2%, prefill ≤ 0.6% slower (short prompt flushes; kept for Adreno), but Q4 decode 24.5 → 22.8 tok/s: 4 rows per group starve the 1024-row k/v of
  workgroups (`vk_q4_gemv` 28 layers: 1 row 31.0, 2 rows 26.8, 4 rows 33.9 ms; a fixed-bound row loop did not help). `q4_matvec_rows(DeviceInfo)` picks 2 rows
  on Intel (vendor 0x8086), 4 elsewhere; same bits. 1.7B Q4 decode 25.3–25.6 (v0.20.0 +4.6%), Qwen3.5-4B Q4 10.2 → 10.6 tok/s. Tune per device, measure both.
- **Direction chosen (2026-12-03): `crates/rust-llm`, SPEC §5c.** Run open-weight models
  (Qwen3-0.6B → farabi-1.7b → issai/Qwen3.5-4B-Kazakh, running since v0.12.0) with a pure-Rust, std-only engine,
  later LoRA fine-tuning in Rust. The user rejects PyTorch for the future and does not
  accept "impossible" for pure-Rust, resource-efficient models: plan within Rust.


## Commands

```sh
cargo test                                   # all tests (unit + integration + doc)
cargo clippy --all-targets -- -D warnings    # must be clean
cargo doc --no-deps                          # must produce 0 warnings
cargo run -p rust-math --example tensor      # also: vector, matrix
cargo run -p rust-grad --example xor          # also: --release --example bigram
cargo run -p rust-gpt --release --example tiny_gpt
cargo run -p rust-gpt --release --bin rustgpt -- help   # train / generate / tokenize / benchmark
cargo bench -p rust-math                     # std-only bench, prints timings (also -p rust-grad)
RUST_CUDA_REQUIRED=1 cargo test -p rust-cuda  # GPU machine; elsewhere the GPU tests skip
RUST_VULKAN_REQUIRED=1 cargo test -p rust-vulkan   # Fedora iGPU; add VK_LOADER_DRIVERS_SELECT='*lvp*' for Mesa's CPU device
cargo run -p rust-vulkan --release --example vk_info      # also: vk_gemm_bench [-- --gpu-only] [M K N ...], vk_train_bench [-- --gpu-only]
cargo run -p rust-vulkan --release --bin rustgpt-vk -- help   # iGPU training and sft (Llama, AdamW), same files as rustgpt
cargo run -p rust-vulkan --release --bin rustllm-vk -- help   # rustllm generate/chat on a Vulkan GPU (Qwen3/Llama Q8)
cargo run -p rust-llm --release --bin rustllm -- bench --model M.rglm   # speed/memory (SPEC §5h); also rustllm-vk bench
cargo run -p rust-cuda --release --example gpu_info
cargo run -p rust-cuda --release --bin rustgpt-gpu -- help   # GPU training (Llama), same files as rustgpt
cargo run -p rust-cuda --release --example parallel_bench -- 2 16 1   # GPUs, batch, micro-batches per GPU
```

Run all three checks (test, clippy, doc) before reporting a milestone as done.

## Environments

The user works on two machines.

- **Termux on Android (proot).** `rustc` is Termux's (host `aarch64-linux-android`), but `cc`
  inside proot is GNU ld, which cannot find `liblog`/`libunwind`. `.cargo/config.toml` sets
  the linker to Termux clang **for the `aarch64-linux-android` target only**. Coverage cannot
  be measured here: Termux `llvm-profdata` reads profraw v10, while rustc writes v11.
- **Fedora, via `claude rc`.** i3-1115G4 (2 cores, 4 threads), 8 GB RAM, Intel UHD Graphics (TGL GT2, no NVIDIA GPU): Vulkan through
  Mesa ANV and lavapipe, `libshaderc` installed, no OpenCL/Level Zero; no passwordless `sudo`. The host target is `x86_64-unknown-linux-gnu`, so
  `.cargo/config.toml` has no effect there. Do not delete it. Rust ≥ 1.87 is needed
  (edition 2024, `is_multiple_of`; declared as `rust-version` in the workspace). If `cargo llvm-cov` is installed, use it to check SPEC's 100 % coverage goal.
- **Brev GPU machine (rented, since 2026-12-09; on 2026-12-10 a 1 × L40S, 8 CPUs, CUDA 12.6 NVRTC preinstalled).** First an A10G 24 GB (sm_86, 4 CPUs, 16 GB RAM); since G6
  **2 × NVIDIA L40S 48 GB** (sm_89, PCIe host bridge, no P2P), 24 CPUs, 141 GB RAM, driver 595, Ubuntu 22.04, Rust 1.100.
  NVRTC is not preinstalled: `sudo apt install cuda-nvrtc-13-2` (also `cuda-nsight-systems-13-2` for `nsys`).
  2026-12-15: 1 × L40S, 128 CPUs, 503 GB RAM, Ubuntu 24.04, driver 620 (CUDA 13.5). `cuda-keyring` was installed but its
  apt list was missing: restore `/etc/apt/sources.list.d/cuda-ubuntu2404-x86_64.list` (`deb [signed-by=/usr/share/keyrings/cuda-archive-keyring.gpg]
  https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/ /`), `apt install cuda-nvrtc-13-5`, then add
  `/usr/local/cuda-13.5/targets/x86_64-linux/lib` to `/etc/ld.so.conf.d/` and run `ldconfig` (no `/usr/local/cuda` link). For GPU training
  (SPEC §5d). The machine can be replaced: check `nvidia-smi`, `data/` and `models/` (empty on the L40S machine) first. On the A10G `data/` was
  rebuilt from `kkwiki-20261201` with `scripts/kkwiki_extract.py` (212M chars, not the same file as Fedora's 96.5M-char
  `kazakh_full.txt`: compare losses only within one corpus); rebuild it the same way on a new machine.

## Colab T4 (scripts/t4.sh)

Free Colab Tesla T4 driven from Fedora by `scripts/t4.sh` (verified end to end 2026-12-23). VM: T4 sm_75 15 GB, 2 CPUs, 12 GB RAM,
113 GB disk, driver 580, CUDA 13.0 NVRTC in `/usr/local/cuda` (no cargo: `build` installs rustup). bf16 mma, cp.async (sm_80+), FP8 (sm_89+)
do not run there: those skips are normal. Code goes to `/content/src`, runs to `/content/runs/NAME/{log,cmd,exit,out/}`.

Rules (user, 2026-12-23):
- Need a GPU → use `t4.sh` yourself; never ask the user to type commands. Run local `cargo check` first, then open the T4 (quota is limited).
- Anything over 10 minutes only through `bg`. Before a long training run do a 200-step trial (loss falls? tokens/s? VRAM fits?
  `--resume` works?), show the result and ask before the long run. Run `down` when the work is done.
- Never without asking: `down --force`, `halt --kill`, closing a `[?]` (foreign) session, deleting anything in `~/colab-runs`, `git push`.
- `Allocation refused` (no GPU given) → do not retry, tell the user. Never call something "working" that was not run.
- Do not run `colab repl`, `colab auth` or `colab ssh` without a command (interactive, they hang). Invent no flags: check `--help` first.
- Keep this section current (≤ 60 lines, verified facts only, no keys or tokens) whenever you learn something new about the T4.
Colab Pro (user, 2026-12-25): CPU, T4 and **L4** (`T4_GPU=L4 scripts/t4.sh up`; `colab new --gpu L4|T4|G4|A100|H100`). L4 is sm_89: bf16,
cp.async and FP8 run there (not on T4). It costs more CU per hour but may cost less in total by finishing sooner. Saving CU:
- Write and check code locally (phone: code + CPU-only build and tests; long phone jobs or GPU work → Colab). GPU only for tests and training.
- An idle GPU still burns CU: stop the session as soon as the work ends (`down`; in a notebook script `google.colab.runtime.unassign()`).
- Keep the cargo cache or built binaries in the ps.kz object storage (`aws`, endpoint `object.pscloud.io` in `~/.aws/config`, bucket
  `s3://colab-cache`), so GPU time is not spent compiling. `t4.sh` does it (2026-12-25, verified on a CPU session): `build` on a VM without
  `target/release` downloads `cache/target-release-x86_64.tar.zst` (17 MB, 3–4 s), sets mtime 1970 on files whose sha256 equals the
  cache's `target/.t4-src-sums`, so cargo rebuilds only changed crates (all fresh: 0.06 s instead of 2 min 20 s), and uploads a new cache
  when something compiled; `cache` uploads it by hand (e.g. after tests). Keep the 1970 trick: phone mtimes could otherwise hide a change.
  Keys never go to the VM (user, 2026-12-25): give it presigned URLs (botocore `generate_presigned_url`, s3v4, path style; aws CLI v1
  presigns only GET). Verified on the phone 2026-12-25: PUT/GET 200, same md5, the same PUT URL overwrites; other key, expired URL, PUT
  through a GET URL → 403. SigV4 URLs live ≤ 7 days. Phone upload ≈ 45 KB/s (3 MB in 67 s).
- Write checkpoints to that storage every 10–15 minutes: `bg` does it (`T4_S3_SEC`, default 900): hard-link snapshot of `$RUNS/NAME` (skipped while
  a `*.tmp` exists), zstd, PUT to `runs/NAME.tar.zst` (log in `$RUNS/NAME/s3.log`), again when the command ends. `bg` on a VM without the run
  restores it from there first (VM downloads directly), else from `~/colab-runs`. Verified: restored run resumed at step 16000, same loss.
  CPU `rustgpt train` ignores STOP (only `rustgpt-gpu`/`-vk` check it): `halt` cannot stop it. `T4_S3=off` disables all ps.kz use.
- Watch `nvidia-smi` (`status`): GPU utilisation under 50% → raise the batch, else the expensive GPU is wasted.
- Try a small model first; only the best variant trains long, and only after asking the user.
- L4 on 2026-12-25 (day, phone): `colab new --gpu L4` gave HTTP 503 three times (after the Terms were accepted), while T4 and CPU
  sessions were allocated at once (balance 97.07 CU): capacity, not the account. Again 503 on 2026-12-26, 2026-12-27 and 2026-12-28 (`t4.sh up` printed nothing for 3 min; `colab new --gpu L4` shows the 503). The L4 path is untested.
TPU (2026-12-27): `colab new --tpu V5E1|V6E1` only (no other TPU). V6E1 hung twice with no reply (killed after 4 and 7 min, no session left), V5E1 gave HTTP 503. 2026-12-28: V5E1 no reply in 3 min, V6E1 connection aborted (no session left). Our code cannot use the TPU chip (no CUDA/Vulkan; only XLA): the interest is the host CPU/RAM, not yet seen.

Verified commands (all from the repo root):
- `scripts/t4.sh up` (≈ 14 s) → `push` (tar of tracked + untracked non-ignored files, uncommitted changes included; only changed files are
  rewritten, ≈ 11 s) → `build` (installs rustup on a fresh VM; workspace release build 2 min 04 s; binaries `rustgpt`, `rustgpt-gpu`,
  `rustllm`, `rustgpt-vk`, `rustllm-vk`) → `run './target/release/rustgpt-gpu --help'` (cwd `/content/src`).
- `test [NAME]` = `bg NAME 'LOG_DIR=$OUT/logs RUST_CUDA_REQUIRED=1 bash scripts/colab_t4.sh'`, ≈ 6 min: env, build, `cargo test --release
  -p rust-cuda` (test build 3 min 44 s, 268 s with the tests), a 200-step f32 smoke run, bf16 refusal, STOP + `--resume` bit-identity.
  Normal result: **81 passed, 0 failed, 29 skipped** (bf16_test 1/13 skipped, fp8 4/8, model 11/3, ops 24/4, parallel 6/1, device 20,
  train 14, doc 1); smoke: device line `Tesla T4 (sm_75), precision: f32, GEMM: gemm.cu, attention: unfused`, 4L D256 T256 B16 char
  ≈ 83K tok/s, loss 5.45 → 2.05 in 200 steps (10 s). Logs: `~/colab-runs/NAME/out/logs/`.
- Corpus (`data/` is git-ignored, `push` skips it): `gzip` locally, `run 'mkdir -p /content/data'` first (upload into a missing
  directory gives `500 Server Error`), `colab upload -s t4 F.gz /content/data/F.gz </dev/null` (33 MB in 14 s; once a write timeout:
  just retry), `run 'cd /content/data && gunzip -f F.gz && md5sum F'`. The token cache lands beside it (`F.cache`, VM only).
- Training (2026-12-23, `wiki25-30m`): `bg NAME './target/release/rustgpt-gpu train --data /content/data/wiki-clean.jsonl --out $OUT/model
  --arch llama --layers 8 --embd 448 --heads 7 --block 512 --dropout 0 --tokenizer unigram --pretokenizer words --vocab-size 4096
  --batch 8 --steps 6000 --lr 1.5e-3 --min-lr 1.5e-4 --warmup 200 --seed 1 --eval-interval 500 --save-interval 1000 --log 100
  --precision f32'` (single quotes: `$OUT` expands on the VM). 23.2M params, 71.4M chars → 21.7M tokens (tokenizer ≈ 55 s on 2 CPUs),
  ≈ 13.2–14.9K tok/s, VRAM 2.4 / 15 GB, 6000 steps ≈ 32 min of GPU, val 4.62 (step 499) → 3.30 (5999) ≈ 1.00 nat/char on its own last-10% split. Each save (`train_state.bin`
  278 MB + weights 93 MB) costs ≈ 38 s: never `--save-interval 50` (rate fell to 4–9K). Corpus check runs: 4L D256 char ≈ 69–83K tok/s.
- Resume: `bg NAME './target/release/rustgpt-gpu train --resume $OUT/model --data /content/data/wiki-clean.jsonl'` (steps from the saved
  config). **Colab reclaimed the VM mid-run** (≈ 35 min after `up`; reason not shown; `watch` logs `HTTP 404 … /colab/ssh` and
  `сессия жабылған`). Recovery verified: `up` → `push` → corpus again → `build` → the same `bg NAME '... --resume ...'`; `bg` first copies
  `~/colab-runs/NAME/` back (370 MB in 4 min 19 s) and the run continued from the last synced checkpoint (step 2000) with the original
  losses bit for bit. Work after the last synced save is lost: `pull NAME` after each save when the VM time matters.
- Generation on the VM (CPU binary, same checkpoint): `run './target/release/rustgpt generate --model /content/runs/NAME/out/model --prompt
  "..." --tokens 120'` (0.2 s). `eval`/`sft`/`chat` there: untested.
- `log NAME [N]`, `pull NAME`, `status`, `down` (pulls every run, then stops; 43–51 s) verified. `watch` syncs every 10 min (verified,
  370 MB checkpoints take minutes and hold the ssh lock, so `log`/`run` wait meanwhile); it stops when the session is gone.

STOP and checkpoints: `rustgpt-gpu` checks `<--out or --resume dir>/STOP` after every step, saves `train_state.bin` + weights, removes STOP,
prints `STOP: training state saved after step N of M` and exits 0. It creates `--out` only at the first save (`--save-interval`, default 500;
0 = only at the end). `halt NAME` touches STOP in `$OUT` and in every `--out`/`--resume` path of the run's command (creating the directory),
waits ≤ 2 min, then pulls. `--save-interval N` also writes mid-run checkpoints that `watch` syncs every 10 min.

Bugs found and fixed in `t4.sh` (2026-12-23):
- `halt` put STOP only in `$OUT`; a run with `--out $OUT/model` never stopped (the directory did not exist yet). Fixed as above.
- Colab allows one `colab ssh` per runtime at a time (`HTTP 429 Already-active SSH session`): `pull` opened two (file list + rsync), so
  nothing was synced. Every ssh now goes through `flock ~/colab-runs/.ssh.lock`; even so the server sometimes frees a closed ssh late,
  so `cssh` retries a 429 (5, 10, … s; nothing ran) and `pull_run` retries rsync. Killing a `watch` leaves its `sleep` child holding
  `.NAME.watch` for ≤ 20 s (a new `watch` then says `бақылауда` and exits): wait, then restart it.
- Editing `t4.sh` while a `t4.sh` process ran (the hours-long `watch`) broke it (bash reads scripts lazily): the body is now in `{ …; exit; }`.
- `test` ran in the foreground (> 10 min rule); it is now a `bg` run. `init` no longer replaces this section. The file was not executable.
Phone (Termux, 2026-12-24): `colab` CLI and ssh work, `pkg install rsync` was needed; `up` for T4 got HTTP 503 (no GPU; do not retry).
A CPU session works the same (`colab new -s cpu`, then `T4_SESSION=cpu scripts/t4.sh push|build|run|bg|pull`): x86 Xeon 2.2 GHz, 2 threads,
AVX2+FMA, 12 GB RAM. Use it for x86 tests the phone cannot finish: `cargo test --release --workspace` there compiles 34 min, 763 passed.
The phone's link is slow (≈ 0.3–0.4 MB/s, `colab upload` of 42 MB timed out once; ssh sometimes stays at HTTP 429 for minutes).
A build cache on Drive or the phone was tried and dropped (2026-12-24; Drive needs browser approval per VM); since 2026-12-25 the cache goes to ps.kz storage (above).
- SFT on the VM (2026-12-24): `rustgpt-gpu sft` with `--replay` works (kk-25m, chat-train.jsonl + train-130m.txt: tokenising 15 + 13 s,
  13.6–15.2K tok/s). Never name an env var `RUNS` in a `bg` command: `t4.sh` exports its own `RUNS=/content/runs` (use `AB_RUNS`).
A `bg` run of 1 h 52 min (four SFT runs, 2026-12-24) finished without the VM being reclaimed. `pull`/`watch` never delete files, so a pulled
run can keep a stale mid-run `train_state.bin` that the VM already removed: judge completion by the log.
2026-12-25 (T4): uploads from the VM to ps.kz ran at 12–41 KB/s (27 MB cache 17.6 min; a 2.3 GB model would take ≈ 16 h, the user stopped
it: do not upload large data from Colab to ps.kz; regenerating on the VM is faster: HF download + `rustllm convert` ≈ 3 min, kkwiki dump +
`kkwiki_extract.py` + `rustllm index` ≈ 13 min). The CPU session earlier reached ≈ 1 MB/s. `build`/`cache` now upload the cache detached
(`/content/.t4-cache.log`); `down` waits for it ≤ 2 min.
Again 2026-12-25 evening (T4): a 32 MB presigned PUT from the VM did not finish in 10 min (< 55 KB/s). User: upload to ps.kz only when
the speed allows; at this speed it is unusable ("жарамсыз"): keep models on the VM (regenerate them), let `bg` save only small runs. HF downloads on the VM: python `huggingface_hub.snapshot_download` works.
2026-12-26 (T4, E4.3): the VM has torch 2.14.1 and transformers 5.24.1 preinstalled (reference checks run there); HF `snapshot_download` of a 7.2 GB
model took 54 s; `convert` keep/q8/q4 of 3.8B ≈ 2 min; a script uploaded with `colab upload` and run by `bg NAME 'bash /content/x.sh'` worked end to end.
2026-12-31: `colab new -s cpu8 --high-mem` gives a bigger CPU VM (8 threads, 4 cores, EPYC 7B12, 50 GB RAM): 1.7B LoRA step (≈ 735 tokens) 57 s vs 196 s on the standard CPU VM
(1 core); 4 and 8 threads equal; `eval` 141 questions 7.4 vs 34 min. `t4.sh bg` once said "session absent" for an open one: check that a run really started.
A `push` can also time out silently in a chained command (a whole run was wasted): check `ls target/release/rustllm-gpu` on the VM before `bg`.
Same day, `cargo test -p …` there: rust-gpt 168, rust-llm 221 (21 ignored), rust-asr 42 (2 ignored) passed in under 2 min. rust-vulkan on lavapipe (`apt install mesa-vulkan-drivers`): Ubuntu
24.04's `libshaderc1` (2023.8) lacks `GL_EXT_integer_dot_product` (21 tests fail to compile a kernel), so build shaderc v2025.4 from source (≈ 2 min) and put it first in `LD_LIBRARY_PATH`:
79/80. The last, `fused_fma_is_measured_and_remembered`, expected every lavapipe to fuse `fma`; Mesa 25.2.8 on this AMD CPU never does (`vk_float_probe`), so the test now accepts either there. GEMM tests follow the measured value and pass.
Untested: quota limits (two sessions ≈ 1.5 h of GPU on 2026-12-23 were allowed), `halt --kill`.

## ASR clean room (SPEC §5j, user 2026-12-28: path (б))

TinyASR (`~/ext/tinyasr`, GPL-3.0) is rebuilt without reading its maths. **Never open** its `src/` model code (`model.rs`, `zapformer.rs`,
`kernels.rs`, `fbank.rs`, `context.rs`, `text.rs`, `tinypar.rs`, `vad.rs`, `onnx.rs`, `lid/`) or the HF repo's `train/`. Allowed: the checkpoint
(`config.json`, tensor names/shapes/values, `tokens.json`, tokenizer files), running their binary as a black box (`examples/transcribe.rs`, ours),
their README, and open-licence work (icefall Zipformer2 Apache-2.0, TDT paper/NeMo Apache-2.0, papers). Record each architecture guess and how it
was confirmed in SPEC §5j.
`crates/rust-asr` (v0.1.0, S3, 2026-12-28, phone): `wav`, `fft`, `resample`, `fbank` (Kaldi; dev-dependency rust-gpt for JSON only). Fixtures:
torchaudio (`gen_fbank_fixtures.py`, run on a Colab CPU VM; ≤ 8.1e-5, its own f32 steps) and an independent numpy f64 (`gen_fbank_f64.py`,
equal to f32 rounding). The model input is 80 bins (`encoder_embed.out` width 2432 = 128·19); its other fbank settings are not known yet.
v0.2.0 (S5, 2026-12-29, phone): `weights`, `nn`, `embed`, `encoder`, `model` (`Model::encode`, segments ≤ 30 s) equal the numpy port to 4e-6 on every
module (`tests/model_test.rs`; tiny random model in the repo, the real one with `RUST_ASR_MODEL`/`RUST_ASR_FIXTURE`, `--ignored`). The formula is fixed
(RESEARCH 3.15: full context, decoder `post_mixed/ab/wavenet/out/sos_dw`, joiner × 1, durations 0..4) and close to the binary, not proven (5.2% greedy text
difference on dev-50); do not tune it on test-20 (8.1% vs the binary's 7.5%, measured once). When the numpy port changes, regenerate the fixtures.
v0.3.0 (S5 done, 2026-12-30, phone): `decoder`, `joiner`, `search` (greedy, beam; the rules of `research/gap.py`), `vocabulary`, `Model::transcribe`,
`examples/transcribe`. Dev-50: token ids equal numpy 50/50 for greedy and beam 4 (check again after any change: `transcribe MODEL kk 0,4 FILES` →
`research/dev50_ref.py report TSV`); WER 8.49% / 7.95% (binary 7.95% / 6.74%). 4 threads: RTF 0.70 (encoder 403 of 491 s; binary 0.22): S6 is next.
Extra final `"` (29 of 50, beam 4; RESEARCH 3.17): the binary never writes characters outside `config.json`'s `lang.N.own`. Dropping such tokens from the
finished text gives 33/50 texts identical to the binary (12 before), WER unchanged; forbidding them inside the search is no better, and it does not explain
the 1.2-point beam gap. v0.3.1 (same day): `Model::decode` does this (`ModelConfig::characters`, `Vocabulary::text_within`; checked on dev-50 in Rust);
`Transcript::tokens` keeps the search's ids, so compare ids, not texts, with unfiltered numpy output (`dev50_ref.py report` filters its side).
v0.4.0 / `rust-math` v0.27.0 (S6 started, 2026-12-30, phone; RESEARCH 3.18): the encoder had run on one thread whatever `RUST_ASR_THREADS` said (`blas::gemm_acc`
is serial by design: use `blas::gemm_acc_parallel`, or `gemm_acc` inside a task). Now products, heads, embed frames and element-wise loops are threaded, same bits
for any thread count (`encoder_bits_do_not_depend_on_threads`); vectorised `exp`. Dev-50, 4 threads: encoder 403 → 150.5 s, RTF greedy 0.59 → 0.225, beam 4
0.69 → 0.339, ids 50/50. Binary on the same two files: greedy 0.22 (ours 0.21), beam 4 0.25 (ours 0.32). Profile with `examples/encoder_profile` (feed-forwards ≈ 51%,
attention 25% at 4 threads).
Fedora (2026-12-31, RESEARCH 3.27, checkpoint in `models/asr/tinyasr-kk`, dev-50 in `data/asr/fleurs-kk-dev`): WER equal to the phone's, RTF f32 greedy 0.036 / beam 4 0.042
(≈ 4.7× the phone), but **Q8 is 1.25–1.4× slower than f32 on x86** (AVX2 f32 panels win; on the phone Q8 is faster): Q8 there only saves memory (365 → 198 MB).
v0.4.1 (same day; RESEARCH 3.19): the hypotheses of a beam round go through the joiner together, its 512×3104 matrix in contiguous 16-column panels (since v0.4.2 every `nn::Linear`; a
row's bits do not depend on the batch or the threads: keep `states_go_through_the_joiner_together`). Before, every hypothesis read the 6.4 MB again (80% of the search).
Dev-50 beam 4: search 87 → 25.6 s, RTF 0.254, ids 50/50; same two files as the binary, interleaved: greedy 0.204 / 0.216, beam 4 0.227 / 0.253. The encoder is ≈ 85% of
the time. Speed check (RESEARCH 3.20, `rust-math` example `quant_layers`, its layer shapes, 14 s, 4 threads): f32 1628 ms, f32 in panels 1036 (same bits), Q8 826, Q4 801:
Q8 gains only ≈ 20% over panels (and ≈ 4× less memory) and needs a WER check.
v0.4.2 (same day; RESEARCH 3.21): every `nn::Linear` is stored in panels (few rows: tasks of panels, ≥ 32 rows: tasks of 16 rows); encoder bits unchanged, ids 50/50, encoder
1.2–1.4× faster in interleaved runs. Hours of measuring throttled the phone (cpu7 `scaling_max_freq` 2208 → 1402 → 1114 MHz; the unchanged binary
ran 1.5–2.2× slower too). Log that file with every timing and compare only interleaved. Cool phone, dev-50 (3.22): encoder 116.2 s, RTF greedy 0.172, beam 4 0.196.
v0.5.0 / `rust-llm` v0.34.0 (same day): `cli` + bin `rustasr` (`--model DIR [--lang] [--beam N|--greedy] [--threads] [--times] FILE.wav...`); `rustllm asr …` runs the `rustasr` next to it
(rust-asr depends on rust-llm, so it cannot be linked in: build both). `segment::split` cuts audio > 30 s at the quietest 0.3 s between 15 and 30 s after the last cut (no VAD). 10 dev sentences
joined (139.5 s): 15/148 word errors, separately 13/148. 
v0.6.0 (same day; RESEARCH 3.23): `Model::load_with(dir, q8)` / `nn::Linear::quantized`: the encoder's linear layers in Q8 (embed, decoder, joiner stay f32; opt-in, `RUST_ASR_Q8=1`
in `examples/transcribe`; `rustllm asr`: v0.7.0). Dev-50, f32 → Q8: WER greedy 8.49 → 8.22%, beam 4 7.95 → 7.82% (1–2 words: no loss, not a gain), encoder 109 → 97 s, peak
memory 365 → 198 MB. f32 stays the numpy-exact reference.
v0.7.0 (same day; RESEARCH 3.24): `rustllm asr`/`rustasr --weights q8|f32`, default **q8** (user's choice); `Model::load` is still f32. Dev-50 through the command: texts equal
the Q8 and f32 runs of 3.23 50/50, peak memory 194 / 357 MB.
v0.8.0 (same day; RESEARCH 3.25; user: no ffmpeg, decode it ourselves): `audio::read` (by content) opens WAV and Ogg/Opus (`ogg`, `opus::{range, silk, tables}`), so `rustllm asr` takes Telegram
`.ogg` and WhatsApp `.opus`. Only SILK is decoded, straight at 16 kHz mono (hybrid's CELT starts at 8 kHz, above what the model hears); CELT-only packets are errors. Samples equal libopus 1.5.2 bit for
bit (keep `opus_test`: hashes of libopus's output), except ≈ 7 ms at bandwidth switches and ≈ 0.5 s after DTX gaps (ours: silence). `silk.rs`/`tables.rs` derive from libopus (BSD, `LICENSE-opus`; this is
not TinyASR code, so outside the clean room). 30.6 s of audio in ≈ 75 ms. The user's voice messages are in `data/audio/` (git-ignored, private: never quote them in docs).
Real voice messages (84 words, references by the user in `data/audio/*.txt`; RESEARCH 3.26): 14 word errors (Q8 = f32, beam 4), 12 of them in the 17 Russian/English words and names, 2 in
67 Kazakh words; the TinyASR binary fails on the same words (the model's limit, not ours). A user word list for the beam search was offered and declined (user, 2026-12-30: not needed). Open: CELT.
S4 research log: `crates/rust-asr/RESEARCH.md` (user, 2026-12-28: keep every finding there), numpy scripts in `crates/rust-asr/research/`
(`ASR_MODEL`, `ASR_FLEURS` env). Judge encoder hypotheses only by `eqmatch.py`'s length-controlled z (CTC, shuffle gaps are fooled).

## `unsafe` policy

- `unsafe` is allowed **only** in `crates/rust-math/src/simd.rs` (the user approved it on
  2026-12-02) and in the `pool` module of `crates/rust-math/src/parallel.rs` (approved
  2026-12-03, one block that erases a job's lifetime) and in the CUDA FFI layer of `crates/rust-cuda`
  (approved 2026-12-09: the `extern "C"` declarations and one safe wrapper module; SPEC §5d) and in the Vulkan FFI layer of
  `crates/rust-vulkan` (approved 2026-12-15: `sys.rs` and `driver.rs`; SPEC §5g) and in `crates/rust-llm/src/mmap.rs` (approved
  2026-12-28, SPEC §5h P2-5: `mmap`/`munmap`/`madvise` and typed views of the mapped file; the crate root has `#![deny(unsafe_code)]`;
  rust-math's `store::Store` stays safe). Every `unsafe` block carries a
  `// SAFETY:` comment, and all bounds are checked with `assert!` in safe code before
  entering it. Diagnostic tools that need `unsafe` (e.g. a counting `GlobalAlloc`) live
  outside the repository.
- Never add SIMD code for a target you cannot compile and run here. x86_64 (AVX2) must be
  written and tested on Fedora (`cargo test` with `simd` on, plus `tests/simd_test.rs`).
- SIMD `f32` results need not be bit-identical to the portable kernel (FMA), but they must
  be deterministic for any thread count. Thread bands are aligned to `kernels::MR` for
  this, and `simd_test.rs` checks it. `f64` always uses the portable kernel. Tests that
  need exact bits use `gemm_view_with(false, …)` or `simd::set_enabled(false)` under the
  file's mutex.

## Code conventions (rust-math)

- Containers are generic over `T: Numeric` (only `f32` and `f64` for now).
- Every fallible public function returns `rust_math::Result<T>` and never panics on bad
  input. The meaning of each error variant is in SPEC §6. Keep it consistent:
  inner-dimension mismatch → `DimensionMismatch`, incompatible shapes → `ShapeMismatch`.
- Containers are non-empty and row-major contiguous. Shapes are stored in canonical form.
- Element-wise binary ops go through `broadcast::zip_with`. New container ops are added
  with the `elementwise_ops!` macro in `src/macros.rs`; it requires `zip_with` and `map`.
- Numeric hot loops live in `src/kernels.rs` (gemm, dot) and `src/reduce.rs` (axis folds).
  Both are crate-private and work on slices; callers validate shapes and axes first.
  Float-only API is generated by `float_ops!`; per-axis methods live in `impl<T: Float>` blocks.
- `Rng`'s output stream is pinned by `tests/random_test.rs::stream_is_pinned`; never change
  the algorithm or seeding silently. Distributions validate their parameters once
  (`random::Uniform`/`Normal`), then sample without checks.
- Reduction policy: accumulate in `f64`, population variance (two-pass), NaN propagates through
  max/min, and argmax/argmin return the first NaN, otherwise the first extreme value.
- Construct containers internally with `from_buffer`/`from_parts` once invariants are
  known to hold, so they are not re-validated.
- `#![warn(missing_docs)]`: every public item needs RustDoc, including a `# Errors`
  section listing each `MathError` variant the function can return.
- Tests are integration tests in `crates/<crate>/tests/<module>_test.rs`. Cover every
  error branch with an exact `Err(MathError::…)` assertion where practical.
- Keep `README.md` (root and crate) and the roadmap table in `SPEC.md` in sync when a
  milestone lands.

## Code conventions (rust-grad)

- Ops live in `src/ops.rs` as `impl<T: Float> Var<T>` methods. The forward computes with
  `rust-math`; the backward closure has the form `|grad_out, inputs, output| -> Vec<grad_in>`.
- A backward closure must **never capture a `Var`**. Capture only constants (axis, exponent,
  shapes) and read values from the `inputs`/`output` arguments. This keeps the graph acyclic
  and lets `Node`'s iterative `Drop` work.
- Gradients of broadcast inputs go through `sum_to(grad, input_shape)`.
- Every new op needs a `gradcheck` test in `tests/ops_test.rs` (f64, ε = 1e-6, tolerance
  1e-6, inputs kept away from kinks or domain edges). Reference values for forward
  results must come from an independent computation (e.g. Python), not from memory.
- Every layer has a stateless form in `nn::functional` (gradcheck-able) and a struct that
  owns its parameters and implements `Module`. Layers validate their input shapes and
  return `MathError`s.
- Optimisers validate hyper-parameters (`InvalidArgument`), skip parameters without a
  gradient, and update through `Var::set_value`.

## Code conventions (rust-llm)

- Errors are `rust_llm::Error`: `Io`, `Format` (malformed or corrupt files, message starts
  with the path), `Config` (bad arguments, missing tensors, unsupported dtypes).
- Every file is validated completely before use: header fields, sizes, offsets, coverage.
  Never trust a size field for an allocation before checking it against the file length.
- Weight files can be larger than RAM (phone): read tensors on demand and convert in
  chunks (`convert::CHUNK_ELEMENTS`); never read a whole checkpoint into memory.
- Outputs are written to `<name>.tmp` and renamed when complete; errors remove the temp file.
- `.rglm` is versioned (v1). Changing the layout needs a version bump and a loader for v1.
- Tests build synthetic files with `tests/common/mod.rs` (`write_safetensors`, `write_raw`,
  an independent `fnv`). Real model files are not in the repo; to check a real header
  without disk space, fetch it with an HTTP range request into a sparse file (`truncate -s`).
- JSON comes from `rust_gpt::dataset::json`; `as_usize` is exact up to 2⁵³.
- Unicode tables are generated (`examples/gen_unicode_tables.rs` from the official UCD
  files); never edit `src/unicode/tables.rs` by hand. Python 3.14's `unicodedata` is also
  16.0.0 and is the independent reference (`tests/fixtures/gen_unicode_fixtures.py`).
- Tokenizer behaviour must match Hugging Face exactly. Unsupported `tokenizer.json` options
  are rejected (`Error::Config`), never approximated. References come from independent
  code: Python `re` for the pre-tokenizer, jinja2 for the chat template (venv in the
  scratchpad, not a project dependency), a classic GPT-2 BPE loop for token ids.
- Real model files stay out of the repo; their tests are `#[ignore]` and read
  `RUSTLLM_QWEN3_DIR` (`cargo test -p rust-llm --release -- --ignored`).
- User text inside prompts is encoded with `AddedTokens::AsText` (no control-token injection):
  build prompts with `ChatTemplate::encode`, never by encoding rendered text with `Recognise`.
  `AsText` still cuts out `normalized`, non-special added tokens (Qwen3.5-Kazakh's 16 000 words):
  they are vocabulary, matched on NFC text anywhere (even inside words), leftmost-longest, as
  Hugging Face does (checked against the `tokenizers` package in the scratchpad venv).
- Chat templates are recognised by the hash of their exact Jinja source; unknown ones are an
  error. A new template needs a `ChatTemplate` variant and a jinja2 fixture
  (`gen_farabi_chat.py`). Qwen3 drops old reasoning, farabi keeps it.
- `finetune` re-implements the Qwen3 forward pass as `Var` ops: when `qwen3.rs` changes, change
  it too (`finetune_test::agrees_with_inference…` catches a mismatch). Every op there needs an
  f64 gradcheck; parallel splits must be fixed sizes so bits do not depend on threads.
- A resumed fine-tuning run must stay bit-identical (`training_learns_and_resumes_exactly`).
  Any new training state or `TrainOptions` field must go into `train.json`.
- Quantisation experiments need separate calibration and test texts (different articles): a
  selection or calibration tuned on the test text flatters itself.
- `examples/kk_eval.jsonl` is a benchmark: changing a question changes the scores, so note it in
  SPEC. An answer or reject word must never appear in its own question (`eval_test` checks it),
  else echoing the question would pass.
- A limited output vocabulary sets other logits to `−∞`: samplers, the repetition and presence
  penalties and `perplexity` (skips and counts such targets) must keep handling `−∞`.
- `ChatSession` keeps `cached` equal to the tokens in the KV cache, also after errors.
- Qwen3.5's DeltaNet state cannot be cut back token by token: `KvCache::truncate` returns how
  much it kept (the last state saved after a multi-token call, or 0). Callers must feed again
  from that length. `ChatSession` feeds history and generation prompt in separate calls so the
  next turn can return to the end of the history.
- Model maths is checked against `tests/fixtures/qwen3_reference.py` (numpy, f64, its own
  safetensors reader; Qwen3, Llama and Qwen3.5). Any change to `qwen3.rs` must keep
  `qwen3_model_test`, `llama_model_test` and `qwen35_model_test` (tiny models, always run),
  `qwen3_forward_test` (real 0.6B, `RUSTLLM_QWEN3_RGLM`), `llama_forward_test` (real Llama 3.2 1B
  bf16, `RUSTLLM_LLAMA3_RGLM`) and `qwen35_forward_test` (`RUSTLLM_QWEN35_SLICE_RGLM`: the first 8
  layers in bf16 from `make_slice.py`, since 4B bf16 does not fit in 8 GB; `RUSTLLM_QWEN35_RGLM`:
  the whole model in Q8) passing. Tokenizer tests read `RUSTLLM_LLAMA3_DIR` and `RUSTLLM_QWEN35_DIR`.
- Qwen3.5 RMSNorm weights are offsets from 1 (loaded as `1 + w`), except DeltaNet's gated norm.
  LoRA and `finetune` support Qwen3 and Llama only and reject Qwen3.5 with
  `Error::Config`. Convert it with `--skip model.visual.` (the vision tower is not used).
- `Tokenizer::encode` never adds the BOS token (Llama). Whole documents (perplexity windows,
  calibration, plain `generate`, fine-tuning `text`) start with `bos_token()`; chat templates write
  it themselves. Llama's Jinja template is not in the repo (Meta's licence); it is recognised by hash.

## Code conventions (rust-cuda)

- `unsafe` only in `src/sys.rs` (C signatures, `dlopen`) and `src/driver.rs` (safe wrappers); the crate root
  has `#![deny(unsafe_code)]`. Every driver function must be sound for any argument: host memory goes to CUDA
  only as a slice with its exact byte length, handles stay inside their owning types (kept alive by `Rc`),
  and modules are loaded only from NVRTC's own output (no public "load these bytes").
- No cuBLAS/cuDNN/NCCL and no `build.rs`. Kernels are CUDA C strings compiled by NVRTC (`Device::compile`).
  NVRTC has no standard headers (no `INFINITY`, `<cmath>`): use built-ins such as `__int_as_float(0xff800000)`.
  Kernels that must match a CPU f32 result bit for bit use `__fmul_rn`/`__fadd_rn`/… (never contracted to FMA).
- Every `Ops` method validates lengths, devices and ids before launching; new ops follow suit and get a test
  against `rust-grad` in `tests/ops_test.rs`.
- Every kernel is checked against the CPU reference (`rust-math`/`rust-grad`/`rust_gpt::Gpt`). Reductions are
  deterministic (fixed splits, no `atomicAdd`), so a GPU run is reproducible bit for bit.
- GPU tests start with `let Some(dev) = device() else { return };`. On the GPU machine run them with
  `RUST_CUDA_REQUIRED=1` so a missing library fails instead of skipping.
- Multi-GPU work (`src/parallel.rs`) uses non-blocking streams ordered by events only; the model's kernels stay on the legacy default
  stream. Asynchronous copies go only through `PinnedHost`, which Rust never reads or writes. `GpuModel::backward` reports each finished
  gradient bucket (`gradient_buckets` order); a model change that writes a bucket's gradients later must update the buckets.
  `tests/parallel_test.rs` checks the replicas' sums bit for bit against one model's gradients.
- `src/model.rs` re-implements `rust_gpt::Gpt` (Llama) on the GPU: when the Llama maths in `rust-gpt`/`rust-grad`
  changes (norm, RoPE, MLP, init-independent parts), change it too; `tests/model_test.rs` compares logits, loss and
  every gradient with the CPU model and catches a mismatch.
- f32 mode stays the CPU-exact reference (model tests compare it with f64 to 2e-4); bf16 products and fused attention are checked
  with bf16 tolerances (≈ 1e-2) and against the f32 path. The fused attention's dropout mask must stay the `dropout` kernel's
  hash of `(b·h·T + i)·T + j`, so both paths drop the same entries (`bf16_with_fused_attention_matches_the_cpu_model`).
- bf16 kernels must give, on the same (already rounded) values, the f32 kernel's results rounded once (`tests/bf16_test.rs` checks the bits):
  `gemm_bf16` with an f32 C has the staged kernel's bits (only when neither is split: fused epilogues and bf16 C never split). Round with
  `bf16_rn` (`common.cu`, portable) or `cvt.rn.bf16.f32`; both equal `Bf16::from_f32`. Code that changes parameters must go through
  `parameters_and_gradients`/`set_parameter`, which mark the bf16 weight copies stale. In the fast path the `wq` entry of the bf16
  copies is the packed `[d, 3d]` matrix `wq|wk|wv` (`to_bf16_block`); `wk`/`wv` have none. Packed and separate flash attention
  must give the same bits (`packed_flash_attention_gives_the_bits_of_separate_buffers`).
- bf16 gradient exchange (`DataParallel::set_bf16_gradients`, `--grad-exchange bf16`, off by default): `send` rounds the replica's own
  gradients in place (the bucket is finished, the default stream no longer touches it) so every replica adds the same rounded terms
  in the same order. The backward callback gets `(bucket, &Ops, &mut [Buf])` for this. It gained only ≈ 1% (the exchange already
  overlaps the backward pass).
- Flash attention stays single-buffered: double-buffering K/V (Q/dO) tiles with cp.async was measured (2026-12-09) and was no faster
  (the loop is bound by mma and exp; more shared memory fits fewer blocks).
- `kernels/common.cu` is put in front of every kernel source: the dropout mask (`dropped`), SwiGLU, `rope_one` and the GEMM epilogues live
  there once. A fused epilogue must give the bits of the separate ops (`fused_epilogues_give_the_bits_of_the_separate_ops`); write adds that
  must not become FMAs with `__fadd_rn`/`__fmul_rn`. GEMM epilogues that read memory go through the staged (shared-memory, float4) path:
  per-element reads from the fragment layout made the GEMMs 50% slower. The bf16 GEMM sits at 128 registers: an extra live value (e.g. a
  block swizzle's m0/n0) spills and costs more than it gains; check `nvcc --resource-usage` on `common.cu + gemm_bf16.cu`.
- Avoid `double` in per-element kernel code: FP64 runs at 1/64 rate on A10G (double cross-entropy took 11.5 ms). Keep
  reductions in fixed-order float trees; register pressure matters (`__launch_bounds__(256, 2)` made bf16 NN GEMM 20–25% faster).
- Device errors are asynchronous: a kernel fault shows up at the next synchronising call and can make the
  context unusable for the rest of the process. Never write a test that faults on purpose.

## Code conventions (rust-vulkan)

- `unsafe` only in `src/sys.rs` (C structures, function tables, `dlopen`) and `src/driver.rs` (safe wrappers); the crate root has
  `#![deny(unsafe_code)]`. Structure layouts come from the official `vulkan_core.h` (measured with gcc) and are pinned by `const`
  size/offset assertions in `sys.rs`: add one for every new structure. `VkPhysicalDeviceLimits` is read by byte offset (`sys::limits`).
- Soundness rules (documented at the top of `driver.rs`): handles live in owning types kept alive by `Rc`; mapped memory is touched only
  by bounds-checked copies; the GPU runs only inside `Recorder::submit`, which waits; a recorder holds an `Rc` to every pipeline and
  buffer it recorded; shader modules come only from shaderc output; pipelines get the binding count and push size from the module's
  reflection, and dispatches must match them; devices are opened with `robustBufferAccess` (free on Intel: measured 2026-12-15).
- Kernels are GLSL (`src/kernels/*.comp`, `#version 450`) compiled by shaderc at run time for Vulkan 1.2. Interface: storage buffers in
  set 0 at bindings 0..n (one runtime array of 32-bit scalars/vectors each), at most one push block of 32-bit scalars. Anything else is
  an `Error::Compile` from `spirv.rs`; extend the reader (and its unit tests) before using other layouts.
- Every `Ops` method validates lengths, devices and dims before dispatching and gets a test in `tests/ops_test.rs`. Products accumulate
  with `fma` in increasing k from zero and are checked bit for bit against the `mul_add` loop; keep that order when tuning (a split-K or
  a different reduction order needs its own reference and a SPEC note).
- GPU tests start with a `device()` helper that skips on `Error::Unavailable` unless `RUST_VULKAN_REQUIRED=1`. Run them on the iGPU and
  on lavapipe (`VK_LOADER_DRIVERS_SELECT='*lvp*'`).
- Exactness on Mesa ANV (measured 2026-12-15): `+ − ×` are correctly rounded; `/`, `sqrt`, `log` are not (a few ulp), and there is no
  `shaderFloat64`. GLSL `fma` is split into mul + add and re-fused only when the product is used nowhere else and is not `precise`, so a
  `precise` fma (or one whose product is CSE'd) is *not* fused: never build rounding corrections on `fma`, and never mark GEMM
  accumulators `precise`. Qualcomm Adreno 512 never fuses GLSL `fma` (two roundings, `precise` or not): bit-exact product references
  must follow `Device::fused_fma()`. Mark CPU-exact expressions without fma `precise` (no contraction). `common.glsl`'s `exp_cpu` must stay an
  operation-for-operation copy of `vmath::exp_f32`. Ops tests state per op whether bits or an f64 tolerance are checked; keep that split.
- Kernel sources: `#version 450` + `common.glsl` + the kernel (`ops.rs::source`). `ops.comp` holds one kernel per `#if defined(NAME)`;
  each must use all its bindings (unused ones are removed and the reflection rejects the gap). Per-row kernels take `WG` (power of two).
- `src/model.rs` re-implements `rust_gpt::Gpt` (dense Llama) like rust-cuda's `model.rs`: when the Llama maths changes, change both;
  `tests/model_test.rs` compares logits, loss and every gradient with the CPU f64 model. With `Gemm::accumulate` the fma chain starts from
  C, so accumulated gradients are not `a + b` bit for bit; repeated steps after `zero_grad` are.
- Benchmark the iGPU alone and interleaved with the CPU (`vk_gemm_bench [--gpu-only]`): they share one power budget, so a CPU run lowers the
  GPU's clock (1024³: 489 alone, 351 interleaved).

## Code conventions (rust-gpt)

- Errors are `rust_gpt::Error`. `MathError` converts with `?`. Use `Config` for bad
  arguments or configurations, `Data` for "not enough data", and `Parse { line }` for
  malformed files.
- Every component takes `&GptConfig` and calls `validate()`. Components own their
  `Dropout`s and expose `set_training`.
- Model tests must keep the causality test and the finite-difference parameter-gradient
  test (`tests/model_test.rs`) passing for both `NormPosition`s and for `Architecture::Llama`.
- `weights.bin` is versioned (`RGPT`, v1; v2 = v1 + the MoE routing biases, written for MoE models only). Changing the layout or the
  `Module::parameters()` order breaks saved models: bump the version and keep a loader
  for v1. Loading validates everything before touching the model.
- Resumed training must stay **bit-identical** to an uninterrupted run
  (`tests/resume_test.rs`). Any new training state (a generator, an optimiser buffer, a
  `TrainConfig` field) must go into `TrainState`/`train_state.bin`, with a version bump.
- CLI parsing is pure (`cli::parse`) and is tested in `tests/cli_test.rs`, including an
  end-to-end train → generate run. Every new flag needs a parse test.
- Reserved keyword: `gen` cannot be used as an identifier (edition 2024).
- Never run `cargo fmt`: the code uses long lines and no rustfmt config reproduces its style.
- `[profile.test] opt-level = 2` is set in the workspace, because training tests are slow
  without it.

## Performance notes (measure, don't assume)

- On this Android/proot phone every syscall is ptrace-trapped: `thread::scope` with three
  threads costs ≈ 5 ms, a Condvar wake-up 0.5–1.4 ms, a spinning hand-over 1–40 µs. This
  is why `--threads 4` used to make the model 4× slower, and why matmul (v0.16.0) uses a
  persistent pool whose workers spin for `pool::SPIN` (10 ms) before sleeping. Never put a
  futex (contended mutex, condvar, spawn) on the per-product path. The pool has at most
  `cores - 1` workers; more spinning threads than cores only take turns.
  With the pool, 4 threads train a 4-layer D=128 model 1.9× faster on the phone
  (bit-identical weights). `DEFAULT_THREADS` is 2 since rust-math v0.21.0, after real `train`
  runs on both machines (Fedora 2026-12-05: 2 threads best, 1.1–1.4×; phone 2026-12-06:
  4 threads best, 1.6–2.7×, 2 threads 1.1–1.6×).
- The phone (Kryo 260, 4 big + 4 little cores) schedules a single thread on a big core;
  the little cores are 2× slower. `available_parallelism()` reports 6 or 8 there,
  varying between runs.
- The phone swaps under memory pressure, which makes timings drift between runs. Compare
  A/B **within one process** (or in back-to-back runs), never against numbers from earlier.
- Android's allocator (scudo) is slow, so a `Tensor::new` costs about 1.4 µs for tiny
  tensors. Avoid needless `Shape::dims()` Vecs in hot paths (use `with_dims`) and
  needless clones. Profile generation with `--example profile_generation`.
- A failed link from out-of-memory can leave a corrupt test binary that segfaults even
  on `--list`. Delete it under `target/debug/deps` and rebuild. If release links run out
  of memory, use
  `CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16`.
- Profile before optimising: `cargo run -p rust-gpt --release --example profile_ops`.
  Run one warm-up first, because the first measurements are about 2× slow until the CPU
  clocks up, which once led to a wrong "no speed-up" conclusion.
- Benchmark A vs B **interleaved** in one process (A, B, A, B, …; take the best). Sequential
  "A then B" measurements are skewed by CPU frequency changes, and this once made
  `matmul_nt` look 30% slower when it was equal.
- `kernels::edge` keeps a contiguous slice fast path for `b.cs == 1`. One-row products
  (every generation step) run entirely in `edge`, and losing that path made generation
  2.7× slower.
- The **portable** gemm micro-kernel (`rust-math/src/kernels.rs`) must stay bit-identical
  to the naive `i-p-j` loop (unit test `bit_identical_to_naive_for_all_edge_cases`). Keep
  the per-element accumulation order when changing it. B panels are always packed
  (except for one-tile-row products) to avoid L1 conflict misses from power-of-two strides.
- Fused ops (`softmax`, `log_softmax`, `Var::layer_norm`) are tested against unfused
  references (the general-axis path, `layer_norm_reference`). Keep those references.
- Tests that change `parallel::set_num_threads` must hold the file's `SETTING` mutex
  and restore `DEFAULT_THREADS`.

- When the model's maths changes (a new op, a different LayerNorm, a different attention),
  update `src/decoder.rs` in the same change: it re-implements the forward pass on
  slices. The decoder tests catch a mismatch.

- On Fedora (i3-1115G4, 2 cores) AVX2 made 256³ 17× faster than SSE2, but gemm was still
  ≈ 58% of training samples at D=128 (gdb sampling, before v0.14.0). `--threads 2` helps only large models (D=256: 1.35×) and slows small ones.
- One-row products on x86 use `simd::row_product`, which streams rows of `B`. Plain 1×16
  tiles were *slower* than the portable loop at 1×1024×1024 (0.83×). Keep it.
  Since v0.23.0 aarch64 has one too (4 rows of `B` at a time; 16 rows was 5× slower): the 1×16 strips
  ran at ≈ 0.2 GMAC/s on a wide `lm_head` (each step a new page). `blas::row_product` (used by `Decoder`)
  splits one-row products with k·n ≥ 2¹⁵ into 16-aligned column blocks across threads (same bits).
  Phone, Nano decoder, 4 threads: V 4096 5.6–7.2 → 4.4 ms/token, V 16384 11.7–14.3 → 6.1. Generation is now
  bound by reading the f32 weights (≈ 6.3 GB/s at 4 threads, ≈ 3.3 at 1).
- `bf16` weights (rust-math v0.24.0, rust-gpt v0.18.0): `Decoder::with_bf16_weights` stores every linear layer's weight
  as bf16 (embeddings, norms, biases stay `T`), `rustgpt generate|chat|eval --weights bf16` (eval rounds in place with
  `round_linear_weights_to_bf16`). The bf16 product must keep the bits of `row_product` on the widened matrix (tests in
  `parallel_test`, `decoder_test`); when the decoder's linear layers change, update `with_bf16_weights` and
  `round_linear_weights_to_bf16` together. aarch64 (NEON) and x86_64 (AVX2, v0.24.1) have a bf16 kernel; elsewhere tiles are widened
  on the stack. Fedora, 2 threads: L8 46M 9.3 → 6.5 ms/token, 23M 5.0 → 3.6, same text as the old bf16 path.
  Phone, Nano: 4 threads 5.0–5.3 → 3.0 ms/token, 1 thread 9.3 → 5.3; Kazakh val nats/char unchanged (1.5520/1.5614).
  The decoder's attention runs one head per task on threads once 2·(pos+1)·d ≥ 2¹⁴ (`MIN_PARALLEL_ATTENTION`); each head
  has its own scratch in `heads`, so bits do not depend on the thread count (`threaded_attention_keeps_the_bits`).
  Phone, Nano bf16, 4 threads: mean 2.32 → 2.01 ms/token (3.04 → 2.48 in the phone's slow state). Phone timings jump
  between two states run to run: compare variants interleaved, several times.
  `Decoder::with_bf16_cache` / `--kv-cache bf16` stores K/V as bf16 (rounded once on store): Nano speed only −3.5% at 4 threads
  (attention is bound by the scalar dot chain, not by reading the 3 MB cache), val nats/char unchanged. `eval --kv-cache f32|bf16`
  scores through the decoder (`eval::DecoderScorer`, ≈ 6× slower than the batched forward pass, same result).
- Ragged columns (`n % 16`) use padded tiles for full tile rows only. The bottom `m % MR`
  rows must always use `edge`: a thread's last band may consist of them alone, so any
  rule that depends on the band's `m` would make results depend on the thread count.

- `vmath::exp_f32` must stay free of FMA: its bits are pinned by a hash for all targets. Code
  that needs `Var::gelu`/`softmax` bits on slices must use `gelu_slice`/`exp_slice`. Avoid
  results that underflow (subnormals cost a microcode assist: it made masked softmax 2× slower).

- `rustgpt benchmark` on glibc is dominated by page faults (heap trimmed on every graph
  drop), and changes of allocation pattern move it either way. Compare real `train` runs
  (user time), or set `MALLOC_TRIM_THRESHOLD_` and `MALLOC_MMAP_THRESHOLD_` very high.
- The phone ran v0.13.0–v0.15.0 on 2026-12-03: `cargo test`, clippy and doc are clean.
  `profile_ops` (warm): matmul 33M MAC 10.0 ms, gelu [4,128,512] 4.45 ms, softmax
  [4,4,128,128] 4.78 ms, bwd matmul 30.3 ms, bwd softmax 8.0 ms.
- Weight init (Tiny Shakespeare, nanoGPT's baby-GPT config, full val): Xavier 1.790,
  GPT-2 init (N(0, 0.02), residual proj /√(2L)) 1.878, lm_head-only N(0, 0.02) 1.802.
  The high initial loss (5.2 vs ln 65 = 4.17) is harmless; keep Xavier unless a new
  measurement says otherwise.
- Quantised dot products must stay bit-identical between NEON, AVX2 and portable code: exact
  integer block sums, then `lane[k % 4] += sum · (sa · sb)` without FMA, then
  `(l0 + l1) + (l2 + l3)` (`quant_test::simd_and_portable_give_identical_bits`).
- Q4 hurts Kazakh far more than English (PPL +25% vs +5.6% on Qwen3-0.6B): measure
  Kazakh perplexity before recommending a lower-bit format.
- Generation on the phone is memory-bound with 4 threads (≈ 5.5 GB/s of weights read per
  second; a pure 4-thread read reaches 5.7 GB/s). Faster kernels only help 1–2 threads.
- Training step profile on the phone (4 layers, D=128, T=64, B=16, V=1024, 1 thread):
  forward 35%, backward 59%, AdamW 3%, clip 1%, graph drop 2%. The allocator takes < 7%
  (≈ 8000 allocations per step); gemm ≈ 65%.

- `Matrix::transpose` (no hot path uses it; matmul takes strided views) uses 16×16 tiles since
  v0.20.1. A/B with `--example transpose_tiles` (2026-12-06), reused buffer, 512×768: Fedora
  tile 32 2.18, 16 0.70, 8 0.75 ns/element; phone 7.13, 3.23, 4.19 (500×700 too: 6.81 → 3.35).
  On the phone a fresh 1.5 MB buffer costs 385 page faults (≈ 3 µs each, ≈ 2.8 ns/element; scudo
  returns large blocks to the system), half of `transpose`'s 5.4 ns; glibc on Fedora has none.

- Automatic mode (`--threads 0`) measures the single-thread MAC rate in its calibration (v0.20.2;
  it was a fixed 2.0, while Fedora AVX2 does ≈ 41). Fedora still picks 1 thread there (1.3× < 2×).
- `kernels::dot`/`gemm_acc` accumulate in `T`. Checked 2026-12-06 (n ≤ 131 072, uniform ±1): error
  ≈ 2e-8 of Σ|x·y| on average, at most 1.1e-7, far below bf16/Q8 weight error; no need for `f64`.

## Known open items

- Performance: on the phone, a 4-layer D=64 GPT forward + backward pass at B=4, T=32
  takes about 100 ms. Through `rustgpt benchmark` (2026-12-03, v0.5.1), a 2-layer model
  with D=64 and T=64 reaches about 5000 tokens/s for training and 12–13k tokens/s for
  decoder generation. 4 layers, D=128: about 975 tokens/s training, 1400 tokens/s
  generation. `--threads 4` was 4× slower there (240 tokens/s) before the v0.16.0 pool, which made it 1.9× faster. Single-threaded gemm and the per-op tensor allocations dominate.
  Two threads by default since v0.21.0; see the performance notes.
