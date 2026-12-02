# CLAUDE.md

Guidance for Claude Code in this repository. Read `SPEC.md` first: it holds the goal,
the roadmap and the design rules. This file covers how to work here.

## Communication

- The user writes in **Kazakh**. Reply in Kazakh. Code identifiers and RustDoc are in English.
- **The user commits by themselves.** Do not run `git commit`/`git push`. At the end of a
  milestone, give a short commit message (2–3 lines) for them to copy.

## Project in one paragraph

RustGPT: a GPT written from scratch in Rust, **std only**. Never add ML or math crates
(`ndarray`, `nalgebra`, `tch`, `burn`, `candle`, …) and never add any external dependency,
including `criterion`. Cargo workspace layout: `crates/rust-math`, `crates/rust-grad` and
`crates/rust-gpt`. Each crate has its own version. The work proceeds in milestones that the user defines. Implement
what the current milestone asks for and nothing from later milestones. For example,
v0.1.0 deliberately had no arithmetic.

## Current status

- `rust-math` v0.5.0 is done (v0.5.0 adds the multi-threaded `parallel` module,
  single-threaded by default): the data model, element-wise ops with broadcasting,
  dot/matmul (including batched), transpose/permute/reshape/broadcast_to, the `Float` trait,
  reductions, exp/ln/sqrt/powf/tanh/abs, a deterministic `Rng` with initialisers, and
  concat/stack/narrow/split/chunk.
- `rust-grad` v0.4.0 is done (stages 2–5, plus `set_grad`, `clip_grad_norm` and `no_grad`): autograd `Var` + `gradcheck`; nn (`Module`,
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
- The proposed next work is fused ops, a SIMD gemm, and measuring `--threads 0` on Fedora
  (SPEC §5b). Confirm the direction with the user before starting.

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
```

Run all three checks (test, clippy, doc) before reporting a milestone as done.

## Environments

The user works on two machines.

- **Termux on Android (proot).** `rustc` is Termux's (host `aarch64-linux-android`), but `cc`
  inside proot is GNU ld, which cannot find `liblog`/`libunwind`. `.cargo/config.toml` sets
  the linker to Termux clang **for the `aarch64-linux-android` target only**. Coverage cannot
  be measured here: Termux `llvm-profdata` reads profraw v10, while rustc writes v11.
- **Fedora, via `claude rc`.** The host target is `x86_64-unknown-linux-gnu`, so
  `.cargo/config.toml` has no effect there. Do not delete it. Rust ≥ 1.87 is needed
  (edition 2024, `is_multiple_of`; declared as `rust-version` in the workspace). If `cargo llvm-cov` is installed, use it to check SPEC's 100 % coverage goal.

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

## Code conventions (rust-gpt)

- Errors are `rust_gpt::Error`. `MathError` converts with `?`. Use `Config` for bad
  arguments or configurations, `Data` for "not enough data", and `Parse { line }` for
  malformed files.
- Every component takes `&GptConfig` and calls `validate()`. Components own their
  `Dropout`s and expose `set_training`.
- Model tests must keep the causality test and the finite-difference parameter-gradient
  test (`tests/model_test.rs`) passing for both `NormPosition`s.
- `weights.bin` is versioned (`RGPT`, v1). Changing the layout or the
  `Module::parameters()` order breaks saved models: bump the version and keep a loader
  for v1. Loading validates everything before touching the model.
- CLI parsing is pure (`cli::parse`) and is tested in `tests/cli_test.rs`, including an
  end-to-end train → generate run. Every new flag needs a parse test.
- Reserved keyword: `gen` cannot be used as an identifier (edition 2024).
- `[profile.test] opt-level = 2` is set in the workspace, because training tests are slow
  without it.

## Performance notes (measure, don't assume)

- On this Android/proot phone, threads make the model **slower** even when isolated
  matmuls get faster. Spawning a thread costs about 0.5 ms, and every syscall is
  ptrace-trapped. `available_parallelism()` is cached for this reason. Keep
  `DEFAULT_THREADS = 1` unless an end-to-end model benchmark (`rustgpt benchmark`)
  shows a real gain.
- The phone swaps under memory pressure, which makes timings drift between runs. Compare
  A/B **within one process** (or in back-to-back runs), never against numbers from earlier.
- A failed link from out-of-memory can leave a corrupt test binary that segfaults even
  on `--list`. Delete it under `target/debug/deps` and rebuild. If release links run out
  of memory, use
  `CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16`.
- Tests that change `parallel::set_num_threads` must hold the file's `SETTING` mutex
  and restore `DEFAULT_THREADS`.

## Known open items

- `Matrix::transpose` costs about 10 ns per element on the phone even though it is tiled.
  The cause has not been investigated.
- Performance: on the phone, a 4-layer D=64 GPT forward + backward pass at B=4, T=32
  takes about 100 ms. Through `rustgpt benchmark`, a 2-layer model with D=64 and T=64
  reaches about 2000 tokens/s for training and about 350 tokens/s for generation. Single-threaded gemm and the per-op tensor allocations dominate.
  Single-threaded by default; see the performance notes.
- `kernels::dot`/`gemm_acc` accumulate in `T`, while the reductions accumulate in `f64`.
  This is fine for now; revisit it if long `f32` dot products turn out to be inaccurate.
