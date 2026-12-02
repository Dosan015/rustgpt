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
including `criterion`. Cargo workspace layout: `crates/rust-math` exists; `rust-grad` and
`rust-gpt` come later. The work proceeds in milestones that the user defines. Implement
what the current milestone asks for and nothing from later milestones. For example,
v0.1.0 deliberately had no arithmetic.

## Current status

- `rust-math` v0.2.0 is done: the data model plus add/sub/mul/div with broadcasting, dot,
  matmul (including batched), transpose/permute, reshape and broadcast_to.
- The proposed next step is `rust-math` v0.3.0 (reductions and exp/ln/sqrt, see SPEC §5),
  followed by stage 2, autograd in a new `crates/rust-grad`.
  Confirm with the user before starting.

## Commands

```sh
cargo test                                   # all tests (unit + integration + doc)
cargo clippy --all-targets -- -D warnings    # must be clean
cargo doc --no-deps                          # must produce 0 warnings
cargo run -p rust-math --example tensor      # also: vector, matrix
cargo bench -p rust-math                     # std-only bench, prints timings
```

Run all three checks (test, clippy, doc) before reporting a milestone as done.

## Environments

The user works on two machines.

- **Termux on Android (proot).** `rustc` is Termux's (host `aarch64-linux-android`), but `cc`
  inside proot is GNU ld, which cannot find `liblog`/`libunwind`. `.cargo/config.toml` sets
  the linker to Termux clang **for the `aarch64-linux-android` target only**. Coverage cannot
  be measured here: Termux `llvm-profdata` reads profraw v10, while rustc writes v11.
- **Fedora, via `claude rc`.** The host target is `x86_64-unknown-linux-gnu`, so
  `.cargo/config.toml` has no effect there. Do not delete it. Rust ≥ 1.85 is needed
  (edition 2024). If `cargo llvm-cov` is installed, use it to check SPEC's 100 % coverage goal.

## Code conventions (rust-math)

- Containers are generic over `T: Numeric` (only `f32` and `f64` for now).
- Every fallible public function returns `rust_math::Result<T>` and never panics on bad
  input. The meaning of each error variant is in SPEC §6. Keep it consistent:
  inner-dimension mismatch → `DimensionMismatch`, incompatible shapes → `ShapeMismatch`.
- Containers are non-empty and row-major contiguous. Shapes are stored in canonical form.
- Element-wise binary ops go through `broadcast::zip_with`. New container ops are added
  with the `elementwise_ops!` macro in `src/macros.rs`; it requires `zip_with` and `map`.
- Numeric hot loops live in `src/kernels.rs` (crate-private) and work on slices. Callers
  validate shapes first.
- Construct containers internally with `from_buffer`/`from_parts` once invariants are
  known to hold, so they are not re-validated.
- `#![warn(missing_docs)]`: every public item needs RustDoc, including a `# Errors`
  section listing each `MathError` variant the function can return.
- Tests are integration tests in `crates/<crate>/tests/<module>_test.rs`. Cover every
  error branch with an exact `Err(MathError::…)` assertion where practical.
- Keep `README.md` (root and crate) and the roadmap table in `SPEC.md` in sync when a
  milestone lands.

## Known open items

- `Matrix::transpose` costs about 10 ns per element on the phone even though it is tiled.
  The cause has not been investigated.
- `kernels::dot`/`gemm_acc` accumulate in `T`; the pre-v0.1.0 prototype accumulated in
  `f64`. Reconsider this for long `f32` reductions in v0.3.0.
