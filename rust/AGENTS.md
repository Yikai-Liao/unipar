# Working on the Rust implementation

The native Rust crate lives in `rust/unipar/` (`rust/Cargo.toml` workspace, `rust/unipar/src/` production engine, and `rust/unipar/tests/` integration suite). `rust/CLAUDE.md` is a symlink to this file; edit `rust/AGENTS.md` directly. The repository [instructions](../AGENTS.md), [shared semantics](../conformance/semantics.md), and [engine reference](../docs/design/engine.md) apply alongside the Rust rules below.

## Unipar Rust core invariants

- **Zero-dependency core & adapter-edge isolation (`rust/unipar/src/`):** core runtime modules (`rust/unipar/src/*.rs` and `rust/unipar/src/scheduler/*.rs`) must never import `tokio`, `rayon`, `rayon_core`, or Linux-only `io_uring`. Ecosystem interoperability (`tokio::io` traits, shadow handles, or Hyper adapters) stays strictly isolated under `rust/unipar/src/compat/`. Mechanically enforced by `rust-core-zero-foreign-runtimes` in [`policy.toml`](../policy.toml).
- **Isolated SIMD kernels (`rust/unipar/src/simd.rs`):** multi-accumulator SIMD reductions (`dot`, `sum`, `sum_sq`) and any `core::arch` / `std::arch` intrinsics live exclusively inside `rust/unipar/src/simd.rs`. Mechanically enforced by `rust-simd-containment` and `rust-simd-kernels-concise` in [`policy.toml`](../policy.toml).
- **Zero `Ordering::SeqCst` in scheduler queues (`rust/unipar/src/scheduler/`):** `SpmcQueue`, `AffRing`, `LifoSlot`, and `Mailbox` use `Acquire`/`Release`/`AcqRel` atomics and `Cell`-backed thread-local state without sequentially-consistent fences or overlapping `&mut` references across reentrant polls. Mechanically enforced by `rust-scheduler-zero-seqcst` in [`policy.toml`](../policy.toml).
- **Leakpocalypse (`std::mem::forget`) and I/O soundness:**
  - Non-`'static` stack-borrowing parallel compute executes through synchronous stack-anchored entry points (`compute_in_place`, `join`, `ParallelIterator`) whose `Drop` guards block until stolen subtasks exit before stack unwinding; never return `Poll::Pending` while background workers access non-`'static` stack borrows.
  - Public socket APIs obey Rust RFC 3128 I/O Safety (`OwnedFd` / `BorrowedFd<'a>` on Unix, `OwnedSocket` / `BorrowedSocket<'a>` on Windows) and readiness-based polling so dropping or forgetting an in-flight `Future` never allows the kernel to DMA into freed stack buffers.
  - Shared-memory types implement `unsafe trait ShmPod` (explicit `#[repr(C)]`, zero uninitialized padding, all-bit-patterns-valid) and resolve slices solely through lifetime-bound `&ShmContext`.

## Universal Rust engineering rules

- **Toolchain & lints:** Rust 2024 edition (`rustc 1.88+`). Compile with `#![deny(unsafe_op_in_unsafe_fn)]` and pass `cargo clippy --workspace --all-targets -- -D warnings`. Module- or crate-wide `#![allow(...)]` / `#![expect(...)]` attributes are forbidden by Foundry governance; any narrow item-level suppression must specify `reason = "..."`.
- **Every `unsafe` block states its `# Safety` / `// SAFETY:` invariant:** document pointer validity, alignment, initialization, thread ownership, and Tree Borrows non-aliasing guarantees at every `unsafe` site.

## Validation

Run from the repository root:

```sh
bun run --silent tools check
cargo test --manifest-path rust/Cargo.toml --workspace
cargo clippy --manifest-path rust/Cargo.toml --workspace --all-targets -- -D warnings
```
