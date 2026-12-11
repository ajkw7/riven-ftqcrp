# Power of 10 Coding Standards

Guidelines adapted from Gerard Holzmann's [The Power of Ten: Rules for Developing Safety-Critical Code](https://spinroot.com/gerard/pdf/P10.pdf) for the Rust and C++ simulation cores. Because this is a research simulator rather than embedded flight software, rules are categorized below as applied as written, adapted, or intentionally omitted.

## Applied as Written

- **Rule 1 (No recursion)**: All core algorithms are iterative. `DecodingGraph` union-find `find` in `rust/crates/riven-decoders/src/graph.rs` uses two bounded iterative passes for path compression, and `combinations` in `rust/crates/riven-decoders/src/lib.rs` uses an iterative lexicographic generator.
- **Rule 2 (Fixed loop bounds)**: Every loop in the Rust and C++ cores iterates over a slice/range length or has an explicit upper bound (`n + 1` rounds in `union_find_decode_with_pairs`, `total` steps in `mwpm_decode_with_pairs`, `defects.len()` in `greedy_match_decode_with_pairs`, `max_iters` in `belief_propagation_decode`).
- **Rule 9 (Restrict pointer use)**: Zero `unsafe` blocks and zero raw pointer arithmetic in the Rust workspace. C++ numerical code uses Eigen value/reference types via `pybind11`.

## Adapted

- **Rule 4 (Short functions)**: Functions in the Rust core are decomposed into single-purpose helpers (~60 lines or fewer), separating circuit construction, scheduling, noise injection, syndrome extraction, and decoding.
- **Rule 5 (Assertion density)**: Preconditions and invariants are checked with `assert!` in Rust and exceptions in C++ (bounds checks, probability ranges `[0, 1]`, NaN-safe comparisons, Kraus completeness `sum K^+ K == I`, duplicate-qubit rejection, and `DeviceProfile` dimensions).
- **Rule 7 (Validate parameters and return values)**: Rust `Result` types and PyO3 `PyResult` boundaries validate inputs (probabilities, positive counts, lattice distances `>= 2`, known codes/decoders) and return structured errors rather than panicking across FFI. UI worker threads catch exceptions and surface them in the UI log.
- **Rule 10 (Clean compilation and static analysis)**: The Rust workspace compiles cleanly with `cargo clippy --workspace --all-targets -- -W clippy::all`; the C++ core enables `/W4` (MSVC) and `-Wall -Wextra` (GCC/Clang).

## Intentionally Omitted

- **Rule 3 (No dynamic allocation after init)**: Not applied. Tableau sizes, lattice dimensions, decoding graphs, and sweep buffers depend on user-supplied qubit counts and code distances at runtime.
- **Rule 6 (Minimal variable scope)**: Enforced idiomatically via small helper functions and Rust ownership/borrowing rules rather than a separate lint pass.
- **Rule 8 (Restrict preprocessor use)**: Rust has no preprocessor; C++ preprocessor usage is limited to `#pragma once` include guards and the `CHECK` / `CHECK_THROWS` test macros in `cpp/tests/test_core.cpp`.
