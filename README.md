# Riven - FTQCRP

Fault-Tolerant Quantum Computing Research Platform uniting a C++/Eigen dense simulator, a Rust stabilizer/QEC/decoder core, a Python experiment and benchmarking API, and an Iced desktop dashboard. See [docs/ROADMAP.md](docs/ROADMAP.md) for module status and [docs/POWER_OF_10.md](docs/POWER_OF_10.md) for safety-critical coding rules.

## Quick Start

Requires CMake, a C++17 compiler (MSVC on Windows, GCC/Clang on POSIX), Rust (`cargo`), Python 3.10+, `pybind11`, `numpy`, `matplotlib`, and `scipy`. The desktop dashboard uses Rust and Iced.

```powershell
pwsh scripts/build.ps1          # Release build + C++/Rust tests (POSIX: scripts/build.sh)
pwsh scripts/build.ps1 -SkipTests -Config Debug
```

Builds `riven_cpp` and `riven_rust` into `python/riven/`:

```powershell
cd python; python examples/repetition_code_demo.py   # CLI threshold sweep + plot
cargo run --manifest-path iced-gui/Cargo.toml --release # Iced desktop dashboard (second terminal)
cd python; python -m pytest tests/ -v                # Python integration tests
cd rust; cargo test --workspace                      # Rust unit tests
ctest --test-dir cpp/build --output-on-failure       # C++ smoke tests
```

The Iced dashboard starts `riven gui-bridge` (falling back to `python -m riven gui-bridge` with `python/` on `PYTHONPATH`), a long-lived JSON-lines process that keeps numpy and the native cores loaded between clicks. Install the package in editable mode (`pip install -e python`) so the `riven` command is on `PATH`. The CLI remains available directly:

```sh
riven status
riven sweep --code bit_flip --rates 0.01,0.05,0.1 --trials 10000 --seed 42 --output results.csv --plot results.png
riven sweep --code surface --distance 5 --rounds 3 --format json --output surface.json
```

You can also run it from the `python/` directory as `python -m riven`.

## Capabilities

- **Dense simulation (`riven_cpp`, Eigen + `pybind11`)**: exact `O(2^n)` state-vector and `O(4^n)` density-matrix simulation, full single- and multi-qubit gate set, partial trace, fidelity, purity, and Kraus noise channels (`bit_flip`, `phase_flip`, `bit_phase_flip`, `depolarizing`, `amplitude_damping`, `phase_damping`, `thermal_relaxation`, `readout`, `leakage`, `coherent_overrotation`, `crosstalk_zz`, `advance_drift`, `cosmic_ray`).
- **Stabilizer simulation (`riven-stabilizer`)**: bit-packed CHP Clifford tableau simulator.
- **QEC codes (`riven-qec`)**: 3-qubit bit-flip and phase-flip repetition codes, Shor-9, Steane `[[7,1,3]]`, and distance-`d` rotated surface code (lattice, X/Z stabilizers, logical operators, `LogicalQubit` trait).
- **Decoders (`riven-decoders`)**: majority-vote and lookup-table (repetition); exact minimum-weight perfect matching (bitmask DP, capped at 24 matching nodes), union-find clustering, and belief propagation over `ParityCheckMatrix` (with union-find fallback on non-convergence).
- **Hardware profiles (`riven-hardware`)**: gate durations, T1/T2, fidelities, connectivity, native gates, and pulse timing with presets for superconducting transmon, trapped-ion, neutral-atom, spin-qubit, and photonic hardware.
- **Compiler & noise (`riven-circuit`)**: backend-agnostic circuit IR, greedy list scheduler, idle-window and crosstalk detection, and chronological Pauli-twirl noise replay (`idle_decay`, `leakage`, `coherent_over_rotation`, `drift`, `correlated_error_groups`, `crosstalk`, `pulse_jitter`, `cosmic_ray`).
- **Syndrome & experiments (`riven-syndrome`, `riven-experiments`)**: stabilizer Tanner graph, multi-round `SyndromeTimeline` temporal filtering, space-time decoding graph, and seeded parallel Monte Carlo sweeps (including distance and multi-round sweeps).
- **Python & UI (`python/riven/`, `iced-gui/`)**: `experiments` (single, distance, and multi-round sweeps; `run_batch`), `dense_noise`, `hardware`, `benchmark`, `history` (SQLite), `report` (Wilson CIs, two-proportion z-test, CSV/JSON/LaTeX/PDF/HDF5/Parquet), `plugins`, `qabs` (`Knapsack01`, `MaxCut`, `TSP` across classical solvers, QAOA, and simulated quantum annealing), `viz`, and a 7-tab Iced dashboard (Repetition Code, Surface Code Lab, Bloch Sphere, Hardware Profiles, Benchmark Dashboard, Circuit Diagram, Report / History) backed by `riven.gui_bridge`.

## Limits

- **Not implemented**: Bacon-Shor, color, qLDPC/hypergraph-product, and toric/XZZX codes; tensor-network, neural, and RL decoders; tensor-network / MPS simulation backend (see [docs/ROADMAP.md](docs/ROADMAP.md)).

## Layout

- `cpp/` (`include/riven_cpp/`, `src/`, `bindings/`, `tests/`): C++ simulation core -> `riven_cpp`
- `rust/crates/`: `riven-stabilizer`, `riven-hardware`, `riven-circuit`, `riven-qec`, `riven-decoders`, `riven-syndrome`, `riven-experiments`, `riven-pyo3` -> `riven_rust`
- `python/riven/`: `__init__.py` (`riven.status()`), `dense_noise.py`, `experiments.py`, `hardware.py`, `history.py`, `benchmark.py`, `report.py`, `plugins.py`, `viz.py`, `qabs/`
- `python/examples/`, `python/tests/`, `iced-gui/`, `ui/app.py` (launcher), `scripts/build.ps1`, `scripts/build.sh`, `docs/ROADMAP.md`, `docs/POWER_OF_10.md`
