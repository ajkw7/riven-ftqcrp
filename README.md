# Riven - FTQCRP

Quantum error correction simulator and experiment toolkit: C++/Eigen dense simulator (`riven_cpp`), Rust stabilizer/QEC/decoder crates (`riven_rust`), Python CLI (`riven`), and Iced desktop GUI. See [docs/ROADMAP.md](docs/ROADMAP.md).

Requires CMake, a C++17 compiler, Rust (`cargo`), Python 3.10+, `pybind11`, `numpy`, `matplotlib`, and `scipy`.

```powershell
pwsh scripts/build.ps1          # Release build + C++/Rust tests (POSIX: scripts/build.sh)
cd python; python examples/repetition_code_demo.py
cargo run --manifest-path iced-gui/Cargo.toml --release
cd python; python -m pytest tests/ -v
cd rust; cargo test --workspace
ctest --test-dir cpp/build --output-on-failure
```

Install editable (`pip install -e python`) for the `riven` CLI:

```sh
riven status
riven sweep --code bit_flip --rates 0.01,0.05,0.1 --trials 10000 --seed 42 --output results.csv --plot results.png
riven sweep --code surface --distance 5 --rounds 3 --format json --output surface.json
```

Layout: `cpp/` (`riven_cpp`), `rust/crates/` (`riven-stabilizer`, `riven-hardware`, `riven-circuit`, `riven-qec`, `riven-decoders`, `riven-syndrome`, `riven-experiments`, `riven-pyo3`), `python/riven/`, `iced-gui/`.

Not implemented: Bacon-Shor, color, qLDPC, toric/XZZX codes; tensor-network/neural/RL decoders; MPS simulation.
