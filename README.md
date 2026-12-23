# Riven - FTQCRP

Quantum error correction simulator and experiment toolkit: C++/Eigen dense simulator (`riven_cpp`), Rust stabilizer/QEC/decoder crates (`riven_rust`), Python CLI (`riven`), and Iced desktop GUI. See [docs/ROADMAP.md](docs/ROADMAP.md).

## Requirements

CMake, a C++17 compiler, Rust (`cargo`), and [`uv`](https://docs.astral.sh/uv/), which installs Python and the Python packages.

## Quick start

```powershell
pwsh scripts/build.ps1          # Release build + C++/Rust tests (POSIX: scripts/build.sh)
uv run --project python python/examples/repetition_code_demo.py
uv run --project python cargo run --manifest-path iced-gui/Cargo.toml --release
```

The build script uses the Python version in `python/.python-version`; build again after changing it. The `riven` CLI runs from the same environment:

```sh
uv run --project python riven status
uv run --project python riven sweep --code bit_flip --rates 0.01,0.05,0.1 --trials 10000 --seed 42 --output results.csv --plot results.png
uv run --project python riven sweep --code surface --distance 5 --rounds 3 --format json --output surface.json
```

## Logical operations and other codes

Other codes, circuit simulation, and logical operations are in `riven.logical`:

```python
from riven import logical
logical.run_css_sweep("toric", [0.02, 0.05], size=4, decoder="bp_osd")
logical.run_logical_operation_sweep("lattice_surgery", [0.01], distance=5)
logical.estimate_resources(logical_qubits=100, t_gates=10**8)
```

`logical.AdaptiveDecoder` learns fault rates from the syndromes it decodes, starting from a model made by `logical.logical_fault_models`. `logical.inject_t` and `logical.simulate_t_injection` give the fidelity of T gates by magic-state injection. `experiments.run_surface_multiround_sweep_with_noise` runs several rounds with hardware noise.

### Circuit-level noise

Two sweeps put faults in every operation of the syndrome extraction circuit. Each Hadamard, CNOT, idle step, reset and measurement fails with the swept rate `p` (depolarizing after gates and on idle qubits, flips on reset and measurement). `CircuitNoise` sets any of these separately:

```python
logical.run_css_circuit_sweep("toric", [0.001], size=3, rounds=3)
logical.run_logical_operation_circuit_sweep("memory", [0.001], distance=5, noise=logical.CircuitNoise(idle=0.0))
```

The state before the first round and the check and logical values after the last are perfect, so the rates are for the noisy rounds alone. The CSS sweep decodes with BP+OSD, which is not a minimum-weight decoder, so failure rates can fall more slowly with distance than the code allows. The distance-3 color code cannot correct every single fault, because it is measured with bare ancillas.

## Reading the results

Logical error rates come with 95% Wilson intervals: `ci_low` and `ci_high` in the CLI output, error bars in plots and the GUI. A point without failures is plotted as its upper bound. In your own code, use `riven.report.with_confidence_intervals(points)`.

`belief_propagation` uses union-find where it does not converge, and for everything in multi-round sweeps. `union_find_trials` counts the affected trials, and the CLI, plots, and GUI say so.

Sweeps are reproducible from their seed. The seeded results pinned in the tests are the same on Windows and Linux; macOS is untested. A seeded multi-round surface-code run without hardware noise gives fewer failures than in earlier versions: the decoder used to expect misread checks at the data error rate, though none happen there. With hardware noise, the decoder estimates from the enabled noise and the device how often checks are misread and data qubits flip. Up to about a third fewer trials fail than when it used the data error rate for both. Drift and cosmic-ray bursts are not part of the estimate.

## Hardware noise

Hardware noise sweeps store a Z-basis logical bit by default. Coherent, crosstalk, cosmic-ray, and correlated-group noise only cause Z errors, which Z-basis bit-flip, surface, and Steane trials cannot show; use `basis="x"` to see them:

```python
from riven import experiments, hardware
device = hardware.build_profile("superconducting_transmon", size=17, cols=1)
noise = hardware.build_noise_config(coherent_over_rotation_rad=0.1)
experiments.run_code_sweep_with_noise("surface", [0.01], device, noise, distance=3, basis="x")
```

Per trial, there is at most one cosmic-ray burst (probability `cosmic_ray_rate_per_shot`), at the start of a random one of the trial's circuits, all equally likely (weighting by duration would be more physical). Correlated groups are drawn at the start of the trial and at every syndrome round, state preparation included, which is also when leaked qubits recover with probability `leakage_reset_prob_per_round`. A recovered qubit comes back in a random state (full depolarization), so recovery mostly helps over several rounds.

Decoder plugins run without hardware noise and refuse to be combined with it.

## Layout

- `cpp/` — `riven_cpp`
- `rust/crates/` — `riven-stabilizer`, `riven-hardware`, `riven-circuit`, `riven-qec`, `riven-decoders`, `riven-syndrome`, `riven-logical`, `riven-sim`, `riven-experiments`, `riven-pyo3`
- `python/riven/`
- `iced-gui/`

## Testing

```powershell
cd python; uv run pytest tests/ -v
cd rust; cargo test --workspace
ctest --test-dir cpp/build --output-on-failure
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
