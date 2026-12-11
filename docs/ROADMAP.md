# Roadmap

Implementation status across core modules, desktop UI, and planned extensions (`Done` | `Partial` | `Planned`).

## Core Modules

| # | Module | Status | Notes |
| --- | --- | --- | --- |
| 1 | Quantum State Simulator | Partial | Exact state vector and density matrix with full gate set, measurement, partial trace, fidelity, and purity (`cpp/`). Missing: tensor-network / MPS backend for larger pure-state circuits. |
| 2 | Noise Simulation Engine | Done | Kraus channels (bit/phase/bit-phase flip, depolarizing, amplitude/phase damping, thermal relaxation, readout error, leakage, coherent over-rotation, ZZ crosstalk, drift, cosmic-ray bursts) in `cpp/src/noise.cpp`, wrapped by `riven.dense_noise.DenseNoiseContext`. Pauli-twirled scheduling-driven noise engine in `rust/crates/riven-circuit/src/noise.rs`, wired end-to-end through `riven_experiments`, PyO3, `riven.hardware`, and the UI. |
| 3 | QEC Code Library | Partial | 3-qubit bit-flip and phase-flip repetition codes, Shor-9, Steane `[[7,1,3]]`, and distance-`d` rotated surface code (`rust/crates/riven-qec`). Missing: Bacon-Shor (requires interleaved multi-round Aliferis-Cross gauge tracking), toric/XZZX surface variants, color codes, hypergraph-product, and qLDPC codes. |
| 4 | Syndrome Extraction Engine | Partial | Single- and multi-round syndrome extraction, Tanner graph (`StabilizerGraph`), temporal detection-event filtering (`SyndromeTimeline`), and space-time decoding graph (`SurfaceCodeLattice::space_time_decoding_graph`). Missing: fault-propagation analysis. |
| 5 | Decoder Framework | Partial | `MajorityVoteDecoder3`, `LookupTableDecoder`, exact `MwpmDecoder` (bitmask DP, capped at 24 matching nodes), `UnionFindDecoder` (Delfosse-Nickerson cluster growth), and `belief_propagation_decode` over `ParityCheckMatrix` with `UnionFind` fallback on non-convergence. Tensor-network and neural/RL decoders remain `Decoder` trait extension points. |
| 6 | Logical Qubit Layer | Done | `LogicalQubit` trait and `run_logical_trial` (`rust/crates/riven-qec/src/logical_qubit.rs`) implemented for `BitFlipCode`, `PhaseFlipCode`, `ShorCode`, `SteaneCode`, and `SurfaceCode`. |
| 7 | Fault-Tolerant Circuit Simulator | Done | Backend-agnostic `Circuit`/`Instruction` IR, greedy list scheduler (`schedule.rs`) with idle-window and crosstalk detection, and `execute_on_tableau` (`noise.rs`) with fast-path bypass when noise is disabled. |
| 8 | Threshold Experiment Framework | Done | Seeded, parallel Monte Carlo sweeps (`run_code_sweep`, `run_code_sweep_with_noise`, `run_surface_distance_sweep`, `run_surface_multiround_sweep`) exposed to Python via `riven.experiments`. |
| 9 | Hardware Models | Done | `DeviceProfile` (`rust/crates/riven-hardware`) with gate durations, T1/T2, fidelities, connectivity, native gates, and pulse timing presets for superconducting transmon, trapped-ion, neutral-atom, spin-qubit, and photonic devices. |
| 10 | Visualization System | Partial | Threshold curve plotting (`riven.viz`), surface-code lattice view with syndrome-timeline scrubber and matched-pair edge overlay, 3D Bloch sphere, hardware connectivity graph, benchmark dashboard, read-only circuit diagram, and SQLite run-history viewer (`iced-gui/`, 7 tabs). Missing: interactive circuit editor and gate-by-gate circuit animation. |
| 11 | Benchmarking Suite | Done | `riven.benchmark` (runtime, Python allocation peak, logical error rate, static hardware preset comparison, coarse threshold crossing heuristic) and `riven.qabs` (combinatorial optimization suite comparing classical baselines against QAOA and simulated quantum annealing). |
| 12 | Experiment Manager | Done | Heterogeneous batch execution (`riven.experiments.run_batch`), SQLite persistence (`riven.history.ExperimentHistory`), Wilson confidence intervals, two-proportion z-tests, and CSV/JSON/LaTeX/PDF/HDF5/Parquet export (`riven.report`). |

## Desktop UI (`iced-gui/`)

7-tab Rust/Iced desktop application. It talks to the Python package through `riven gui-bridge` (`python/riven/gui_bridge.py`), a persistent JSON-lines process; `ui/app.py` remains as a launcher for it.

- **Repetition Code**: threshold sweep plot and table for the 3-qubit bit-flip code.
- **Surface Code Lab**: rotated surface-code lattice viewer, single- and multi-round trials, syndrome-timeline scrubber, and matched-pair decoder overlay.
- **Bloch Sphere**: interactive single-qubit gate buttons over `riven_cpp.StateVector`.
- **Hardware Profiles**: device preset loader, connectivity graph, and noise-aware sweep runner.
- **Benchmark Dashboard**: multi-code runtime, peak Python memory, and logical error rate comparison.
- **Circuit Diagram**: column-scheduled gate diagram rendered from `riven.experiments.circuit_diagram`.
- **Report / History**: SQLite run-history browser (`riven.history`) with code filtering and CSV/JSON export.

## Planned Extensions

Magic state distillation, lattice surgery, logical qubit movement, braiding, defect-based computation, adaptive decoding, distributed logical qubits, and algorithm resource estimation.

## Known Technical Limitations

- **Uniform decoding-graph weights**: `SurfaceCodeLattice::decoding_graph` and `space_time_decoding_graph` assign weight `1.0` to all spatial, boundary, and temporal edges rather than log-likelihood weights `ln((1-p)/p)`.
- **Device fidelity fields**: `DeviceProfile` `gate_fidelities`, `measurement_fidelity`, `reset_fidelity`, `frequency_ghz`, and `temperature_mk` are stored for hardware summaries and benchmarks, not injected as separate per-gate or readout errors in `riven-circuit`.
- **Python `plugins` registry**: `riven.plugins` provides decorator and entry-point registration for custom decoders, codes, and noise models, but `riven.experiments` and the dashboard bridge (`riven.gui_bridge`) currently dispatch over the built-in Rust enums.
- **Threshold estimation**: `riven.benchmark.estimate_threshold` uses a simple smallest-vs-largest-distance crossing heuristic rather than finite-size-scaling curve fitting.

## Next Priorities

1. **Bacon-Shor `[[9,1,3]]`**: implement interleaved multi-round gauge tracking (Aliferis-Cross) to reconstruct stabilizers across rounds without quantum back-action contamination.
2. **Additional QEC codes**: toric/XZZX surface-code variants, color codes, and hypergraph-product/qLDPC codes.
3. **Additional decoders**: tensor-network and learned (neural/RL) decoders implementing `riven_decoders::Decoder`.
4. **Tensor-network / MPS backend**: pure-state MPS simulator and automatic backend dispatch (state vector vs stabilizer vs MPS).
5. **Logical computing**: magic state injection/distillation, lattice surgery, and fault-tolerant resource estimation on top of `LogicalQubit`.
