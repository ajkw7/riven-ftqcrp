import tempfile
from pathlib import Path

import pytest

import riven


def test_run_repetition_code_sweep_returns_threshold_points():
    points = riven.experiments.run_repetition_code_sweep([0.05, 0.1], trials_per_point=1000, seed=1)
    assert len(points) == 2
    for pt in points:
        assert 0.0 <= pt.logical_error_rate <= 1.0
        assert pt.trials == 1000


def test_plot_threshold_curve_saves_a_file():
    points = riven.experiments.run_repetition_code_sweep([0.05, 0.1, 0.2], trials_per_point=2000, seed=2)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "threshold.png"
        riven.viz.plot_threshold_curve(points, save_path=out)
        assert out.exists()
        assert out.stat().st_size > 0


def test_status_reports_both_cores():
    s = riven.status()
    assert "cpp_core" in s
    assert "rust_core" in s


@pytest.mark.parametrize("code", riven.experiments.CODE_CHOICES)
def test_run_code_sweep_covers_every_code(code):
    points = riven.experiments.run_code_sweep(code, [0.05], trials_per_point=200, seed=3, distance=3)
    assert len(points) == 1
    assert 0.0 <= points[0].logical_error_rate <= 1.0
    assert points[0].code  # every code kind reports a non-empty label


def test_run_code_sweep_with_noise_matches_default_at_zero_noise():
    device = riven.hardware.build_profile("superconducting_transmon", size=1, cols=5)
    noise = riven.hardware.build_noise_config()
    with_noise = riven.experiments.run_code_sweep_with_noise(
        "bit_flip", [0.05], device, noise, trials_per_point=300, seed=5
    )
    plain = riven.experiments.run_code_sweep("bit_flip", [0.05], trials_per_point=300, seed=5)
    assert len(with_noise) == 1
    assert with_noise[0].logical_failures == plain[0].logical_failures


def test_run_code_sweep_with_noise_leakage_raises_error_rate():
    device = riven.hardware.build_profile("superconducting_transmon", size=1, cols=5)
    quiet = riven.hardware.build_noise_config()
    noisy = riven.hardware.build_noise_config(leakage_prob_per_gate=0.5)
    quiet_rate = riven.experiments.run_code_sweep_with_noise(
        "bit_flip", [0.0], device, quiet, trials_per_point=500, seed=6
    )[0].logical_error_rate
    noisy_rate = riven.experiments.run_code_sweep_with_noise(
        "bit_flip", [0.0], device, noisy, trials_per_point=500, seed=6
    )[0].logical_error_rate
    assert noisy_rate > quiet_rate


def test_run_code_sweep_belief_propagation_decoder():
    points = riven.experiments.run_code_sweep(
        "surface", [0.02], trials_per_point=500, seed=7, distance=3, decoder="belief_propagation"
    )
    assert len(points) == 1
    assert 0.0 <= points[0].logical_error_rate <= 1.0


@pytest.mark.parametrize("code", riven.experiments.CODE_CHOICES)
def test_circuit_diagram_covers_every_code(code):
    diagram = riven.experiments.circuit_diagram(code, distance=3, decoder="mwpm")
    assert diagram.num_qubits > 0
    assert len(diagram.instructions) > 0
    for label, qubits in diagram.instructions:
        assert isinstance(label, str)
        assert all(0 <= q < diagram.num_qubits for q in qubits)


def test_circuit_diagram_is_deterministic():
    a = riven.experiments.circuit_diagram("steane7")
    b = riven.experiments.circuit_diagram("steane7")
    assert a.instructions == b.instructions


def test_run_surface_distance_sweep_multiple_distances():
    points = riven.experiments.run_surface_distance_sweep([3, 5], [0.01, 0.02], trials_per_point=300, seed=4)
    assert len(points) == 4
    codes = {p.code for p in points}
    assert any("surface_d3" in c for c in codes)
    assert any("surface_d5" in c for c in codes)
