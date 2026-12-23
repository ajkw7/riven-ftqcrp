import tempfile
import warnings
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


def test_sweeps_report_when_union_find_ran_instead_of_belief_propagation():
    single = riven.experiments.run_code_sweep("surface", [0.0, 0.08], 300, seed=7, decoder="belief_propagation")
    assert single[0].union_find_trials == 0
    assert 0 < single[1].union_find_trials < 300
    assert riven.experiments.union_find_note(single[:1]) is None
    assert f"in {single[1].union_find_trials} of 600" in riven.experiments.union_find_note(single)
    many = riven.experiments.run_surface_multiround_sweep(3, 2, [0.05], 300, seed=7, decoder="belief_propagation")
    assert many[0].union_find_trials == 300 and "UnionFind" in many[0].code
    assert riven.experiments.run_code_sweep("surface", [0.08], 300, decoder="mwpm")[0].union_find_trials is None


def test_plot_shows_intervals_and_bounds_rates_without_failures():
    def point(p, failures):
        return riven.experiments.GenericThresholdPoint("surface_d3_BeliefPropagation", p, 1000, failures, failures / 1000, None, 5)

    ax = riven.viz.plot_threshold_curve([point(0.01, 0), point(0.1, 50)]).axes[0]
    bars, = [c for c in ax.containers]
    (_, low), (_, high) = bars.lines[2][0].get_segments()[0]
    assert (low, high) == pytest.approx(riven.report.wilson_confidence_interval(50, 1000))
    bound, = [line for line in ax.lines if "no failures" in str(line.get_label())]
    assert bound.get_ydata()[0] == pytest.approx(riven.report.wilson_confidence_interval(0, 1000)[1])
    assert "10 of 2000" in ax.figure.texts[0].get_text()


def test_leakage_reset_lowers_the_error_rate():
    rates = []
    for reset in (0.0, 0.5, 1.0):
        device, noise = _noise_setup(leakage_prob_per_gate=0.01, leakage_reset_prob_per_round=reset)
        point = riven.experiments.run_code_sweep_with_noise("bit_flip", [0.0], device, noise, 20_000, seed=2)[0]
        rates.append(point.logical_error_rate)
    assert rates[0] > rates[1] > rates[2]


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


def _noise_setup(distance=3, **noise):
    device = riven.hardware.build_profile("superconducting_transmon", size=2 * distance**2 - 1, cols=1)
    return device, riven.hardware.build_noise_config(**noise)


@pytest.mark.parametrize("code", riven.experiments.X_BASIS_CODES)
def test_x_basis_shows_noise_that_z_basis_warns_about(code):
    device, noise = _noise_setup(coherent_over_rotation_rad=0.5)
    run = lambda **kw: riven.experiments.run_code_sweep_with_noise(code, [0.0], device, noise, 400, **kw)[0]  # noqa: E731
    with pytest.warns(UserWarning, match="only cause Z errors.*use basis='x'"):
        assert run().logical_failures == 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        x = run(basis="x")
    assert x.logical_error_rate > 0.05
    assert x.code.endswith("_x_basis")


def test_x_basis_is_refused_where_it_does_not_exist():
    device, noise = _noise_setup()
    for code in ("shor9", "phase_flip"):
        with pytest.raises(ValueError, match="basis 'x' is available for"):
            riven.experiments.run_code_sweep_with_noise(code, [0.0], device, noise, 10, basis="x")
    with pytest.raises(ValueError, match="unknown basis"):
        riven.experiments.run_code_sweep_with_noise("surface", [0.0], device, noise, 10, basis="y")
    with pytest.raises(ValueError, match="basis"):
        riven.experiments.run_batch([riven.experiments.ExperimentConfig("surface", [0.1], basis="x")], persist=False)


def test_distance_suppresses_readout_errors():
    rates = []
    for distance in (3, 5):
        device, noise = _noise_setup(distance, readout_errors=True)
        misread = 1 - device.measurement_fidelity
        point = riven.experiments.run_code_sweep_with_noise(
            "surface", [0.0], device, noise, 20_000, seed=1, distance=distance, decoder="mwpm"
        )[0]
        rates.append(point.logical_error_rate)
    assert rates[0] < 0.5 * misread
    assert rates[1] < rates[0]


def test_mwpm_works_at_distance_7():
    point = riven.experiments.run_code_sweep("surface", [0.2], 50, seed=1, distance=7, decoder="mwpm")[0]
    assert 0 < point.logical_error_rate < 1


def test_bad_input_raises_an_ordinary_exception():
    device, noise = _noise_setup(correlated_error_groups=[([99], 1.0)])
    with pytest.raises(ValueError, match="qubit 99"):
        riven.experiments.run_code_sweep_with_noise("surface", [0.0], device, noise, 10)


def test_noisy_multiround_sweep_matches_the_rust_api():
    # The counts are pinned in riven-experiments, `seeded_results_shared_with_the_python_tests`.
    device = riven.hardware.build_profile("superconducting_transmon", size=17, cols=1)
    noise = riven.hardware.build_noise_config(coherent_over_rotation_rad=0.1, readout_errors=True)
    run = lambda basis, **kw: riven.experiments.run_surface_multiround_sweep_with_noise(  # noqa: E731
        3, 2, [0.02, 0.05], device, noise, 400, seed=7, decoder="mwpm", basis=basis, **kw
    )
    x = run("x")
    with pytest.warns(UserWarning, match="only cause Z errors"):
        z = run("z")
    assert x[0].code == "surface_d3_Mwpm_r2_x_basis"
    assert ([p.logical_failures for p in z], [p.logical_failures for p in x]) == ([11, 40], [24, 65])


def test_noisy_multiround_sweep_rejects_bad_arguments():
    device = riven.hardware.build_profile("superconducting_transmon", size=17, cols=1)
    quiet = riven.hardware.build_noise_config()
    run = riven.experiments.run_surface_multiround_sweep_with_noise
    outside = riven.hardware.build_noise_config(correlated_error_groups=[([17], 0.1)])
    for args, kw in [
        ((1, 2, [0.1], device, quiet), {}),
        ((5, 2, [0.1], device, quiet), {}),
        ((3, 0, [0.1], device, quiet), {}),
        ((3, 2, [1.1], device, quiet), {}),
        ((3, 2, [float("nan")], device, quiet), {}),
        ((3, 2, [0.1], device, outside), {}),
        ((3, 2, [0.1], device, quiet, 0), {}),
        ((3, 2, [0.1], device, quiet, 10), {"decoder": "guess"}),
        ((3, 2, [0.1], device, quiet, 10), {"basis": "y"}),
    ]:
        with pytest.raises(ValueError):
            run(*args, **kw)
    for bad in ({"leakage_prob_per_gate": 1.5}, {"drift_sigma_per_us": -1.0}, {"coherent_over_rotation_rad": float("inf")}):
        with pytest.raises(ValueError):
            riven.hardware.build_noise_config(**bad)
