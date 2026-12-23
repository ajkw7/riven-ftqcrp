import pytest

import riven


def test_benchmark_code_reports_timing_and_memory():
    result = riven.benchmark.benchmark_code("bit_flip", p=0.1, trials=500, seed=1)
    assert result.runtime_seconds >= 0.0
    assert result.peak_memory_bytes >= 0
    assert 0.0 <= result.logical_error_rate <= 1.0


def test_compare_codes_covers_all_requested():
    results = riven.benchmark.compare_codes(["bit_flip", "phase_flip"], p=0.1, trials=300, seed=2)
    assert len(results) == 2
    assert {r.label for r in results} == {"bit_flip", "phase_flip"}


def test_compare_decoders_covers_distance_x_decoder_grid():
    results = riven.benchmark.compare_decoders([3], p=0.05, trials=300, seed=3)
    assert len(results) == len(riven.experiments.DECODER_CHOICES)


def test_compare_hardware_returns_rows_per_preset():
    rows = riven.benchmark.compare_hardware(["trapped_ion", "spin_qubit"], size=3)
    assert len(rows) == 2
    for row in rows:
        assert row["avg_gate_fidelity"] > 0


def test_estimate_threshold_requires_multiple_distances():
    with pytest.raises(ValueError):
        riven.benchmark.estimate_threshold([3], [0.01])


def test_estimate_threshold_runs_without_error():
    result = riven.benchmark.estimate_threshold([3, 5], [0.01, 0.05, 0.15], trials_per_point=300, seed=5)
    assert result is None or (0.01 <= result <= 0.15)


def test_fit_threshold_fss_recovers_known_threshold():
    p_true = 0.06
    nu_true = 1.5
    points = []
    for d in (3, 5, 7):
        for p in (0.03, 0.045, 0.055, 0.065, 0.075, 0.09):
            x = (p - p_true) * (d ** (1.0 / nu_true))
            p_l = max(0.01, min(0.99, 0.25 + 0.8 * x + 0.3 * x * x))
            trials = 50_000
            points.append(
                riven.experiments.GenericThresholdPoint(
                    code=f"surface_d{d}_union_find",
                    physical_error_rate=p,
                    trials=trials,
                    logical_failures=round(p_l * trials),
                    logical_error_rate=p_l,
                    analytic_logical_error_rate=None,
                )
            )
    est = riven.benchmark.fit_threshold_fss(points)
    assert est.method == "finite_size_scaling"
    assert est.threshold == pytest.approx(p_true, abs=1e-3)
    assert est.nu == pytest.approx(nu_true, abs=0.1)


def test_fit_threshold_fss_returns_none_when_no_crossing():
    points = [
        riven.experiments.GenericThresholdPoint("surface_d3_union_find", 0.01, 1000, 100, 0.1, None),
        riven.experiments.GenericThresholdPoint("surface_d3_union_find", 0.02, 1000, 200, 0.2, None),
        riven.experiments.GenericThresholdPoint("surface_d5_union_find", 0.01, 1000, 20, 0.02, None),
        riven.experiments.GenericThresholdPoint("surface_d5_union_find", 0.02, 1000, 50, 0.05, None),
    ]
    est = riven.benchmark.fit_threshold_fss(points)
    assert est.threshold is None
    assert est.method == "none"


def _points(rates):
    return [
        riven.experiments.GenericThresholdPoint(f"surface_d{d}_union_find", p, 1000, round(r * 1000), r, None)
        for p, by_distance in rates.items()
        for d, r in zip((3, 5), by_distance)
    ]


def test_equal_failure_rates_are_not_a_threshold():
    # Nothing fails at the lowest rates, and the larger distance wins after that.
    points = _points({0.001: (0.0, 0.0), 0.002: (0.0, 0.0), 0.01: (0.02, 0.01), 0.02: (0.05, 0.03)})
    assert riven.benchmark.fit_threshold_fss(points).method == "none"
    assert riven.benchmark.fit_threshold_fss(_points({0.01: (0.0, 0.0), 0.02: (0.1, 0.2)})).method == "none"


def test_crossing_at_a_sampled_rate_is_found():
    points = _points({0.05: (0.1, 0.05), 0.08: (0.2, 0.2)})
    assert riven.benchmark.fit_threshold_fss(points).method == "none"
    by_p = {0.05: {3: 0.1, 5: 0.05}, 0.08: {3: 0.2, 5: 0.2}, 0.1: {3: 0.3, 5: 0.4}}
    assert riven.benchmark._crossing_guess(by_p, 3, 5) == pytest.approx(0.08)
    del by_p[0.08]
    assert riven.benchmark._crossing_guess(by_p, 3, 5) == pytest.approx(0.05 + 0.05 / 3)
