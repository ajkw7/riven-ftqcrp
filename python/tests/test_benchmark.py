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
    assert result is None or result in [0.01, 0.05, 0.15]
