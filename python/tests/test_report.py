import json
import tempfile
from pathlib import Path

import pytest

import riven


def test_wilson_confidence_interval_contains_point_estimate():
    lo, hi = riven.report.wilson_confidence_interval(50, 100)
    assert lo < 0.5 < hi


def test_wilson_confidence_interval_zero_trials():
    assert riven.report.wilson_confidence_interval(0, 0) == (0.0, 0.0)


def test_wilson_confidence_interval_rejects_invalid_counts():
    with pytest.raises(ValueError):
        riven.report.wilson_confidence_interval(10, 5)
    with pytest.raises(ValueError):
        riven.report.wilson_confidence_interval(-1, 5)


def test_wilson_confidence_interval_is_useful_at_the_extremes():
    for trials in (1, 100, 20_000):
        lo, hi = riven.report.wilson_confidence_interval(0, trials)
        assert lo == 0.0 and 0.0 < hi < 1.0
        assert hi == pytest.approx(1.96**2 / (trials + 1.96**2))
        assert riven.report.wilson_confidence_interval(trials, trials) == pytest.approx((1 - hi, 1.0))


def test_two_proportion_z_test_identical_rates_gives_high_p_value():
    z, p_value = riven.report.two_proportion_z_test(50, 100, 50, 100)
    assert abs(z) < 1e-9
    assert p_value > 0.9


def test_two_proportion_z_test_very_different_rates_gives_low_p_value():
    z, p_value = riven.report.two_proportion_z_test(5, 1000, 500, 1000)
    assert p_value < 0.01


def test_to_csv_and_to_json_roundtrip():
    points = riven.experiments.run_repetition_code_sweep([0.05, 0.1], trials_per_point=500, seed=6)
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "out.csv"
        json_path = Path(tmp) / "out.json"
        riven.report.to_csv(points, csv_path)
        riven.report.to_json(points, json_path)
        assert csv_path.stat().st_size > 0
        data = json.loads(json_path.read_text())
        assert len(data) == 2
        assert "logical_error_rate" in data[0]


def test_to_latex_table_produces_valid_looking_tex():
    points = riven.experiments.run_repetition_code_sweep([0.05], trials_per_point=200, seed=7)
    tex = riven.report.to_latex_table(points, caption="Test_caption 100%", label="tab:test")
    assert riven.report._latex_escape("logical_error_rate") in tex
    assert r"Test\_caption 100\%" in tex
    assert r"\begin{table}" in tex
    assert r"\end{table}" in tex


def test_threshold_study_writes_artifacts():
    with tempfile.TemporaryDirectory() as tmp:
        rows = riven.report.threshold_study([3, 5], [0.02, 0.05], trials_per_point=300, seed=8, out_dir=tmp)
        assert len(rows) == 4
        assert (Path(tmp) / "threshold_study.csv").exists()
        assert (Path(tmp) / "threshold_study.json").exists()
        assert (Path(tmp) / "threshold_study.tex").exists()
        for row in rows:
            assert row["ci_low"] <= row["logical_error_rate"] <= row["ci_high"]
