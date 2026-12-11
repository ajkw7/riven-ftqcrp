import threading

import riven
from riven.history import ExperimentHistory


def test_run_batch_covers_heterogeneous_configs(tmp_path):
    with ExperimentHistory(tmp_path / "history.db") as history:
        configs = [
            riven.experiments.ExperimentConfig(code="bit_flip", physical_error_rates=[0.05], trials_per_point=200, seed=1),
            riven.experiments.ExperimentConfig(code="steane7", physical_error_rates=[0.02], trials_per_point=200, seed=2),
            riven.experiments.ExperimentConfig(
                code="surface", physical_error_rates=[0.02], trials_per_point=200, seed=3, distance=3, decoder="mwpm"
            ),
        ]
        points = riven.experiments.run_batch(configs, history=history)
        assert len(points) == 3
        assert {p.code for p in points} == {"bit_flip_repetition", "steane_7", "surface_d3_Mwpm"}


def test_run_batch_persists_to_history(tmp_path):
    with ExperimentHistory(tmp_path / "history.db") as history:
        assert history.count() == 0
        configs = [riven.experiments.ExperimentConfig(code="bit_flip", physical_error_rates=[0.05, 0.1], trials_per_point=200, seed=4)]
        riven.experiments.run_batch(configs, history=history)
        assert history.count() == 2

        rows = history.query(code="bit_flip_repetition")
        assert len(rows) == 2
        assert all(row["code"] == "bit_flip_repetition" for row in rows)


def test_run_batch_skips_persistence_when_disabled(tmp_path):
    with ExperimentHistory(tmp_path / "history.db") as history:
        configs = [riven.experiments.ExperimentConfig(code="bit_flip", physical_error_rates=[0.05], trials_per_point=200, seed=5)]
        riven.experiments.run_batch(configs, history=history, persist=False)
        assert history.count() == 0


def test_query_filters_by_code_and_distinct_codes(tmp_path):
    with ExperimentHistory(tmp_path / "history.db") as history:
        configs = [
            riven.experiments.ExperimentConfig(code="bit_flip", physical_error_rates=[0.05], trials_per_point=200, seed=6),
            riven.experiments.ExperimentConfig(code="phase_flip", physical_error_rates=[0.05], trials_per_point=200, seed=7),
        ]
        riven.experiments.run_batch(configs, history=history)
        assert len(history.query(code="bit_flip_repetition")) == 1
        assert len(history.query(code="phase_flip_repetition")) == 1
        assert len(history.query()) == 2
        assert history.distinct_codes() == ["bit_flip_repetition", "phase_flip_repetition"]


def test_history_is_thread_safe(tmp_path):
    with ExperimentHistory(tmp_path / "history.db") as history:
        errors = []

        def worker():
            try:
                history.record_points(
                    [{"code": "bit_flip", "physical_error_rate": 0.1, "trials": 10, "logical_failures": 1, "logical_error_rate": 0.1}]
                )
            except Exception as exc:
                errors.append(exc)

        t = threading.Thread(target=worker)
        t.start()
        t.join()
        assert not errors
        assert history.count() == 1
