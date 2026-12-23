"""Tests for the JSON-lines bridge used by the Iced dashboard (iced-gui/)."""

from __future__ import annotations

import io
import json

import pytest

from riven import gui_bridge


def call(op: str, **args):
    response = gui_bridge.handle({"id": 7, "op": op, "args": args})
    assert response["id"] == 7
    return response


def test_choices_lists_codes_decoders_and_presets():
    result = call("choices")["result"]
    assert "surface" in result["codes"]
    assert "union_find" in result["decoders"]
    assert result["presets"]
    assert set(result["status"]) == {"cpp_core", "rust_core"}


def test_repetition_sweep_returns_one_point_per_step():
    result = call("repetition_sweep", p_min=0.01, p_max=0.3, steps=3, trials=200, seed=1)["result"]
    assert [round(p["physical_error_rate"], 4) for p in result["points"]][0] == 0.01
    assert len(result["points"]) == 3


@pytest.mark.parametrize("args", [{"p_min": 0.3, "p_max": 0.1}, {"p_min": 0.0, "p_max": 0.1}])
def test_repetition_sweep_rejects_bad_ranges(args):
    response = call("repetition_sweep", steps=3, trials=100, seed=0, **args)
    assert response["ok"] is False
    assert "p min" in response["error"]


def test_surface_trials_include_geometry_and_timeline():
    single = call("surface_trial", distance=3, p=0.05, seed=1, decoder="mwpm")["result"]
    assert single["rounds"] == 1
    assert single["num_measurement_blips"] is None
    assert single["lattice"]["num_data"] == 9
    multi = call("surface_trial", distance=3, p=0.05, seed=1, decoder="union_find", rounds=3)["result"]
    assert multi["rounds"] == 3
    assert len(multi["x_defect_history"]) == 3


def test_bloch_replays_gates_in_the_dense_core():
    result = call("bloch", gates=["H"])["result"]
    assert result["vector"] == pytest.approx([1.0, 0.0, 0.0], abs=1e-9)
    assert call("bloch", gates=["nope"])["ok"] is False


def test_hardware_and_circuit_payloads_are_plain_json():
    profile = call("hardware_profile", preset="trapped_ion", size=4)["result"]
    assert profile["num_qubits"] == 4
    diagram = call("circuit_diagram", code="bit_flip", distance=3, decoder="union_find")["result"]
    assert diagram["instructions"] and all(isinstance(q, list) for _, q in diagram["instructions"])
    json.dumps(profile)
    json.dumps(diagram)


def test_unknown_op_and_serve_loop(monkeypatch):
    assert call("nope")["error"] == "unknown op 'nope'"
    stdin = io.StringIO('{"id": 1, "op": "bloch", "args": {}}\nnot json\n')
    stdout = io.StringIO()
    monkeypatch.setattr("sys.stdin", stdin)
    monkeypatch.setattr("sys.stdout", stdout)
    assert gui_bridge.serve() == 0
    first, second = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert first["ok"] is True
    assert second["ok"] is False and "invalid JSON" in second["error"]


def test_non_finite_values_become_null():
    assert gui_bridge._finite({"a": [float("nan"), 1.0, float("inf")]}) == {"a": [None, 1.0, None]}


def test_gui_bridge_dispatches_plugin_decoder():
    import riven

    try:
        @riven.plugins.register_decoder("bridge_noop_decoder")
        def bridge_noop(_defects):
            return []

        choices = call("choices")["result"]
        assert "bridge_noop_decoder" in choices["decoders"]

        res = call("surface_trial", distance=3, p=0.0, seed=1, decoder="bridge_noop_decoder")["result"]
        assert res["rounds"] == 1
        assert res["logical_error"] is False
        assert res["lattice"]["num_data"] == 9
    finally:
        riven.plugins.unregister_decoder("bridge_noop_decoder")


def test_noise_sweep_reports_noise_the_basis_cannot_show():
    args = dict(
        preset="superconducting_transmon", code="surface", distance=3, decoder="mwpm", trials=200, seed=1,
        idle_decay=False, leakage=0.0, coherent=0.5, crosstalk=0.0, cosmic_ray=0.0,
    )
    z = call("noise_sweep", **args)["result"]
    assert "coherent_over_rotation_rad" in z["warnings"][0]
    x = call("noise_sweep", basis="x", **args)["result"]
    assert x["warnings"] == []
    assert x["points"][0]["logical_error_rate"] > z["points"][0]["logical_error_rate"]


def test_mwpm_trial_at_the_largest_gui_distance():
    trial = call("surface_trial", distance=9, p=0.3, seed=1, decoder="mwpm", rounds=2)
    assert trial["ok"] and trial["result"]["num_x_defects"] > 12


def test_bridge_reports_intervals_and_the_decoder_that_ran(monkeypatch, tmp_path):
    point = call("repetition_sweep", p_min=0.001, p_max=0.3, steps=2, trials=100, seed=1)["result"]["points"][0]
    assert point["logical_failures"] == 0 and point["ci_low"] == 0.0 < point["ci_high"]

    trial = dict(distance=3, p=0.0, seed=1)
    bp = "belief_propagation"
    assert call("surface_trial", decoder=bp, **trial)["result"]["decoder_used"] == bp
    assert call("surface_trial", decoder=bp, rounds=2, **trial)["result"]["decoder_used"].startswith("union_find")
    assert call("surface_trial", decoder="mwpm", rounds=2, **trial)["result"]["decoder_used"] == "mwpm"

    bench = dict(codes=["bit_flip", "surface"], p=0.1, trials=200, seed=1, distance=3)
    result = call("benchmark", decoder=bp, **bench)["result"]
    assert all(r["ci_low"] < r["logical_error_rate"] < r["ci_high"] for r in result["results"])
    assert "of 200 belief_propagation trials" in result["notes"][0]
    assert call("benchmark", decoder="mwpm", **bench)["result"]["notes"] == []

    import riven

    with riven.history.ExperimentHistory(tmp_path / "history.db") as history:
        monkeypatch.setattr(riven.history, "default_history", lambda: history)
        riven.experiments.run_batch([riven.experiments.ExperimentConfig("surface", [0.1], 50, decoder=bp)], history=history)
        row = call("history")["result"]["rows"][0]
        assert row["ci_low"] < row["logical_error_rate"] < row["ci_high"]
        assert row["union_find_trials"] > 0
