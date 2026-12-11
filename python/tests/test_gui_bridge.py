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
