"""JSON-lines bridge between the Rust/Iced dashboard (``iced-gui/``) and Riven.

The dashboard starts ``riven gui-bridge`` (or ``python -m riven gui-bridge``)
once and keeps it running, so numpy and the native ``riven_cpp`` /
``riven_rust`` cores are imported a single time rather than per click. Each
request is one JSON object per line on stdin::

    {"id": 1, "op": "repetition_sweep", "args": {"p_min": 0.01, ...}}

and each response is one JSON object per line on stdout::

    {"id": 1, "ok": true, "result": {...}}
    {"id": 1, "ok": false, "error": "message"}

``--once`` handles a single request and exits; the dashboard uses it to run a
second request concurrently while the persistent process is busy.

Every handler returns plain JSON data (lists, dicts, numbers, strings) so the
Rust side never needs to know about Python or native types.
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

import riven

CODE_REQUIRED_QUBITS = {"bit_flip": 5, "phase_flip": 5, "shor9": 17, "steane7": 13}
MAX_TRACE_QUBITS = 32
BLOCH_GATES = ("H", "X", "Y", "Z", "S", "Sdg", "T", "Tdg")


def surface_code_qubits(distance: int) -> int:
    return distance * distance + (distance * distance - 1)


def _geomspace(p_min: float, p_max: float, steps: int) -> list[float]:
    if not 0.0 < p_min < p_max <= 1.0:
        raise ValueError("physical p min must be > 0 and strictly less than physical p max (<= 1)")
    if steps < 2:
        raise ValueError("sweep needs at least 2 points")
    return [float(p) for p in np.geomspace(p_min, p_max, steps)]


def _positive_int(args: dict[str, Any], key: str) -> int:
    value = int(args[key])
    if value <= 0:
        raise ValueError(f"{key} must be greater than zero")
    return value


def _notes(points: Sequence[Any]) -> list[str]:
    note = riven.experiments.union_find_note(points)
    return [note] if note else []


# --- handlers ---------------------------------------------------------------


def op_choices(_args: dict[str, Any]) -> dict[str, Any]:
    return {
        "codes": riven.experiments.available_codes(),
        "decoders": riven.experiments.available_decoders(),
        "noise_models": riven.experiments.available_noise_models(),
        "presets": riven.hardware.list_presets(),
        "bloch_gates": list(BLOCH_GATES),
        "status": riven.status(),
    }


def op_repetition_sweep(args: dict[str, Any]) -> dict[str, Any]:
    ps = _geomspace(float(args["p_min"]), float(args["p_max"]), int(args["steps"]))
    points = riven.experiments.run_repetition_code_sweep(
        ps, trials_per_point=_positive_int(args, "trials"), seed=int(args["seed"])
    )
    return {"points": riven.report.with_confidence_intervals(points)}


def _surface_lattice(distance: int):
    if not 2 <= distance <= 9:
        raise ValueError("distance must be between 2 and 9")
    return riven.riven_rust.SurfaceCodeLattice(distance)


def _lattice_geometry(lattice) -> dict[str, Any]:
    return {
        "distance": lattice.distance,
        "num_data": lattice.num_data,
        "num_ancilla": lattice.num_ancilla,
        "checks": [
            {"kind": kind, "ancilla": ancilla, "data": list(data), "row": row, "col": col}
            for kind, ancilla, data, row, col in lattice.checks()
        ],
        "logical_x": list(lattice.logical_x),
        "logical_z": list(lattice.logical_z),
    }


def op_surface_lattice(args: dict[str, Any]) -> dict[str, Any]:
    return _lattice_geometry(_surface_lattice(int(args["distance"])))


def _pairs(pairs) -> list[list[int | None]]:
    return [[a, b] for a, b in pairs]


def op_surface_trial(args: dict[str, Any]) -> dict[str, Any]:
    lattice = _surface_lattice(int(args["distance"]))
    p, seed, decoder = float(args["p"]), int(args["seed"]), str(args["decoder"])
    rounds = args.get("rounds")
    if decoder not in riven.experiments.DECODER_CHOICES and decoder in riven.plugins.list_decoders():
        decoder_fn = riven.plugins.get_decoder(decoder)
        n_rounds = 1 if rounds is None else _positive_int(args, "rounds")
        res = riven.experiments._run_surface_trial_with_plugin_decoder(
            lattice, p, seed, decoder_fn, rounds=n_rounds
        )
        res["lattice"] = _lattice_geometry(lattice)
        res["decoder_used"] = decoder
        return res
    if rounds is None:
        result = lattice.run_trial(p, seed, decoder)
        total_rounds = 1
        blips = None
    else:
        result = lattice.run_multiround_trial(p, seed, _positive_int(args, "rounds"), decoder)
        total_rounds = result.rounds
        blips = result.num_measurement_blips
    decoder_used = decoder
    if result.union_find_fallback:
        # Belief propagation decodes single rounds only.
        decoder_used = f"{decoder}, with union_find where it failed" if rounds is None else f"union_find (for {decoder})"
    return {
        "decoder_used": decoder_used,
        "lattice": _lattice_geometry(lattice),
        "rounds": total_rounds,
        "logical_bit_in": int(result.logical_bit_in),
        "logical_bit_out": int(result.logical_bit_out),
        "logical_error": bool(result.logical_error),
        "num_x_defects": result.num_x_defects,
        "num_z_defects": result.num_z_defects,
        "num_measurement_blips": blips,
        "x_defect_history": [list(r) for r in result.x_defect_history],
        "z_defect_history": [list(r) for r in result.z_defect_history],
        "x_matched_pairs": _pairs(result.x_matched_pairs),
        "z_matched_pairs": _pairs(result.z_matched_pairs),
    }


def op_bloch(args: dict[str, Any]) -> dict[str, Any]:
    """Replays a gate sequence on a fresh 1-qubit state in the dense C++ core."""
    state = riven.riven_cpp.StateVector(1)
    for name in args.get("gates", []):
        if name not in BLOCH_GATES:
            raise ValueError(f"unsupported gate {name!r}")
        state.apply_gate(getattr(riven.riven_cpp.gates, name)(), [0])
    amps = np.asarray(state.amplitudes)
    a, b = complex(amps[0]), complex(amps[1])
    x = 2 * (a.conjugate() * b).real
    y = 2 * (a.conjugate() * b).imag
    z = abs(a) ** 2 - abs(b) ** 2
    theta = 2 * math.acos(min(1.0, max(-1.0, abs(a))))
    return {
        "alpha": [a.real, a.imag],
        "beta": [b.real, b.imag],
        "vector": [x, y, z],
        "theta_deg": math.degrees(theta),
    }


def op_hardware_profile(args: dict[str, Any]) -> dict[str, Any]:
    size = int(args["size"])
    if not 2 <= size <= 12:
        raise ValueError("size must be between 2 and 12")
    profile = riven.hardware.build_profile(str(args["preset"]), size=size)
    return riven.hardware.summarize(profile).to_dict()


def op_noise_sweep(args: dict[str, Any]) -> dict[str, Any]:
    code = str(args["code"])
    distance = int(args["distance"])
    if code == "surface":
        required = surface_code_qubits(distance)
    elif code in CODE_REQUIRED_QUBITS:
        required = CODE_REQUIRED_QUBITS[code]
    elif code in riven.plugins.list_codes():
        required = int(getattr(riven.plugins.get_code(code), "required_qubits", 5))
    else:
        raise ValueError(f"unknown code {code!r}")
    device = riven.hardware.build_profile(str(args["preset"]), size=required, cols=1)
    noise_model = args.get("noise_model")
    if noise_model:
        noise: Any = str(noise_model)
    else:
        noise = riven.hardware.build_noise_config(
            idle_decay=bool(args["idle_decay"]),
            leakage_prob_per_gate=float(args["leakage"]),
            coherent_over_rotation_rad=float(args["coherent"]),
            crosstalk_strength_rad=float(args["crosstalk"]),
            cosmic_ray_rate_per_shot=float(args["cosmic_ray"]),
            gate_fidelity_errors=bool(args.get("gate_fidelity_errors", False)),
            readout_errors=bool(args.get("readout_errors", False)),
            reset_errors=bool(args.get("reset_errors", False)),
            thermal_excitation=bool(args.get("thermal_excitation", False)),
        )
    ps = _geomspace(0.001, 0.2, 6)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        points = riven.experiments.run_code_sweep_with_noise(
            code, ps, device, noise,
            trials_per_point=_positive_int(args, "trials"), seed=int(args["seed"]),
            distance=distance, decoder=str(args["decoder"]), basis=str(args.get("basis", "z")),
        )
    return {
        "points": riven.report.with_confidence_intervals(points),
        "warnings": [str(w.message) for w in caught],
        "notes": _notes(points),
    }


def op_benchmark(args: dict[str, Any]) -> dict[str, Any]:
    codes = [str(c) for c in args["codes"]]
    if not codes:
        raise ValueError("select at least one code")
    results = riven.benchmark.compare_codes(
        codes, float(args["p"]), _positive_int(args, "trials"), int(args["seed"]),
        int(args["distance"]), str(args["decoder"]),
    )
    rows = riven.report.with_confidence_intervals(results)
    keys = ("label", "runtime_seconds", "peak_memory_bytes", "logical_error_rate", "ci_low", "ci_high")
    return {"results": [{key: row[key] for key in keys} for row in rows], "notes": _notes(results)}


def op_circuit_diagram(args: dict[str, Any]) -> dict[str, Any]:
    diagram = riven.experiments.circuit_diagram(str(args["code"]), int(args["distance"]), str(args["decoder"]))
    return {
        "code": diagram.code,
        "num_qubits": diagram.num_qubits,
        "instructions": [[label, list(qubits)] for label, qubits in diagram.instructions],
    }


def op_circuit_trace(args: dict[str, Any]) -> dict[str, Any]:
    """Runs an edited circuit once and reports every qubit after each gate."""
    num_qubits = _positive_int(args, "num_qubits")
    if num_qubits > MAX_TRACE_QUBITS:
        raise ValueError(f"gate-by-gate playback supports up to {MAX_TRACE_QUBITS} qubits, this circuit has {num_qubits}")
    steps = riven.logical.trace_circuit(num_qubits, args["instructions"], seed=int(args.get("seed", 0)))
    return {"steps": [asdict(s) for s in steps]}


def _history_rows(args: dict[str, Any]):
    history = riven.history.default_history()
    code = args.get("code") or None
    limit = int(args.get("limit", 200))
    if not 1 <= limit <= 10_000:
        raise ValueError("row limit must be between 1 and 10000")
    return history, riven.report.with_confidence_intervals(history.query(code=code, limit=limit))


def op_history(args: dict[str, Any]) -> dict[str, Any]:
    history, rows = _history_rows(args)
    return {
        "db_path": str(history.db_path),
        "codes": history.distinct_codes(),
        "rows": [
            {
                "recorded_at": datetime.fromtimestamp(row["recorded_at"]).strftime("%Y-%m-%d %H:%M:%S"),
                "code": row["code"],
                "physical_error_rate": row["physical_error_rate"],
                "trials": row["trials"],
                "logical_failures": row["logical_failures"],
                "logical_error_rate": row["logical_error_rate"],
                "ci_low": row["ci_low"],
                "ci_high": row["ci_high"],
                "union_find_trials": row["union_find_trials"],
            }
            for row in rows
        ],
    }


def op_history_export(args: dict[str, Any]) -> dict[str, Any]:
    _history, rows = _history_rows(args)
    if not rows:
        raise ValueError("nothing to export; the history query returned no rows")
    path = Path(str(args["path"]))
    if args["format"] == "csv":
        riven.report.to_csv(rows, path)
    elif args["format"] == "json":
        riven.report.to_json(rows, path)
    else:
        raise ValueError("format must be 'csv' or 'json'")
    return {"rows": len(rows), "path": str(path.resolve())}


HANDLERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "choices": op_choices,
    "repetition_sweep": op_repetition_sweep,
    "surface_lattice": op_surface_lattice,
    "surface_trial": op_surface_trial,
    "bloch": op_bloch,
    "hardware_profile": op_hardware_profile,
    "noise_sweep": op_noise_sweep,
    "benchmark": op_benchmark,
    "circuit_diagram": op_circuit_diagram,
    "circuit_trace": op_circuit_trace,
    "history": op_history,
    "history_export": op_history_export,
}


def handle(request: dict[str, Any]) -> dict[str, Any]:
    request_id = request.get("id")
    handler = HANDLERS.get(str(request.get("op")))
    if handler is None:
        return {"id": request_id, "ok": False, "error": f"unknown op {request.get('op')!r}"}
    try:
        return {"id": request_id, "ok": True, "result": handler(dict(request.get("args") or {}))}
    except Exception as exc:  # surfaced in the UI rather than killing the bridge
        return {"id": request_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _finite(value: Any) -> Any:
    """Replaces NaN/inf (not valid JSON) with null, recursively."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def _respond(response: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(_finite(response), default=str, allow_nan=False) + "\n")
    sys.stdout.flush()


def serve(once: bool = False) -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as exc:
            _respond({"id": None, "ok": False, "error": f"invalid JSON request: {exc}"})
        else:
            _respond(handle(request))
        if once:
            break
    return 0
