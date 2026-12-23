import math
import threading
import time

import pytest

from riven import gui_bridge, logical


@pytest.mark.parametrize(
    "code, size, n, k",
    [("rotated_surface", 3, 9, 1), ("xzzx", 3, 9, 1), ("toric", 3, 18, 2), ("color_666", 5, 19, 1), ("hypergraph_product", 3, 58, 16), ("bivariate_bicycle", 3, 72, 12)],
)
def test_code_parameters(code, size, n, k):
    info = logical.css_code_info(code, size)
    assert (info["num_qubits"], info["num_logical"]) == (n, k)


@pytest.mark.parametrize("decoder", logical.CSS_DECODERS)
def test_css_sweep_suppresses_errors(decoder):
    low, high = logical.run_css_sweep("color_666", [0.01, 0.15], 1000, decoder=decoder)
    assert low.logical_error_rate < 0.02 < high.logical_error_rate


def test_xzzx_gains_from_bias():
    css, xzzx = (logical.run_css_sweep(c, [0.15], 3000, decoder="tensor_network", bias=100.0)[0] for c in ("rotated_surface", "xzzx"))
    assert xzzx.logical_error_rate < 0.8 * css.logical_error_rate


def test_backends_are_chosen_and_agree():
    ghz = [("h", [0])] + [("cnot", [q, q + 1]) for q in range(29)] + [("measure", [q]) for q in range(30)]
    clifford = logical.simulate_circuit(30, ghz, shots=50)
    with_t = logical.simulate_circuit(30, [("t", [0]), *ghz], shots=50)
    assert (clifford["backend"], with_t["backend"]) == ("stabilizer", "mps")
    for run in (clifford, with_t):
        assert {tuple(o) for o in run["outcomes"]} == {(0,) * 30, (1,) * 30}
    assert logical.simulate_circuit(2, [("t", [0])])["backend"] == "statevector"


def test_trace_follows_a_t_gate():
    steps = logical.trace_circuit(1, [("h", [0]), ("t", [0]), ("measure", [0])])
    r = math.sqrt(0.5)
    assert [s.outcome is None for s in steps] == [True, True, True, False]
    assert steps[2].bloch[0] == pytest.approx([r, r, 0.0])


@pytest.mark.parametrize("bad", [[("frob", [0])], [("cnot", [0])], [("cnot", [0, 0])], [("h", [5])], [("measure", [0, 1])]])
def test_bad_circuits_raise(bad):
    with pytest.raises(ValueError):
        logical.simulate_circuit(2, bad)
    with pytest.raises(ValueError):
        logical.trace_circuit(2, bad)


def test_fault_report():
    report = logical.analyze_syndrome_faults("rotated_surface", 3)
    assert report["undetected_logical_faults"] == []
    assert max(f["data_weight"] for f in report["hook_errors"]) >= 2
    assert sum(report["faults_by_data_weight"].values()) == report["total_faults"]


def test_logical_operations():
    for method in ("lattice_surgery", "braiding"):
        assert logical.logical_cnot_action(method) == {"Xc": ["Xc", "Xt"], "Zc": ["Zc"], "Xt": ["Xt"], "Zt": ["Zc", "Zt"]}
    rate = {op: logical.run_logical_operation_sweep(op, [0.01], 4000)[0].logical_error_rate for op in logical.LOGICAL_OPERATIONS}
    assert 0 < rate["memory"] == rate["distributed_memory"] < min(rate["lattice_surgery"], rate["movement"])
    seam = logical.run_logical_operation_sweep("distributed_memory", [0.01], 4000, bell_error=0.1)[0]
    assert seam.logical_error_rate > rate["memory"]
    with pytest.raises(ValueError):
        logical.run_logical_operation_sweep("memory", [0.01], bell_error=0.1)


def test_magic_states_and_resources():
    assert logical.distill_15_to_1(1e-3)["output_error"] == pytest.approx(35e-9, rel=0.02)
    e = logical.estimate_resources(100, 10**8, physical_error=1e-4)
    assert (e["distance"], e["physical_qubits"]) == (13, 55_432)
    with pytest.raises(ValueError):
        logical.estimate_resources(100, 10**8, physical_error=0.02)


def test_bridge_trace_is_plain_json():
    request = {"id": 1, "op": "circuit_trace", "args": {"num_qubits": 2, "instructions": [["h", [0]], ["cnot", [0, 1]], ["measure", [1]]], "seed": 3}}
    result = gui_bridge.handle(request)["result"]
    assert len(result["steps"]) == 4 and result["steps"][-1]["outcome"] in (0, 1)
    assert result["steps"][2]["bloch"][0] == pytest.approx([0, 0, 0])
    assert not gui_bridge.handle({"op": "circuit_trace", "args": {"num_qubits": 40, "instructions": []}})["ok"]


def test_neighbouring_seeds_give_independent_sweeps():
    # The second point of seed s must not repeat the first point of seed s + 1.
    run = lambda seed: [p.logical_failures for p in logical.run_logical_operation_sweep("memory", [0.02] * 6, 5000, seed)]  # noqa: E731
    a, b = run(10), run(11)
    assert a[1:] != b[:-1]
    assert a == run(10)


def test_circuit_noise_sweeps_match_the_rust_api():
    # Pinned in riven-experiments and riven-logical (`..._shared_with_the_python_tests`).
    toric = logical.run_css_circuit_sweep("toric", [0.005, 0.02], 600, seed=5, rounds=2)
    assert [p.logical_failures for p in toric] == [74, 482]
    ops = ("memory", "lattice_surgery", "movement")
    counts = [logical.run_logical_operation_circuit_sweep(op, [0.005], 2000, seed=4)[0].logical_failures for op in ops]
    assert counts == [191, 377, 382]


def test_circuit_noise_limits():
    quiet = logical.CircuitNoise(0.0, 0.0, 0.0, 0.0, 0.0)
    assert logical.run_css_circuit_sweep("color_666", [0.1], 200, noise=quiet)[0].logical_failures == 0
    for op in logical.LOGICAL_OPERATIONS:
        assert logical.run_logical_operation_circuit_sweep(op, [0.1], 200, noise=quiet)[0].logical_failures == 0
    # Data noise alone, once, is the code-capacity model (5 standard deviations).
    n, p = 4000, 0.08
    once = logical.CircuitNoise(0.0, 0.0, 0.0, 0.0, 0.0, data=p)
    a = logical.run_css_circuit_sweep("toric", [p], n, rounds=1, noise=once)[0].logical_error_rate
    b = logical.run_css_sweep("toric", [p], n, seed=1)[0].logical_error_rate
    assert abs(a - b) < 5 * math.sqrt(2 * b * (1 - b) / n)
    # More distance helps at a low rate, and Bell errors only touch the split patch.
    d3, d5 = (logical.run_logical_operation_circuit_sweep("memory", [0.002], 20_000, distance=d)[0].logical_error_rate for d in (3, 5))
    assert d5 < 0.8 * d3
    seam = logical.run_logical_operation_circuit_sweep("distributed_memory", [0.002], 20_000, bell_error=0.05)[0]
    assert seam.logical_error_rate > 1.5 * d3


def test_adaptive_decoding_matches_the_rust_api_and_learns():
    device, _ = logical.logical_fault_models("memory", 0.05, measurement_error=0.01)
    prior, _ = logical.logical_fault_models("memory", 0.01, measurement_error=0.05)
    shots, flipped = device.sample(4000, seed=3)
    decoder = logical.AdaptiveDecoder(prior, 2000.0, 100)
    wrong = lambda guesses: sum(g != f for g, f in zip(guesses, flipped, strict=True))  # noqa: E731
    adaptive = decoder.decode_batch(shots)
    # Pinned in riven-logical, `seeded_decoding_shared_with_the_python_tests`.
    assert [wrong(logical.MatchingDecoder(prior).decode_batch(shots)), wrong(adaptive)] == [653, 475]
    one_by_one = logical.AdaptiveDecoder(prior, 2000.0, 100)
    assert [one_by_one.decode(s) for s in shots[:500]] == adaptive[:500]
    distance = lambda m: sum(abs(a[2] - b[2]) for a, b in zip(m.faults, device.faults, strict=True))  # noqa: E731
    assert distance(decoder.learned()) < 0.5 * distance(prior)


def test_circuit_level_fault_models_can_be_decoded():
    for op in logical.LOGICAL_OPERATIONS:
        for model in logical.logical_fault_models(op, 1e-3, noise=logical.CircuitNoise()):
            faults = [f for f in model.faults if f[0]]
            assert logical.MatchingDecoder(model).decode_batch([f[0] for f in faults]) == [f[1] for f in faults]


def test_t_injection():
    assert logical.inject_t(1.0, 0.3) == pytest.approx(1.0)
    assert logical.inject_t(1.0, 0.3, faulty=True, seed=1) == pytest.approx(math.cos(1.0) ** 2)
    # Pinned in riven-logical, `seeded_injection_shared_with_the_python_tests`.
    assert logical.simulate_t_injection(1.0, 0.3, 0.2, 1000, seed=5) == pytest.approx(0.869006417619391, abs=1e-12)


@pytest.mark.parametrize(
    "call",
    [
        lambda: logical.run_css_circuit_sweep("toric", [0.1], 10, rounds=0),
        lambda: logical.run_css_circuit_sweep("toric", [0.1], 10, noise=logical.CircuitNoise(idle=1.5)),
        lambda: logical.run_css_circuit_sweep("toric", [float("nan")], 10),
        lambda: logical.run_css_circuit_sweep("nope", [0.1], 10),
        lambda: logical.run_logical_operation_circuit_sweep("memory", [0.1], 10, bell_error=0.1),
        lambda: logical.run_logical_operation_circuit_sweep("nope", [0.1], 10),
        lambda: logical.logical_fault_models("memory", 0.1, measurement_error=0.1, noise=logical.CircuitNoise()),
        lambda: logical.FaultModel(2, [([0, 1, 1], False, 0.1)]),
        lambda: logical.FaultModel(2, [([2], False, 0.1)]),
        lambda: logical.FaultModel(2, [([1, 1], False, 0.1)]),
        lambda: logical.FaultModel(2, [([1], False, -0.1)]),
        lambda: logical.FaultModel(1, [([0], False, 0.1)]).sample(0),
        lambda: logical.AdaptiveDecoder(logical.FaultModel(1, []), 0.5),
        lambda: logical.AdaptiveDecoder(logical.FaultModel(1, []), refresh=0),
        lambda: logical.AdaptiveDecoder(logical.FaultModel(1, [])).decode([1]),
        lambda: logical.MatchingDecoder(logical.FaultModel(2, [])).decode_batch([[0], [0, 0]]),
        lambda: logical.inject_t(float("inf"), 0.0),
        lambda: logical.simulate_t_injection(1.0, 0.0, 1.5),
        lambda: logical.simulate_t_injection(1.0, 0.0, 0.5, trials=0),
    ],
)
def test_bad_arguments_raise_value_errors(call):
    with pytest.raises(ValueError):
        call()


def test_long_runs_release_the_gil():
    ticks = []
    stop = threading.Event()

    def tick():
        while not stop.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0.005)

    thread = threading.Thread(target=tick)
    thread.start()
    start = time.perf_counter()
    logical.run_logical_operation_circuit_sweep("memory", [0.005], 200_000, distance=5)
    end = time.perf_counter()
    stop.set()
    thread.join()
    # With the GIL held, the thread could only run before and after the call.
    assert sum(start + 0.01 < t < end - 0.01 for t in ticks) > 3
