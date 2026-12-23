import pytest

import riven


def test_list_presets_matches_builders():
    presets = riven.hardware.list_presets()
    assert "superconducting_transmon" in presets
    assert "trapped_ion" in presets


def test_build_and_summarize_superconducting():
    profile = riven.hardware.build_profile("superconducting_transmon", size=2, cols=3)
    summary = riven.hardware.summarize(profile)
    assert summary.num_qubits == 6
    assert summary.t1_us > 0
    assert "cx" in summary.gate_durations_ns
    d = summary.to_dict()
    assert d["name"] == summary.name


def test_unknown_preset_raises():
    with pytest.raises(ValueError):
        riven.hardware.build_profile("not_a_real_preset")


def test_all_presets_build_and_summarize():
    for preset in riven.hardware.list_presets():
        profile = riven.hardware.build_profile(preset, size=3)
        summary = riven.hardware.summarize(profile)
        expected_qubits = 9 if preset == "superconducting_transmon" else 3
        assert summary.num_qubits == expected_qubits
        assert 0.0 < summary.measurement_fidelity <= 1.0


def test_build_noise_config_defaults_are_off():
    noise = riven.hardware.build_noise_config()
    summary = riven.hardware.summarize_noise(noise)
    assert summary.idle_decay is False
    assert summary.leakage_prob_per_gate == 0.0
    assert summary.correlated_error_groups == []


def test_build_noise_config_sets_requested_fields():
    noise = riven.hardware.build_noise_config(leakage_prob_per_gate=0.3, correlated_error_groups=[([0, 1], 0.1)])
    summary = riven.hardware.summarize_noise(noise)
    assert summary.leakage_prob_per_gate == 0.3
    assert summary.correlated_error_groups == [([0, 1], 0.1)]
    d = summary.to_dict()
    assert d["leakage_prob_per_gate"] == 0.3


def test_build_noise_config_rejects_unknown_field():
    with pytest.raises(ValueError):
        riven.hardware.build_noise_config(not_a_real_field=1.0)


def test_build_noise_config_fidelity_flags_round_trip_and_run():
    noise = riven.hardware.build_noise_config(
        gate_fidelity_errors=True,
        readout_errors=True,
        reset_errors=True,
        thermal_excitation=True,
    )
    summary = riven.hardware.summarize_noise(noise)
    assert summary.gate_fidelity_errors is True
    assert summary.readout_errors is True
    assert summary.reset_errors is True
    assert summary.thermal_excitation is True
    d = summary.to_dict()
    assert d["gate_fidelity_errors"] is True
    assert d["readout_errors"] is True
    assert d["reset_errors"] is True
    assert d["thermal_excitation"] is True

    device = riven.hardware.build_profile("superconducting_transmon", size=5, cols=1)
    pts = riven.experiments.run_code_sweep_with_noise(
        "bit_flip", [0.01], device, noise, trials_per_point=50, seed=7
    )
    assert len(pts) == 1
    assert 0.0 <= pts[0].logical_error_rate <= 1.0
