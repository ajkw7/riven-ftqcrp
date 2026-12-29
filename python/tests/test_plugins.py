import pytest

import riven


def test_register_and_get_decoder():
    try:
        @riven.plugins.register_decoder("test_decoder_x")
        def my_decoder(defects):
            return list(defects)

        assert "test_decoder_x" in riven.plugins.list_decoders()
        assert riven.plugins.get_decoder("test_decoder_x") is my_decoder
    finally:
        riven.plugins.unregister_decoder("test_decoder_x")


def test_double_registration_raises():
    try:
        @riven.plugins.register_code("test_code_y")
        def my_code():
            pass

        with pytest.raises(ValueError):

            @riven.plugins.register_code("test_code_y")
            def my_code_again():
                pass
    finally:
        riven.plugins.unregister_code("test_code_y")


def test_unknown_plugin_raises_keyerror():
    with pytest.raises(KeyError):
        riven.plugins.get_noise_model("does_not_exist")


def test_register_noise_model():
    try:
        @riven.plugins.register_noise_model("test_noise_z")
        def my_noise(p):
            return p

        assert riven.plugins.get_noise_model("test_noise_z")(0.1) == 0.1
        assert "test_noise_z" in riven.plugins.list_noise_models()
    finally:
        riven.plugins.unregister_noise_model("test_noise_z")


def test_plugin_code_decoder_and_noise_dispatch_through_experiments():
    try:
        @riven.plugins.register_code("custom_toy_code")
        def toy_code(ps, trials, seed, distance=3, decoder="union_find", **_kwargs):
            return [
                {
                    "physical_error_rate": p,
                    "trials": trials,
                    "logical_failures": 0,
                    "logical_error_rate": 0.0,
                }
                for p in ps
            ]

        @riven.plugins.register_decoder("noop_custom_decoder")
        def noop_decoder(_defects):
            return []

        @riven.plugins.register_noise_model("custom_ro_noise")
        def ro_noise():
            return {"readout_errors": True}

        assert "custom_toy_code" in riven.experiments.available_codes()
        assert "noop_custom_decoder" in riven.experiments.available_decoders()
        assert "custom_ro_noise" in riven.experiments.available_noise_models()

        pts = riven.experiments.run_code_sweep("custom_toy_code", [0.01, 0.05], trials_per_point=10, seed=1)
        assert len(pts) == 2 and all(pt.logical_error_rate == 0.0 for pt in pts)

        spts = riven.experiments.run_code_sweep(
            "surface", [0.0], trials_per_point=5, seed=2, distance=3, decoder="noop_custom_decoder"
        )
        assert len(spts) == 1 and spts[0].logical_error_rate == 0.0

        device = riven.hardware.build_profile("superconducting_transmon", size=5, cols=1)
        npts = riven.experiments.run_code_sweep_with_noise(
            "bit_flip", [0.01], device, "custom_ro_noise", trials_per_point=20, seed=3
        )
        assert len(npts) == 1
    finally:
        riven.plugins.unregister_code("custom_toy_code")
        riven.plugins.unregister_decoder("noop_custom_decoder")
        riven.plugins.unregister_noise_model("custom_ro_noise")


@pytest.fixture
def noop_decoder():
    riven.plugins.register_decoder("noop_fixture")(lambda _defects: [])
    yield "noop_fixture"
    riven.plugins.unregister_decoder("noop_fixture")


def test_plugin_decoder_refuses_hardware_noise(noop_decoder):
    device = riven.hardware.build_profile("superconducting_transmon", size=17, cols=1)
    run = riven.experiments.run_code_sweep_with_noise
    noisy = riven.hardware.build_noise_config(readout_errors=True)
    with pytest.raises(ValueError, match="cannot be combined with hardware noise"):
        run("surface", [0.01], device, noisy, 5, decoder=noop_decoder)
    quiet = riven.hardware.build_noise_config()
    assert run("surface", [0.0], device, quiet, 5, decoder=noop_decoder)[0].logical_failures == 0


def test_neighbouring_seeds_share_no_plugin_trials(noop_decoder, monkeypatch):
    used = []
    monkeypatch.setattr(
        riven.experiments,
        "_run_surface_trial_with_plugin_decoder",
        lambda _lattice, _p, seed, _fn: used.append(seed) or {"logical_error": False},
    )
    for seed in (7, 8, 7 + 1_000_003):
        riven.experiments.run_code_sweep("surface", [0.1, 0.2], 50, seed=seed, decoder=noop_decoder)
    assert len(set(used)) == 300
    first = used[:100]
    used.clear()
    riven.experiments.run_code_sweep("surface", [0.1, 0.2], 50, seed=7, decoder=noop_decoder)
    assert used == first


def test_plugin_decoder_sees_only_defects_that_errors_cause():
    seen = []

    @riven.plugins.register_decoder("recording_fixture")
    def record(defects, context):
        seen.append((context["kind"], list(defects)))
        return []

    try:
        lattice = riven.riven_rust.SurfaceCodeLattice(3)
        run = riven.experiments._run_surface_trial_with_plugin_decoder
        for seed in range(20):
            result = run(lattice, 0.0, seed, record, rounds=2)
            assert result["x_defect_history"] == result["z_defect_history"] == [[], []]
            assert not result["logical_error"]
        assert len(seen) == 40 and not any(defects for _, defects in seen)
        # Errors still show.
        run(lattice, 0.3, 1, record)
        assert any(defects for kind, defects in seen if kind == "X")
    finally:
        riven.plugins.unregister_decoder("recording_fixture")
