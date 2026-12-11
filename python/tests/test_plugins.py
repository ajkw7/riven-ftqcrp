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
