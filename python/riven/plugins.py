"""Plugin system: lets third-party code register additional decoders,
codes, or noise models without modifying riven itself.

Two ways to register:
1. Directly, via the `@register_*` decorators (e.g. in a notebook or an
   app that imports riven).
2. Via a setuptools entry-point group (`riven.plugins` by default) in a
   separately-installed package's `pyproject.toml`; `load_entry_point_plugins`
   imports each entry point, and the module's own `@register_*` calls at
   import time do the rest.
"""

from __future__ import annotations

from typing import Callable

_DECODERS: dict[str, Callable] = {}
_CODES: dict[str, Callable] = {}
_NOISE_MODELS: dict[str, Callable] = {}


def _make_register(registry: dict[str, Callable], kind: str):
    def register(name: str):
        def wrapper(fn: Callable) -> Callable:
            if name in registry:
                raise ValueError(f"{kind} '{name}' is already registered")
            registry[name] = fn
            return fn

        return wrapper

    return register


register_decoder = _make_register(_DECODERS, "decoder")
register_code = _make_register(_CODES, "code")
register_noise_model = _make_register(_NOISE_MODELS, "noise model")


def _make_getter(registry: dict[str, Callable], kind: str):
    def get(name: str) -> Callable:
        if name not in registry:
            raise KeyError(f"no {kind} plugin registered as '{name}'; available: {list(registry)}")
        return registry[name]

    return get


get_decoder = _make_getter(_DECODERS, "decoder")
get_code = _make_getter(_CODES, "code")
get_noise_model = _make_getter(_NOISE_MODELS, "noise model")


def list_decoders() -> list[str]:
    return list(_DECODERS)


def list_codes() -> list[str]:
    return list(_CODES)


def list_noise_models() -> list[str]:
    return list(_NOISE_MODELS)


def unregister_decoder(name: str) -> None:
    _DECODERS.pop(name, None)


def unregister_code(name: str) -> None:
    _CODES.pop(name, None)


def unregister_noise_model(name: str) -> None:
    _NOISE_MODELS.pop(name, None)


def load_entry_point_plugins(group: str = "riven.plugins") -> list[str]:
    """Discovers and imports every module registered under `group` in any
    installed package's entry points. Each module is expected to call
    `register_decoder`/`register_code`/`register_noise_model` (typically
    as decorators) as a side effect of being imported. Returns the names
    of the entry points loaded."""
    from importlib.metadata import entry_points

    eps = entry_points()
    selected = eps.select(group=group) if hasattr(eps, "select") else eps.get(group, [])
    loaded = []
    for ep in selected:
        ep.load()
        loaded.append(ep.name)
    return loaded
