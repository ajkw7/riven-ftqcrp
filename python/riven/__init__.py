"""Riven: a fault-tolerant quantum computing research platform.

This package unifies two native cores:

- ``riven_cpp``  (C++/Eigen): dense state-vector and density-matrix
  simulation, gate library, and Kraus-operator noise channels.
- ``riven_rust`` (Rust): stabilizer tableau simulator, QEC codes, decoders,
  hardware profiles, and parallel Monte Carlo experiment sweeps.
"""

from __future__ import annotations

_BUILD_HINT = "Run scripts/build.ps1 (or scripts/build.sh) from the repo root first."

try:
    from . import riven_cpp
except ImportError as exc:  # pragma: no cover - environment/build issue, not a code path
    raise ImportError(f"Native extension 'riven_cpp' is not built. {_BUILD_HINT}") from exc

try:
    from . import riven_rust
except ImportError as exc:  # pragma: no cover - environment/build issue, not a code path
    raise ImportError(f"Native extension 'riven_rust' is not built. {_BUILD_HINT}") from exc

from . import benchmark, dense_noise, experiments, hardware, history, logical, plugins, qabs, report, viz  # noqa: E402  (must follow native-extension imports)


def status() -> dict[str, str]:
    """Reports which native cores are loaded, for a quick sanity check."""
    return {
        "cpp_core": "riven_cpp loaded (dense state-vector / density-matrix simulation)",
        "rust_core": "riven_rust loaded (stabilizer tableau, QEC codes, decoders, experiments)",
    }


__all__ = [
    "riven_cpp",
    "riven_rust",
    "dense_noise",
    "experiments",
    "viz",
    "hardware",
    "history",
    "logical",
    "benchmark",
    "report",
    "plugins",
    "qabs",
    "status",
]
