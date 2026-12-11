"""Compatibility launcher for the Rust/Iced Riven dashboard."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


def main() -> int:
    manifest = Path(__file__).resolve().parents[1] / "iced-gui" / "Cargo.toml"
    return subprocess.call(["cargo", "run", "--manifest-path", str(manifest), "--release", "--", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
