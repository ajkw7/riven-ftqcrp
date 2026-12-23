"""End-to-end demo: physical vs logical error rate for the 3-qubit bit-flip
repetition code, exercising the full layered stack (Rust stabilizer sim ->
QEC code -> decoder -> experiment sweep -> Python viz).

Run from the python/ directory: uv run examples/repetition_code_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import riven


def main() -> None:
    print("Riven status:", riven.status())

    ps = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
    print(f"\nRunning bit-flip repetition code sweep over {len(ps)} physical error rates...")
    points = riven.experiments.run_repetition_code_sweep(ps, trials_per_point=50_000, seed=1234)

    print(f"\n{'p (physical)':>14}  {'p_L (empirical)':>16}  {'p_L (analytic)':>15}  {'break-even?':>12}")
    for pt in points:
        break_even = "YES" if pt.logical_error_rate < pt.physical_error_rate else "no"
        print(f"{pt.physical_error_rate:>14.3f}  {pt.logical_error_rate:>16.5f}  {pt.analytic_logical_error_rate:>15.5f}  {break_even:>12}")

    out_path = Path(__file__).resolve().parent / "repetition_code_threshold.png"
    riven.viz.plot_threshold_curve(points, save_path=out_path)
    print(f"\nSaved threshold plot to {out_path}")


if __name__ == "__main__":
    main()
