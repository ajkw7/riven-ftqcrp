"""Statistics (confidence intervals, significance tests) and multi-format export
for sweep results.

CSV, JSON, LaTeX, PNG, SVG, and PDF work with standard dependencies; HDF5 and
Parquet require optional `h5py` and `pandas`+`pyarrow` packages.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Sequence


def wilson_confidence_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if trials < 0 or successes < 0 or successes > trials:
        raise ValueError(f"invalid binomial counts: successes={successes}, trials={trials}")
    if trials == 0:
        return (0.0, 0.0)
    if successes in (0, trials):  # one bound is exact; rounding would miss it
        far = z**2 / (trials + z**2)
        return (0.0, far) if successes == 0 else (1.0 - far, 1.0)
    p = successes / trials
    denom = 1 + z**2 / trials
    center = (p + z**2 / (2 * trials)) / denom
    half_width = (z * math.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2))) / denom
    return (max(0.0, center - half_width), min(1.0, center + half_width))


def _standard_normal_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def two_proportion_z_test(successes_a: int, trials_a: int, successes_b: int, trials_b: int) -> tuple[float, float]:
    """Two-proportion z-test (large-sample approximation). Returns (z,
    two-sided p-value); useful for asking "is decoder A's logical error
    rate actually different from decoder B's, or within noise?"."""
    if trials_a == 0 or trials_b == 0:
        return (0.0, 1.0)
    p_a = successes_a / trials_a
    p_b = successes_b / trials_b
    p_pool = (successes_a + successes_b) / (trials_a + trials_b)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / trials_a + 1 / trials_b))
    if se == 0:
        return (0.0, 1.0)
    z = (p_a - p_b) / se
    return (z, 2 * (1 - _standard_normal_cdf(abs(z))))


def _rows(records: Sequence[Any]) -> list[dict[str, Any]]:
    return [asdict(r) if is_dataclass(r) else dict(r) for r in records]


def with_confidence_intervals(records: Sequence[Any]) -> list[dict[str, Any]]:
    """Sweep points as dicts, with the 95% Wilson interval of the logical error
    rate added as `ci_low` and `ci_high`."""
    rows = _rows(records)
    for row in rows:
        row["ci_low"], row["ci_high"] = wilson_confidence_interval(row["logical_failures"], row["trials"])
    return rows


def to_csv(records: Sequence[Any], path: str | Path) -> None:
    rows = _rows(records)
    path = Path(path)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def to_json(records: Sequence[Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(_rows(records), indent=2), encoding="utf-8")


_LATEX_REPLACEMENTS = (
    ("\\", r"\textbackslash{}"),
    ("&", r"\&"),
    ("%", r"\%"),
    ("$", r"\$"),
    ("#", r"\#"),
    ("_", r"\_"),
    ("{", r"\{"),
    ("}", r"\}"),
    ("~", r"\textasciitilde{}"),
    ("^", r"\textasciicircum{}"),
)


def _latex_escape(value: Any) -> str:
    s = f"{value:.6g}" if isinstance(value, float) else str(value)
    for src, dst in _LATEX_REPLACEMENTS:
        s = s.replace(src, dst)
    return s


def to_latex_table(records: Sequence[Any], path: str | Path | None = None, caption: str = "", label: str = "") -> str:
    rows = _rows(records)
    if not rows:
        if path is not None:
            Path(path).write_text("", encoding="utf-8")
        return ""
    columns = list(rows[0].keys())
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\begin{tabular}{" + "l" * len(columns) + "}",
        r"\toprule",
        " & ".join(_latex_escape(c) for c in columns) + r" \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(_latex_escape(row[c]) for c in columns) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if caption:
        lines.append(rf"\caption{{{_latex_escape(caption)}}}")
    if label:
        lines.append(rf"\label{{{label}}}")
    lines.append(r"\end{table}")
    text = "\n".join(lines)
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


def to_hdf5(records: Sequence[Any], path: str | Path, dataset_name: str = "data") -> None:
    try:
        import h5py
        import numpy as np
    except ImportError as exc:
        raise ImportError("to_hdf5 requires the optional 'h5py' package (uv pip install h5py)") from exc
    rows = _rows(records)
    if not rows:
        return
    with h5py.File(path, "w") as f:
        grp = f.create_group(dataset_name)
        for key in rows[0]:
            values = [row[key] for row in rows]
            try:
                grp.create_dataset(key, data=np.array(values))
            except (TypeError, ValueError):
                grp.create_dataset(key, data=np.array([str(v) for v in values], dtype="S"))


def to_parquet(records: Sequence[Any], path: str | Path) -> None:
    try:
        import pandas as pd

        pd.DataFrame(_rows(records)).to_parquet(path)
    except ImportError as exc:
        raise ImportError("to_parquet requires the optional 'pandas' and 'pyarrow' packages") from exc


def figures_to_pdf(figures: Sequence[Any], path: str | Path) -> None:
    """Bundles matplotlib Figures into one multi-page PDF report."""
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(path) as pdf:
        for fig in figures:
            pdf.savefig(fig)


def threshold_study(
    distances: list[int],
    physical_error_rates: list[float],
    trials_per_point: int = 5_000,
    seed: int = 0,
    decoder: str = "union_find",
    out_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Runs a multi-distance surface-code sweep, attaches Wilson confidence
    intervals, and optionally writes CSV/JSON/LaTeX artifacts to `out_dir`."""
    from . import experiments

    points = experiments.run_surface_distance_sweep(distances, physical_error_rates, trials_per_point, seed, decoder)
    enriched = with_confidence_intervals(points)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        to_csv(enriched, out_dir / "threshold_study.csv")
        to_json(enriched, out_dir / "threshold_study.json")
        to_latex_table(enriched, out_dir / "threshold_study.tex", caption="Surface code threshold study", label="tab:threshold")

    return enriched
