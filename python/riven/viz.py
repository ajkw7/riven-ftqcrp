"""Matplotlib visualization helpers for threshold and logical error curves."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .experiments import GenericThresholdPoint, ThresholdPoint, union_find_note
from .report import wilson_confidence_interval


def plot_threshold_curve(
    points: Sequence[ThresholdPoint | GenericThresholdPoint],
    save_path: str | Path | None = None,
    show: bool = False,
):
    """Plots empirical (and optional analytic) logical error rate against
    physical error rate on log-log axes, with 95% Wilson intervals. Rates with
    no failures do not fit on a log axis, so only their upper bound is drawn.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if show:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6, 4.5))
    else:
        fig = Figure(figsize=(6, 4.5))
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)

    ps = [p.physical_error_rate for p in points if p.physical_error_rate > 0]
    measured = [
        (p.physical_error_rate, p.logical_error_rate, *wilson_confidence_interval(p.logical_failures, p.trials))
        for p in points
        if p.physical_error_rate > 0
    ]
    empirical_pts = [m for m in measured if m[1] > 0]
    upper_bounds = [(p, hi) for p, rate, _, hi in measured if rate == 0 and hi > 0]
    analytic_pts = [
        (p.physical_error_rate, p.analytic_logical_error_rate)
        for p in points
        if p.physical_error_rate > 0
        and p.analytic_logical_error_rate is not None
        and p.analytic_logical_error_rate > 0
    ]

    if ps:
        ax.plot(ps, ps, "k--", alpha=0.4, label="break-even (logical = physical)")
    if analytic_pts:
        ax.plot(
            [x for x, _ in analytic_pts],
            [y for _, y in analytic_pts],
            "-",
            color="#4C72B0",
            linewidth=2,
            label="analytic",
        )
    if empirical_pts:
        ax.errorbar(
            [x for x, *_ in empirical_pts],
            [y for _, y, _, _ in empirical_pts],
            yerr=[
                [max(y - lo, 0.0) for _, y, lo, _ in empirical_pts],
                [max(hi - y, 0.0) for _, y, _, hi in empirical_pts],
            ],
            fmt="o",
            color="#DD8452",
            markersize=6,
            capsize=3,
            label="Monte Carlo (95% interval)",
        )
    if upper_bounds:
        ax.plot(
            [x for x, _ in upper_bounds],
            [hi for _, hi in upper_bounds],
            "v",
            color="#DD8452",
            markerfacecolor="none",
            label="no failures (95% upper bound)",
        )
    if ps:
        ax.set_xscale("log")
    if empirical_pts or analytic_pts or upper_bounds:
        ax.set_yscale("log")
    ax.set_xlabel("physical error rate p")
    ax.set_ylabel("logical error rate")
    title = points[0].code if points and hasattr(points[0], "code") else "3-qubit bit-flip repetition code"
    ax.set_title(title)
    note = union_find_note(points)
    if note:
        fig.text(0.01, 0.005, note, fontsize=5)
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.2)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    if show:
        import matplotlib.pyplot as plt

        plt.show()
    return fig
