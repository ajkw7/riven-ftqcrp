"""Matplotlib visualization helpers for threshold and logical error curves."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .experiments import GenericThresholdPoint, ThresholdPoint


def plot_threshold_curve(
    points: Sequence[ThresholdPoint | GenericThresholdPoint],
    save_path: str | Path | None = None,
    show: bool = False,
):
    """Plots empirical (and optional analytic) logical error rate against
    physical error rate on log-log axes.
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
    empirical_pts = [(p.physical_error_rate, p.logical_error_rate) for p in points if p.physical_error_rate > 0 and p.logical_error_rate > 0]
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
        ax.plot(
            [x for x, _ in empirical_pts],
            [y for _, y in empirical_pts],
            "o",
            color="#DD8452",
            markersize=6,
            label="Monte Carlo",
        )
    if ps:
        ax.set_xscale("log")
    if empirical_pts or analytic_pts:
        ax.set_yscale("log")
    ax.set_xlabel("physical error rate p")
    ax.set_ylabel("logical error rate")
    title = points[0].code if points and hasattr(points[0], "code") else "3-qubit bit-flip repetition code"
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.2)
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=150)
    if show:
        import matplotlib.pyplot as plt

        plt.show()
    return fig
