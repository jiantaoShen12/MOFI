"""Redraw the developmental program panel in the manuscript layout."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd


PROGRAM_COLORS = {"EB": "#9ebcdf", "Transition": "#24b8c3", "Organoid": "#855853"}


def render_figure5b(curves: pd.DataFrame, output: Path) -> Path:
    """Plot the paired RNA–ATAC scores at observed and reconstructed times."""
    style = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 14,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.2,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
    with mpl.rc_context(style):
        fig, ax = plt.subplots(figsize=(7.2, 4.27), facecolor="white")
        fig.subplots_adjust(left=0.097, bottom=0.13, right=0.986, top=0.85)
        fig.text(0.02, 0.95, "B", va="center", fontsize=26, weight="bold")
        fig.text(0.095, 0.95, "Multi-omics stage dynamics", va="center", fontsize=20, weight="bold")
        handles = []
        for program, color in PROGRAM_COLORS.items():
            group = curves.loc[curves["program"].eq(program)].sort_values("time")
            pred = group.loc[group["source"].eq("pred")]
            observed = group.loc[group["source"].eq("real")]
            line, = ax.plot(pred["time"], pred["score"], color=color, lw=3.0, label=f"{program} pred")
            handles.append(line)
            ax.scatter(observed["time"], observed["score"], color=color, marker="X", s=29, zorder=3)

        handles.append(Line2D([], [], color="#111111", marker="X", markersize=12, ls="none", label="Real"))
        ax.set_axisbelow(True)
        ax.grid(color="#eeeeee", ls="--", lw=1)
        ax.axhline(0, color="#777777", lw=1.2)
        ax.set_xlim(-0.45, 9.45)
        ax.set_ylim(-1.03, 3.65)
        ax.set_yticks([-1, 0, 1, 2, 3])
        ax.set_xticks([0, 2, 4, 6, 8, 9], ["D4", "D9", "D12", "D21", "D31", "D61"])
        ax.set_xlabel("Time", weight="bold")
        ax.set_ylabel("program score (z)", fontsize=18)
        ax.legend(handles=handles, loc="upper right", frameon=False, borderaxespad=0.3)
        for suffix in (".png", ".pdf", ".svg"):
            fig.savefig(output.with_suffix(suffix), dpi=300)
        plt.close(fig)
    return output
