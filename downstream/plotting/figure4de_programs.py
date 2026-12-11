"""Reproduce the transformation-program UMAPs in Fig. 4D (left) and Fig. 4E."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits


PROGRAM_COLORS = ("#33356b", "#593594", "#8c3995", "#be4f79", "#e3775e", "#f6a845")
PANELS = (
    ("RNA", 10, "D  Gene-to-protein programs", ("RNASE3", "TPSB2", "CTSG", "IL1B")),
    ("Protein", 6, "E  Protein-to-gene programs", ("integrinB7", "CD49d", "CD29")),
)


def replay_figure4de(table_path: Path, output_dir: Path) -> Path:
    """Refit K-means on the archived MasP layout and redraw the two scatter panels."""
    table = pd.read_csv(table_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    with threadpool_limits(limits=1):
        for assay, n_clusters, _, markers in PANELS:
            frame = table.loc[table["assay"].eq(assay)].copy()
            coordinates = frame[["umap1", "umap2"]].to_numpy()
            raw = KMeans(n_clusters=n_clusters, random_state=42, n_init=20).fit_predict(coordinates)
            norms = frame["response_norm"].to_numpy()
            mean_norm = [norms[raw == label].mean() for label in range(n_clusters)]
            order = np.argsort(-np.asarray(mean_norm), kind="stable")
            reproduced = np.argsort(order)[raw]
            if not np.array_equal(reproduced, frame["class_id"].to_numpy()):
                raise ValueError(f"Recomputed {assay} clusters differ from the historical MasP assignments")
            frame["display_class"] = reproduced + 1
            if not set(markers).issubset(frame.loc[frame["display_class"].eq(1), "variable"]):
                raise ValueError(f"A manuscript {assay} label is outside Class 1")
            results.append(frame)

    pd.concat(results).to_csv(output_dir / "figure4de_clusters.csv", index=False)
    style = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
    path = output_dir / "figure4de_umap.png"
    with mpl.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15))
        for ax, frame, (assay, _, title, markers) in zip(axes, results, PANELS):
            for rank, color in enumerate(PROGRAM_COLORS, start=1):
                points = frame.loc[frame["display_class"].eq(rank)]
                ax.scatter(points["umap1"], points["umap2"], c=color,
                           s=8 if assay == "RNA" else 16,
                           linewidths=0.25, edgecolors="#27252c")
            ax.set(title=title, xlabel="UMAP1", ylabel="UMAP2", xticks=[], yticks=[])
            ax.text(0.025, 0.975, assay, va="top", transform=ax.transAxes)
            ax.text(0.035, 0.075, "\n".join(markers), transform=ax.transAxes, fontsize=7)
        handles = [Line2D([], [], marker="o", linestyle="", color=color, label=f"Class {rank}")
                   for rank, color in enumerate(PROGRAM_COLORS, start=1)]
        fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False)
        fig.tight_layout(rect=(0, 0.11, 1, 1))
        fig.savefig(path, dpi=300)
        fig.savefig(path.with_suffix(".pdf"))
        fig.savefig(path.with_suffix(".svg"))
        plt.close(fig)
    return path
