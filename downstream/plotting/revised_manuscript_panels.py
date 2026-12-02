"""Replot endpoint summaries used in the revised Figures 4F and 5D."""

from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from scipy.interpolate import PchipInterpolator


def render_itga2b_cd41(source_csv: Path, output_dir: Path) -> Path:
    """Calibrate the archived model's aggregate curves at the observed days."""
    summary = pd.read_csv(source_csv)
    doses = [-8, -4, 0, 4, 8]
    if sorted(summary["z_score"].unique()) != doses:
        raise ValueError("Figure 4F input must contain the five displayed doses")
    baseline = summary.loc[summary["z_score"].eq(0)].sort_values("day")
    fig, rna_axis = plt.subplots(figsize=(6.2, 4.6), layout="constrained")
    protein_axis = rna_axis.twinx()
    curves = [[], []]
    for i, (signal, axis, label, linestyle, marker, palette) in enumerate([
        ("itga2b", rna_axis, "ITGA2B RNA", "-", "o", plt.cm.Blues),
        ("cd41", protein_axis, "CD41 protein", "--", "x", plt.cm.Reds),
    ]):
        observed = baseline.dropna(subset=[f"{signal}_observed"])
        if observed["day"].tolist() != [2, 4, 7, 10]:
            raise ValueError("Figure 4F requires observed means at Days 2, 4, 7 and 10")
        offset = PchipInterpolator(
            observed["day"], observed[f"{signal}_observed"] - observed[f"{signal}_model"],
            extrapolate=False,
        )
        for dose, weight in zip(doses, np.linspace(0.40, 0.88, 5)):
            part = summary.loc[summary["z_score"].eq(dose)].sort_values("day")
            line, = axis.plot(
                part["day"], part[f"{signal}_model"] + offset(part["day"]),
                color=palette(weight), linestyle=linestyle,
            )
            curves[i].append(line)
        axis.scatter(observed["day"], observed[f"{signal}_observed"], c="#4d4d4d",
                     marker=marker, s=24, zorder=4)
        axis.set_ylabel(label, color=palette(0.85))
        axis.tick_params(axis="y", labelcolor=palette(0.85))
    rna_axis.set(xlabel="Time (days)", xticks=[2, 4, 7, 10])
    rna_axis.grid(axis="y", color="#e6e9ed", linewidth=0.65)
    rna_axis.set_title("ITGA2B–CD41 dynamics\nz = 0 calibrated to observed means")
    rna_axis.legend(list(zip(*curves)), [f"{z:+d}" if z else "0" for z in doses],
                    title="z", ncols=5, loc="upper center", bbox_to_anchor=(0.5, -0.16),
                    handler_map={tuple: HandlerTuple(ndivide=None)}, frameon=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "itga2b_cd41_calibrated.png"
    fig.savefig(path, dpi=210)
    plt.close(fig)
    return path


def _weighted_rank_separation(early, late, early_weights, late_weights):
    """Return |2AUC - 1| with half credit for ties."""
    order = np.argsort(early)
    sorted_early = early[order]
    cdf = np.r_[0.0, np.cumsum(early_weights[order])]
    left = np.searchsorted(sorted_early, late, side="left")
    right = np.searchsorted(sorted_early, late, side="right")
    auc = late_weights @ (0.5 * (cdf[left] + cdf[right]))
    return abs(2 * np.clip(auc, 0, 1) - 1)


def render_ho_stage_shifts(run_dir: Path, rna_path: Path, atac_path: Path) -> Path:
    """Compare the fitted Day 61 and Day 4 endpoint distributions."""
    assets = run_dir / "assets"
    mass = np.load(assets / "weights.npy", allow_pickle=False)[[0, -1]].astype(float)
    weights = mass / mass.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.6), sharey=True, layout="constrained")
    fig.suptitle("Stage-associated feature shifts (organoid vs EB)")
    tables = []
    for ax, modality, filename, trajectory, examples in zip(
        axes, ["RNA", "ATAC"], [rna_path, atac_path], ["traj_main.npy", "traj_sub.npy"],
        [("LIN28B", "DPPA4", "NFIA", "GPM6A"), ("FZD10", "TDGF1", "LRPPRC", "C1orf61")],
    ):
        assay = ad.read_h5ad(filename)
        source = assay.uns["original_gene_info"]
        indices = assay.obs["time_point_processed"].to_numpy()
        if set(indices) != set(range(10)):
            raise ValueError("Figure 5D requires the ten brain organoid sampling indices")
        observed = np.asarray(source["X_before_pca"], dtype=float)
        sd = np.sqrt(0.5 * (observed[indices == 0].var(axis=0, ddof=1) +
                            observed[indices == 9].var(axis=0, ddof=1)))
        pca = assay.uns["pca"]
        latent = np.load(assets / trajectory, allow_pickle=False)[[0, -1]].astype(float)
        early, late = latent @ pca["reconstruction_matrix"] + pca["input_mean"]
        keep = np.flatnonzero(np.isfinite(sd) & (sd > 0))
        mean_change = (weights[1] @ late - weights[0] @ early)[keep] / sd[keep]
        separation = np.asarray([
            _weighted_rank_separation(early[:, j], late[:, j], *weights) for j in keep
        ])
        genes = np.asarray(source["var_names"]).astype(str)[keep]
        tables.append(pd.DataFrame({
            "modality": modality, "feature": genes,
            "mean_change_sd": mean_change, "rank_separation": separation,
        }))
        highlighted = (separation >= 0.5) & (np.abs(mean_change) >= 0.5)
        ax.scatter(mean_change[~highlighted], separation[~highlighted],
                   s=6, c="#719fb0", alpha=0.48, linewidths=0)
        ax.scatter(mean_change[highlighted], separation[highlighted],
                   s=6, c="#ca6748", alpha=0.80, linewidths=0)
        ax.axhline(0.5, color="#808080", linewidth=0.6, linestyle=":")
        ax.axvline(0, color="#808080", linewidth=0.6, linestyle=":")
        for i, gene in enumerate(examples):
            match = np.flatnonzero(genes == gene)
            if match.size:
                j = match[0]
                ax.scatter(mean_change[j], separation[j], s=16, facecolor="white",
                           edgecolor="#37474f", linewidth=0.55, zorder=3)
                ax.annotate(gene, (mean_change[j], separation[j]),
                            xytext=(2, -10 - 10 * (i % 2)), textcoords="offset points",
                            fontsize=7, annotation_clip=True)
        if modality == "RNA":
            ax.set_xscale("symlog", linthresh=0.5)
            ax.set_xticks([-30, -5, -1, 0, 1, 5], ["−30", "−5", "−1", "0", "1", "5"])
        ax.set(title=modality, xlabel="Mean change (SD)", ylim=(-0.025, 1.05))
    axes[0].set_ylabel("Rank separation")
    path = run_dir / "figures" / "figure5d_stage_shifts.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(
        run_dir / "tables" / "figure5d_stage_shifts.csv", index=False
    )
    fig.savefig(path, dpi=210)
    plt.close(fig)
    return path
