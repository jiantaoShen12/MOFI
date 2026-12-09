"""Recompute the Fig. 2F and Supplementary Table 1 distances from frozen predictions."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import ot
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets" / "simulation"
ARCHIVE = DATA / "benchmark"
METHODS = ("analytic", "learned", "direct_concatenation", "moscot")
POPULATION_SEEDS = (104729, 130363, 155921)
OPTIMIZER_SEEDS = (22, 23, 24, 25, 26)
READOUTS = (
    ("both_t1", 1, 2),
    ("both_t1", 1, 3),
    ("both_t2", 2, 2),
    ("both_t2", 2, 3),
    ("both_t3", 3, 2),
    ("both_t3", 3, 3),
    ("primary_t2", 2, 2),
    ("secondary_endpoints_only", 1, 3),
    ("secondary_endpoints_only", 2, 3),
    ("secondary_endpoints_only", 3, 3),
)


def wasserstein_1(target, prediction, mass):
    """Exact Euclidean W1 with uniform target mass and normalized prediction mass."""
    target = np.asarray(target, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64).reshape(-1)
    if not np.isfinite(target).all() or not np.isfinite(prediction).all():
        raise ValueError("Non-finite simulation coordinates")
    if len(mass) != len(prediction) or not np.isfinite(mass).all() or (mass < 0).any() or mass.sum() <= 0:
        raise ValueError("Invalid prediction masses")
    uniform = np.full(len(target), 1.0 / len(target), dtype=np.float64)
    cost = ot.dist(target, prediction, metric="euclidean")
    return float(ot.emd2(uniform, mass / mass.sum(), cost, numItermax=10_000_000))


def development_targets():
    data = ad.read_h5ad(DATA / "simulation4_merged.h5ad")
    time_indices = np.rint(data.obs["samples"].to_numpy(dtype=float) / 0.75).astype(int)
    features = np.asarray(data.X, dtype=np.float64)
    return {time: features[time_indices == time][:, [0, 1, 4]] for time in range(5)}


def replay_holdouts():
    targets = development_targets()
    cases = pd.read_csv(ARCHIVE / "holdout_cases.csv", dtype={"seed": "Int64"})
    with np.load(ARCHIVE / "holdout_predictions.npz", allow_pickle=False) as arrays:
        cases["recomputed_W1"] = [
            wasserstein_1(
                targets[row.time][:, :row.dimensions],
                arrays[f"{row.case}_positions"],
                arrays[f"{row.case}_weights"],
            )
            for row in cases.itertuples(index=False)
        ]
    keys = ["fold", "time", "dimensions", "method", "seed"]
    table = cases[cases.panel.eq("table1")].copy()
    expected_cases = {
        (fold, time, dim, method, seed)
        for fold, time, dim in READOUTS
        for method in METHODS
        for seed in (OPTIMIZER_SEEDS if method != "moscot" else (-1,))
    }
    grid = table[keys].fillna({"seed": -1})
    if grid.duplicated().any() or set(grid.itertuples(index=False, name=None)) != expected_cases:
        raise ValueError("The Table 1 prediction grid is incomplete")
    plot = table[table.method.ne("learned")].set_index(keys)
    overrides = cases[cases.panel.eq("figure2f")].set_index(keys)
    if not overrides.index.is_unique or not overrides.index.isin(plot.index).all():
        raise ValueError("Invalid Fig. 2F overrides")
    plot.update(overrides)
    errors = np.abs(cases.recomputed_W1 - cases.reference_W1)
    if not np.isfinite(errors).all() or errors.max() > 3e-5:
        raise ValueError(f"Holdout replay differs by {errors.max():.6g}")
    np.testing.assert_array_equal(
        np.round(cases.recomputed_W1.to_numpy(), 3),
        np.round(cases.reference_W1.to_numpy(), 3),
    )
    return table, plot.reset_index(), float(errors.max())


def replay_independent_populations():
    rows = []
    with ExitStack() as stack:
        targets = {
            pop: stack.enter_context(np.load(ARCHIVE / f"target_snapshots_{pop}.npz", allow_pickle=False))
            for pop in POPULATION_SEEDS
        }
        mofi = stack.enter_context(np.load(ARCHIVE / "mofi_external_predictions.npz", allow_pickle=False))
        concat = stack.enter_context(np.load(ARCHIVE / "stvcr_external_predictions.npz", allow_pickle=False))
        for population in POPULATION_SEEDS:
            for seed in OPTIMIZER_SEEDS:
                for fold, time, dim in READOUTS:
                    for arm, method in enumerate(METHODS[:3]):
                        predictions = mofi if arm < 2 else concat
                        prefix = f"arm{arm}_{population}_{fold}_{seed}_{time}"
                        target = targets[population][f"time_{time}"][:, :dim]
                        value = wasserstein_1(target, predictions[f"{prefix}_xyz"][:, :dim], predictions[f"{prefix}_weights"])
                        rows.append((population, seed, fold, time, dim, method, value))
    keys = ["population_seed", "optimizer_seed", "fold", "time", "dimensions", "method"]
    frame = pd.DataFrame(rows, columns=keys + ["recomputed_W1"])
    reference = pd.read_csv(ARCHIVE / "external_scores.csv")
    frame = frame.merge(reference, on=keys, validate="one_to_one", how="outer")
    errors = np.abs(frame.recomputed_W1 - frame.reference_W1)
    if not np.isfinite(errors).all() or errors.max() > 1e-9:
        raise ValueError(f"Independent-population replay differs by {errors.max():.6g}")
    return frame, float(errors.max())


def summary(frame, groups):
    return frame.groupby(groups, sort=False).recomputed_W1.agg(mean="mean", sd="std", count="size").reset_index()


def plot_holdouts(frame, path):
    figure, axes = plt.subplot_mosaic([["primary", "secondary"], ["single", "single"]], figsize=(9, 6))
    titles = {"primary": "Paired holdout · primary assay", "secondary": "Paired holdout · secondary assay",
              "single": "Single-assay holdout"}
    groups = {
        "primary": [(fold, time, dim) for fold, time, dim in READOUTS[:6] if dim == 2],
        "secondary": [(fold, time, dim) for fold, time, dim in READOUTS[:6] if dim == 3],
        "single": READOUTS[6:],
    }
    handles = []
    for name, axes_group in axes.items():
        labels = []
        for position, (fold, time, dim) in enumerate(groups[name]):
            data = frame[(frame.fold == fold) & (frame.time == time) & (frame.dimensions == dim)]
            labels.append(f"{'Primary' if dim == 2 else 'Secondary'}, t = {time}" if name == "single" else f"t = {time}")
            artists = []
            for method, offset, color in [("analytic", -.21, "#688eb1"), ("direct_concatenation", 0, "#dd967c")]:
                sample = data.loc[data.method.eq(method), "recomputed_W1"].to_numpy()
                box = axes_group.boxplot(sample, positions=[position+offset], widths=.15,
                                         patch_artist=True, showfliers=False, manage_ticks=False)
                box["boxes"][0].set_facecolor(color)
                artists.append(box["boxes"][0])
                axes_group.scatter(position+offset+np.linspace(-.045,.045,len(sample)),sample,color="#444444",s=8,zorder=3)
            marker = axes_group.scatter(position+.21, data.loc[data.method.eq("moscot"),"recomputed_W1"],
                                        marker="^", color="#478c50", zorder=3)
            handles = [*artists, marker]
        axes_group.set(xticks=range(len(labels)), xticklabels=labels, title=titles[name], ylabel="Euclidean W1")
        axes_group.set_axisbelow(True)
        axes_group.grid(axis="y", alpha=.25)
    figure.legend(handles, ["Analytic-map MOFI", "Direct concatenation (stVCR)", "Moscot"],
                  loc="upper center", ncol=3, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, .93))
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "figure2_benchmark",
                        help="Directory for scores, summaries and the regenerated plot")
    args = parser.parse_args()
    table, figure, holdout_error = replay_holdouts()
    external, external_error = replay_independent_populations()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "table1_holdout_by_seed.csv", index=False)
    summary(table, ["fold", "time", "dimensions", "method"]).to_csv(args.output_dir / "table1_holdout.csv", index=False)
    figure.to_csv(args.output_dir / "figure2f_by_seed.csv", index=False)
    plot_holdouts(figure, args.output_dir / "figure2f_holdouts.png")
    external.to_csv(args.output_dir / "table1_independent_by_seed.csv", index=False)
    external["mask"] = np.where(external.fold.str.startswith("both_"), "paired", "single")
    by_seed = external.groupby(["population_seed", "optimizer_seed", "method", "mask"], as_index=False).recomputed_W1.mean()
    summary(by_seed, ["population_seed", "method", "mask"]).to_csv(args.output_dir / "table1_independent.csv", index=False)
    print(f"Table 1: {len(table)} holdout scores ({holdout_error:.3g} maximum absolute W1 difference).")
    print(f"Fig. 2F: {len(figure)} scores across ten readouts.")
    print(f"Independent populations: {len(external)} scores ({external_error:.3g} maximum absolute W1 difference).")


if __name__ == "__main__":
    main()
