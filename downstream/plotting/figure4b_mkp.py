"""Reproduce the three RNA UMAP panels in Figure 4B."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import numpy as np
from sklearn.neighbors import NearestNeighbors
import torch

from CytoBridge.pl.plot_joint import apply_umap_transform, load_umap
from CytoBridge.pl.plot_ode_v3 import _build_traj_cmap, _draw_background, _draw_endpoints
from CytoBridge.tl.analysis_dense_time import (
    _build_ode_trajectory,
    _project_feature_to_latent,
    _reconstruct_latent_to_feature,
)

DOSES = (8, 0, -8)
STARTING_ROWS = (7718, 6222, 1678, 593, 6939, 4080, 8289, 1861)
STARTING_TYPES = ("HSC", "HSC", "MasP", "MasP", "MasP", "MasP", "MkP", "MasP")
HIGHLIGHTED_HSC_ROW = 7718
PROGRAM = ("ITGA2B", "GP1BA", "PF4", "PPBP")
BACKGROUND_COLORS = {
    "HSC": "#83c3ae",
    "EryP": "#ed9a86",
    "MasP": "#9eaac8",
    "MkP": "#dc91c6",
}


def _project_paths(reducer, latent_paths):
    """Interpolate each state locally in the fitted RNA UMAP reference."""
    anchors = np.asarray(reducer._raw_data, dtype=np.float32)
    embedding = np.asarray(reducer.embedding_, dtype=float)
    states = latent_paths.reshape(-1, latent_paths.shape[-1])
    neighbors = NearestNeighbors(n_neighbors=48, algorithm="brute", n_jobs=2).fit(anchors)
    distances, indices = neighbors.kneighbors(states)
    squared = distances ** 2
    local = squared - squared[:, :1]
    bandwidth = np.maximum(local[:, 23:24], 1e-8)
    weights = np.exp(-3.0 * local / bandwidth)
    weights /= weights.sum(axis=1, keepdims=True)
    return np.einsum("nk,nkd->nd", weights, embedding[indices]).reshape(*latent_paths.shape[:2], 2)


def _plot_panel(path, observed, labels, positions, times, lower, upper):
    cmap = _build_traj_cmap("sunset_31800")
    norm = Normalize(times[0], times[-1])
    fig = plt.figure(figsize=(3.60, 3.60), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    _draw_background(ax, observed, labels, BACKGROUND_COLORS, "scatter")
    for row, trace in zip(STARTING_ROWS, positions.transpose(1, 0, 2)):
        highlighted = row == HIGHLIGHTED_HSC_ROW
        segments = np.stack([trace[:-1], trace[1:]], axis=1)
        colors = cmap(norm(0.5 * (times[:-1] + times[1:])))
        opacity = np.linspace(0.45, 1.0, len(segments))
        halo = colors.copy()
        halo[:, 3] = 0.11 * opacity
        colors[:, 3] = (0.98 if highlighted else 0.78) * opacity
        ax.add_collection(LineCollection(segments, colors=halo, linewidths=2.8, capstyle="round", zorder=2))
        ax.add_collection(LineCollection(
            segments, colors=colors, linewidths=2.35 if highlighted else 1.2,
            capstyle="round", zorder=3.2 if highlighted else 3,
        ))
        _draw_endpoints(ax, trace, times, 0, len(times) - 1, norm, cmap)

    endpoint = positions[-1, STARTING_ROWS.index(HIGHLIGHTED_HSC_ROW)]
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = endpoint + np.array([sx * 0.66, sy * 0.58])
            ax.plot(
                [x - sx * 0.23, x, x], [y, y, y - sy * 0.23],
                color="#293e88", linewidth=1.8, solid_capstyle="butt", zorder=10,
            )
    ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]))
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    fig.savefig(path, dpi=400, transparent=False, facecolor="white")
    plt.close(fig)


def render_figure4b_umaps(ctx, root, output_dir, device):
    """Render finalized Fig. 4B UMAPs at +8, zero and −8 Day 2 cohort SD."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    adata, _ = ctx.load_primary_secondary_processed(backed=False)
    bundle, _ = ctx.load_primary_secondary_bundles()
    labels = adata.obs[ctx.cell_type_key].astype(str).to_numpy()
    observed_times = np.asarray(adata.obs[ctx.time_key], dtype=float)
    source = np.flatnonzero(observed_times == observed_times.min())
    rows = np.asarray(STARTING_ROWS)
    if len(source) != 8356 or not np.isin(rows, source).all():
        raise ValueError("Figure 4B requires the released donor 31800 Day 2 cohort")
    if tuple(labels[rows]) != STARTING_TYPES:
        raise ValueError("Figure 4B starting-cell annotations differ from the release")
    latent = np.asarray(adata.obsm["X_latent"], dtype=np.float32)
    all_features = _reconstruct_latent_to_feature(latent[source], bundle).astype(np.float32)
    feature_ids = [list(bundle.var_names).index(gene) for gene in PROGRAM]
    sd = all_features[:, feature_ids].std(axis=0)
    starting_features = all_features[np.searchsorted(source, rows)]
    reducer = load_umap(Path(root) / "paper_data/umap/hspc_31800/perturb_primary.pkl")
    mask = np.isin(labels, list(BACKGROUND_COLORS))
    background = np.asarray(apply_umap_transform(reducer, latent))[mask]
    model = ctx.load_model().to(device).eval()
    dynamics = ctx.load_dynamic_adata()
    dt = float(ctx.manifest["dt"])
    first, last = float(ctx.time_grid[0]), float(ctx.time_grid[-1])
    times = np.linspace(first, last, round((last - first) / dt) + 1)

    trajectories = {}
    for dose in DOSES:
        shifted = starting_features.copy()
        shifted[:, feature_ids] += np.float32(dose) * sd
        with torch.no_grad():
            trace = _build_ode_trajectory(
                model=model, x0=_project_feature_to_latent(shifted, bundle),
                times=times, adata=dynamics, dt=dt, device=device,
            )["main_latent"]
        trajectories[dose] = _project_paths(reducer, trace)

    bounds = np.concatenate([background, *[p.reshape(-1, 2) for p in trajectories.values()]])
    lower, upper = bounds.min(axis=0), bounds.max(axis=0)
    padding = (upper - lower) * 0.025
    paths = {}
    for dose, trace in trajectories.items():
        target = output_dir / f"figure4b_umap_{'positive' if dose > 0 else 'negative' if dose < 0 else 'unperturbed'}.png"
        _plot_panel(target, background, labels[mask], trace, times, lower - padding, upper + padding)
        paths[dose] = target
    return paths
