"""Recompute the cortical ERBB4 perturbation from the released model and reference UMAPs."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from CytoBridge.pl.plot_joint import apply_umap_transform, load_umap
from CytoBridge.tl.analysis import simulate_trajectory
from CytoBridge.tl.analysis_dense_time import (
    _build_classifier_space_latent,
    _map_to_secondary,
    _predict_proba_for_classes,
    _project_feature_to_latent,
    _reconstruct_latent_to_feature,
)


MAIN_DOSES = (-3, -2, -1, 0, 1, 2, 3)
DISPLAY_DOSES = (0, 2)
FATE_ORDER = ("IN-MGE", "IN-CGE", "IN-fetal", "IPC", "RG")


def erbb4_dose_sweep(ctx, output_dir, *, device="cpu"):
    """Predict endpoint composition at the seven manuscript doses for all Week 18 cells."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    primary, _ = ctx.load_primary_secondary_processed(backed=False)
    bundle, _ = ctx.load_primary_secondary_bundles()
    times = np.asarray(primary.obs[ctx.time_key], dtype=float)
    source = np.flatnonzero(times == times.min())
    if len(source) != 956:
        raise ValueError("Figure 6 requires all 956 Week 18 starting cells")
    display_positions = np.random.default_rng(4).choice(len(source), size=6, replace=False)
    display = pd.DataFrame(
        {
            "display_index": np.arange(1, len(display_positions) + 1),
            "source_index": display_positions,
            "source_row": source[display_positions],
            "source_cell_type": primary.obs[ctx.cell_type_key].to_numpy()[source[display_positions]],
        }
    )
    display.to_csv(output_dir / "display_cells.csv", index=False)

    latent = np.asarray(primary.obsm["X_latent"][source], dtype=np.float32)
    features = _reconstruct_latent_to_feature(latent, bundle).astype(np.float32)
    erbb4 = list(bundle.var_names).index("ERBB4")
    baseline = features[:, erbb4]
    sd = baseline.std(ddof=0)
    measured = np.asarray(primary.uns["original_gene_info"]["X_before_pca"])[source, erbb4]
    classifier = ctx.load_classifier_bundle()
    classes = np.asarray(classifier["classes"], dtype=str)
    mapper = ctx.build_mapper(device=device)
    model = ctx.load_model().to(device).eval()
    dynamics = ctx.load_dynamic_adata()
    dt = float(ctx.manifest["dt"])
    first, last = float(ctx.time_grid[0]), float(ctx.time_grid[-1])
    dense_times = np.linspace(first, last, round((last - first) / dt) + 1)

    def classify(main, secondary):
        joint = _build_classifier_space_latent(
            train_space=classifier["train_space"],
            main_latent=main,
            sub_latent=secondary,
            mapper=mapper,
            map_batch=classifier["map_batch"],
        )
        return _predict_proba_for_classes(
            classifier=classifier["classifier"], X=joint, target_classes=classes, renormalize_subset=False
        )[0]

    records, support = [], []
    display_paths, population_states = {}, {}
    for z in MAIN_DOSES:
        shifted = features.copy()
        shifted[:, erbb4] += np.float32(z) * sd
        initial_latent = _project_feature_to_latent(shifted, bundle)
        projected = _reconstruct_latent_to_feature(initial_latent, bundle)[:, erbb4]
        for name, reference in [("measured range", measured), ("reconstructed range", baseline)]:
            below, above = projected < reference.min() - 1e-5, projected > reference.max() + 1e-5
            support.append(
                dict(
                    z=z,
                    reference=name,
                    n=len(projected),
                    lower=reference.min(),
                    upper=reference.max(),
                    n_below=below.sum(),
                    n_above=above.sum(),
                    fraction_outside=(below | above).mean(),
                    projected_mean=projected.mean(),
                    projected_min=projected.min(),
                    projected_max=projected.max(),
                    requested_ERBB4_shift=float(z) * float(sd),
                )
            )
        grid = dense_times if z in DISPLAY_DOSES else [first, last]
        with torch.no_grad():
            paths, mass = simulate_trajectory(
                dynamics, model, torch.as_tensor(initial_latent, device=device), 0.0, grid, dt, device
            )
        mass = np.asarray(mass, dtype=float).reshape(len(grid), len(source))
        if not np.isfinite(paths).all() or not np.isfinite(mass).all() or np.any(mass <= 0):
            raise ValueError("Invalid simulated trajectory or particle mass")
        ends = paths[[0, -1]]
        mapped = _map_to_secondary(mapper, ends)["sub_latent"]
        prob = np.stack([classify(x, y) for x, y in zip(ends, mapped)])
        initial, final = [np.average(p, weights=w, axis=0) for p, w in zip(prob, mass[[0, -1]])]
        if not np.allclose([initial.sum(), final.sum()], 1, rtol=0, atol=1e-7):
            raise ValueError("Predicted cell-type probabilities must sum to one")
        for label, p0, p1 in zip(classes, initial, final):
            records.append(
                dict(
                    z=z,
                    cell_type=label,
                    n=len(source),
                    prob_initial=p0,
                    prob_final=p1,
                    relative_total_mass=mass[-1].sum() / mass[0].sum(),
                )
            )
        if z in DISPLAY_DOSES:
            population_states[z] = {
                "RNA": ends[-1],
                "ATAC": mapped[-1],
                "weight": mass[-1] / mass[-1].sum(),
                "probabilities": pd.DataFrame(prob[-1], columns=classes).loc[:, list(FATE_ORDER)],
            }
            exemplars = paths[:, display_positions]
            with torch.no_grad():
                pathway = mapper.T(exemplars.reshape(-1, exemplars.shape[-1])).detach().cpu().numpy()
            display_paths[z] = {"RNA": exemplars, "ATAC": pathway.reshape(*exemplars.shape[:-1], -1)}

    main = pd.DataFrame(records).sort_values(["z", "cell_type"]).reset_index(drop=True)
    baseline_prob = main.loc[main.z.eq(0)].set_index("cell_type")["prob_final"]
    main["delta_final"] = main["prob_final"] - main["cell_type"].map(baseline_prob)
    main = main[["z", "cell_type", "n", "prob_initial", "prob_final", "delta_final", "relative_total_mass"]]
    main.to_csv(output_dir / "erbb4_main_dose_fates.csv", index=False)
    pd.DataFrame(support).to_csv(output_dir / "erbb4_main_dose_support.csv", index=False)
    return main, display, display_paths, dense_times, population_states


def project_erbb4_examples(ctx, reference_dir, display, paths, time_grid, population_states, output_dir):
    """Project each paired comparison jointly into the released RNA and mapped-ATAC UMAPs."""
    primary, _ = ctx.load_primary_secondary_processed(backed=False)
    labels = primary.obs[ctx.cell_type_key].astype(str).to_numpy()
    times = primary.obs[ctx.time_key].to_numpy(dtype=float)
    trajectories, backgrounds, endpoints, checks = [], [], [], []
    doses = sorted(population_states)
    if doses != sorted(paths):
        raise ValueError("Trajectory and terminal-population comparisons must use the same doses")
    for assay, filename in [("RNA", "erbb4_primary.pkl"), ("ATAC", "erbb4_secondary.pkl")]:
        reducer = load_umap(str(Path(reference_dir) / filename), expected_n_components=2)
        background = np.asarray(reducer.embedding_)
        if background.shape != (len(primary), 2):
            raise ValueError(f"Unexpected {assay} UMAP reference size")
        backgrounds.append(
            pd.DataFrame(
                {
                    "space": assay,
                    "source_row": np.arange(len(primary)),
                    "time": times,
                    "cell_type": labels,
                    "umap1": background[:, 0],
                    "umap2": background[:, 1],
                }
            )
        )
        final_states = np.stack([population_states[z][assay] for z in doses])
        example_states = np.stack([paths[z][assay] for z in doses])
        sample = display.source_index.to_numpy(dtype=int)
        np.testing.assert_allclose(example_states[:, -1], final_states[:, sample], rtol=1e-5, atol=1e-5)
        # Endpoints come first, then all earlier time steps of each condition, in time-major order.
        prior_states = example_states[:, :-1]
        dim = final_states.shape[-1]
        joined = np.concatenate((final_states.reshape(-1, dim), prior_states.reshape(-1, dim)))
        _, first, inverse = np.unique(joined, axis=0, return_index=True, return_inverse=True)
        first_order = np.argsort(first)
        unique_xy = apply_umap_transform(reducer, joined[first[first_order]])
        xy = unique_xy[np.argsort(first_order)[inverse]]
        split = len(doses) * final_states.shape[1]
        final_xy = xy[:split].reshape(*final_states.shape[:-1], 2)
        prior_xy = xy[split:].reshape(*prior_states.shape[:-1], 2)
        coordinates = np.concatenate((prior_xy, final_xy[:, None, sample, :]), axis=1)
        np.testing.assert_array_equal(coordinates[:, -1], final_xy[:, sample])
        checks.append(
            {
                "space": assay,
                "dose_low": doses[0],
                "dose_high": doses[-1],
                "input_rows": len(joined),
                "unique_rows": len(first),
                "example_count": len(sample),
                "endpoint_rows_per_dose": final_states.shape[1],
                "steps_per_example": len(time_grid),
                "max_example_to_population_endpoint_umap_difference": 0.0,
            }
        )
        for z, data in zip(doses, coordinates):
            trajectories.append(
                pd.DataFrame(
                    {
                        "space": assay,
                        "z": z,
                        "time": np.repeat(time_grid, len(display)),
                        "display_index": np.tile(display.display_index, len(time_grid)),
                        "source_index": np.tile(sample, len(time_grid)),
                        "source_row": np.tile(display.source_row, len(time_grid)),
                        "source_cell_type": np.tile(display.source_cell_type, len(time_grid)),
                        "umap1": data[:, :, 0].ravel(),
                        "umap2": data[:, :, 1].ravel(),
                    }
                )
            )
        for z, xy in zip(doses, final_xy):
            state = population_states[z]
            weight = state["weight"]
            probabilities = state["probabilities"]
            if not np.isfinite(xy).all() or not np.isclose(weight.sum(), 1):
                raise ValueError(f"Invalid {assay} endpoint coordinates or normalized mass at dose {z}")
            point = pd.DataFrame(
                {
                    "z": z,
                    "space": assay,
                    "source_index": np.arange(len(weight)),
                    "umap1": xy[:, 0],
                    "umap2": xy[:, 1],
                    "terminal_weight": weight,
                }
            )
            for name in FATE_ORDER:
                point["p_" + name.replace("-", "_")] = probabilities[name].to_numpy()
            for name in FATE_ORDER:
                suffix = name.replace("-", "_")
                point["mass_" + suffix] = weight * point["p_" + suffix]
            endpoints.append(point)
    paths = pd.concat(trajectories, ignore_index=True)
    background = pd.concat(backgrounds, ignore_index=True)
    paths.to_csv(Path(output_dir) / "display_trajectories_umap.csv", index=False)
    paths[["space", "z", "time", "display_index", "source_index", "umap1", "umap2"]].to_csv(
        Path(output_dir) / "figure6c_paths.csv", index=False
    )
    background.to_csv(Path(output_dir) / "display_background_umap.csv", index=False)
    endpoints = pd.concat(endpoints, ignore_index=True)
    endpoints.to_csv(Path(output_dir) / "erbb4_endpoints_umap.csv", index=False)
    pd.DataFrame(checks).to_csv(Path(output_dir) / "erbb4_projection_checks.csv", index=False)
    return paths, background, endpoints
