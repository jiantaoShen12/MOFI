"""Write the four data-only Figure 6C insets using the original trajectory renderer.

From a MOFI checkout run, for example:
python figure6c_native_maps.py --data results/figure6_revised --out results/figure6_revised/native_maps --repo-root .

The input directory contains display_background_umap.csv, erbb4_examples_umap.csv,
and erbb4_endpoints_umap.csv. Supply --background to read the observed reference
CSV from another directory. The six tracked sources and both frozen UMAP fits
are identical across the two conditions. The ATAC positions are mapped from RNA.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, to_hex
from matplotlib.path import Path as PolygonPath
import numpy as np
import pandas as pd


# Fixed to the original published-layout PDF's clipped plot windows.
# Lengths, origins, clipping boxes, scales and offsets are in PDF points.
# All three coordinate systems used below have a bottom-left origin.
GEOMETRY = {
    "RNA": {
        "points_per_umap": 12.7223659179,
        "native_origin": (105.9787793322, 132.6648912099),
        "native_axis_box": (44.546875, 58.8204615212, 364.5527569204, 315.9395384788),
        "native_clip": (45.0, 59.28, 364.55, 315.92),
        "master": {
            0: (0.5176, 0.52209, 15.65787, 196.38034, 153.73760, 352.20869),
            2: (0.52405, 0.52876, 203.13779, 194.98534, 342.93725, 352.80240),
        },
    },
    "ATAC": {
        "points_per_umap": 14.1948822704,
        "native_origin": (141.1080863541, 130.6363802848),
        "native_axis_box": (37.046875, 70.7481886573, 357.0527569204, 304.0118113427),
        "native_clip": (37.5, 71.21002, 357.05, 304.0),
        "master": {
            0: (0.51864, 0.58289, 19.17116, 28.78266, 159.76863, 85.08020),
            2: (0.54064, 0.57563, 207.74617, 29.29963, 354.30758, 84.89600),
        },
    },
}


def find_file(directory, *names):
    for name in names:
        path = directory / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"{directory} does not contain any of {names}")


def affine(xscale, yscale, dx, dy):
    return np.array([[xscale, 0.0, dx], [0.0, yscale, dy], [0.0, 0.0, 1.0]])


def coordinates(points, matrix):
    values = np.asarray(points, dtype=float)
    return values @ matrix[:2, :2].T + matrix[:2, 2]


def map_geometry(space, dose):
    geo = GEOMETRY[space]
    scale = geo["points_per_umap"]
    native = affine(scale, scale, *geo["native_origin"])
    x1, y1, x2, y2 = geo["native_clip"]
    inner = affine(1.0, 1.0, -x1, -y1) @ native
    xs, ys, dx, dy, hx, hy = geo["master"][dose]
    master = affine(xs, ys, dx, dy) @ native
    visible = coordinates([[x1, y1], [x2, y2]], np.linalg.inv(native))
    ax = geo["native_axis_box"]
    original = coordinates([[ax[0], ax[1]], [ax[2], ax[3]]], np.linalg.inv(native))
    return {
        "width": x2 - x1,
        "height": y2 - y1,
        "native": native,
        "inner": inner,
        "master": master,
        "xlim": visible[:, 0],
        "ylim": visible[:, 1],
        "axis": original,
        "hex_xy": np.array([hx, hy]),
    }


def describe_reference(geometry, background):
    # The original artwork has a six-sided, flat-topped polygon of fixed paper size.
    # Count all observed background cell labels, independent of the inferred paths.
    vertices = geometry["hex_xy"] + np.array(
        [
            [9.6, 0.0],
            [4.8, -8.31384],
            [-4.8, -8.31384],
            [-9.6, 0.0],
            [-4.8, 8.31384],
            [4.8, 8.31384],
            [9.6, 0.0],
        ]
    )
    inv = np.linalg.inv(geometry["master"])
    polygon_umap = coordinates(vertices, inv)
    inside = PolygonPath(polygon_umap).contains_points(background[["umap1", "umap2"]].to_numpy())
    counts = background.loc[inside, "cell_type"].value_counts().to_dict()
    return {
        "original_center_in_master_points": geometry["hex_xy"].tolist(),
        "original_center_in_umap": coordinates([geometry["hex_xy"]], inv)[0].tolist(),
        "original_vertices_in_umap": polygon_umap.tolist(),
        "observed_count": int(inside.sum()),
        "all_observed_IN_MGE": int((background.cell_type == "IN-MGE").sum()),
        "observed_counts_by_cell_type": {str(k): int(v) for k, v in counts.items()},
        "IN_MGE_purity": float(counts.get("IN-MGE", 0) / inside.sum()),
    }


def render_inner(ax, path, observed, renderer, cell_type_colors):
    # Use the same background and endpoint primitives as plot_ode_v3. The glow,
    # line and midpoint-arrow settings reproduce its trajectory drawing block.
    obs = observed.sort_values(["time", "source_row"], kind="stable")
    xy = obs[["umap1", "umap2"]].to_numpy()
    cmap = renderer._build_traj_cmap("sunset1")
    norm = Normalize(0.0, 4.0)
    renderer._draw_background(
        ax,
        xy,
        obs.cell_type.to_numpy(dtype=str),
        cell_type_colors,
        "auto",
        cmap=cmap,
        norm=norm,
        is_time_color=False,
    )
    for _, group in path.groupby("display_index", sort=True):
        group = group.sort_values("time")
        t = group.time.to_numpy()
        pts = group[["umap1", "umap2"]].to_numpy()
        if len(pts) != 81 or not np.isfinite(pts).all() or not np.allclose(t, np.linspace(0.0, 4.0, 81)):
            raise ValueError("Each displayed source must contain all 81 frozen, time-aligned positions")
        segments = np.stack([pts[:-1], pts[1:]], axis=1)
        colors = cmap(norm((t[:-1] + t[1:]) / 2.0))
        progress = np.linspace(0.45, 1.0, len(segments))
        for opacity, width, level in ((0.11, 3.9, 2), (0.78, 1.4, 3)):
            stroke = colors.copy()
            stroke[:, 3] = opacity * progress
            ax.add_collection(
                LineCollection(segments, colors=stroke, linewidths=width, capstyle="round", zorder=level)
            )
        mid = (len(t) - 1) // 2
        ax.annotate(
            "",
            xy=pts[mid + 1],
            xytext=pts[mid - 1],
            arrowprops=dict(
                arrowstyle="-|>", color=cmap(norm(float(t[mid]))), lw=0, mutation_scale=8, alpha=0.85
            ),
            zorder=3.4,
        )
        renderer._draw_endpoints(ax, pts, t, 0, len(t) - 1, norm, cmap)
    return cmap


def write_insets(data, out, background_path=None, *, svg=False):
    from downstream.plotting.hc_author5_palette import AUTHOR5_COLORS
    from CytoBridge.pl import plot_ode_v3 as renderer

    # CytoBridge exports a function under the module name in some package versions.
    if not hasattr(renderer, "_draw_background"):
        from importlib import import_module

        renderer = import_module("CytoBridge.pl.plot_ode_v3")
    out.mkdir(parents=True, exist_ok=True)
    bfile = background_path or find_file(data, "display_background_umap.csv")
    bg = pd.read_csv(bfile)
    paths = pd.read_csv(find_file(data, "erbb4_examples_umap.csv", "display_trajectories_umap.csv"))
    ends = pd.read_csv(find_file(data, "erbb4_endpoints_umap.csv"))
    if set(paths.z) != {0, 2} or set(paths.space) != {"RNA", "ATAC"}:
        raise ValueError("The source must contain the paired zero and +2 SD predictions in both modalities")
    manifest = {
        "conventions": "Matrices act on [UMAP1, UMAP2, 1] column vectors. Native PDF, inner inset PDF and the 595 by 819-point master use bottom-left coordinates. For a top-left reader use y_top=height-y.",
        "original_plotting_source": "CytoBridge/pl/tf/perturb.py and CytoBridge/pl/plot_ode_v3.py",
        "source": "6,163 observations grouped by time in each modality; six previously selected source trajectories at each of two doses",
        "axes_calibration": "Data-unit scales and native coordinate origins calibrated on tick positions of the two original Figure 6C form XObjects; native clips and placement affine matrices taken from the four form wrappers.",
        "background": "RNA observed 50D latent and the mapped ATAC counterparts of the same observed RNA reference, from the released UMAP embeddings.",
        "background_palette": "Named AUTHORS' five-cell palette from downstream/plotting/hc_author5_palette.py; each raw RGB and single-layer opacity matches the embedded background of all four original manuscript forms.",
        "background_marker_alpha": 0.18,
        "path_time": "All 81 originally computed UMAP points at t=0..4 in 0.05 steps, mean segment time controls sunset1 color.",
        "annotation": "The observed-only audit describes the intact master hexagons. Inset PDFs contain only the colored background, six trajectories, their original arrows, and start/end markers.",
        "maps": {},
    }
    settings = {
        "font.family": "Arial",
        "font.size": 9,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.bbox": None,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.facecolor": "white",
    }
    with matplotlib.rc_context(settings):
        for space in ("RNA", "ATAC"):
            background = bg[bg.space == space]
            if len(background) != 6163 or background.source_row.nunique() != 6163:
                raise ValueError("Each backdrop must contain every observed reference row exactly once")
            _, handles = renderer._build_bg_palette(background.cell_type.to_numpy(), AUTHOR5_COLORS)
            colors = {h.get_label(): to_hex(h.get_markerfacecolor()) for h in handles}
            for dose in (0, 2):
                geometry = map_geometry(space, dose)
                path = paths[(paths.space == space) & (paths.z == dose)]
                endpoint = ends[(ends.space == space) & (ends.z == dose)].set_index("source_index")
                last = path[path.time == 4].set_index("source_index")
                if len(endpoint) != 956 or len(last) != 6:
                    raise ValueError("Incomplete endpoint cohort")
                np.testing.assert_array_equal(
                    last[["umap1", "umap2"]], endpoint.loc[last.index, ["umap1", "umap2"]]
                )
                fig = plt.figure(figsize=(geometry["width"] / 72, geometry["height"] / 72), dpi=300)
                ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
                ax.set_xlim(*geometry["xlim"])
                ax.set_ylim(*geometry["ylim"])
                ax.set_aspect("equal", adjustable="box")
                ax.set_axis_off()
                cmap = render_inner(ax, path, background, renderer, AUTHOR5_COLORS)
                fig.canvas.draw()
                test = path[["umap1", "umap2"]].to_numpy()
                np.testing.assert_allclose(
                    ax.transData.transform(test) * 72.0 / fig.dpi,
                    coordinates(test, geometry["inner"]),
                    rtol=0,
                    atol=1e-7,
                )
                stem = f"figure6c_{space.lower()}_z{dose}"
                fig.savefig(out / (stem + ".pdf"), dpi=300, bbox_inches=None, pad_inches=0)
                fig.savefig(out / (stem + ".png"), dpi=300, bbox_inches=None, pad_inches=0)
                if svg:
                    fig.savefig(out / (stem + ".svg"), dpi=300, bbox_inches=None, pad_inches=0)
                plt.close(fig)
                payload = {
                    "file": stem + ".pdf",
                    "size_points": [geometry["width"], geometry["height"]],
                    "native_axis_full_umap_limits_xyxy": geometry["axis"].reshape(-1).tolist(),
                    "inset_visible_x_limits": geometry["xlim"].tolist(),
                    "inset_visible_y_limits": geometry["ylim"].tolist(),
                    "original_native_crop_pdf_xyxy": list(GEOMETRY[space]["native_clip"]),
                    "source_background_colors": colors,
                    "time_cmap_at_0_1_2_3_4": [to_hex(cmap(t / 4)) for t in [0.0, 1.0, 2.0, 3.0, 4.0]],
                    "n_observed": len(background),
                    "n_reference_paths": 6,
                    "n_positions_per_path": 81,
                    "original_region": describe_reference(geometry, background),
                }
                for key in ["native", "inner", "master"]:
                    payload["umap_to_" + key + "_pdf"] = geometry[key].tolist()
                    payload[key + "_pdf_to_umap"] = np.linalg.inv(geometry[key]).tolist()
                manifest["maps"][stem] = payload
    (out / "figure6c_native_geometry.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--background", type=Path)
    parser.add_argument("--svg", action="store_true", help="Also export each native inset as an SVG")
    parser.add_argument(
        "--repo-root", type=Path, help="Path to a MOFI checkout when CytoBridge is not installed"
    )
    args = parser.parse_args()
    if args.repo_root is not None:
        root = args.repo_root.resolve()
        sys.path[:0] = [str(root / "src"), str(root)]
    write_insets(args.data, args.out, args.background, svg=args.svg)
