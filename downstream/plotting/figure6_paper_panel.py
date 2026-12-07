"""Rebuild the original Figure 6C–D frames from the released cortical inference."""

import argparse
from importlib import import_module
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.patches import Ellipse, Polygon, Rectangle
from matplotlib.text import Annotation
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

from downstream.plotting.figure6_erbb4 import DISPLAY_DOSES, MAIN_DOSES
from downstream.plotting.figure6c_native_maps import map_geometry, render_inner
from downstream.plotting.hc_author5_palette import AUTHOR5_COLORS


CONFIG = Path(__file__).resolve().parents[2] / "configs/analysis_inputs"
COLUMNS = ("IN-MGE", "IN-CGE", "IPC", "IN-fetal", "RG")
WIDTH, TOP, BOTTOM = 595, 415, 819


def _trajectory_insets(fig, frame, data, positions, doses):
    renderer = import_module("CytoBridge.pl.plot_ode_v3")
    bg = pd.read_csv(data / "display_background_umap.csv")
    paths = pd.read_csv(data / "figure6c_paths.csv")
    endpoints = pd.read_csv(data / "erbb4_endpoints_umap.csv")
    height = BOTTOM - TOP
    for i, (space, dose) in enumerate((s, z) for s in ("RNA", "ATAC") for z in doses):
        backdrop = bg[bg.space == space]
        track = paths[(paths.space == space) & (paths.z == dose)]
        end = endpoints[(endpoints.space == space) & (endpoints.z == dose)].set_index("source_index")
        last = track[track.time == 4].set_index("source_index")
        if len(backdrop) != 6163 or len(end) != 956 or len(last) != 6:
            raise ValueError(
                "The original layout uses 6,163 reference cells and six paths from all 956 sources"
            )
        np.testing.assert_array_equal(last[["umap1", "umap2"]], end.loc[last.index, ["umap1", "umap2"]])
        x, y, X, Y = positions[i]
        # The left and right Illustrator viewports have fixed placement for each assay.
        geometry = map_geometry(space, (0, 2)[i % 2])
        ax = fig.add_axes([x / WIDTH, (BOTTOM - Y) / height, (X - x) / WIDTH, (Y - y) / height])
        ax.set(xlim=geometry["xlim"], ylim=geometry["ylim"], aspect="auto")
        ax.set_axis_off()
        render_inner(ax, track, backdrop, renderer, AUTHOR5_COLORS)
        scale = np.sqrt((X - x) * (Y - y) / (geometry["width"] * geometry["height"]))
        for artist in ax.collections:
            if isinstance(artist, PathCollection):
                artist.set_sizes(artist.get_sizes() * scale**2)
            if isinstance(artist, (LineCollection, PathCollection)):
                artist.set_linewidths(artist.get_linewidths() * scale)
        for artist in ax.texts:
            if isinstance(artist, Annotation) and artist.arrow_patch is not None:
                artist.arrow_patch.set_mutation_scale(8 * scale)
        # These observed-reference polygons mark the same IN-MGE region in both conditions.
        rcx, rcy = geometry["hex_xy"]
        center = np.array((rcx, BOTTOM - rcy))
        verts = np.array(
            [[9.6, 0.0], [4.8, -8.314], [-4.8, -8.314], [-9.6, 0.0], [-4.8, 8.314], [4.8, 8.314]]
        )
        frame.add_patch(
            Polygon(center + verts, closed=True, fill=False, edgecolor="#ed3324", lw=0.85, zorder=7)
        )
        frame.text(center[0] + 11, center[1] + 3, "IN-MGE", fontsize=8.2, color="#352d30", zorder=7)


def _heatmap(ax, data, lookup, doses):
    records = pd.read_csv(data / "erbb4_main_dose_fates.csv")
    table = records.pivot(index="z", columns="cell_type", values="prob_final").loc[list(doses), list(COLUMNS)]
    if set(records.n) != {956} or not np.allclose(table.sum(axis=1), 1):
        raise ValueError("The heatmap requires all five class probabilities for each full-population dose")
    color_positions = np.rint(table.to_numpy() * (len(lookup) - 1)).astype(int)
    for i, row in enumerate(lookup[color_positions]):
        for j, rgb in enumerate(row):
            ax.add_patch(
                Rectangle(
                    (468.6 + j * 18.94, 456.15 + i * 40.29),
                    19.06,
                    40.41,
                    facecolor=rgb,
                    edgecolor="none",
                    zorder=2,
                )
            )
    ax.add_patch(
        Rectangle((468.6, 456.15), 94.70, 282.03, facecolor="none", edgecolor="#4d4d4f", lw=0.62, zorder=3)
    )
    ax.imshow(
        lookup[None, :, :],
        extent=(469.5, 564.15, 789.6, 781.99),
        aspect="auto",
        interpolation="nearest",
        zorder=2,
    )
    # The original arrow reads from the lowest dose at the top to the largest at the bottom.
    gradient = np.linspace([0.83, 0.92, 0.94], [0.12, 0.15, 0.30], 180).reshape(-1, 1, 3)
    ax.imshow(
        gradient, extent=(435.0, 436.4, 727.0, 456.0), aspect="auto", interpolation="bilinear", zorder=3
    )
    ax.add_patch(
        Polygon(
            [(430.7, 720.0), (435.8, 732.0), (440.9, 720.0), (435.8, 723.0)],
            closed=True,
            facecolor="#2b324f",
            edgecolor="none",
            zorder=3,
        )
    )


@plt.rc_context(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.bbox": None,
    }
)
def render_erbb4_paper_panels(data, output_dir, *, display_doses=DISPLAY_DOSES, main_doses=MAIN_DOSES):
    """Save the original two-by-two trajectory frame and single seven-by-five heatmap."""
    data, output_dir = Path(data), Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    if len(display_doses) != 2 or display_doses[0] != 0 or len(main_doses) != 7:
        raise ValueError(
            "The figure has two visualization conditions beginning at zero and seven heatmap rows"
        )
    layout = json.loads((CONFIG / "hc_figure6_panel_layout.json").read_text(encoding="utf-8"))
    lut = pd.read_csv(CONFIG / "hc_figure6d_colorbar_srgb.csv")
    np.testing.assert_allclose(lut.probability, np.linspace(0, 1, 197))
    lookup = lut[["red", "green", "blue"]].to_numpy() / 255.0
    fig = plt.figure(figsize=(WIDTH / 72, (BOTTOM - TOP) / 72), facecolor="white")
    frame = fig.add_axes([0, 0, 1, 1], label="original_frame", zorder=5)
    frame.patch.set_visible(False)
    frame.set_xlim(0, WIDTH)
    frame.set_ylim(BOTTOM, TOP)
    frame.set_axis_off()
    _trajectory_insets(fig, frame, data, layout["viewports"], display_doses)
    _heatmap(frame, data, lookup, main_doses)
    frame.imshow(
        np.array(layout["time_gradient_rgb"])[None, :, :] / 255.0,
        extent=(41.3, 196.6, 784.8, 768.6),
        aspect="auto",
        interpolation="bilinear",
        zorder=2,
    )
    for x0, y0, x1, y1, width, color in layout["line_segments"]:
        frame.plot([x0, x1], [y0, y1], color=color, lw=width, solid_capstyle="butt", zorder=4)
    for x0, y0, x1, y1, color in layout["legend_dots"]:
        frame.add_patch(
            Ellipse(((x0 + x1) / 2, (y0 + y1) / 2), x1 - x0, y1 - y0, color=color, lw=0, zorder=4)
        )
    text_vars = {f"dose_{i}": (f"{z:+g}" if z else "0") for i, z in enumerate(main_doses)}
    text_vars["treated_title"] = f"ERBB4 increase (z = {display_doses[1]:+g})"
    for label in layout["text"]:
        dose_tick = label["text"].startswith("{dose_")
        frame.text(
            467.1 if dose_tick else label["x"],
            label["y"],
            label["text"].format(**text_vars),
            fontsize=label["size"],
            rotation=label["rotation"],
            rotation_mode="anchor",
            color=label["color"],
            weight=label["weight"],
            ha="right" if dose_tick else "left",
            va="baseline",
            zorder=6,
        )
    panels = [("figure6cd_erbb4", 0, WIDTH), ("figure6c_erbb4", 0, 410), ("figure6d_erbb4", 412, WIDTH)]
    for name, left, right in panels:
        bbox = Bbox.from_extents(left / 72, 0, right / 72, (BOTTOM - TOP) / 72)
        for extension in ("png", "pdf", "svg"):
            fig.savefig(output_dir / f"{name}.{extension}", dpi=300, bbox_inches=bbox, pad_inches=0)
    plt.close(fig)
    return output_dir / "figure6c_erbb4.png", output_dir / "figure6d_erbb4.png"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    render_erbb4_paper_panels(args.data, args.output_dir)
