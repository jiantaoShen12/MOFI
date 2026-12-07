"""Plot PRTG from the released fit or archived population means."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


DAYS = (4, 7, 9, 11, 12, 18, 21, 26, 31, 61)
COMPONENTS = [f"pc_{number:02d}" for number in range(1, 51)]


def decode_prtg(directory):
    """Decode each historical assay and time using its archived PRTG loading."""
    directory = Path(directory)
    latent = pd.read_csv(directory / "daily_latent_means.csv", float_precision="round_trip")
    decoders = pd.read_csv(directory / "prtg_decoders.csv", float_precision="round_trip")
    result = []
    for assay in ("RNA", "ATAC"):
        decoder = decoders.loc[decoders.assay.eq(assay) & decoders.gene.eq("PRTG")].iloc[0]
        days = pd.DataFrame({"gene": "PRTG", "assay": assay, "day": DAYS, "time_index": np.arange(len(DAYS))})
        for column, kind in [("observed", "observed_mean"), ("predicted", "mass_weighted_prediction")]:
            stage = latent.loc[latent.assay.eq(assay) & latent.mean_kind.eq(kind)]
            ordered = stage.set_index("day", verify_integrity=True).loc[list(DAYS), COMPONENTS]
            days[column] = ordered.to_numpy(dtype=float) @ decoder[COMPONENTS].to_numpy(dtype=float) + float(decoder.center)
        result.append(days)
    return pd.concat(result, ignore_index=True)


def current_fit_prtg(directory):
    """Read the released fit at the same ten stages as the manuscript panel."""
    directory = Path(directory)
    times = np.arange(len(DAYS))
    result = []
    for assay, modality in (("RNA", "main_var"), ("ATAC", "sec_var")):
        stage = pd.DataFrame({"gene": "PRTG", "assay": assay, "day": DAYS, "time_index": times})
        for column, kind in (("observed", "real"), ("predicted", "pred")):
            markers = pd.read_csv(directory / f"{modality}_marker_{kind}.csv")
            values = markers.loc[markers.marker.eq("PRTG")].set_index("time", verify_integrity=True)
            stage[column] = values.loc[times, "mean_expr"].to_numpy(dtype=float)
        result.append(stage)
    return pd.concat(result, ignore_index=True)


def render_figure5c(rows, gene, output_dir, *, historical=True):
    """Render the ten modeled/observed samples in original sampling-stage order."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    days = list(DAYS)
    rna_line, atac_line = "#3B6188", "#B64037"
    rna_point, atac_point = "#2D5473", "#712922"
    ink = "#231F20"
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in available), "sans-serif")
    width, height = 282, 183
    raw_left, raw_bottom = 298, 402.89
    fig = plt.figure(figsize=(width / 72, height / 72), facecolor="white")
    pos = ((344.378 - raw_left) / width, (424.507 - raw_bottom) / height, 187.479 / width, 124.180 / height)
    rna = fig.add_axes(pos)
    atac = rna.twinx()
    staged = np.arange(10)
    for assay, axis, line_color, point_color, line_style, marker, size in [
        ("RNA", rna, rna_line, rna_point, "-", "o", 4.338),
        ("ATAC", atac, atac_line, atac_point, (0, (5, 2)), "D", 3.757),
    ]:
        group = rows.loc[(rows["gene"] == gene) & (rows["assay"] == assay)].sort_values("time_index")
        if (
            group["day"].tolist() != days
            or not np.isfinite(group[["predicted", "observed"]].to_numpy()).all()
        ):
            raise ValueError(
                f"{assay} needs one finite observation and prediction on every Fig. 5C sampling day"
            )
        axis.plot(
            staged,
            group["predicted"],
            color=line_color,
            linestyle=line_style,
            lw=1.402,
            solid_capstyle="projecting",
            dash_capstyle="butt",
            zorder=2,
        )
        axis.plot(
            staged,
            group["observed"],
            color=point_color,
            marker=marker,
            ls="none",
            ms=size,
            mec="white",
            mew=0.449,
            zorder=3,
        )
        axis.spines["top"].set_visible(False)
        axis.tick_params(
            axis="y", colors=line_color, direction="out", width=0.561, length=1.96, labelsize=8.99, pad=2.25
        )
    rna.spines["left"].set_color(rna_line)
    rna.spines["left"].set_linewidth(0.841)
    rna.spines["right"].set_visible(False)
    rna.spines["bottom"].set_color(ink)
    rna.spines["bottom"].set_linewidth(0.561)
    atac.spines["right"].set_color(atac_line)
    atac.spines["right"].set_linewidth(0.841)
    atac.spines["left"].set_visible(False)
    atac.spines["bottom"].set_visible(False)
    if historical and gene in ("PRTG", "GPM6A"):
        rna.set_ylim((424.507 - 455.0) / 15.0, (548.687 - 455.0) / 15.0)
        rna.set_yticks([0, 1.5, 3, 4.5, 6], labels=["0.0", "1.5", "3.0", "4.5", "6.0"])
        atac.set_ylim((424.507 - 443.0) / 74.0, (548.687 - 443.0) / 74.0)
        atac.set_yticks(np.arange(0, 1.41, 0.2), labels=["0.00", "", "0.40", "", "", "1.00", "", "1.40"])
    elif historical and gene == "STMN2":
        rna.set_ylim((424.507 - 456.8) / 21.5, (548.687 - 456.8) / 21.5)
        rna.set_yticks(range(5), labels=[f"{i:.1f}" for i in range(5)])
        rate = (536.759 - 427.219) / (0.40 - 0.05)
        atac.set_ylim(0.05 + (424.507 - 427.219) / rate, 0.05 + (548.687 - 427.219) / rate)
        atac.set_yticks(np.arange(0.05, 0.401, 0.05), labels=["0.05", "", "0.15", "", "", "0.30", "", "0.40"])
    rna.set_axisbelow(True)
    rna.yaxis.grid(True, color="#e6e6e6", linestyle="--", linewidth=0.40)
    rna.set_xlim(-0.45, 9.45)
    rna.set_xticks([0, 2, 4, 6, 8, 9], labels=["D4", "D9", "D12", "D21", "D31", "D61"])
    rna.tick_params(axis="x", colors=ink, length=1.96, width=0.561, labelsize=8.99, pad=2.25)
    for axis in (rna, atac):
        for tick in axis.get_xticklabels() + axis.get_yticklabels():
            tick.set_family(family)

    def point(x, y):
        return (x - raw_left) / width, (y - raw_bottom) / height

    def label(x, y, s, size=8.44, **kwargs):
        fig.text(
            *point(x, y),
            s,
            color=kwargs.pop("color", ink),
            fontsize=size,
            va="baseline",
            family=family,
            **kwargs,
        )

    def sample(x0, x1, y, color, style):
        x0p, yp = point(x0, y)
        x1p, _ = point(x1, y)
        fig.add_artist(
            Line2D(
                [x0p, x1p],
                [yp, yp],
                transform=fig.transFigure,
                color=color,
                linewidth=1.402,
                linestyle=style,
                dash_capstyle="butt",
            )
        )

    sample(416.584, 431.702, 542.222, rna_line, "-")
    sample(415.471, 432.354, 529.268, atac_line, (0, (5, 2)))
    label(439.106, 538.365, f"{gene}| RNA")
    label(439.106, 526.314, f"{gene}| ATAC")
    for y, mark, color, ms, txt, ty in [
        (445.222, "o", rna_point, 8.173, "Real RNA", 443.004),
        (433.268, "D", atac_point, 7.078, "Real ATAC", 431.051),
    ]:
        fx, fy = point(352.362, y)
        fig.add_artist(
            Line2D(
                [fx],
                [fy],
                transform=fig.transFigure,
                marker=mark,
                ms=ms,
                ls="none",
                mfc=color,
                mec="white",
                mew=0.449,
            )
        )
        label(367.556, ty, txt)
    label(300.738, 566.869, "C", 15, fontweight="bold")
    title = f"{gene} RNA and ATAC dynamics" if historical else f"{gene} dynamics (released fit)"
    label(340.058, 567.294, title, 12, fontweight="bold")
    label(
        319.353,
        470.969,
        "RNA value",
        8.99,
        rotation=90,
        rotation_mode="anchor",
        color=rna_line,
        fontweight="bold",
    )
    label(
        563.376,
        452.959,
        "ATAC VALUE",
        8.99,
        rotation=90,
        rotation_mode="anchor",
        color=atac_line,
        fontweight="bold",
    )
    label(438, 403.66, "Time", 8.99, ha="center", fontweight="bold")
    result = output_dir / f"figure5c_{gene.lower()}.png"
    fig.savefig(result, dpi=300)
    fig.savefig(result.with_suffix(".svg"))
    fig.savefig(result.with_suffix(".pdf"))
    plt.close(fig)
    return result
