from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
FROZEN_JSON = PAPER_DIR / "reproducibility" / "p6_results_frozen.json"
STUDIO_V2 = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import OI, apply_style, export_figure, style_axes  # noqa: E402


def tidy(s: str) -> str:
    return (s.replace(" (W8,dM2)", "").replace(" (W8,dM1)", "")
             .replace(" (W1,dM1)", "").replace(" (W1,dM2)", ""))


def main() -> None:
    apply_style("springer_snjnl", base_font=10.0, title_font=10.2, tick_font=9.4, legend_font=9.0)
    csv_path = HERE / "plot_data.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing required plot_data.csv: {csv_path}")
    if not FROZEN_JSON.exists():
        raise FileNotFoundError(f"Missing required frozen JSON: {FROZEN_JSON}")
    df = pd.read_csv(csv_path)
    for col in ("task", "model", "x_defect", "y_excess"):
        if col not in df.columns or df[col].isna().any():
            raise ValueError(f"Missing or NaN column '{col}' in {csv_path}")
    res = json.loads(FROZEN_JSON.read_text(encoding="utf-8"))
    colors = [OI["blue"], OI["vermilion"], OI["green"], OI["purple"], OI["gold"], OI["sky"], OI["grey"], OI["black"]]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

    panels = [
        ("T2a", "(a) T2a: initial-state transfer", "Max linearity defect", "Unseen-state excess error", "T2a_rq2_lindefect_vs_unseen_excess", "upper right"),
        ("T3", "(b) T3: local-frame transfer", "Max equivariance error", "Gauge-shift excess error", "T3_rq2_equiv_vs_gauge_excess", "upper right"),
        ("T4", "(c) T4: control exploitation", "Invalid-state fraction", "Surrogate-HEOM gap", "T4_rq2_invalid_vs_exploitation_gap", "upper left"),
        ("T2b", "(d) T2b: coupling OOD (neg.)", "In-dist. invalid fraction", "Coupling-shift excess", "T2b_rq2_invalid_vs_ood_excess", "upper right"),
    ]

    # Calibrated for Springer sn-jnl (373.5 pt = 5.188 in -> scale ~ 0.94)
    fig, axes = plt.subplots(2, 2, figsize=(5.35, 7.20))
    fig.subplots_adjust(wspace=0.42, hspace=1.12, left=0.14, right=0.97, top=0.82, bottom=0.07)

    # Row-matched title pads giving generous vertical clearance above multi-row legends in (b) and (d)
    row_pads = [62.0, 62.0, 78.0, 78.0]

    for idx, (ax, (task, title, xlab, ylab, key, box_loc)) in enumerate(zip(axes.flat, panels)):
        style_axes(ax)
        sub = df[df["task"] == task].copy()
        if sub.empty:
            raise ValueError(f"Empty task slice '{task}'")
        models = sorted(sub["model"].unique())
        xspan_raw = max(float(sub["x_defect"].max() - sub["x_defect"].min()), 1e-4)
        yspan_raw = max(float(sub["y_excess"].max() - sub["y_excess"].min()), 1e-4)

        for i, m in enumerate(models):
            q = sub[sub["model"] == m]
            xs = q["x_defect"].to_numpy(dtype=float)
            ys = q["y_excess"].to_numpy(dtype=float)
            if task in ("T3", "T2b") and np.all(xs < 0.001 * xspan_raw) and np.all(np.abs(ys) < 0.02 * yspan_raw):
                ang = 2.0 * np.pi * i / max(1, len(models))
                xs = xs + 0.012 * xspan_raw * np.cos(ang)
                ys = ys + 0.012 * yspan_raw * np.sin(ang)
            ax.scatter(xs, ys, color=colors[i % len(colors)],
                       marker=markers[i % len(markers)], s=44, alpha=0.88,
                       edgecolors="white", lw=0.5, label=tidy(m), zorder=3 + (i % 3))

        rho, lo, hi, n = res[key]
        ax.axhline(0.0, color=OI["grey"], lw=0.9, ls=":", zorder=1)
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)

        y0, y1 = ax.get_ylim()
        span = max(y1 - y0, 1e-4)
        ax.set_ylim(y0 - 0.16 * span, y1 + 0.36 * span)
        x0, x1 = ax.get_xlim()
        xspan = max(x1 - x0, 1e-4)
        left_pad = 0.12 if task == "T2b" else 0.08
        ax.set_xlim(x0 - left_pad * xspan, x1 + 0.08 * xspan)

        txt = rf"$\rho_s = {rho:.2f}$ ($n={n}$)" + "\n" + rf"95% CI $[{lo:.2f}, {hi:.2f}]$"
        stat_bbox = dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#CBD2D9", alpha=1.0)
        if box_loc == "upper left":
            ax.text(0.07, 0.96, txt, transform=ax.transAxes, va="top", ha="left", fontsize=9.0,
                    linespacing=1.32, bbox=stat_bbox, zorder=8)
        else:
            ax.text(0.96, 0.96, txt, transform=ax.transAxes, va="top", ha="right", fontsize=9.0,
                    linespacing=1.32, bbox=stat_bbox, zorder=8)

        # Clean opaque-masked origin cluster callouts strictly in empty whitespace with clean pointers to (0,0)
        if task == "T3":
            ax.text(
                2.25, 0.045, "Origin cluster:\nadmissible models",
                va="center", ha="left", fontsize=8.8, color=OI["slate"], linespacing=1.18,
                bbox=dict(fc="white", alpha=1.0, ec="none", pad=2.0), zorder=8,
            )
            ax.add_patch(
                FancyArrowPatch(
                    (2.12, 0.012), (0.28, 0.004),
                    arrowstyle="-|>,head_length=4.0,head_width=2.3", mutation_scale=1.0,
                    color=OI["slate"], lw=1.0, shrinkA=0, shrinkB=4.0, zorder=7,
                )
            )
        elif task == "T2b":
            ax.text(
                0.0020, -0.048, "Origin cluster:\nadmissible models",
                va="center", ha="left", fontsize=8.8, color=OI["slate"], linespacing=1.18,
                bbox=dict(fc="white", alpha=1.0, ec="none", pad=2.0), zorder=8,
            )
            ax.add_patch(
                FancyArrowPatch(
                    (0.0005, -0.036), (0.0, -0.004),
                    arrowstyle="-|>,head_length=4.0,head_width=2.3", mutation_scale=1.0,
                    color=OI["slate"], lw=1.0, shrinkA=0, shrinkB=4.5, zorder=7,
                )
            )

        ncol_val = 2
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            frameon=True,
            ncol=ncol_val,
            fontsize=8.8,
            columnspacing=0.45,
            handletextpad=0.18,
            borderpad=0.26,
            markerscale=0.88,
        )
        ax.set_title(title, loc="left", pad=row_pads[idx])

    export_figure(
        fig, HERE, "fig4",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig4.pdf",
        source_csvs=[HERE / "plot_data.csv", FROZEN_JSON],
        preset="springer_snjnl",
        notes="V3 print-size calibrated (sn-jnl) Spearman associations between physical defects and shifted excess error.",
    )


if __name__ == "__main__":
    main()
