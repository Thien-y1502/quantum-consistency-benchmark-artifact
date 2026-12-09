from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
FROZEN_JSON = PAPER_DIR / "reproducibility" / "p6_results_frozen.json"
STUDIO_V2 = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import OI, apply_style, export_figure, place_panel_top_legend, style_axes  # noqa: E402


def tidy(s: str) -> str:
    return (s.replace(" (W8,dM2)", "").replace(" (W8,dM1)", "")
             .replace(" (W1,dM1)", "").replace(" (W1,dM2)", ""))


def main() -> None:
    apply_style("springer_snjnl", base_font=9.5, title_font=10.0, tick_font=8.9, legend_font=8.5)
    df = pd.read_csv(HERE / "plot_data.csv")
    res = json.loads(FROZEN_JSON.read_text(encoding="utf-8"))
    colors = [OI["blue"], OI["vermilion"], OI["green"], OI["purple"], OI["gold"], OI["sky"], OI["grey"], OI["black"]]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

    panels = [
        ("T2a", "(a) T2a: initial-state transfer", "Max linearity defect", "Unseen-state excess error", "T2a_rq2_lindefect_vs_unseen_excess", "upper right"),
        ("T3", "(b) T3: local-frame transfer", "Max equivariance error", "Gauge-shift excess error", "T3_rq2_equiv_vs_gauge_excess", "upper right"),
        ("T4", "(c) T4: control exploitation", "Invalid-state fraction", "Surrogate-HEOM gap", "T4_rq2_invalid_vs_exploitation_gap", "upper left"),
        ("T2b", "(d) T2b: coupling OOD (negative)", "In-dist. invalid fraction", "Coupling-shift excess", "T2b_rq2_invalid_vs_ood_excess", "upper right"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(6.75, 6.95))
    fig.subplots_adjust(wspace=0.34, hspace=0.82, left=0.12, right=0.98, top=0.86, bottom=0.07)

    # Row-matched title pads so row-sibling panel titles share identical baseline above max legend height
    row_pads = [34.0, 34.0, 52.0, 52.0]

    for idx, (ax, (task, title, xlab, ylab, key, box_loc)) in enumerate(zip(axes.flat, panels)):
        style_axes(ax)
        sub = df[df["task"] == task].copy()
        models = sorted(sub["model"].unique())
        xspan_raw = max(float(sub["x_defect"].max() - sub["x_defect"].min()), 1e-4)
        yspan_raw = max(float(sub["y_excess"].max() - sub["y_excess"].min()), 1e-4)

        for i, m in enumerate(models):
            q = sub[sub["model"] == m]
            xs = q["x_defect"].to_numpy(dtype=float)
            ys = q["y_excess"].to_numpy(dtype=float)
            # Tiny deterministic visual jitter strictly for stacked points near origin (0,0) in T3 / T2b
            if task in ("T3", "T2b") and np.all(xs < 0.001 * xspan_raw) and np.all(np.abs(ys) < 0.02 * yspan_raw):
                ang = 2.0 * np.pi * i / max(1, len(models))
                xs = xs + 0.012 * xspan_raw * np.cos(ang)
                ys = ys + 0.012 * yspan_raw * np.sin(ang)
            ax.scatter(xs, ys, color=colors[i % len(colors)],
                       marker=markers[i % len(markers)], s=48, alpha=0.88,
                       edgecolors="white", lw=0.5, label=tidy(m), zorder=3 + (i % 3))

        rho, lo, hi, n = res[key]
        ax.axhline(0.0, color=OI["grey"], lw=0.9, ls=":", zorder=1)
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)

        y0, y1 = ax.get_ylim()
        span = max(y1 - y0, 1e-4)
        ax.set_ylim(y0 - 0.16 * span, y1 + 0.30 * span)
        x0, x1 = ax.get_xlim()
        xspan = max(x1 - x0, 1e-4)
        ax.set_xlim(x0 - 0.08 * xspan, x1 + 0.08 * xspan)

        txt = rf"$\rho_s = {rho:.2f}$ ($n={n}$)" + "\n" + rf"95% CI $[{lo:.2f}, {hi:.2f}]$"
        if box_loc == "upper left":
            ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left", fontsize=8.6,
                    bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CBD2D9", alpha=0.95), zorder=5)
        else:
            ax.text(0.96, 0.96, txt, transform=ax.transAxes, va="top", ha="right", fontsize=8.6,
                    bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CBD2D9", alpha=0.95), zorder=5)

        if task in ("T3", "T2b"):
            ax.text(0.04, 0.16, "Origin cluster:\nadmissible models", transform=ax.transAxes,
                    va="bottom", ha="left", fontsize=8.5, color=OI["slate"])

        ncol_val = 2 if len(models) <= 4 else 3
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            frameon=True,
            ncol=ncol_val,
            fontsize=8.5,
            columnspacing=0.65,
            handletextpad=0.25,
            borderpad=0.30,
        )
        ax.set_title(title, loc="left", pad=row_pads[idx])

    export_figure(
        fig, HERE, "fig4",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig4.pdf",
        source_csvs=[HERE / "plot_data.csv", FROZEN_JSON],
        preset="springer_snjnl",
        notes="Spearman associations between standard-protocol physical defects and shifted excess error.",
    )


if __name__ == "__main__":
    main()
