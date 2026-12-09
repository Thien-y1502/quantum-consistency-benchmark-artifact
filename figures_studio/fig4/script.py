from pathlib import Path
import json
import sys
import pandas as pd
import matplotlib.pyplot as plt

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
    apply_style("springer_snjnl", base_font=9.8, title_font=10.3, tick_font=9.1, legend_font=8.6)
    df = pd.read_csv(HERE / "plot_data.csv")
    res = json.loads(FROZEN_JSON.read_text(encoding="utf-8"))
    colors = [OI["blue"], OI["vermilion"], OI["green"], OI["purple"], OI["gold"], OI["sky"], OI["grey"], OI["black"]]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

    panels = [
        ("T2a", "(a) T2a: initial-state transfer", "Max linearity defect", "Unseen-state excess error", "T2a_rq2_lindefect_vs_unseen_excess", "upper right", "lower right"),
        ("T3", "(b) T3: local-frame transfer", "Max equivariance error", "Gauge-shift excess error", "T3_rq2_equiv_vs_gauge_excess", "upper right", "lower right"),
        ("T4", "(c) T4: control exploitation", "Invalid-state fraction", "Surrogate-HEOM control gap", "T4_rq2_invalid_vs_exploitation_gap", "upper left", "lower right"),
        ("T2b", "(d) T2b: bath-coupling OOD (negative)", "In-dist. invalid fraction", "Coupling-shift excess error", "T2b_rq2_invalid_vs_ood_excess", "upper right", "lower left"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 8.8))
    fig.subplots_adjust(wspace=0.25, hspace=0.62, left=0.09, right=0.98, top=0.90, bottom=0.08)

    for ax, (task, title, xlab, ylab, key, box_loc, leg_loc) in zip(axes.flat, panels):
        style_axes(ax)
        sub = df[df["task"] == task]
        models = sorted(sub["model"].unique())
        for i, m in enumerate(models):
            q = sub[sub["model"] == m]
            ax.scatter(q["x_defect"], q["y_excess"], color=colors[i % len(colors)],
                       marker=markers[i % len(markers)], s=52, alpha=0.9,
                       edgecolors="white", lw=0.5, label=tidy(m), zorder=3)

        rho, lo, hi, n = res[key]
        ax.axhline(0.0, color=OI["grey"], lw=0.9, ls=":", zorder=1)
        ax.set_title(title, loc="left", pad=48 if len(models) > 4 else (38 if len(models) > 2 else 26))
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)

        y0, y1 = ax.get_ylim()
        span = max(y1 - y0, 1e-4)
        ax.set_ylim(y0 - 0.18 * span, y1 + 0.30 * span)
        x0, x1 = ax.get_xlim()
        xspan = max(x1 - x0, 1e-4)
        ax.set_xlim(x0 - 0.06 * xspan, x1 + 0.08 * xspan)

        txt = rf"$\rho_s = {rho:.2f}$ ($n={n}$)" + "\n" + rf"95% CI $[{lo:.2f}, {hi:.2f}]$"
        if box_loc == "upper left":
            ax.text(0.03, 0.96, txt, transform=ax.transAxes, va="top", ha="left", fontsize=8.8,
                    bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#CBD2D9", alpha=0.95), zorder=5)
        else:
            ax.text(0.97, 0.96, txt, transform=ax.transAxes, va="top", ha="right", fontsize=8.8,
                    bbox=dict(boxstyle="round,pad=0.30", fc="white", ec="#CBD2D9", alpha=0.95), zorder=5)

        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            frameon=True,
            ncol=min(len(models), 3) if len(models) > 4 else min(len(models), 2),
            fontsize=8.6,
            columnspacing=0.8,
            handletextpad=0.3,
        )

    export_figure(
        fig, HERE, "fig4",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig4.pdf",
        source_csvs=[HERE / "plot_data.csv", FROZEN_JSON],
        preset="springer_snjnl",
        notes="Spearman associations between standard-protocol physical defects and shifted excess error.",
    )


if __name__ == "__main__":
    main()
