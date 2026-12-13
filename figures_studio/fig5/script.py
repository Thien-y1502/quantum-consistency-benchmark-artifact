from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
STUDIO_V2 = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import OI, add_clean_lateral_callout, apply_style, export_figure, place_top_legend, style_axes  # noqa: E402


def main() -> None:
    apply_style("springer_snjnl", base_font=9.8, title_font=10.2, tick_font=9.2, legend_font=9.0)
    csv_path = HERE / "plot_data.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing required plot_data.csv: {csv_path}")
    df = pd.read_csv(csv_path)
    for col in ("task", "model", "fidelity", "transient_skill"):
        if col not in df.columns or df[col].isna().any():
            raise ValueError(f"Missing or NaN column '{col}' in {csv_path}")
    panels = [
        ("T2b spin-boson", "(a) T2b spin-boson", (-4.95, 1.45), (0.38, 1.04)),
        ("T1-spin XXZ ring", "(b) T1-spin XXZ ring", (-2.50, 1.04), (0.45, 1.04)),
        ("T1-device circuits", "(c) T1-device circuits", (-0.85, 1.22), (0.48, 1.04)),
    ]

    # Calibrated for Springer sn-jnl (373.5 pt = 5.188 in -> scale ~ 0.94)
    fig = plt.figure(figsize=(5.55, 6.05))
    gs = GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.28)
    ax_list = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    fig.subplots_adjust(left=0.12, right=0.97, top=0.80, bottom=0.09)

    white_mask = dict(fc="white", alpha=1.0, ec="none", pad=1.5)

    for ax, (task, title, ylim, xlim) in zip(ax_list, panels):
        style_axes(ax)
        sub = df[df["task"] == task]
        if sub.empty:
            raise ValueError(f"Empty task slice '{task}'")
        ax.axvspan(0.93, 1.04, ymin=0.0, ymax=1.0, color="#E8EEF4", alpha=0.65, zorder=0)
        ax.axhline(0.0, color=OI["vermilion"], ls="--", lw=1.2, zorder=1)

        for _, r in sub.iterrows():
            m = str(r["model"])
            x, y = float(r["fidelity"]), float(r["transient_skill"])
            if m == "Exact steady state":
                ax.scatter([x], [y], color=OI["vermilion"], marker="D", s=46, edgecolor="white", lw=0.7, zorder=6)
            elif m == "Persistence":
                ax.scatter([x], [y], color=OI["grey"], marker="X", s=52, edgecolor="white", lw=0.7, zorder=4)
            elif m in ("CPTP-ME (W8,dM2)", "Transformer", "NODE-MPNN"):
                ax.scatter([x], [y], color=OI["blue"], marker="o", s=50, edgecolor="white", lw=0.7, zorder=4)
            elif m == "LocalKraus":
                # Keep LocalKraus visibly rendered ABOVE the S=0 diamond in Panel (b)!
                ax.scatter([x], [y], color=OI["green"], marker="^", s=50, edgecolor="white", lw=0.8, zorder=7)
            elif m in ("Markov (W1,dM1)", "MeanField"):
                ax.scatter([x], [y], color=OI["green"], marker="^", s=48, edgecolor="white", lw=0.7, zorder=5)
            else:
                ax.scatter([x], [y], color=OI["sky"], marker="o", s=36, edgecolor="white", lw=0.5, zorder=2)

        oracle = sub[sub["model"] == "Exact steady state"].iloc[0]
        pers = sub[sub["model"] == "Persistence"].iloc[0]
        olbl = "Terminal oracle\n" + (r"($F_{\mathrm{late}}=0.9996$)" if task == "T2b spin-boson" else r"($S=0$)")
        dy_or = -1.55 if task == "T2b spin-boson" else (-0.72 if task == "T1-spin XXZ ring" else -0.34)
        # Panel (b) shifted right (0.785) so left edge clearly clears left black y-axis spine!
        tx_or = 0.78 if task == "T2b spin-boson" else (0.785 if task == "T1-spin XXZ ring" else 0.79)
        add_clean_lateral_callout(
            ax,
            xy=(float(oracle["fidelity"]), float(oracle["transient_skill"])),
            xytext=(tx_or, dy_or),
            text=olbl,
            color=OI["vermilion"],
            side="left",
            shrinkB=5.5,
            fontsize=8.8,
            bold=False,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=OI["vermilion"], lw=0.80, alpha=1.0),
        )

        ax.text(float(pers["fidelity"]) + 0.025, float(pers["transient_skill"]) + (0.06 if task == "T1-device circuits" else 0.24),
                "Persistence", ha="left", va="bottom", fontsize=8.8, color=OI["grey"],
                bbox=white_mask, zorder=8)

        if task == "T2b spin-boson":
            top = sub[sub["model"] == "CPTP-ME (W8,dM2)"].iloc[0]
            ax.text(0.91, float(top["transient_skill"]), "CPTP-ME\n(0.975)",
                    ha="right", va="center", fontsize=8.8, color=OI["blue"],
                    bbox=white_mask, zorder=8)
        elif task == "T1-spin XXZ ring":
            top = sub[sub["model"] == "MPNN"].iloc[0]
            mf = sub[sub["model"] == "MeanField"].iloc[0]
            lk = sub[sub["model"] == "LocalKraus"].iloc[0]
            ax.text(0.915, float(top["transient_skill"]) + 0.06, "MPNN / Transf.\n(0.65)",
                    ha="right", va="center", fontsize=8.8, color=OI["blue"],
                    bbox=white_mask, zorder=8)
            add_clean_lateral_callout(
                ax,
                xy=(float(lk["fidelity"]), float(lk["transient_skill"])),
                xytext=(0.815, 0.29),
                text="LocalKraus (0.08)",
                color=OI["green"],
                side="left",
                shrinkB=4.5,
                fontsize=8.8,
                bold=False,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=OI["green"], lw=0.80, alpha=1.0),
            )
            ax.text(float(mf["fidelity"]) - 0.03, float(mf["transient_skill"]) - 0.05, "MeanField",
                    ha="right", va="center", fontsize=8.8, color=OI["green"],
                    bbox=white_mask, zorder=8)
        else:
            top = sub[sub["model"] == "GRU-MPNN"].iloc[0]
            ax.text(0.918, float(top["transient_skill"]) - 0.04,
                    "NODE-MPNN /\nGRU-MPNN (0.94 to 0.95)",
                    ha="right", va="center", fontsize=8.8, color=OI["blue"],
                    bbox=white_mask, zorder=8)

        ax.set_title(title, loc="left", pad=6)
        ax.set_xlabel("Mean state fidelity")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)

    ax_list[0].set_ylabel(r"Transient skill $S$")
    ax_list[2].set_ylabel(r"Transient skill $S$ (larger is better)")

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["blue"], ms=6.0, label="Top learned model"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["sky"], ms=6.0, label="Other learned"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=OI["green"], ms=6.0, label="MeanField / Markov / LocalKraus"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=OI["vermilion"], ms=6.0, label=r"Terminal oracle ($S=0$)"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor=OI["grey"], ms=6.0, label="Persistence"),
        Patch(facecolor="#E8EEF4", edgecolor="#CBD5E1", label=r"High-fidelity band ($F\geq 0.93$)"),
    ]
    place_top_legend(fig, handles=handles, labels=[h.get_label() for h in handles],
                     ncol=2, y=0.84, top_margin=0.79, fontsize=8.8,
                     columnspacing=0.9, handletextpad=0.35)

    export_figure(
        fig, HERE, "fig5",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig5.pdf",
        source_csvs=[HERE / "plot_data.csv"],
        preset="springer_snjnl",
        notes="V3 print-size calibrated (sn-jnl) mean state fidelity vs transient skill across T2b, T1-spin, and T1-device.",
    )


if __name__ == "__main__":
    main()
