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
    apply_style("springer_snjnl", base_font=9.5, title_font=10.0, tick_font=8.9, legend_font=8.7)
    df = pd.read_csv(HERE / "plot_data.csv")
    panels = [
        ("T2b spin-boson", "(a) T2b spin-boson", (-4.85, 1.40), (0.38, 1.04)),
        ("T1-spin XXZ ring", "(b) T1-spin XXZ ring", (-2.45, 0.98), (0.45, 1.04)),
        ("T1-device circuits", "(c) T1-device circuits", (-0.82, 1.18), (0.48, 1.04)),
    ]

    fig = plt.figure(figsize=(6.75, 6.20))
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.28)
    ax_list = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    fig.subplots_adjust(left=0.11, right=0.97, top=0.84, bottom=0.09)

    for ax, (task, title, ylim, xlim) in zip(ax_list, panels):
        style_axes(ax)
        sub = df[df["task"] == task]
        ax.axvspan(0.93, 1.04, ymin=0.0, ymax=1.0, color="#E8EEF4", alpha=0.65, zorder=0)
        ax.axhline(0.0, color=OI["vermilion"], ls="--", lw=1.2, zorder=1)

        for _, r in sub.iterrows():
            m = str(r["model"])
            x, y = float(r["fidelity"]), float(r["transient_skill"])
            if m == "Exact steady state":
                ax.scatter([x], [y], color=OI["vermilion"], marker="D", s=60, edgecolor="white", lw=0.7, zorder=6)
            elif m == "Persistence":
                ax.scatter([x], [y], color=OI["grey"], marker="X", s=56, edgecolor="white", lw=0.7, zorder=4)
            elif m in ("CPTP-ME (W8,dM2)", "Transformer", "NODE-MPNN"):
                ax.scatter([x], [y], color=OI["blue"], marker="o", s=54, edgecolor="white", lw=0.7, zorder=4)
            elif m in ("LocalKraus", "Markov (W1,dM1)", "MeanField"):
                # Higher zorder & hollow ring outline so baseline marker stays visible near top learned model
                ax.scatter([x], [y], color=OI["green"], marker="^", s=52, edgecolor="white", lw=0.7, zorder=5)
            else:
                ax.scatter([x], [y], color=OI["sky"], marker="o", s=38, edgecolor="white", lw=0.5, zorder=2)

        oracle = sub[sub["model"] == "Exact steady state"].iloc[0]
        pers = sub[sub["model"] == "Persistence"].iloc[0]
        olbl = "Terminal oracle\n" + (r"($F_{\mathrm{late}}=0.9996$)" if task == "T2b spin-boson" else r"($S=0$)")
        dy_or = -1.45 if task == "T2b spin-boson" else (-0.65 if task == "T1-spin XXZ ring" else -0.32)
        add_clean_lateral_callout(
            ax,
            xy=(float(oracle["fidelity"]), float(oracle["transient_skill"])),
            xytext=(0.79, dy_or),
            text=olbl,
            color=OI["vermilion"],
            side="left",
            shrinkB=6.0,
            fontsize=8.6,
            bold=False,
        )

        ax.text(float(pers["fidelity"]) + 0.02, float(pers["transient_skill"]) + (0.06 if task == "T1-device circuits" else 0.22),
                "Persistence", ha="left", va="bottom", fontsize=8.6, color=OI["grey"])

        if task == "T2b spin-boson":
            top = sub[sub["model"] == "CPTP-ME (W8,dM2)"].iloc[0]
            ax.text(float(top["fidelity"]) - 0.04, float(top["transient_skill"]), "CPTP-ME\n(0.975)",
                    ha="right", va="center", fontsize=8.6, color=OI["blue"])
        elif task == "T1-spin XXZ ring":
            top = sub[sub["model"] == "MPNN"].iloc[0]
            mf = sub[sub["model"] == "MeanField"].iloc[0]
            lk = sub[sub["model"] == "LocalKraus"].iloc[0]
            ax.text(float(top["fidelity"]) - 0.04, float(top["transient_skill"]), "MPNN / Transf.\n(0.65)",
                    ha="right", va="center", fontsize=8.6, color=OI["blue"])
            add_clean_lateral_callout(
                ax,
                xy=(float(lk["fidelity"]), float(lk["transient_skill"])),
                xytext=(0.74, 0.34),
                text="LocalKraus (0.08)",
                color=OI["green"],
                side="left",
                shrinkB=6.5,
                fontsize=8.6,
                bold=False,
            )
            ax.text(float(mf["fidelity"]) - 0.03, float(mf["transient_skill"]) + 0.08, "MeanField",
                    ha="right", va="bottom", fontsize=8.6, color=OI["green"])
        else:
            top = sub[sub["model"] == "GRU-MPNN"].iloc[0]
            ax.text(float(top["fidelity"]) - 0.04, float(top["transient_skill"]) - 0.04,
                    "NODE-MPNN /\nGRU-MPNN (0.94 to 0.95)",
                    ha="right", va="center", fontsize=8.6, color=OI["blue"])

        ax.set_title(title, loc="left", pad=6)
        ax.set_xlabel("Mean state fidelity")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)

    ax_list[0].set_ylabel(r"Transient skill $S$")
    ax_list[2].set_ylabel(r"Transient skill $S$ (larger is better)")

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["blue"], ms=6.2, label="Top learned model"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["sky"], ms=6.2, label="Other learned"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=OI["green"], ms=6.2, label="MeanField / Markov / LocalKraus"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=OI["vermilion"], ms=6.2, label=r"Terminal oracle ($S=0$)"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor=OI["grey"], ms=6.2, label="Persistence"),
        Patch(facecolor="#E8EEF4", edgecolor="#CBD5E1", label=r"High-fidelity band ($F\geq 0.93$)"),
    ]
    place_top_legend(fig, handles=handles, labels=[h.get_label() for h in handles],
                     ncol=3, y=0.88, top_margin=0.83, fontsize=8.6)

    export_figure(
        fig, HERE, "fig5",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig5.pdf",
        source_csvs=[HERE / "plot_data.csv"],
        preset="springer_snjnl",
        notes="Mean state fidelity vs transient skill across T2b, T1-spin, and T1-device tasks.",
    )


if __name__ == "__main__":
    main()
