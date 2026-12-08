from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
STUDIO_V2 = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import OI, apply_style, export_figure, ortho_callout, style_axes  # noqa: E402


def main() -> None:
    apply_style("springer_snjnl", base_font=9.8, title_font=10.3, tick_font=9.1, legend_font=8.8)
    df = pd.read_csv(HERE / "plot_data.csv")
    panels = [
        ("T2b spin-boson", "(a) T2b spin-boson", (-4.85, 1.38), (0.38, 1.04)),
        ("T1-spin XXZ ring", "(b) T1-spin XXZ ring", (-2.45, 0.95), (0.45, 1.04)),
        ("T1-device circuits", "(c) T1-device circuits", (-0.80, 1.15), (0.48, 1.04)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.85))
    fig.subplots_adjust(wspace=0.22, top=0.77, bottom=0.16, left=0.07, right=0.98)

    for ax, (task, title, ylim, xlim) in zip(axes, panels):
        style_axes(ax)
        sub = df[df["task"] == task]
        ax.axvspan(0.93, 1.04, ymin=0.0, ymax=1.0, color="#F4F6F9", alpha=0.6, zorder=0)
        ax.axhline(0.0, color=OI["vermilion"], ls="--", lw=1.2, zorder=1)

        for _, r in sub.iterrows():
            m = str(r["model"])
            x, y = float(r["fidelity"]), float(r["transient_skill"])
            if m == "Exact steady state":
                ax.scatter([x], [y], color=OI["vermilion"], marker="D", s=64, edgecolor="white", lw=0.7, zorder=5)
            elif m == "Persistence":
                ax.scatter([x], [y], color=OI["grey"], marker="X", s=60, edgecolor="white", lw=0.7, zorder=4)
            elif m in ("CPTP-ME (W8,dM2)", "Transformer", "NODE-MPNN"):
                ax.scatter([x], [y], color=OI["blue"], marker="o", s=54, edgecolor="white", lw=0.7, zorder=4)
            elif m in ("LocalKraus", "Markov (W1,dM1)", "MeanField"):
                ax.scatter([x], [y], color=OI["green"], marker="^", s=48, edgecolor="white", lw=0.6, zorder=3)
            else:
                ax.scatter([x], [y], color=OI["sky"], marker="o", s=40, edgecolor="white", lw=0.5, zorder=2)

        oracle = sub[sub["model"] == "Exact steady state"].iloc[0]
        pers = sub[sub["model"] == "Persistence"].iloc[0]
        olbl = "Terminal oracle\n" + (r"($F_{\mathrm{late}}=0.9996$)" if task == "T2b spin-boson" else r"($S=0$)")
        dy_or = -1.15 if task == "T2b spin-boson" else (-0.52 if task == "T1-spin XXZ ring" else -0.26)
        ortho_callout(ax, olbl, xy=(float(oracle["fidelity"]), float(oracle["transient_skill"])),
                      xytext=(0.82, dy_or), color=OI["vermilion"], mode="hv", fontsize=8.8)

        ax.text(float(pers["fidelity"]) + 0.02, float(pers["transient_skill"]) + (0.05 if task == "T1-device circuits" else 0.18),
                "Persistence", ha="left", va="bottom", fontsize=8.8, color=OI["grey"])

        if task == "T2b spin-boson":
            top = sub[sub["model"] == "CPTP-ME (W8,dM2)"].iloc[0]
            ax.text(float(top["fidelity"]) - 0.03, float(top["transient_skill"]), "CPTP-ME\n(0.975)",
                    ha="right", va="center", fontsize=8.8, color=OI["blue"])
        elif task == "T1-spin XXZ ring":
            top = sub[sub["model"] == "MPNN"].iloc[0]
            mf = sub[sub["model"] == "MeanField"].iloc[0]
            lk = sub[sub["model"] == "LocalKraus"].iloc[0]
            ax.text(float(top["fidelity"]) - 0.03, float(top["transient_skill"]), "MPNN / Transf.\n(0.65)",
                    ha="right", va="center", fontsize=8.8, color=OI["blue"])
            ortho_callout(ax, "LocalKraus (0.08)", xy=(float(lk["fidelity"]), float(lk["transient_skill"])),
                          xytext=(0.76, 0.25), color=OI["green"], mode="hv", fontsize=8.7, bold=False)
            ax.text(float(mf["fidelity"]) - 0.02, float(mf["transient_skill"]) + 0.08, "MeanField",
                    ha="right", va="bottom", fontsize=8.8, color=OI["green"])
        else:
            top = sub[sub["model"] == "GRU-MPNN"].iloc[0]
            ax.text(float(top["fidelity"]) - 0.03, float(top["transient_skill"]) - 0.03, "NODE-MPNN /\nGRU-MPNN (0.94-0.95)",
                    ha="right", va="center", fontsize=8.7, color=OI["blue"])

        ax.set_title(title, loc="left")
        ax.set_xlabel("Mean state fidelity")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)

    axes[0].set_ylabel(r"Transient skill $S$ (larger is better)")

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["blue"], ms=6.5, label="Top learned model"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["sky"], ms=6.5, label="Other learned models"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=OI["green"], ms=6.5, label="MeanField / Markov / LocalKraus"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=OI["vermilion"], ms=6.5, label=r"Terminal oracle ($S=0$)"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor=OI["grey"], ms=6.5, label="Persistence"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.98), ncol=5, frameon=True)

    export_figure(
        fig, HERE, "fig5",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig5.pdf",
        source_csvs=[HERE / "plot_data.csv"],
        preset="springer_snjnl",
        notes="Mean state fidelity vs transient skill across T2b, T1-spin, and T1-device tasks.",
    )


if __name__ == "__main__":
    main()
