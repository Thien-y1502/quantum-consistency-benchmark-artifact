from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
STUDIO_V2 = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import OI, apply_style, export_figure, ortho_callout, style_axes  # noqa: E402


def tidy(s: str) -> str:
    return (s.replace(" (W8,dM2)", "").replace(" (W8,dM1)", "")
             .replace(" (W1,dM1)", "").replace(" (W1,dM2)", ""))


def main() -> None:
    apply_style("springer_snjnl", base_font=9.8, title_font=10.3, tick_font=9.0, legend_font=8.6)
    df = pd.read_csv(HERE / "plot_data.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.05))
    fig.subplots_adjust(wspace=0.28, bottom=0.22, top=0.88, left=0.06, right=0.98)

    # Panel (a): T2a
    style_axes(axes[0], grid=None)
    axes[0].grid(True, axis="y", ls=":", lw=0.65, alpha=0.45)
    t2a = df[df["task"] == "T2a_unseen_state"].set_index("model").loc[["CPTP-ME (W8,dM2)", "GRU-AR", "Banchi-RNN", "AIQD-su(2)"]]
    x = np.arange(4)
    w = 0.26
    axes[0].bar(x - w, t2a["invalid_frac"], width=w, color=OI["grey"], label="Invalid state $I$")
    axes[0].bar(x, t2a["linearity_defect"], width=w, color=OI["blue"], label=r"Linearity defect $\delta_{\max}$")
    axes[0].bar(x + w, t2a["excess_td"], width=w, color=OI["vermilion"], label="Unseen-state excess TD")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([tidy(m) for m in t2a.index], rotation=15, ha="right")
    axes[0].set_ylabel("Diagnostic defect / error")
    axes[0].set_title(r"(a) T2a: mixture non-linearity vs. validity $I$", loc="left")
    axes[0].set_ylim(0, 0.62)
    ortho_callout(axes[0], "$I=0$ yet\n" + r"$\delta_{\max}=0.27$", xy=(2.0, 0.268), xytext=(1.55, 0.43),
                  color=OI["blue"], mode="vh", fontsize=8.8)
    axes[0].legend(loc="upper left", frameon=True)

    # Panel (b): T2b
    style_axes(axes[1], grid=None)
    axes[1].grid(True, axis="y", ls=":", lw=0.65, alpha=0.45)
    t2b = df[df["task"] == "T2b_ood_coupling"].set_index("model").loc[["CPTP-ME (W8,dM2)", "Free-linear (W8,dM2)", "GRU-AR", "Banchi-RNN"]]
    x2 = np.arange(4)
    axes[1].bar(x2 - w, t2b["std_td"], width=w, color=OI["green"], label="In-dist. TD")
    axes[1].bar(x2, t2b["excess_td"], width=w, color=OI["gold"], label=r"OOD $\lambda$ excess TD")
    axes[1].bar(x2 + w, t2b["choi_negativity"].fillna(0.0), width=w, color=OI["purple"], label=r"Choi penalty ($\max -\lambda_{\min}$)")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([tidy(m) for m in t2b.index], rotation=15, ha="right")
    axes[1].set_ylabel("Error / Choi negativity")
    axes[1].set_title("(b) T2b: low ID error hides CP violation", loc="left")
    axes[1].set_ylim(0, 0.285)
    ortho_callout(axes[1], "Lowest ID TD (0.0028)\nbut Choi=0.202, OOD +0.009",
                  xy=(1 + w, 0.202), xytext=(2.10, 0.248), color=OI["purple"], mode="hv", fontsize=8.6)
    for idx_na in (2, 3):
        axes[1].text(idx_na + w, 0.006, "N/A", ha="center", va="bottom", fontsize=8.6, color=OI["grey"])
    axes[1].legend(loc="center right", bbox_to_anchor=(1.0, 0.45), frameon=True)

    # Panel (c): T3
    style_axes(axes[2], grid=None)
    axes[2].grid(True, axis="y", ls=":", lw=0.65, alpha=0.45)
    t3 = df[df["task"] == "T3_gauge_ring"].set_index("model").loc[["GQIN", "QIN-noneq", "CanonGNN", "MPNN", "GQIN-noT", "MeanField"]]
    x3 = np.arange(6)
    w3 = 0.34
    axes[2].bar(x3 - w3 / 2, t3["std_td"], width=w3, color=OI["blue"], label="Canonical frame TD")
    axes[2].bar(x3 + w3 / 2, t3["shifted_td"], width=w3, color=OI["vermilion"], label="Rotated frame TD")
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(list(t3.index), rotation=18, ha="right")
    axes[2].set_ylabel("Trajectory trace distance")
    axes[2].set_title("(c) T3: broken local-frame covariance", loc="left")
    axes[2].set_ylim(0, 0.51)
    ortho_callout(axes[2], "Canonical tie (0.055)\n" + r"$\to 3.3\times$ loss ($e_{\max}=0.57$)",
                  xy=(1 + w3 / 2, 0.182), xytext=(1.35, 0.295), color=OI["vermilion"], mode="vh", fontsize=8.6)
    axes[2].text(3.65, 0.372, r"$e_{\max}=3.62$", ha="center", fontsize=8.6, color=OI["vermilion"])
    axes[2].legend(loc="upper left", frameon=True)

    export_figure(
        fig, HERE, "fig6",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig6.pdf",
        source_csvs=[HERE / "plot_data.csv"],
        preset="springer_snjnl",
        notes="Axis-by-axis physical failure anatomy across T2a, T2b, and T3.",
    )


if __name__ == "__main__":
    main()
