from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
STUDIO_V2 = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import OI, add_clean_lateral_callout, apply_style, export_figure, place_panel_top_legend, style_axes  # noqa: E402


def tidy(s: str) -> str:
    return (s.replace(" (W8,dM2)", "").replace(" (W8,dM1)", "")
             .replace(" (W1,dM1)", "").replace(" (W1,dM2)", ""))


def main() -> None:
    apply_style("springer_snjnl", base_font=9.8, title_font=10.0, tick_font=9.2, legend_font=9.0)
    csv_path = HERE / "plot_data.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing required plot_data.csv: {csv_path}")
    df = pd.read_csv(csv_path)
    if "task" not in df.columns or "model" not in df.columns:
        raise ValueError(f"Missing required columns in {csv_path}")
    # Calibrated for Springer sn-jnl (373.5 pt = 5.188 in -> scale ~ 0.94)
    fig = plt.figure(figsize=(5.55, 6.50))
    gs = GridSpec(2, 2, figure=fig, hspace=0.76, wspace=0.36, height_ratios=[1.0, 1.0])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, :])
    fig.subplots_adjust(left=0.115, right=0.955, top=0.85, bottom=0.10)

    # Panel (a): T2a
    style_axes(ax0, grid=None)
    ax0.grid(True, axis="y", ls=":", lw=0.65, alpha=0.45)
    t2a = df[df["task"] == "T2a_unseen_state"].set_index("model").loc[["CPTP-ME (W8,dM2)", "GRU-AR", "Banchi-RNN", "AIQD-su(2)"]]
    x = np.arange(4)
    w = 0.25
    ax0.bar(x - w, t2a["invalid_frac"], width=w, color=OI["grey"], label="Invalid state $I$")
    ax0.bar(x, t2a["linearity_defect"], width=w, color=OI["blue"], label=r"Linearity $\delta_{\max}$")
    ax0.bar(x + w, t2a["excess_td"], width=w, color=OI["vermilion"], label="Unseen excess TD")
    ax0.set_xticks(x)
    ax0.set_xticklabels([tidy(m) for m in t2a.index], rotation=22, ha="right")
    ax0.set_ylabel("Defect / error")
    ax0.set_ylim(0, 0.64)
    add_clean_lateral_callout(
        ax0, xy=(2.0, 0.275), xytext=(1.35, 0.45),
        text="$I=0$ yet\n" + r"$\delta_{\max}=0.27$",
        color=OI["blue"], side="left", shrinkB=5.0, fontsize=8.8, bold=False,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=OI["blue"], lw=0.80, alpha=1.0),
    )
    place_panel_top_legend(ax0, ncol=2, fontsize=8.6, pad=5.0, title_above=True,
                           columnspacing=0.55, handlelength=1.2, handletextpad=0.25)
    ax0.set_title(r"(a) T2a: non-linearity vs. validity", loc="left", pad=44)

    # Panel (b): T2b
    style_axes(ax1, grid=None)
    ax1.grid(True, axis="y", ls=":", lw=0.65, alpha=0.45)
    t2b = df[df["task"] == "T2b_ood_coupling"].set_index("model").loc[["CPTP-ME (W8,dM2)", "Free-linear (W8,dM2)", "GRU-AR", "Banchi-RNN"]]
    x2 = np.arange(4)
    ax1.bar(x2 - w, t2b["std_td"], width=w, color=OI["green"], label="In-dist. TD")
    ax1.bar(x2, t2b["excess_td"], width=w, color=OI["gold"], label=r"OOD $\lambda$ excess")
    valid = t2b["choi_negativity"].notna()
    missing_models = list(t2b.index[~valid])
    assert missing_models == ["GRU-AR", "Banchi-RNN"], f"Unexpected missing choi_negativity rows: {missing_models}"
    ax1.bar(x2[valid] + w, t2b.loc[valid, "choi_negativity"].to_numpy(), width=w, color=OI["purple"], label=r"Choi $\mathcal{N}(J)$")
    ax1.set_xticks(x2)
    ax1.set_xticklabels([tidy(m) for m in t2b.index], rotation=22, ha="right")
    ax1.set_ylabel("Error / Choi neg.")
    ax1.set_xlim(-0.55, 3.72)
    ax1.set_ylim(0, 0.375)
    add_clean_lateral_callout(
        ax1, xy=(1.0 + w, 0.206), xytext=(1.96, 0.295),
        text="ID TD 0.0028\nChoi 0.202, OOD +0.009",
        color=OI["purple"], side="left", ha="center", va="center", shrinkB=5.0, fontsize=8.6, bold=False,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=OI["purple"], lw=0.80, alpha=1.0),
    )
    for idx_na in (2, 3):
        ax1.text(idx_na + w, 0.008, "N/A", ha="center", va="bottom", fontsize=8.8, color=OI["grey"])
    place_panel_top_legend(ax1, ncol=2, fontsize=8.6, pad=5.0, title_above=True,
                           columnspacing=0.55, handlelength=1.2, handletextpad=0.25)
    ax1.set_title("(b) T2b: ID error hides CP violation", loc="left", x=-0.08, pad=44)

    # Panel (c): T3
    style_axes(ax2, grid=None)
    ax2.grid(True, axis="y", ls=":", lw=0.65, alpha=0.45)
    t3 = df[df["task"] == "T3_gauge_ring"].set_index("model").loc[["GQIN", "QIN-noneq", "CanonGNN", "MPNN", "GQIN-noT", "MeanField"]]
    x3 = np.arange(6)
    w3 = 0.34
    ax2.bar(x3 - w3 / 2, t3["std_td"], width=w3, color=OI["blue"], label="Canonical frame TD")
    ax2.bar(x3 + w3 / 2, t3["shifted_td"], width=w3, color=OI["vermilion"], label="Rotated frame TD")
    ax2.set_xticks(x3)
    ax2.set_xticklabels(list(t3.index))
    ax2.set_ylabel("Trajectory trace distance")
    ax2.set_ylim(0, 0.50)
    add_clean_lateral_callout(
        ax2, xy=(1.0 + w3 / 2, 0.186), xytext=(1.52, 0.325),
        text="Canonical tie (0.055)\n" + r"$\to 3.3\times$ loss ($e_{\max}=0.57$)",
        color=OI["vermilion"], side="left", shrinkB=5.0, fontsize=8.8, bold=False,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=OI["vermilion"], lw=0.80, alpha=1.0),
    )
    ax2.text(
        3.0 + w3 / 2, 0.412, r"$e_{\max}=3.62$", ha="center", va="bottom", fontsize=8.8,
        color=OI["vermilion"], bbox=dict(fc="white", alpha=1.0, ec="none", pad=1.5), zorder=6,
    )
    place_panel_top_legend(ax2, ncol=2, fontsize=8.8, pad=6.0, title_above=True)
    ax2.set_title("(c) T3: broken local-frame covariance", loc="left", pad=28)

    export_figure(
        fig, HERE, "fig6",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig6.pdf",
        source_csvs=[HERE / "plot_data.csv"],
        preset="springer_snjnl",
        notes="V3 print-size calibrated (sn-jnl) axis-by-axis physical failure anatomy across T2a, T2b, and T3.",
    )


if __name__ == "__main__":
    main()
