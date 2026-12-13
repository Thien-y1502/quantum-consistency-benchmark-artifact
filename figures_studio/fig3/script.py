from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
STUDIO_V2 = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import OI, apply_style, export_figure, place_panel_top_legend, style_axes  # noqa: E402


def tidy(s: str) -> str:
    return (s.replace(" (W8,dM2)", "").replace(" (W8,dM1)", "")
             .replace(" (W1,dM1)", "").replace(" (W1,dM2)", ""))


def plot_slope(ax, sub: pd.DataFrame, title: str, highlight_colors: dict, tau_str: str) -> None:
    for _, r in sub.iterrows():
        m = str(r["model_or_w"])
        c = highlight_colors.get(m, OI["grey"])
        lw = 2.0 if m in highlight_colors else 1.1
        zo = 4 if m in highlight_colors else 2
        r0, r1 = int(r["rank_td"]), int(r["rank_composite"])
        ax.plot([0, 1], [r0, r1], color=c, lw=lw, marker="o", ms=4.8, zorder=zo)
        ax.text(-0.08, r0, f"{r0}. {tidy(m)}", va="center", ha="right", fontsize=8.8, color=c)
        ax.text(1.08, r1, f"{r1}. {tidy(m)}", va="center", ha="left", fontsize=8.8, color=c)
    n = len(sub)
    ax.set_xlim(-1.42, 2.42)
    ax.set_ylim(n + 0.65, 0.35)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["TD-only", "TD +\ncons."])
    ax.set_yticks([])
    for sp in ("left", "right", "top", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.axvline(0, color="#D8E0E8", lw=0.9, zorder=0)
    ax.axvline(1, color="#D8E0E8", lw=0.9, zorder=0)
    ax.set_title(f"{title}\n({tau_str})", loc="left", pad=6)


def main() -> None:
    apply_style("springer_snjnl", base_font=9.8, title_font=10.0, tick_font=9.2, legend_font=9.0)
    df = pd.read_csv(HERE / "plot_data.csv")
    t2b = df[df["panel"] == "T2b_ranking"]
    t3 = df[df["panel"] == "T3_ranking"]
    sens = df[df["panel"] == "weight_sensitivity"]

    # Calibrated for Springer sn-jnl (373.5 pt = 5.188 in -> scale ~ 0.94)
    fig = plt.figure(figsize=(5.45, 5.80))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.22, 1.00], hspace=0.58, wspace=0.14)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, :])
    fig.subplots_adjust(left=0.12, right=0.98, top=0.91, bottom=0.09)

    plot_slope(
        ax0, t2b, "(a) T2b spin-boson ($w=1$)",
        {"Free-linear (W8,dM2)": OI["vermilion"], "CPTP-ME (W8,dM2)": OI["blue"]},
        r"$\tau=0.21$, top-1 flip",
    )
    plot_slope(
        ax1, t3, "(b) T3 gauge ring ($w=1$)",
        {"GQIN": OI["blue"], "QIN-noneq": OI["purple"], "MPNN": OI["vermilion"]},
        r"$\tau=0.33$, top-1 stable",
    )

    style_axes(ax2)
    style_map = {
        "T1-spin": (OI["blue"], "o", "-"),
        "T1-device": (OI["green"], "s", "--"),
        "T2a": (OI["sky"], "^", "-."),
        "T2b": (OI["vermilion"], "D", ":"),
        "T3": (OI["purple"], "v", "-"),
    }
    jitter = {"T1-spin": -0.055, "T1-device": 0.0, "T2a": 0.055, "T2b": 0.0, "T3": 0.0}
    for tname, (col, mk, ls) in style_map.items():
        q = sens[sens["task"] == tname].copy()
        q["w"] = q["model_or_w"].astype(float)
        q = q.sort_values("w")
        xs = q["w"].to_numpy() + jitter[tname]
        tau = q["kendall_tau"].to_numpy()
        yerr_lo = (tau - q["tau_lo"].to_numpy()).clip(min=0.0)
        yerr_hi = (q["tau_hi"].to_numpy() - tau).clip(min=0.0)
        ax2.errorbar(xs, tau, yerr=[yerr_lo, yerr_hi], color=col, marker=mk, ls=ls,
                     lw=1.8, ms=5.2, capsize=3.2, elinewidth=1.3, label=tname)

    ax2.set_xticks([0.5, 1.0, 2.0])
    ax2.set_ylim(0.05, 1.14)
    ax2.set_xlim(0.32, 2.18)
    ax2.set_xlabel(r"Consistency penalty weight $w$")
    ax2.set_ylabel(r"Kendall $\tau$ (95% CI)")
    ax2.set_title("(c) Weight sensitivity across 5 tasks", loc="left", pad=8)
    ax2.text(1.48, 0.88, r"T1-spin, T1-device, T2a: $\tau=1.00$",
             ha="center", va="top", fontsize=8.8, color=OI["slate"],
             bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CBD2D9", alpha=0.92))
    place_panel_top_legend(ax2, ncol=5, fontsize=8.8, pad=6.0, title_above=True,
                           columnspacing=0.65, handlelength=1.4, handletextpad=0.30)

    export_figure(
        fig, HERE, "fig3",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig3.pdf",
        source_csvs=[HERE / "plot_data.csv"],
        preset="springer_snjnl",
        notes="V3 print-size calibrated (sn-jnl) model ranking reversals on T2b and T3 and weight sensitivity.",
    )


if __name__ == "__main__":
    main()
