from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
STUDIO_V2 = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import OI, apply_style, export_figure, place_top_legend, style_axes  # noqa: E402


def tidy(s: str) -> str:
    return (s.replace(" (W8,dM2)", "").replace(" (W8,dM1)", "")
             .replace(" (W1,dM1)", "").replace(" (W1,dM2)", ""))


def plot_slope(ax, sub: pd.DataFrame, title: str, highlight_colors: dict, tau_str: str) -> None:
    for _, r in sub.iterrows():
        m = str(r["model_or_w"])
        c = highlight_colors.get(m, OI["grey"])
        lw = 2.1 if m in highlight_colors else 1.15
        zo = 4 if m in highlight_colors else 2
        r0, r1 = int(r["rank_td"]), int(r["rank_composite"])
        ax.plot([0, 1], [r0, r1], color=c, lw=lw, marker="o", ms=5.0, zorder=zo)
        ax.text(-0.06, r0, f"{r0}. {tidy(m)}", va="center", ha="right", fontsize=8.8, color=c)
        ax.text(1.06, r1, f"{r1}. {tidy(m)}", va="center", ha="left", fontsize=8.8, color=c)
    n = len(sub)
    ax.set_xlim(-1.05, 2.05)
    ax.set_ylim(n + 0.65, 0.35)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["TD-only", "TD + consistency"])
    ax.set_yticks([])
    for sp in ("left", "right", "top", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.axvline(0, color="#D8E0E8", lw=0.9, zorder=0)
    ax.axvline(1, color="#D8E0E8", lw=0.9, zorder=0)
    ax.set_title(f"{title}\n({tau_str})", loc="left", pad=6)


def main() -> None:
    apply_style("springer_snjnl", base_font=9.8, title_font=10.3, tick_font=9.1, legend_font=8.9)
    df = pd.read_csv(HERE / "plot_data.csv")
    t2b = df[df["panel"] == "T2b_ranking"]
    t3 = df[df["panel"] == "T3_ranking"]
    sens = df[df["panel"] == "weight_sensitivity"]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.25),
                             gridspec_kw={"width_ratios": [1.22, 1.15, 0.96], "wspace": 0.30})
    fig.subplots_adjust(left=0.04, right=0.98, top=0.76, bottom=0.14)

    plot_slope(
        axes[0], t2b, "(a) T2b spin-boson ($w=1$)",
        {"Free-linear (W8,dM2)": OI["vermilion"], "CPTP-ME (W8,dM2)": OI["blue"]},
        r"$\tau=0.21$, top-1 flip",
    )
    plot_slope(
        axes[1], t3, "(b) T3 gauge ring ($w=1$)",
        {"GQIN": OI["blue"], "QIN-noneq": OI["purple"], "MPNN": OI["vermilion"]},
        r"$\tau=0.33$, top-1 stable",
    )

    style_axes(axes[2])
    style_map = {
        "T1-spin": (OI["blue"], "o", "-"),
        "T1-device": (OI["green"], "s", "--"),
        "T2a": (OI["sky"], "^", "-."),
        "T2b": (OI["vermilion"], "D", ":"),
        "T3": (OI["purple"], "v", "-"),
    }
    jitter = {"T1-spin": -0.03, "T1-device": 0.0, "T2a": 0.03, "T2b": 0.0, "T3": 0.0}
    for tname, (col, mk, ls) in style_map.items():
        q = sens[sens["task"] == tname].copy()
        q["w"] = q["model_or_w"].astype(float)
        q = q.sort_values("w")
        xs = q["w"].to_numpy() + jitter[tname]
        tau = q["kendall_tau"].to_numpy()
        yerr_lo = (tau - q["tau_lo"].to_numpy()).clip(min=0.0)
        yerr_hi = (q["tau_hi"].to_numpy() - tau).clip(min=0.0)
        axes[2].errorbar(xs, tau, yerr=[yerr_lo, yerr_hi], color=col, marker=mk, ls=ls,
                         lw=1.9, ms=5.5, capsize=3.5, elinewidth=1.4, label=tname)

    axes[2].set_xticks([0.5, 1.0, 2.0])
    axes[2].set_ylim(0.05, 1.08)
    axes[2].set_xlabel(r"Consistency penalty weight $w$")
    axes[2].set_ylabel(r"Kendall rank agreement $\tau$ (95% CI)")
    axes[2].set_title("(c) Weight sensitivity (5 tasks)", loc="left")
    place_top_legend(fig, ncol=5, y=0.88, top_margin=0.77, fontsize=9.0)

    export_figure(
        fig, HERE, "fig3",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig3.pdf",
        source_csvs=[HERE / "plot_data.csv"],
        preset="springer_snjnl",
        notes="Model ranking reversals on T2b and T3 and weight sensitivity across five tasks.",
    )


if __name__ == "__main__":
    main()
