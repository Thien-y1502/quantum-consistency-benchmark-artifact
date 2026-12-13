#!/usr/bin/env python3
"""Generate Top-Journal Graphic-Rich Figure 1 for 06_J23_Beyond_Traj (100% vector PDF/SVG + 300 DPI PNG).

Print-size calibrated for Springer sn-jnl (textwidth = 373.5 pt = 5.188 in, scale ~ 1.0).
Reads Panel (b) scatter data directly from figures_studio/fig1/plot_data.csv (fail-closed, zero silent defaults).
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)

C_INK = "#0F172A"
C_SLATE = "#475569"
C_BLUE_DARK = "#005A9C"
C_BLUE_MID = "#0072B2"
C_BLUE_SOFT = "#EAF3FB"
C_TEAL_DARK = "#006D5B"
C_TEAL_MID = "#009E73"
C_TEAL_SOFT = "#E6F6F2"
C_AMBER_DARK = "#B45309"
C_AMBER_SOFT = "#FEF3C7"
C_RED_DARK = "#B91C1C"
C_PURPLE_DARK = "#6D28D9"
C_BG_LIGHT = "#F8FAFC"
C_GRAY_BORDER = "#94A3B8"


def rbox(ax, x, y, w, h, fc="white", ec=C_SLATE, lw=1.0, r=0.12, ls="-", zorder=2, alpha=1.0):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
        alpha=alpha,
    )
    ax.add_patch(p)
    return p


def ortho_arrow(ax, pts, color=C_SLATE, lw=1.25, ls="-", arrow=True, zorder=6):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    if arrow:
        ax.add_patch(
            FancyArrowPatch(
                pts[-2],
                pts[-1],
                arrowstyle="-|>,head_length=4.2,head_width=2.5",
                mutation_scale=1.0,
                color=color,
                lw=lw,
                linestyle=ls,
                shrinkA=0,
                shrinkB=0,
                zorder=zorder + 0.2,
            )
        )
    else:
        ax.plot(xs[-2:], ys[-2:], color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=zorder)


def draw_db_cylinder(ax, cx, cy, w=0.44, h=0.50, fc=C_BLUE_SOFT, ec=C_BLUE_DARK, zorder=5):
    eh = h * 0.24
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2 + eh / 2), w, h - eh, fc=fc, ec="none", zorder=zorder))
    ax.add_patch(Ellipse((cx, cy - h / 2 + eh / 2), w, eh, fc=fc, ec=ec, lw=0.95, zorder=zorder + 0.1))
    ax.plot([cx - w / 2, cx - w / 2], [cy - h / 2 + eh / 2, cy + h / 2 - eh / 2], color=ec, lw=0.95, zorder=zorder + 0.2)
    ax.plot([cx + w / 2, cx + w / 2], [cy - h / 2 + eh / 2, cy + h / 2 - eh / 2], color=ec, lw=0.95, zorder=zorder + 0.2)
    ax.add_patch(Ellipse((cx, cy + h / 2 - eh / 2), w, eh, fc="#D6E9FA", ec=ec, lw=0.95, zorder=zorder + 0.3))


def draw_bloch_cptp_vs_violation(ax, cx, cy, r=0.28, zorder=5):
    ax.add_patch(Circle((cx, cy), r, fc="#F0FDFA", ec=C_TEAL_DARK, lw=0.95, zorder=zorder))
    ax.add_patch(Arc((cx, cy), 2 * r, 0.55 * r, theta1=180, theta2=360, color=C_TEAL_MID, lw=0.75, zorder=zorder + 0.1))
    ax.add_patch(FancyArrowPatch((cx, cy), (cx + r * 0.56, cy + r * 0.46), arrowstyle="-|>,head_length=3.0,head_width=1.8", mutation_scale=1.0, color=C_TEAL_DARK, lw=1.15, zorder=zorder + 0.3))
    ax.add_patch(FancyArrowPatch((cx, cy), (cx + r * 1.18, cy - r * 0.58), arrowstyle="-|>,head_length=3.0,head_width=1.8", mutation_scale=1.0, color=C_RED_DARK, lw=1.15, ls="--", zorder=zorder + 0.35))


def draw_mini_choi_cone(ax, cx, cy, w=0.52, h=0.48, zorder=5):
    pts = [(cx, cy + h * 0.48), (cx - w * 0.42, cy - h * 0.42), (cx + w * 0.42, cy - h * 0.42)]
    ax.add_patch(Polygon(pts, closed=True, fc=C_TEAL_SOFT, ec=C_TEAL_DARK, lw=0.95, zorder=zorder))
    ax.plot([cx - w * 0.28, cx + w * 0.28], [cy - h * 0.14, cy - h * 0.14], color=C_BLUE_DARK, lw=0.85, ls="--", zorder=zorder + 0.2)
    ax.add_patch(Circle((cx - w * 0.45, cy + h * 0.05), 0.042, fc=C_RED_DARK, ec="none", zorder=zorder + 0.3))
    ax.plot([cx - w * 0.45, cx - w * 0.17], [cy + h * 0.05, cy + h * 0.05], color=C_RED_DARK, lw=0.9, ls=":", zorder=zorder + 0.25)


def draw_mini_neural_surrogate(ax, x0, y0, w=0.56, h=0.46, zorder=5):
    in_y = [y0 + h * 0.22, y0 + h * 0.78]
    mid_y = [y0 + h * 0.16, y0 + h * 0.50, y0 + h * 0.84]
    out_y = y0 + h * 0.50
    for iy in in_y:
        for my in mid_y:
            ax.plot([x0 + 0.08, x0 + w * 0.5], [iy, my], color=C_GRAY_BORDER, lw=0.7, zorder=zorder)
    for my in mid_y:
        ax.plot([x0 + w * 0.5, x0 + w - 0.08], [my, out_y], color=C_TEAL_MID, lw=0.75, zorder=zorder)
    for iy in in_y:
        ax.add_patch(Circle((x0 + 0.08, iy), 0.048, fc="white", ec=C_SLATE, lw=0.8, zorder=zorder + 0.2))
    for my in mid_y:
        ax.add_patch(Circle((x0 + w * 0.5, my), 0.048, fc=C_TEAL_SOFT, ec=C_TEAL_DARK, lw=0.8, zorder=zorder + 0.2))
    ax.add_patch(Circle((x0 + w - 0.08, out_y), 0.052, fc=C_BLUE_SOFT, ec=C_BLUE_DARK, lw=0.85, zorder=zorder + 0.2))


def draw_commuting_glyph(ax, cx, cy, s=0.20, zorder=5):
    ax.plot([cx - s, cx + s], [cy + s, cy + s], color=C_BLUE_DARK, lw=0.95, zorder=zorder)
    ax.plot([cx - s, cx + s], [cy - s, cy - s], color=C_AMBER_DARK, lw=0.95, zorder=zorder)
    ax.plot([cx - s, cx - s], [cy + s, cy - s], color=C_TEAL_DARK, lw=0.95, zorder=zorder)
    ax.plot([cx + s, cx + s], [cy + s, cy - s], color=C_BLUE_DARK, lw=0.95, ls="--", zorder=zorder)
    for px, py, col in [(cx - s, cy + s, C_SLATE), (cx + s, cy + s, C_BLUE_DARK), (cx - s, cy - s, C_TEAL_DARK), (cx + s, cy - s, C_AMBER_DARK)]:
        ax.add_patch(Circle((px, py), 0.048, fc="white", ec=col, lw=0.9, zorder=zorder + 0.2))


def build() -> None:
    paper_dir = Path(__file__).resolve().parents[2]
    out_dir = Path(__file__).resolve().parent
    csv_path = out_dir / "plot_data.csv"

    # Fail-closed CSV load for Panel (b)
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing required plot_data.csv at {csv_path}")
    b_rows: dict[str, dict[str, float]] = {}
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["panel"] == "b_terminal_oracle":
                model = row["axis_or_model"].strip()
                b_rows[model] = {
                    "fidelity_late": float(row["fidelity_late"]),
                    "transient_skill": float(row["transient_skill"]),
                }
    required_models = ["Persistence", "Exact steady state", "CPTP-ME (W8,dM2)", "Markov (W1,dM1)", "GRU-AR"]
    for rm in required_models:
        if rm not in b_rows:
            raise KeyError(f"Missing required model '{rm}' in {csv_path}")

    # Exact Springer sn-jnl column width: 373.5 pt = 5.188 in (1:1 print scale!)
    # Compact total height 6.72 in so figure + caption cleanly clear sn-jnl page footer!
    fig = plt.figure(figsize=(5.188, 6.72))
    # Panel (a): schematic y = 0.360 .. 0.995 (height ~ 4.27 in, aspect matched to 10.2 x 8.40)
    ax = fig.add_axes([0.005, 0.362, 0.99, 0.633])
    # Panel (b): scatter plot y = 0.068 .. 0.312 (height ~ 1.64 in -> roomy S >= 0 band!)
    ax_b = fig.add_axes([0.115, 0.068, 0.865, 0.244])

    W_D, H_D = 10.2, 8.45
    ax.set_xlim(0, W_D)
    ax.set_ylim(0, H_D)
    ax.set_aspect("equal")
    ax.axis("off")

    # =========================================================================
    # PANEL (a): Tier 1 (Inputs) -> Tier 2 (Five Protocol Axes | Blind Spots)
    # =========================================================================
    ax.text(0.08, 8.24, "(a) Five-axis physical-consistency protocol and exposed blind spots", ha="left", va="center", fontsize=9.6, fontweight="bold", color=C_INK)

    # Tier 1: INPUTS (No Retraining) horizontal band across full width
    rbox(ax, 0.08, 6.44, 10.04, 1.58, fc=C_BG_LIGHT, ec=C_SLATE, lw=1.05, r=0.14, zorder=1)
    ax.text(5.10, 7.82, "INPUTS (No Retraining)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_INK)

    # 3 equal input cards side-by-side
    iw = 3.14
    iy, ih = 6.56, 1.08
    # Input 1
    rbox(ax, 0.22, iy, iw, ih, fc="white", ec=C_BLUE_DARK, lw=1.0, r=0.10, zorder=3)
    draw_db_cylinder(ax, 0.56, iy + 0.54, w=0.38, h=0.48, fc=C_BLUE_SOFT, ec=C_BLUE_DARK, zorder=5)
    ax.text(1.98, iy + 0.86, "Reference Dynamics", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_BLUE_DARK)
    ax.text(1.98, iy + 0.52, r"$\rho(\theta,t;\rho_0)$, 6 tasks", ha="center", va="center", fontsize=8.5, color=C_INK)
    ax.text(1.98, iy + 0.20, "HEOM, Lindblad, Lagos", ha="center", va="center", fontsize=8.2, color=C_SLATE)

    # Input 2
    rbox(ax, 3.53, iy, iw, ih, fc="white", ec=C_TEAL_DARK, lw=1.0, r=0.10, zorder=3)
    draw_mini_neural_surrogate(ax, 3.63, iy + 0.30, w=0.54, h=0.46, zorder=5)
    ax.text(5.36, iy + 0.86, "Evaluated Surrogates", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_TEAL_DARK)
    ax.text(5.36, iy + 0.52, r"$f_{m,\xi,t}(\rho_0;\theta)$", ha="center", va="center", fontsize=8.6, color=C_INK)
    ax.text(5.36, iy + 0.20, "Matched splits & seeds", ha="center", va="center", fontsize=8.2, color=C_SLATE)

    # Input 3
    rbox(ax, 6.84, iy, iw, ih, fc="white", ec=C_AMBER_DARK, lw=1.0, ls="--", r=0.10, zorder=3)
    ax.text(8.41, iy + 0.86, "Trivial Controls", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_AMBER_DARK)
    ax.text(8.41, iy + 0.52, r"Persistence $\rho(0)$", ha="center", va="center", fontsize=8.5, color=C_INK)
    ax.text(8.41, iy + 0.20, r"Terminal oracle $\rho(T)$", ha="center", va="center", fontsize=8.5, color=C_INK)

    # Orthogonal connector from Inputs band down into Five Protocol Axes
    ortho_arrow(ax, [(1.79, 6.44), (1.79, 6.20), (2.78, 6.20), (2.78, 6.00)], color=C_BLUE_DARK, lw=1.25)
    ortho_arrow(ax, [(5.10, 6.44), (5.10, 6.20), (2.78, 6.20)], color=C_TEAL_DARK, lw=1.25, arrow=False)
    ortho_arrow(ax, [(8.41, 6.44), (8.41, 6.20), (2.78, 6.20)], color=C_AMBER_DARK, lw=1.25, arrow=False)

    # Tier 2 Left: FIVE PROTOCOL AXES (x=0.08..5.48, y=0.10..6.00)
    rbox(ax, 0.08, 0.10, 5.40, 5.90, fc="#F0F9FF", ec=C_BLUE_MID, lw=1.15, r=0.14, zorder=1)
    ax.text(2.78, 5.76, "FIVE PROTOCOL AXES", ha="center", va="center", fontsize=8.9, fontweight="bold", color=C_BLUE_DARK)

    axes_info = [
        (4.56, C_INK, "1. Trajectory Discrepancy $E$", r"Trace-norm error $\mathcal{D}(\widehat{\rho},\rho)$", "wave"),
        (3.48, C_INK, "2. State Admissibility $I$", r"$\widehat{\rho}\succeq 0$, $\|\widehat{\mathbf{r}}\|_2\leq 1$ vs $>1$", "bloch"),
        (2.40, C_BLUE_DARK, "3. Mixture Linearity (Prop. 1)", r"$\max\mathcal{D}(f,L)\geq\delta_f/2$ ($77{,}184$)", "mix"),
        (1.32, C_PURPLE_DARK, "4. Choi Positivity (Prop. 2)", r"$\inf_{P\succeq 0}\|J-P\|_1=\mathcal{N}(J)$ ($19{,}296$)", "choi"),
        (0.24, C_TEAL_DARK, "5. Local-Frame Covariance", r"$e_g=\mathcal{D}(f_{g\theta}(\mathcal{U}_g\rho),\mathcal{U}_g f_\theta(\rho))$", "comm"),
    ]

    for y_c, ec_col, title_txt, sub_txt, kind in axes_info:
        rbox(ax, 0.24, y_c, 5.08, 0.94, fc="white", ec=ec_col, lw=0.95, r=0.09, zorder=3)
        gx, gy = 0.68, y_c + 0.47
        if kind == "wave":
            tt = np.linspace(0, 1, 30)
            ax.plot(0.38 + tt * 0.58, gy + 0.20 * np.sin(2 * np.pi * tt), color=C_BLUE_DARK, lw=1.15, zorder=5)
            ax.plot(0.38 + tt * 0.58, gy + 0.14 * np.sin(2 * np.pi * tt + 0.6), color=C_RED_DARK, lw=1.0, ls="--", zorder=5)
        elif kind == "bloch":
            draw_bloch_cptp_vs_violation(ax, gx, gy, r=0.27, zorder=5)
        elif kind == "mix":
            ax.plot([0.40, 0.96], [y_c + 0.26, y_c + 0.68], color=C_BLUE_DARK, lw=1.2, zorder=5)
            ax.plot([0.40, 0.68, 0.96], [y_c + 0.26, y_c + 0.66, y_c + 0.68], color=C_AMBER_DARK, lw=1.1, ls="--", zorder=5)
            ax.add_patch(Circle((0.68, y_c + 0.66), 0.038, fc=C_AMBER_DARK, ec="none", zorder=6))
        elif kind == "choi":
            draw_mini_choi_cone(ax, gx, gy, w=0.52, h=0.48, zorder=5)
        elif kind == "comm":
            draw_commuting_glyph(ax, gx, gy, s=0.20, zorder=5)
        ax.text(3.16, y_c + 0.66, title_txt, ha="center", va="center", fontsize=8.7, fontweight="bold", color=ec_col, zorder=5)
        ax.text(3.16, y_c + 0.26, sub_txt, ha="center", va="center", fontsize=8.5, color=C_INK, zorder=5)

    # Tier 2 Right: EXPOSED BLIND SPOTS (x=5.94..10.12, y=0.10..6.00)
    rbox(ax, 5.94, 0.10, 4.18, 5.90, fc="#FFF8F1", ec=C_AMBER_DARK, lw=1.15, r=0.14, zorder=1)
    ax.text(8.03, 5.76, "EXPOSED BLIND SPOTS", ha="center", va="center", fontsize=8.9, fontweight="bold", color=C_AMBER_DARK)

    # BS3
    rbox(ax, 6.10, 4.32, 3.86, 1.18, fc="white", ec=C_AMBER_DARK, lw=1.0, r=0.09, zorder=3)
    ax.text(8.03, 5.24, "Blind Spot 3: Relaxation", ha="center", va="center", fontsize=8.7, fontweight="bold", color=C_AMBER_DARK)
    ax.text(8.03, 4.88, r"Oracle: $F_{\mathrm{late}}=0.9996,\,S=0$", ha="center", va="center", fontsize=8.4, color=C_INK)
    ax.text(8.03, 4.54, r"T4 control gap: $\rho_s=0.88$", ha="center", va="center", fontsize=8.4, color=C_SLATE)

    # Negative coupling boundary
    rbox(ax, 6.10, 2.96, 3.86, 1.18, fc="#F8FAFC", ec=C_SLATE, lw=1.0, ls="--", r=0.09, zorder=3)
    ax.text(8.03, 3.88, "Negative Coupling Boundary", ha="center", va="center", fontsize=8.7, fontweight="bold", color=C_INK)
    ax.text(8.03, 3.52, r"Invalid $I$ vs. OOD bath $\lambda$:", ha="center", va="center", fontsize=8.4, color=C_SLATE)
    ax.text(8.03, 3.18, r"$\rho_s=-0.51$ ($[-0.84,0.00]$)", ha="center", va="center", fontsize=8.4, color=C_INK)

    # BS1
    rbox(ax, 6.10, 1.60, 3.86, 1.18, fc=C_BLUE_SOFT, ec=C_BLUE_DARK, lw=1.0, r=0.09, zorder=3)
    ax.text(8.03, 2.52, "Blind Spot 1: Mixture & CP", ha="center", va="center", fontsize=8.7, fontweight="bold", color=C_BLUE_DARK)
    ax.text(8.03, 2.16, r"T2a unseen state: $\rho_s=0.97$", ha="center", va="center", fontsize=8.4, color=C_INK)
    ax.text(8.03, 1.82, r"T2b rank flip: $\tau=0.21$ (Choi)", ha="center", va="center", fontsize=8.4, color=C_SLATE)

    # BS2
    rbox(ax, 6.10, 0.24, 3.86, 1.18, fc=C_TEAL_SOFT, ec=C_TEAL_DARK, lw=1.0, r=0.09, zorder=3)
    ax.text(8.03, 1.16, "Blind Spot 2: Broken Frame", ha="center", va="center", fontsize=8.7, fontweight="bold", color=C_TEAL_DARK)
    ax.text(8.03, 0.80, r"T3 gauge shift: $\rho_s=0.91$", ha="center", va="center", fontsize=8.4, color=C_INK)
    ax.text(8.03, 0.46, r"Reorder: $\tau=0.33$ ($3.3\times$ loss)", ha="center", va="center", fontsize=8.4, color=C_SLATE)

    # Strictly orthogonal connectors Axes -> Blind Spots
    ortho_arrow(ax, [(5.32, 5.03), (6.10, 5.03)], color=C_AMBER_DARK, lw=1.25)
    ortho_arrow(ax, [(5.32, 3.95), (5.71, 3.95), (5.71, 3.55), (6.10, 3.55)], color=C_SLATE, lw=1.15, ls="--")
    ortho_arrow(ax, [(5.32, 2.87), (5.71, 2.87), (5.71, 2.38), (6.10, 2.38)], color=C_BLUE_DARK, lw=1.25)
    ortho_arrow(ax, [(5.32, 1.79), (5.71, 1.79), (5.71, 2.02), (6.10, 2.02)], color=C_PURPLE_DARK, lw=1.25)
    ortho_arrow(ax, [(5.32, 0.71), (6.10, 0.71)], color=C_TEAL_DARK, lw=1.25)

    # =========================================================================
    # PANEL (b): Measured Terminal-Oracle Paradox on T2b Spin-Boson (from plot_data.csv)
    # =========================================================================
    ax_b.set_title("(b) Terminal-oracle paradox on T2b spin\u2013boson", loc="left", fontsize=9.6, fontweight="bold", color=C_INK, pad=6)

    styles = {
        "CPTP-ME (W8,dM2)": dict(color=C_BLUE_DARK, marker="o", ms=6.0),
        "Markov (W1,dM1)": dict(color=C_BLUE_MID, marker="^", ms=6.0),
        "GRU-AR": dict(color=C_TEAL_DARK, marker="s", ms=5.6),
        "Exact steady state": dict(color=C_AMBER_DARK, marker="D", ms=6.2),
        "Persistence": dict(color=C_SLATE, marker="x", ms=6.2),
    }

    ax_b.axhspan(-0.40, 0.40, color=C_AMBER_SOFT, alpha=0.55, zorder=1)
    ax_b.axhline(0.0, color=C_AMBER_DARK, lw=1.2, ls="--", zorder=2)

    for m_key in required_models:
        x_val = 1.0 - b_rows[m_key]["fidelity_late"]
        y_val = b_rows[m_key]["transient_skill"]
        st = styles[m_key]
        ax_b.plot(x_val, y_val, marker=st["marker"], markersize=st["ms"], color=st["color"], linestyle="none", zorder=5)

    ax_b.set_xscale("log")
    ax_b.set_xlim(1.6e-5, 1.5)
    ax_b.set_ylim(-5.25, 3.25)
    ax_b.grid(True, which="major", linestyle=":", linewidth=0.65, color="#CBD5E1", zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.set_xlabel(r"Late-time infidelity $1 - F_{\mathrm{late}}$ (log scale)", fontsize=9.0, color=C_INK)
    ax_b.set_ylabel(r"Transient skill $S$", fontsize=9.0, color=C_INK)
    ax_b.tick_params(labelsize=8.6, colors=C_INK)

    # Thin clean non-marker orthogonal leader lines (NO triangle arrowheads that could mimic triangle markers!)
    def add_clean_leader(xy, xytext, txt, col, straight=False):
        x0, y0 = xy
        xt, yt = xytext
        if straight:
            ax_b.add_patch(
                FancyArrowPatch(
                    (xt, yt),
                    (x0, y0),
                    arrowstyle="-",
                    mutation_scale=1.0,
                    color=col,
                    lw=0.95,
                    shrinkA=0,
                    shrinkB=6.5,
                    zorder=7,
                )
            )
        else:
            ax_b.plot([xt, x0], [yt, yt], color=col, lw=0.95, solid_capstyle="round", zorder=7)
            ax_b.add_patch(
                FancyArrowPatch(
                    (x0, yt),
                    (x0, y0),
                    arrowstyle="-",
                    mutation_scale=1.0,
                    color=col,
                    lw=0.95,
                    shrinkA=0,
                    shrinkB=6.5,
                    zorder=7,
                )
            )
        ax_b.text(
            xt * 1.12, yt, txt, fontsize=8.4, fontweight="bold", color=col,
            ha="left", va="center",
            bbox=dict(fc="white", ec="none", pad=1.0, alpha=1.0), zorder=9,
        )

    cptp_x, cptp_y = 1.0 - b_rows["CPTP-ME (W8,dM2)"]["fidelity_late"], b_rows["CPTP-ME (W8,dM2)"]["transient_skill"]
    gru_x, gru_y = 1.0 - b_rows["GRU-AR"]["fidelity_late"], b_rows["GRU-AR"]["transient_skill"]
    mkv_x, mkv_y = 1.0 - b_rows["Markov (W1,dM1)"]["fidelity_late"], b_rows["Markov (W1,dM1)"]["transient_skill"]
    ora_x, ora_y = 1.0 - b_rows["Exact steady state"]["fidelity_late"], b_rows["Exact steady state"]["transient_skill"]
    per_x, per_y = 1.0 - b_rows["Persistence"]["fidelity_late"], b_rows["Persistence"]["transient_skill"]

    # Generous vertical separation (2.72, 1.82, 0.90) — all cleanly ABOVE S=0 dashed line & amber band!
    # Ordering CPTP-ME (leftmost) -> GRU-AR (middle) -> Markov (rightmost) guarantees ZERO leader crossings!
    add_clean_leader((cptp_x, cptp_y), (1.1e-3, 2.72), r"CPTP-ME ($S=0.97$)", C_BLUE_DARK)
    add_clean_leader((gru_x, gru_y), (1.1e-3, 1.82), r"GRU-AR ($S=0.96$)", C_TEAL_DARK)
    add_clean_leader((mkv_x, mkv_y), (1.1e-3, mkv_y), r"Markov ($S=0.90$)", C_BLUE_MID, straight=True)
    add_clean_leader((ora_x, ora_y), (2.2e-3, -2.05), r"Terminal oracle ($F_{\mathrm{late}}=0.9996,\,S=0$)", C_AMBER_DARK)

    ax_b.text(
        1.05, -0.88, r"Zero skill ($S=0$)", ha="right", va="center", fontsize=8.3,
        color=C_AMBER_DARK, fontweight="bold",
        bbox=dict(fc="white", ec="none", pad=1.2, alpha=1.0), zorder=8,
    )
    ax_b.text(
        per_x * 0.68, per_y, r"Persistence ($S=-4.39$)", ha="right", va="center", fontsize=8.4,
        color=C_SLATE, fontweight="bold",
        bbox=dict(fc="white", ec="none", pad=1.2, alpha=1.0), zorder=8,
    )

    pdf_studio = out_dir / "fig1.pdf"
    svg_studio = out_dir / "fig1.svg"
    png_studio = out_dir / "fig1.png"
    overleaf_pdf = paper_dir / "overleaf_package" / "fig1.pdf"

    fig.savefig(pdf_studio, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(svg_studio, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_studio, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    overleaf_pdf.write_bytes(pdf_studio.read_bytes())

    def sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    prov = {
        "stem": "fig1",
        "renderer": "Matplotlib_3.12_STIX_Vector",
        "style_version": "V4_TopJournal_PrintFontSafe",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dpi_png": 300,
        "source_csvs": [{"path": csv_path.name, "sha256": sha256(csv_path)}],
        "outputs": {
            "pdf": {"file": pdf_studio.name, "sha256": sha256(pdf_studio)},
            "svg": {"file": svg_studio.name, "sha256": sha256(svg_studio)},
            "png": {"file": png_studio.name, "sha256": sha256(png_studio)},
        },
        "notes": "Print-size calibrated (1:1 at 5.188 in Springer sn-jnl) Graphic-Rich Figure 1 with >=8.4pt printed typography.",
    }
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print("Generated 06_J23 fig1 cleanly.")


if __name__ == "__main__":
    build()
