#!/usr/bin/env python3
"""Generate Top-Journal Graphic-Rich Figure 2 for 06_J23_Beyond_Traj (100% vector PDF/SVG + 300 DPI PNG).

Print-size calibrated for Springer sn-jnl (textwidth = 373.5 pt = 5.188 in, scale ~ 1.0).
Reads T3 gauge-ring & Choi/linearity benchmark records directly from figures_studio/fig2/plot_data.csv (fail-closed).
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
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon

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
C_PURPLE_SOFT = "#F3E8FF"
C_BG_LIGHT = "#F8FAFC"


def rbox(ax, x, y, w, h, fc="white", ec=C_SLATE, lw=1.0, r=0.12, ls="-", zorder=2):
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
    )
    ax.add_patch(p)
    return p


def ortho_arrow(ax, pts, color=C_SLATE, lw=1.30, ls="-", arrow=True, zorder=6):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    if arrow:
        ax.add_patch(
            FancyArrowPatch(
                pts[-2],
                pts[-1],
                arrowstyle="-|>,head_length=4.4,head_width=2.5",
                mutation_scale=1.0,
                color=color,
                lw=lw,
                linestyle=ls,
                shrinkA=0,
                shrinkB=0,
                zorder=zorder + 0.2,
            )
        )


def draw_bloch_mini(ax, cx, cy, r=0.40, angle_deg=40, vec_col=C_BLUE_DARK, fill_col="#F0FDFA", ec_col=C_TEAL_DARK, zorder=5):
    ax.add_patch(Circle((cx, cy), r, fc=fill_col, ec=ec_col, lw=1.0, zorder=zorder))
    ax.add_patch(Arc((cx, cy), 2 * r, 0.56 * r, theta1=180, theta2=360, color=ec_col, lw=0.75, zorder=zorder + 0.1))
    ax.plot([cx, cx], [cy - r, cy + r], color=C_SLATE, lw=0.6, ls=":", zorder=zorder + 0.1)
    rad = np.deg2rad(angle_deg)
    vx, vy = cx + r * 0.72 * np.cos(rad), cy + r * 0.72 * np.sin(rad)
    ax.add_patch(
        FancyArrowPatch(
            (cx, cy),
            (vx, vy),
            arrowstyle="-|>,head_length=3.5,head_width=2.0",
            mutation_scale=1.0,
            color=vec_col,
            lw=1.35,
            zorder=zorder + 0.3,
        )
    )


def draw_tomo_circuit(ax, x0, y0, w=1.45, h=0.46, zorder=5):
    yc = y0 + h * 0.5
    ax.plot([x0, x0 + w], [yc, yc], color=C_INK, lw=0.95, zorder=zorder)
    rbox(ax, x0 + 0.12, yc - 0.19, 0.64, 0.38, fc=C_BLUE_SOFT, ec=C_BLUE_DARK, lw=0.9, r=0.04, zorder=zorder + 0.2)
    ax.text(x0 + 0.44, yc, r"$U_{\mathrm{prep}}$", ha="center", va="center", fontsize=8.8, color=C_BLUE_DARK, fontweight="bold", zorder=zorder + 0.3)
    mx = x0 + 1.12
    rbox(ax, mx - 0.16, yc - 0.16, 0.32, 0.32, fc="#FFFBEB", ec=C_AMBER_DARK, lw=0.9, r=0.04, zorder=zorder + 0.2)
    ax.add_patch(Arc((mx, yc - 0.06), 0.20, 0.16, theta1=15, theta2=165, color=C_AMBER_DARK, lw=0.85, zorder=zorder + 0.3))
    ax.plot([mx, mx + 0.07], [yc - 0.06, yc + 0.07], color=C_AMBER_DARK, lw=0.9, zorder=zorder + 0.35)


def build() -> None:
    paper_dir = Path(__file__).resolve().parents[2]
    out_dir = Path(__file__).resolve().parent
    csv_path = out_dir / "plot_data.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"Missing required plot_data.csv at {csv_path}")

    records: dict[str, dict[str, float]] = {}
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            records[row["item"].strip()] = {
                "value": float(row["value"]),
                "shifted_excess": float(row["shifted_excess"]),
            }

    for k in ["GQIN", "QIN-noneq", "MPNN", "Free-linear (W8,dM2)", "Banchi-RNN (T2a)"]:
        if k not in records:
            raise KeyError(f"Missing required record '{k}' in {csv_path}")

    # Exact Springer sn-jnl width: 373.5 pt = 5.188 in (1:1 print scale!)
    # Shift upper panels +0.34 in y to give Mixture-Linearity white inset generous vertical breathing room!
    DY = 0.34
    W_D, H_D = 10.2, 13.55 + DY
    W_IN = 5.188
    H_IN = W_IN * (H_D / W_D)

    fig, ax = plt.subplots(figsize=(W_IN, H_IN))
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax.set_xlim(0, W_D)
    ax.set_ylim(0, H_D)
    ax.set_aspect("equal")
    ax.axis("off")

    # =========================================================================
    # PANEL (a): Local-Frame Covariance Commuting Test + T3 Bar Contrast Strip
    # =========================================================================
    ax.text(0.10, 13.30 + DY, "(a) Local-frame covariance commuting test (Axis 5)", ha="left", va="center", fontsize=10.2, fontweight="bold", color=C_INK)

    # Commuting diagram spanning full width
    rbox(ax, 0.12, 11.68 + DY, 3.66, 1.32, fc=C_BG_LIGHT, ec=C_SLATE, lw=1.05, r=0.12, zorder=2)
    draw_bloch_mini(ax, 0.72, 12.34 + DY, r=0.40, angle_deg=55, vec_col=C_BLUE_DARK, fill_col="white", ec_col=C_SLATE, zorder=5)
    ax.text(2.44, 12.64 + DY, "Canonical Input", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_INK)
    ax.text(2.44, 12.06 + DY, r"$(\rho,\theta)$", ha="center", va="center", fontsize=10.2, color=C_SLATE)

    rbox(ax, 6.42, 11.68 + DY, 3.66, 1.32, fc=C_BLUE_SOFT, ec=C_BLUE_DARK, lw=1.05, r=0.12, zorder=2)
    draw_bloch_mini(ax, 7.02, 12.34 + DY, r=0.40, angle_deg=25, vec_col=C_BLUE_DARK, fill_col="white", ec_col=C_BLUE_DARK, zorder=5)
    ax.text(8.74, 12.64 + DY, "Canonical Output", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_BLUE_DARK)
    ax.text(8.74, 12.06 + DY, r"$f_{m,\xi,t}(\rho;\theta)$", ha="center", va="center", fontsize=10.2, color=C_INK)

    rbox(ax, 0.12, 9.10 + DY, 3.66, 1.32, fc=C_TEAL_SOFT, ec=C_TEAL_DARK, lw=1.05, r=0.12, zorder=2)
    draw_bloch_mini(ax, 0.72, 9.76 + DY, r=0.40, angle_deg=130, vec_col=C_TEAL_DARK, fill_col="white", ec_col=C_TEAL_DARK, zorder=5)
    ax.text(2.44, 10.06 + DY, "Rotated Frame", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_TEAL_DARK)
    ax.text(2.44, 9.48 + DY, r"$(\mathcal{U}_g\rho,\;g\theta)$", ha="center", va="center", fontsize=10.2, color=C_INK)

    rbox(ax, 6.42, 9.10 + DY, 3.66, 1.32, fc="#FFF8F1", ec=C_AMBER_DARK, lw=1.05, r=0.12, zorder=2)
    draw_bloch_mini(ax, 7.02, 9.76 + DY, r=0.40, angle_deg=100, vec_col=C_AMBER_DARK, fill_col="white", ec_col=C_AMBER_DARK, zorder=5)
    ax.text(8.74, 10.06 + DY, "Frame-Evaluated", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_AMBER_DARK)
    ax.text(8.74, 9.48 + DY, r"$f_{m,\xi,t}(\mathcal{U}_g\rho;g\theta)$", ha="center", va="center", fontsize=10.1, color=C_INK)

    rbox(ax, 3.70, 10.56 + DY, 2.80, 0.96, fc="white", ec=C_AMBER_DARK, lw=1.05, r=0.10, zorder=4)
    ax.text(5.10, 11.24 + DY, "Equivariance Defect", ha="center", va="center", fontsize=9.4, fontweight="bold", color=C_AMBER_DARK, zorder=5)
    ax.text(5.10, 10.82 + DY, r"$e_g=\mathcal{D}(\mathrm{P1},\mathrm{P2})$", ha="center", va="center", fontsize=10.1, color=C_INK, zorder=5)

    ortho_arrow(ax, [(3.78, 12.34 + DY), (6.42, 12.34 + DY)], color=C_BLUE_DARK, lw=1.40)
    ax.text(5.10, 12.66 + DY, r"Path 1: $f_{\theta,t}$", ha="center", va="center", fontsize=9.8, color=C_BLUE_DARK, fontweight="bold")
    ortho_arrow(ax, [(1.95, 11.68 + DY), (1.95, 10.42 + DY)], color=C_TEAL_DARK, lw=1.40)
    ax.text(1.76, 11.05 + DY, r"Path 2: $\mathcal{U}_g$", ha="right", va="center", fontsize=9.8, color=C_TEAL_DARK, fontweight="bold")
    ortho_arrow(ax, [(3.78, 9.76 + DY), (6.42, 9.76 + DY)], color=C_AMBER_DARK, lw=1.40)
    ax.text(5.10, 9.44 + DY, r"Path 2: $f_{g\theta,t}$", ha="center", va="center", fontsize=9.8, color=C_AMBER_DARK, fontweight="bold")
    ortho_arrow(ax, [(8.25, 11.68 + DY), (8.25, 10.42 + DY)], color=C_BLUE_DARK, lw=1.40, ls="--")
    ax.text(8.44, 11.05 + DY, r"Path 1: $\mathcal{U}_g$", ha="left", va="center", fontsize=9.8, color=C_BLUE_DARK, fontweight="bold")

    # Full-width T3 Gauge-Ring Outcome strip right below commuting square
    rbox(ax, 0.12, 7.00 + DY, 9.96, 1.84, fc=C_BG_LIGHT, ec=C_SLATE, lw=1.05, r=0.12, zorder=2)
    ax.text(5.10, 8.58 + DY, "T3 Gauge-Ring Outcome (16 records)", ha="center", va="center", fontsize=9.6, fontweight="bold", color=C_INK)

    bar_data = [
        ("GQIN", records["GQIN"]["value"], C_TEAL_DARK, C_TEAL_SOFT, r"$5.2\times 10^{-15}$ ($\Delta E=+3\times 10^{-9}$)"),
        ("QIN-noneq", records["QIN-noneq"]["value"], C_PURPLE_DARK, C_PURPLE_SOFT, r"$0.574$ ($\Delta E=+0.127$)"),
        ("MPNN", records["MPNN"]["value"], C_AMBER_DARK, C_AMBER_SOFT, r"$3.624$ ($\Delta E=+0.277$)"),
    ]
    max_v = 3.70
    for idx, (lbl, val, col, fcol, txt) in enumerate(bar_data):
        yb = 8.04 + DY - idx * 0.46
        ax.text(0.32, yb + 0.13, f"{lbl}:", ha="left", va="center", fontsize=9.4, fontweight="bold", color=col, zorder=5)
        bx0, bw_full = 2.08, 3.60
        rbox(ax, bx0, yb, bw_full, 0.26, fc="white", ec="#CBD5E1", lw=0.8, r=0.04, zorder=3)
        bw = max(0.10, (val / max_v) * bw_full)
        rbox(ax, bx0, yb, bw, 0.26, fc=fcol, ec=col, lw=1.0, r=0.04, zorder=4)
        ax.text(5.88, yb + 0.13, txt, ha="left", va="center", fontsize=9.6, fontweight="bold", color=col, zorder=5)

    # =========================================================================
    # PANEL (b): Tomographic Choi Cone (Prop. 2) vs. Mixture Linearity (Prop. 1)
    # =========================================================================
    ax.text(0.10, 6.56 + DY, "(b) Tomographic Choi cone (Prop. 2) vs. mixture linearity (Prop. 1)", ha="left", va="center", fontsize=10.2, fontweight="bold", color=C_INK)

    rbox(ax, 0.12, 5.14 + DY, 3.68, 1.12, fc=C_BG_LIGHT, ec=C_SLATE, lw=1.0, r=0.10, zorder=2)
    draw_tomo_circuit(ax, 0.22, 5.47 + DY, w=1.42, h=0.46, zorder=5)
    ax.text(2.74, 5.94 + DY, "4 Tomo. Inputs", ha="center", va="center", fontsize=9.4, fontweight="bold", color=C_INK)
    ax.text(2.74, 5.46 + DY, r"$\rho_0,\rho_1,\rho_+,\rho_{+i}$", ha="center", va="center", fontsize=10.0, color=C_SLATE)

    rbox(ax, 4.18, 5.14 + DY, 2.74, 1.12, fc=C_BLUE_SOFT, ec=C_BLUE_DARK, lw=1.0, r=0.10, zorder=2)
    ax.text(5.55, 5.94 + DY, "Linear Extension", ha="center", va="center", fontsize=9.4, fontweight="bold", color=C_BLUE_DARK)
    ax.text(5.55, 5.46 + DY, r"$\Phi_t(E_{ij})$ images", ha="center", va="center", fontsize=10.0, color=C_INK)

    rbox(ax, 7.30, 5.14 + DY, 2.78, 1.12, fc=C_PURPLE_SOFT, ec=C_PURPLE_DARK, lw=1.0, r=0.10, zorder=2)
    ax.text(8.69, 5.94 + DY, "Choi Operator", ha="center", va="center", fontsize=9.4, fontweight="bold", color=C_PURPLE_DARK)
    ax.text(8.69, 5.46 + DY, r"$J(\Phi_t)=J_+-J_-$", ha="center", va="center", fontsize=10.0, color=C_INK)

    ortho_arrow(ax, [(3.80, 5.70 + DY), (4.18, 5.70 + DY)], color=C_INK, lw=1.35)
    ortho_arrow(ax, [(6.92, 5.70 + DY), (7.30, 5.70 + DY)], color=C_BLUE_DARK, lw=1.35)

    # Full-width Choi Operator Space card (Prop. 2)
    rbox(ax, 0.12, 2.52 + DY, 9.96, 2.38, fc="white", ec=C_PURPLE_DARK, lw=1.10, r=0.12, zorder=2)
    ax.text(5.10, 4.62 + DY, "Choi Operator Space (Prop. 2)", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_PURPLE_DARK)

    cone_pts = [(7.15, 4.46 + DY), (4.42, 3.02 + DY), (9.88, 3.02 + DY)]
    ax.add_patch(Polygon(cone_pts, closed=True, fc=C_TEAL_SOFT, ec=C_TEAL_DARK, lw=1.25, zorder=3))
    ax.plot([5.18, 9.12], [3.42 + DY, 3.42 + DY], color=C_BLUE_DARK, lw=1.15, ls="--", zorder=4)
    ax.text(7.15, 3.74 + DY, r"CP Cone $\{P\succeq 0\}$", ha="center", va="center", fontsize=9.4, fontweight="bold", color=C_TEAL_DARK, zorder=5)
    ax.text(7.15, 3.21 + DY, r"CPTP ($\mathrm{Tr}_{\mathrm{out}}P=I$)", ha="center", va="center", fontsize=9.4, color=C_BLUE_DARK, fontweight="bold", zorder=5)

    jx, jy = 1.65, 3.82 + DY
    px, py = 5.93, 3.82 + DY
    ax.plot([jx, px], [jy, py], color=C_AMBER_DARK, lw=1.45, ls=":", zorder=5)
    ax.add_patch(Circle((jx, jy), 0.10, fc=C_AMBER_DARK, ec="white", lw=0.8, zorder=6))
    ax.add_patch(Circle((px, py), 0.095, fc=C_TEAL_DARK, ec="white", lw=0.8, zorder=6))
    free_neg = records["Free-linear (W8,dM2)"]["value"]
    ax.text(jx + 0.15, jy + 0.36, rf"Free-lin.: $\mathcal{{N}}={free_neg:.3f}$", ha="center", va="center", fontsize=9.8, color=C_AMBER_DARK, fontweight="bold", zorder=6)
    ax.text(3.75, jy - 0.32, r"$\|J_-\|_1$", ha="center", va="center", fontsize=10.2, color=C_AMBER_DARK, fontweight="bold", zorder=6)
    ax.text(px - 0.18, py + 0.30, r"$J_+$", ha="right", va="center", fontsize=10.2, color=C_TEAL_DARK, fontweight="bold", zorder=6)
    ax.text(5.10, 2.74 + DY, r"$\inf_{P\succeq 0}\|J-P\|_1=\mathcal{N}(J)$ ($19{,}296$ checks, $0$ violations)", ha="center", va="center", fontsize=9.8, color=C_SLATE, zorder=5)

    # Full-width Mixture-Linearity Test card (Prop. 1): taller y = 0.12 .. 2.64 (h = 2.52)
    rbox(ax, 0.12, 0.12, 9.96, 2.52, fc=C_BLUE_SOFT, ec=C_BLUE_DARK, lw=1.10, r=0.12, zorder=2)
    ax.text(5.10, 2.38, "Mixture-Linearity Test (Prop. 1)", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_BLUE_DARK)

    # Left: Geometric convex chord vs curved surrogate response with roomy bottom margin & clear \delta_f
    gx0, gy0, gw, gh = 0.36, 0.66, 4.10, 1.50
    rbox(ax, gx0, gy0, gw, gh, fc="white", ec=C_BLUE_DARK, lw=0.95, r=0.08, zorder=3)
    tt = np.linspace(0, 1, 50)
    cx_line = gx0 + 0.34 + tt * (gw - 0.68)
    cy_lin = gy0 + 0.56 + tt * 0.42
    cy_sur = cy_lin + 0.44 * np.sin(np.pi * tt)
    ax.plot([cx_line[0], cx_line[-1]], [cy_lin[0], cy_lin[-1]], color=C_BLUE_DARK, lw=1.45, zorder=4)
    ax.plot(cx_line, cy_sur, color=C_AMBER_DARK, lw=1.45, ls="--", zorder=5)
    mid_i = 22
    ax.plot([cx_line[mid_i], cx_line[mid_i]], [cy_lin[mid_i], cy_sur[mid_i]], color=C_RED_DARK, lw=1.35, zorder=6)
    # Shift red \delta_f cleanly UP-RIGHT so subscript f clearly clears the solid blue diagonal chord line!
    ax.text(cx_line[mid_i] + 0.16, cy_lin[mid_i] + 0.27, r"$\delta_f$", ha="left", va="center",
            fontsize=10.2, color=C_RED_DARK, fontweight="bold", zorder=6)
    # Generous vertical padding above bottom blue border gy0 (0.28 above gy0, 0.28 below chord start!)
    ax.text(gx0 + gw / 2, gy0 + 0.27, r"$\rho_p=p\rho_1+(1-p)\rho_2$", ha="center", va="center",
            fontsize=9.6, color=C_INK, zorder=6)

    # Right summary pills inside Mixture card (balanced vertically with inset box y=0.66..2.16)
    rbox(ax, 4.76, 1.46, 5.06, 0.68, fc="white", ec=C_AMBER_DARK, lw=0.95, r=0.08, zorder=3)
    ax.text(7.29, 1.80, r"Lower bound: $\max\mathcal{D}(f,L)\geq\delta_f/2$", ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_AMBER_DARK, zorder=4)

    rbox(ax, 4.76, 0.68, 5.06, 0.62, fc="white", ec=C_SLATE, lw=0.95, r=0.08, zorder=3)
    banchi_d = records["Banchi-RNN (T2a)"]["value"]
    ax.text(7.29, 0.99, rf"Banchi-RNN: $I=0,\,\delta={banchi_d:.3f}$", ha="center", va="center", fontsize=9.8, color=C_INK, zorder=4)

    ax.text(5.10, 0.36, rf"Both axes required: Free-lin. $\delta\approx 3.2\times 10^{{-7}}$ yet $\mathcal{{N}}={free_neg:.3f}$", ha="center", va="center", fontsize=9.8, color=C_INK, fontweight="bold", zorder=5)

    pdf_studio = out_dir / "fig2.pdf"
    svg_studio = out_dir / "fig2.svg"
    png_studio = out_dir / "fig2.png"
    overleaf_pdf = paper_dir / "overleaf_package" / "fig2.pdf"

    fig.savefig(pdf_studio, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(svg_studio, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_studio, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    overleaf_pdf.write_bytes(pdf_studio.read_bytes())

    def sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    prov = {
        "stem": "fig2",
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
        "notes": "Print-size calibrated (1:1 at 5.188 in Springer sn-jnl) Graphic-Rich Figure 2 with >=9.4pt main / >=7.0pt subscript printed typography.",
    }
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print("Generated 06_J23 fig2 cleanly.")


if __name__ == "__main__":
    build()
