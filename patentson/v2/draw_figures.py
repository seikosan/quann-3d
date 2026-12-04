#!/usr/bin/env python3
"""Draw FIG. 1-10 for the 'patentson' patent (black-and-white line art).

Each figure follows the BRIEF DESCRIPTION OF THE DRAWINGS in patent_v2.md.
Output: patentson/FIG_1.png ... patentson/FIG_10.png (300 dpi, white bg).

Usage:  python3 patentson/draw_figures.py
"""
from __future__ import annotations

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = HERE

LW = 1.4
FS = 10
GRAY = "#f2f2f2"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def new_fig(w: float, h: float, xlim: tuple, ylim: tuple):
    fig, ax = plt.subplots(figsize=(w, h), dpi=300)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fs=FS, fill="white", lw=LW, bold=False,
        ls="-", radius=0.15):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f"round,pad=0,rounding_size={radius}",
                       fc=fill, ec="black", lw=lw, ls=ls, zorder=2)
    ax.add_patch(p)
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, weight="bold" if bold else "normal",
                zorder=3, linespacing=1.35)


def arrow(ax, p1, p2, label=None, fs=9, loff=(0.0, 0.28), lw=1.3, ls="-",
          rad=0.0, ms=15):
    kw = dict(arrowstyle="-|>", mutation_scale=ms, lw=lw, color="black",
              ls=ls, zorder=2, shrinkA=3, shrinkB=3)
    if rad:
        kw["connectionstyle"] = f"arc3,rad={rad}"
    ax.add_patch(FancyArrowPatch(p1, p2, **kw))
    if label:
        ax.text((p1[0] + p2[0]) / 2 + loff[0], (p1[1] + p2[1]) / 2 + loff[1],
                label, ha="center", va="center", fontsize=fs, zorder=4)


def cloud(ax, center, n, spread, seed, s=16, fc="black"):
    rng = np.random.default_rng(seed)
    pts = rng.normal(0.0, spread, size=(n, 2)) + np.array(center)
    ax.scatter(pts[:, 0], pts[:, 1], s=s, c=fc, linewidths=0.6, zorder=3)
    return pts


def figlabel(ax, x, y, text, fs=11):
    ax.text(x, y, text, ha="center", va="bottom", fontsize=fs,
            weight="bold", zorder=4)


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("yazildi:", path)


# ---------------------------------------------------------------------------
# FIG. 1 - system block diagram
# ---------------------------------------------------------------------------
def fig1():
    fig, ax = new_fig(11.5, 5.6, (0, 14), (0, 6.4))
    y, h = 3.4, 1.5
    comps = [
        (0.2, 1.7, "Raw Input\ntext · tabular ·\nimage · time series", 9, False),
        (2.3, 1.7, "Context\nEncoder 110", 10, False),
        (4.4, 1.5, "Point\nProjection 112", 10, False),
        (6.3, 1.7, "Pair Geometry\nEncoder 114", 10, False),
        (8.4, 1.9, "Geometric Evolution\nOperator 116\n$F_1 \\to F_2 \\to \\cdots \\to F_T$", 9.5, False),
        (10.7, 1.6, "Geometric\nReader 118", 10, False),
        (12.7, 1.2, "Decision\nOutput", 10, True),
    ]
    for x, w, t, s, b in comps:
        box(ax, x, y, w, h, t, fs=s, bold=b, fill=GRAY if b else "white")
    arrow(ax, (1.9, y + h / 2), (2.3, y + h / 2), "$h_1..h_N$")
    arrow(ax, (4.0, y + h / 2), (4.4, y + h / 2), "$P_0$")
    arrow(ax, (5.9, y + h / 2), (6.3, y + h / 2), "pair features")
    arrow(ax, (8.0, y + h / 2), (8.4, y + h / 2))
    arrow(ax, (10.3, y + h / 2), (10.7, y + h / 2), "$P_T$")
    arrow(ax, (12.3, y + h / 2), (12.7, y + h / 2))
    ax.text(13.3, y - 0.45, "$k^*$, conf, OOD", ha="center", fontsize=9.5)

    box(ax, 10.7, 0.9, 1.6, 1.2, "Attractor\nStore 120\n$A_1..A_K$", fs=9, fill=GRAY)
    arrow(ax, (11.5, 2.1), (11.5, 3.4))
    box(ax, 8.4, 0.9, 1.9, 1.2, "Trajectory\nAnalyzer 122", fs=9, fill=GRAY)
    arrow(ax, (9.35, 3.4), (9.35, 2.1), "store $P_0..P_T$", loff=(0.95, 0))
    # explanation route: TA -> down -> right -> up into output
    ax.plot([9.35, 9.35], [0.9, 0.5], color="black", lw=1.1, ls=(0, (4, 2)), zorder=2)
    ax.plot([9.35, 13.3], [0.5, 0.5], color="black", lw=1.1, ls=(0, (4, 2)), zorder=2)
    arrow(ax, (13.3, 0.5), (13.3, 3.4), "explanation", loff=(0.62, 0),
          ls=(0, (4, 2)), lw=1.1)
    figlabel(ax, 7.0, 0.12, "FIG. 1")
    save(fig, "FIG_1.png")


# ---------------------------------------------------------------------------
# FIG. 2 - forward pass, T evolution steps
# ---------------------------------------------------------------------------
def fig2():
    fig, ax = new_fig(12, 4.6, (0, 16), (0, 5))
    yc = 2.5
    cloud(ax, (0.9, yc), 8, 0.45, seed=1)
    ax.text(0.9, yc - 1.05, "$P_0$", ha="center", fontsize=11)
    box(ax, 2.55, yc - 0.55, 0.9, 1.1, "$F_1$", fs=12)
    cloud(ax, (5.1, yc), 8, 0.40, seed=2)
    ax.text(5.1, yc - 1.05, "$P_1$", ha="center", fontsize=11)
    box(ax, 6.75, yc - 0.55, 0.9, 1.1, "$F_2$", fs=12)
    cloud(ax, (9.3, yc), 8, 0.35, seed=3)
    ax.text(9.3, yc - 1.05, "$P_2$", ha="center", fontsize=11)
    ax.text(10.85, yc, "$\\cdots$", ha="center", va="center", fontsize=16, zorder=4)
    box(ax, 11.95, yc - 0.55, 0.9, 1.1, "$F_T$", fs=12)
    cloud(ax, (13.5, yc), 8, 0.28, seed=4)
    ax.text(13.5, yc - 1.05, "$P_T$", ha="center", fontsize=11)
    for x1, x2 in [(1.55, 2.55), (3.45, 4.45), (5.75, 6.75), (9.95, 11.95)]:
        arrow(ax, (x1, yc), (x2, yc))
    box(ax, 14.3, yc - 0.75, 1.5, 1.5, "Geometric\nReader 118", fs=9)
    arrow(ax, (13.95, yc), (14.3, yc))
    ax.text(15.05, yc - 1.4, "$c$, $\\sigma^2$, $d_k$, $k^*$", ha="center", fontsize=10)
    ax.text(8, 4.55, "Forward pass:  $P_t = F_t(P_{t-1};\\,\\theta_t)$,   t = 1, ..., T",
            ha="center", fontsize=11)
    figlabel(ax, 8, 0.3, "FIG. 2")
    save(fig, "FIG_2.png")


# ---------------------------------------------------------------------------
# FIG. 3 - attractor landscape, cloud converging to A_3
# ---------------------------------------------------------------------------
def fig3():
    fig, ax = new_fig(7.5, 6.6, (0, 10), (0, 10))
    for g in range(0, 11, 2):
        ax.plot([g, g], [0, 10], color="#e0e0e0", lw=0.6, zorder=0)
        ax.plot([0, 10], [g, g], color="#e0e0e0", lw=0.6, zorder=0)
    att = {"$A_1$": (2.2, 7.6), "$A_2$": (7.8, 8.2), "$A_3$": (6.9, 4.3),
           "$A_4$": (2.6, 2.4), "$A_5$": (8.4, 1.8)}
    for lab, (x, yv) in att.items():
        ax.plot([x], [yv], marker="*", ms=17, mfc="white", mec="black",
                mew=1.4, zorder=4)
        ax.text(x + 0.4, yv + 0.35, lab, fontsize=11, zorder=4)
    pts = cloud(ax, (6.55, 4.0), 45, 0.55, seed=7, s=13)
    c = pts.mean(axis=0)
    sigma = float(np.sqrt(((pts - c) ** 2).sum(axis=1).mean()))
    circ = Circle(c, 2 * sigma, fill=False, ec="black", lw=1.1, ls="--", zorder=3)
    ax.add_patch(circ)
    ax.text(c[0] + 2 * sigma + 0.2, c[1] + 0.4, "$\\sigma(P_T)$", fontsize=10)
    ax.plot([c[0]], [c[1]], marker="x", ms=11, mew=2.2, color="black", zorder=5)
    ax.text(c[0] - 1.15, c[1] - 0.6, "$c(P_T)$", fontsize=10)
    arrow(ax, c, (6.9, 4.3), "d$_{min}$", loff=(-0.6, 0.35), lw=1.5)
    ax.text(5, 9.5, "Attractor landscape in $\\mathbb{R}^D$ (2-D projection)",
            ha="center", fontsize=11)
    ax.text(5, 0.45, "Point cloud $P_T$ converged to attractor $A_3$",
            ha="center", fontsize=10)
    figlabel(ax, 5, 0.08, "FIG. 3")
    save(fig, "FIG_3.png")


# ---------------------------------------------------------------------------
# FIG. 4 - convergence trajectory sigma(P_t) vs step t
# ---------------------------------------------------------------------------
def fig4():
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=300)
    t = np.arange(0, 11)
    sig_id = 0.50 * np.exp(-0.42 * t) + 0.04
    sig_ood = 0.30 + 0.17 * np.tanh(0.55 * t)
    ax.plot(t, sig_id, "k-", lw=1.8, marker="o", ms=4, label="In-distribution input")
    ax.plot(t, sig_ood, "k--", lw=1.8, marker="s", ms=4, label="OOD input")
    ax.axhline(0.20, color="black", lw=1.0, ls=":")
    ax.text(10.12, 0.20, "$\\sigma_{threshold}$", va="center", fontsize=10)
    ax.annotate("converged", xy=(10, sig_id[-1]), xytext=(8.1, 0.13), fontsize=10,
                arrowprops=dict(arrowstyle="->", lw=0.9))
    ax.annotate("diverged", xy=(10, sig_ood[-1]), xytext=(7.9, 0.55), fontsize=10,
                arrowprops=dict(arrowstyle="->", lw=0.9))
    ax.set_xlabel("Evolution step $t$", fontsize=11)
    ax.set_ylabel("$\\sigma(P_t)$", fontsize=11)
    ax.set_xticks(t)
    ax.set_ylim(0, 0.65)
    ax.set_xlim(-0.3, 11.6)
    ax.legend(loc="center right", fontsize=10, framealpha=0.9)
    ax.grid(True, lw=0.5, color="#cccccc")
    ax.set_title("Convergence trajectory: $\\sigma(P_t)$ vs step $t$", fontsize=11)
    fig.text(0.5, 0.015, "FIG. 4", ha="center", fontsize=11, weight="bold")
    save(fig, "FIG_4.png")


# ---------------------------------------------------------------------------
# FIG. 5 - trajectory-based explanation
# ---------------------------------------------------------------------------
def fig5():
    fig, ax = new_fig(9, 6.4, (0, 12), (0, 8))
    ax.plot([9.5], [4.0], marker="*", ms=20, mfc="white", mec="black",
            mew=1.6, zorder=4)
    ax.text(9.95, 4.35, "$A_3$", fontsize=12)
    initials = np.array([[1.5, 6.3], [2.5, 4.9], [1.8, 3.1],
                         [3.2, 6.0], [2.2, 1.9], [3.8, 3.9]])
    finals = np.array([[8.7, 4.6], [8.9, 4.1], [8.6, 3.5],
                       [9.1, 4.4], [8.8, 3.8], [9.0, 4.8]])
    crit = {1, 4}
    for i in range(6):
        p0, p1 = initials[i], finals[i]
        is_crit = i in crit
        arrow(ax, p0, p1, rad=0.15 if i % 2 == 0 else -0.15,
              lw=2.2 if is_crit else 1.0,
              ls="-" if is_crit else (0, (4, 2)), ms=13)
        ax.plot([p0[0]], [p0[1]], "o", ms=9, mfc="white", mec="black",
                mew=1.4, zorder=5)
        ax.plot([p1[0]], [p1[1]], "o", ms=7, mfc="black", mec="black", zorder=5)
        ax.text(p0[0] - 0.5, p0[1] + 0.18, f"$p_{i+1}$", fontsize=10)
    ax.text(2.0, 4.05, "$p_2$: critical\n(moved centroid toward $A_3$)",
            fontsize=9, ha="left")
    ax.text(1.6, 1.0, "$p_5$: critical\n(stabilized convergence)",
            fontsize=9, ha="left")
    # legend (bottom right)
    ax.plot([6.8], [1.35], "o", ms=9, mfc="white", mec="black", mew=1.4)
    ax.text(7.2, 1.35, "position at $t=0$", va="center", fontsize=9)
    ax.plot([9.6], [1.35], "o", ms=7, mfc="black")
    ax.text(10.0, 1.35, "position at $t=T$", va="center", fontsize=9)
    ax.plot([6.8, 7.6], [0.75, 0.75], "k-", lw=2.2)
    ax.text(7.75, 0.75, "critical trajectory", va="center", fontsize=9)
    ax.plot([9.6, 10.4], [0.75, 0.75], "k--", lw=1.0)
    ax.text(10.55, 0.75, "non-critical", va="center", fontsize=9)
    ax.text(6, 7.55, "Trajectory-based explanation: each point's path $P_0 \\to \\cdots \\to P_T$",
            ha="center", fontsize=11)
    figlabel(ax, 6, 0.12, "FIG. 5")
    save(fig, "FIG_5.png")


# ---------------------------------------------------------------------------
# FIG. 6 - hierarchical attractor store
# ---------------------------------------------------------------------------
def fig6():
    fig, ax = new_fig(10, 6.6, (0, 13), (0, 8.5))
    ax.text(6.5, 8.15, "Hierarchical attractor store (language model embodiment)",
            ha="center", fontsize=11)
    ax.plot([6.5], [7.3], "o", ms=10, mfc="black", zorder=5)
    ax.text(6.9, 7.45, "query point $q$ (predicted next-point)", fontsize=10)
    ax.text(0.35, 5.6, "Level 1\n(cluster)", fontsize=10, ha="left", va="center")
    bx = [1.6, 4.4, 7.2, 10.0]
    blab = ["$B_1$", "$B_2$", "$B_3$", "$B_4$"]
    for x, lab in zip(bx, blab):
        sel = lab == "$B_2$"
        box(ax, x, 5.0, 1.8, 1.2, f"{lab}\ncluster attractor", fs=9.5,
            lw=2.4 if sel else 1.4, fill=GRAY if sel else "white")
    for x, lab in zip(bx, blab):
        sel = lab == "$B_2$"
        arrow(ax, (6.5, 7.15), (x + 0.9, 6.25),
              lw=2.0 if sel else 0.9, ls="-" if sel else (0, (3, 2)), ms=12)
    ax.text(4.9, 6.85, "nearest cluster $c^*$", fontsize=9.5)
    ax.text(11.0, 4.5, "$C$ clusters,  $C \\ll K$", fontsize=9.5)
    ax.text(0.35, 2.15, "Level 2\n(word)", fontsize=10, ha="left", va="center")
    wx = [3.0, 4.3, 5.6, 6.9, 8.2]
    wlab = ["$A_{2,1}$", "$A_{2,2}$", "$A_{2,3}$", "$A_{2,4}$", "$A_{2,5}$"]
    for x, lab in zip(wx, wlab):
        sel = lab == "$A_{2,3}$"
        box(ax, x, 1.6, 1.1, 1.1, lab, fs=9.5,
            lw=2.4 if sel else 1.2, fill=GRAY if sel else "white")
    for x, lab in zip(wx, wlab):
        sel = lab == "$A_{2,3}$"
        arrow(ax, (5.3, 5.0), (x + 0.55, 2.75),
              lw=2.0 if sel else 0.9, ls="-" if sel else (0, (3, 2)), ms=12)
    ax.text(9.0, 3.75, "nearest word $w^*$", fontsize=9.5)
    ax.text(9.7, 1.35, "$V/C$ words per cluster", fontsize=9.5)
    box(ax, 10.6, 1.6, 2.1, 1.1, "output token\n$= A_{c^*,\\,w^*}$",
        fs=9.5, bold=True, fill=GRAY)
    ax.plot([6.15, 6.15], [1.6, 1.1], "k-", lw=1.4, zorder=2)
    ax.plot([6.15, 11.65], [1.1, 1.1], "k-", lw=1.4, zorder=2)
    arrow(ax, (11.65, 1.1), (11.65, 1.6), ms=13)
    figlabel(ax, 6.5, 0.2, "FIG. 6")
    save(fig, "FIG_6.png")


# ---------------------------------------------------------------------------
# FIG. 7 - INT8 deployment package
# ---------------------------------------------------------------------------
def fig7():
    fig, ax = new_fig(10, 6.2, (0, 13), (0, 8))
    box(ax, 0.4, 0.9, 12.2, 6.4, "", radius=0.3, lw=2.0)
    ax.text(6.5, 6.9, "INT8 Quantized Deployment Package", ha="center",
            fontsize=12, weight="bold")
    ax.text(6.5, 6.5, "(single versioned artifact)", ha="center", fontsize=10)
    y, h = 3.6, 1.9
    comps = [
        (0.9, 2.2, "Context Encoder\nINT8 weights\nFP32 final-layer act."),
        (3.4, 2.2, "Point Projection\nINT8 weights\nFP32 activations"),
        (5.9, 2.2, "Evolution Operators\nINT8 weights\nFP32 activations"),
        (8.4, 2.2, "Geometric Reader\nFP32 arithmetic\n$c$, $\\sigma^2$, $\\lambda_2$, $d_k$"),
        (10.9, 1.6, "Attractor Store\nINT8\n$K \\times D \\times 1$ B"),
    ]
    for x, w, t in comps:
        box(ax, x, y, w, h, t, fs=9)
    for x1, x2 in [(3.1, 3.4), (5.6, 5.9), (8.1, 8.4), (10.6, 10.9)]:
        arrow(ax, (x1, y + h / 2), (x2, y + h / 2), ms=12)
    ax.annotate("FP32 even when\nthe rest is INT8", xy=(9.5, 5.55),
                xytext=(9.3, 6.05), fontsize=9, ha="center",
                arrowprops=dict(arrowstyle="->", lw=0.9))
    box(ax, 0.9, 1.4, 11.6, 1.3,
        "Version metadata:   model v1.0.0   |   attractor v1.0.0   |   T = 10   |   D = 16   |   K = 50,000",
        fs=9.5, fill=GRAY)
    figlabel(ax, 6.5, 0.3, "FIG. 7")
    save(fig, "FIG_7.png")


# ---------------------------------------------------------------------------
# FIG. 8 - gradient-free (QUANN) point optimization
# ---------------------------------------------------------------------------
def fig8():
    fig, ax = new_fig(10.5, 6.4, (0, 14), (0, 8.5))
    ax.text(7.0, 8.15, "Gradient-free point position optimization (QUANN-style)",
            ha="center", fontsize=11)
    box(ax, 4.5, 6.7, 5.0, 1.0,
        "Task / Geometric Loss\n$L = L_{attractor} + \\alpha\\, L_{variance} + \\beta\\, L_{margin}$",
        fs=9, bold=True)
    # left branch: gradient-based (backprop) path
    arrow(ax, (5.6, 6.7), (3.4, 6.0), lw=1.4)
    box(ax, 0.9, 5.1, 4.6, 0.9, "Backpropagation:\ncompute $\\partial L / \\partial \\theta$",
        fs=9.5)
    arrow(ax, (3.2, 5.1), (3.2, 4.5))
    box(ax, 0.9, 3.6, 4.6, 0.9, "Gradient-based update (AdamW)",
        fs=9.5, bold=True)
    arrow(ax, (3.2, 3.6), (3.2, 3.0))
    box(ax, 0.9, 1.8, 4.6, 1.2, "Context Encoder  ·  Point Projection\nEvolution Operators",
        fs=9)
    ax.text(3.2, 1.35, "full gradient step", ha="center", fontsize=9)
    # right branch: gradient-free candidate evaluation (no gradients)
    arrow(ax, (8.4, 6.7), (10.6, 6.0), lw=1.4)
    box(ax, 8.5, 5.1, 4.8, 0.9, "Forward pass only\n(no gradients computed)",
        fs=9.5)
    arrow(ax, (10.9, 5.1), (10.9, 4.5))
    box(ax, 8.5, 3.6, 4.8, 0.9, "QUANN refinement:\ncandidate $\\to$ accept / roll back",
        fs=9, bold=True)
    arrow(ax, (10.9, 3.6), (10.9, 3.0))
    box(ax, 8.5, 1.55, 4.8, 1.45,
        "candidate $c = $ clamp$(p_i + d_i\\,\\sigma_i\\,(hi - lo))$\n"
        "1 forward pass, same mini-batch\n"
        "accept: keep $c$, $\\sigma_i \\times$ shrink\n"
        "reject: rollback, reverse $d_i$, bisect, $\\sigma_i \\times$ grow",
        fs=7.5)
    ax.text(10.9, 1.05, "candidate evaluation and acceptance;\nno gradient is used",
            ha="center", fontsize=8.5)
    ax.text(7.0, 0.5, "Applied after the gradient-based update, as a refinement step;\navoids destabilizing the geometric landscape",
            ha="center", fontsize=9.5)
    figlabel(ax, 7.0, 0.12, "FIG. 8")
    save(fig, "FIG_8.png")


# ---------------------------------------------------------------------------
# FIG. 9 - language model embodiment
# ---------------------------------------------------------------------------
def fig9():
    fig, ax = new_fig(12.5, 5.6, (0, 18.5), (0, 7))
    y, h = 3.6, 1.6
    comps = [
        (0.2, 1.3, "Input\ntokens", 9.5, False),
        (1.9, 1.9, "Token\nEmbedding 910", 9.5, False),
        (4.2, 2.1, "Transformer\nEncoder 920", 9.5, False),
        (6.7, 2.1, "Word-to-Point\nProjection 930", 9.5, False),
        (9.2, 1.9, "Cloud\nEncoder 940", 9.5, False),
        (11.5, 1.9, "Point Head\n950", 9.5, False),
        (13.8, 2.0, "Geometric\nLookup 970", 9.5, False),
        (16.3, 2.0, "Output\ntoken, conf, OOD", 9.5, True),
    ]
    for x, w, t, s, b in comps:
        box(ax, x, y, w, h, t, fs=s, bold=b, fill=GRAY if b else "white")
    arrow(ax, (1.5, y + h / 2), (1.9, y + h / 2), "$h_i$")
    arrow(ax, (3.8, y + h / 2), (4.2, y + h / 2))
    arrow(ax, (6.3, y + h / 2), (6.7, y + h / 2), "$p_i$")
    arrow(ax, (8.8, y + h / 2), (9.2, y + h / 2), "cloud state")
    arrow(ax, (11.1, y + h / 2), (11.5, y + h / 2))
    arrow(ax, (13.4, y + h / 2), (13.8, y + h / 2), "$p_{next}$")
    arrow(ax, (15.8, y + h / 2), (16.3, y + h / 2))
    box(ax, 13.6, 1.0, 2.4, 1.4, "Hierarchical Attractor\nStore 960\n$C$ clusters $\\to$ $V/C$ words",
        fs=8.5, fill=GRAY)
    arrow(ax, (14.8, 2.4), (14.8, 3.6))
    box(ax, 4.2, 1.0, 2.1, 1.4, "Word Head\n(training only;\nremoved at inference)",
        fs=8.5, ls=(0, (4, 2)))
    arrow(ax, (5.25, 3.6), (5.25, 2.4), ls=(0, (4, 2)), lw=1.1)
    ax.text(9.25, 6.55, "Language model embodiment", ha="center", fontsize=11)
    figlabel(ax, 9.25, 0.25, "FIG. 9")
    save(fig, "FIG_9.png")


# ---------------------------------------------------------------------------
# FIG. 10 - geometric query (point removal)
# ---------------------------------------------------------------------------
def fig10():
    fig, ax = new_fig(11, 6.8, (0, 14), (0, 8.5))
    ax.text(7.0, 8.1, "Geometric query: point removal and re-execution",
            ha="center", fontsize=11)
    # top pipeline (original)
    y1 = 5.6
    cloud(ax, (1.3, y1), 9, 0.5, seed=21, s=15)
    ax.plot([1.75], [y1 + 0.25], "o", ms=11, mfc="white", mec="black",
            mew=2.2, zorder=5)
    ax.text(1.75, y1 + 0.78, "$p_k$", ha="center", fontsize=11)
    ax.text(1.3, y1 - 1.1, "$P_0$ (with $p_k$)", ha="center", fontsize=10)
    box(ax, 3.3, y1 - 0.7, 2.4, 1.4, "Evolve\n$T$ steps", fs=10)
    arrow(ax, (2.35, y1), (3.3, y1))
    cloud(ax, (7.2, y1), 8, 0.3, seed=22, s=15)
    ax.text(7.2, y1 - 1.1, "$P_T$", ha="center", fontsize=10)
    arrow(ax, (5.7, y1), (6.35, y1))
    box(ax, 8.6, y1 - 0.7, 2.6, 1.4, "Metrics\n$c$, $\\sigma^2$, $k^*$, conf", fs=9.5)
    arrow(ax, (8.0, y1), (8.6, y1))
    # bottom pipeline (without p_k)
    y2 = 2.6
    cloud(ax, (1.3, y2), 8, 0.5, seed=23, s=15)
    ax.plot([1.75], [y2 + 0.25], "o", ms=11, mfc="white", mec="black",
            mew=1.6, ls="--", zorder=5)
    ax.text(1.75, y2 + 0.78, "$p_k$ removed", ha="center", fontsize=9.5)
    ax.text(1.3, y2 - 1.1, "$P_0 \\setminus \\{p_k\\}$", ha="center", fontsize=10)
    box(ax, 3.3, y2 - 0.7, 2.4, 1.4, "Evolve\n$T$ steps", fs=10)
    arrow(ax, (2.35, y2), (3.3, y2))
    cloud(ax, (7.2, y2), 8, 0.42, seed=24, s=15)
    ax.text(7.2, y2 - 1.1, "$P_T'$", ha="center", fontsize=10)
    arrow(ax, (5.7, y2), (6.35, y2))
    box(ax, 8.6, y2 - 0.7, 2.6, 1.4, "Metrics\n$c'$, $\\sigma'^2$, $k^*(P_T')$, conf'",
        fs=9.5)
    arrow(ax, (8.0, y2), (8.6, y2))
    # comparison box
    box(ax, 3.3, 0.55, 7.9, 1.15,
        "Compare final states:   $\\Delta\\sigma^2$   ·   $\\Delta c$   ·   $\\Delta$conf   ·   $k^*$ vs $k^*(P_T')$   $\\Rightarrow$   criticality of $p_k$",
        fs=10, bold=True, fill=GRAY)
    arrow(ax, (9.9, y2 - 0.7), (9.9, 1.7), ms=13)
    ax.plot([11.2, 12.6], [y1, y1], "k-", lw=1.3, zorder=2)
    ax.plot([12.6, 12.6], [y1, 1.1], "k-", lw=1.3, zorder=2)
    arrow(ax, (12.6, 1.1), (11.2, 1.1), ms=13)
    figlabel(ax, 7.0, 0.12, "FIG. 10")
    save(fig, "FIG_10.png")


def main() -> None:
    for fn in (fig1, fig2, fig3, fig4, fig5,
               fig6, fig7, fig8, fig9, fig10):
        fn()
    print("tamam: 10 figür")


if __name__ == "__main__":
    main()
