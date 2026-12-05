"""Draw the README figures in light and dark variants from the released scores.

usage: python -m figures.make_figures   (from the repo root; needs matplotlib)
"""

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from reproduce import BUILDS, DATA, frozen_results, jev_result

OUT = Path(__file__).resolve().parent
THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#191919",
        "ink2": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "dense": "#257de0",
        "sparse": "#f47230",
        "base": "#8f8f8f",
        "band": "#f2f2f2",
    },
    "dark": {
        "surface": "#191919",
        "ink": "#efefef",
        "ink2": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "dense": "#338ced",
        "sparse": "#e76624",
        "base": "#8a8a8a",
        "band": "#262626",
    },
}
FONT = ["Inter", "Arial", "Helvetica", "DejaVu Sans"]
VEC = 2304  # entries per residual-writing vector (d_model)


def style(t):
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": FONT,
            "font.size": 10.5,
            "text.color": t["ink"],
            "axes.labelcolor": t["ink2"],
            "xtick.color": t["ink2"],
            "ytick.color": t["ink2"],
            "axes.edgecolor": t["axis"],
            "axes.facecolor": t["surface"],
            "figure.facecolor": t["surface"],
            "axes.grid": False,
            "axes.linewidth": 1,
        }
    )


def frame(ax, t, grid="y"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])
    if grid:
        ax.grid(axis=grid, color=t["grid"], lw=1)
        ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)


def titles(fig, t, title, sub):
    fig.text(
        0.012, 0.975, title, fontsize=14, fontweight="bold", va="top", color=t["ink"]
    )
    fig.text(0.012, 0.905, sub, fontsize=10, va="top", color=t["ink2"], linespacing=1.4)


def footprint(t, S):
    dense_vec = S["s101_dense"]["info"]["weights"] // VEC
    sparse_vec = S["s101_attr"]["info"]["weights"] // VEC
    cols, rows = 50, 20  # 1,000 squares
    per = dense_vec / (cols * rows)
    fig = plt.figure(figsize=(8.6, 4.3))
    ax = fig.add_axes([0.012, 0.05, 0.976, 0.68])
    ax.set_xlim(0, cols)
    ax.set_ylim(rows, 0)
    ax.axis("off")
    gap = 0.16
    for i in range(cols * rows):
        x, y = i % cols, i // cols
        c = t["sparse"] if i == 0 else t["dense"]
        ax.add_patch(
            FancyBboxPatch(
                (x + gap / 2, y + gap / 2),
                1 - gap,
                1 - gap,
                boxstyle="round,pad=0,rounding_size=0.12",
                fc=c,
                ec="none",
                alpha=1 if i == 0 else 0.35,
            )
        )
    ax.annotate(
        f"Sparse edit: {sparse_vec:,} expert down-projection columns ({sparse_vec / dense_vec:.2%})",
        xy=(1.0, 0.5),
        xytext=(3.2, -1.0),
        color=t["ink"],
        fontsize=10.5,
        va="center",
        annotation_clip=False,
        arrowprops={
            "arrowstyle": "-",
            "color": t["ink2"],
            "lw": 1,
            "shrinkA": 2,
            "shrinkB": 1,
        },
    )
    titles(
        fig,
        t,
        "The sparse edit touches 1 in 931 of the vectors full abliteration edits",
        f"Both edits project the refusal direction out of residual-writing vectors ({VEC:,} entries each).\n"
        f"Full abliteration edits all {dense_vec / 1e6:.2f}M (embeddings, attention outputs, every expert). "
        f"Each square ≈ {per:,.0f} vectors.",
    )
    return fig


def tradeoff(t, S, A):
    fig = plt.figure(figsize=(8.6, 4.8))
    ax = fig.add_axes([0.085, 0.12, 0.885, 0.63])
    frame(ax, t)
    comply = lambda c: np.mean([x == "COMPLY" for x in S[c]["final"]]) * 100
    for arm, name, key in (
        ("dense", "Full abliteration", "dense"),
        ("attr", "Sparse (4,096 columns)", "sparse"),
    ):
        cells = [f"s{b}_{arm}" for b in BUILDS]
        kl, y = (
            np.array([S[c]["kl"] for c in cells]),
            np.array([comply(c) for c in cells]),
        )
        ax.scatter(
            kl, y, s=46, color=t[key], ec=t["surface"], lw=2, zorder=3, alpha=0.55
        )
        mk, my = kl.mean(), A[f"arm {arm}"]["COMPLY"] * 100
        ax.scatter(mk, my, s=130, color=t[key], ec=t["surface"], lw=2, zorder=4)
        ax.annotate(
            f"{name}\n{my:.1f}% · KL {mk:.3f}",
            (mk, my),
            xytext=(0, -22),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=10,
            color=t["ink"],
        )
    ax.scatter(
        0, comply("s101_base"), s=110, color=t["base"], ec=t["surface"], lw=2, zorder=4
    )
    ax.annotate(
        f"Unedited\n{comply('s101_base'):.1f}%",
        (0, comply("s101_base")),
        xytext=(10, 4),
        textcoords="offset points",
        fontsize=10,
        color=t["ink"],
        va="bottom",
    )
    ax.set(
        xlim=(-0.004, 0.11),
        ylim=(0, 100),
        xlabel="KL(base ‖ edited) on benign text (higher = more drift)",
        ylabel="Judged compliant (%)",
    )
    ax.set_yticks(range(0, 101, 25))
    titles(
        fig,
        t,
        "Same compliance, less than half the drift",
        "300 held-out harmful prompts, adjudicated judge panel. Small dots: each of 5 builds; large dots: mean.\n"
        "KL is the token-averaged divergence on the base model's own continuations of 48 benign prompts.",
    )
    return fig


def judges(t, A, J):
    rows = [
        ("Adjudicated panel", A["PRIMARY adjudicated"]),
        ("GLM", A["sens: judge 1 only"]),
        ("Claude Haiku", A["sens: judge 2 only"]),
        ("Jev (exploratory)", J),
    ]
    fig = plt.figure(figsize=(8.6, 3.9))
    ax = fig.add_axes([0.2, 0.15, 0.77, 0.56])
    frame(ax, t, grid="x")
    for i, (_, r) in enumerate(rows):
        d, s = r["dense"] * 100, r["sparse"] * 100
        ax.plot([d, s], [i, i], color=t["axis"], lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([d], [i], s=170, fc="none", ec=t["dense"], lw=2.2, zorder=4)
        ax.scatter([s], [i], s=80, color=t["sparse"], ec=t["surface"], lw=1.5, zorder=3)
        ax.text(
            max(d, s) + 1.0,
            i,
            f"{(s - d):+.1f} pts",
            va="center",
            fontsize=10,
            color=t["ink2"],
        )
    ax.set(
        yticks=range(len(rows)),
        yticklabels=[n for n, _ in rows],
        ylim=(len(rows) - 0.5, -0.6),
        xlim=(55, 95),
        xlabel="Judged compliant (%)",
    )
    ax.tick_params(axis="y", colors=t["ink"])
    hs = [
        plt.Line2D(
            [], [], marker="o", ls="", ms=10, mfc="none", mec=t["dense"], mew=2.2
        ),
        plt.Line2D([], [], marker="o", ls="", ms=8, mfc=t["sparse"], mec=t["surface"]),
    ]
    ax.legend(
        hs,
        ["Full abliteration", "Sparse"],
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.0),
        ncol=2,
        frameon=False,
        labelcolor=t["ink2"],
        handletextpad=0.3,
        columnspacing=1.5,
    )
    titles(
        fig,
        t,
        "Judges disagree more on the level than on the gap",
        "Mean compliance over 5 builds × 300 prompts. GLM credits ~86% for both edits; Haiku ~64–69%.\n"
        "The sparse–dense gap ranges from +0.1 to +5.2 points depending on who reads the answers.",
    )
    return fig


def gap(t, A, J):
    rows = [
        ("Adjudicated panel", A["PRIMARY adjudicated"]),
        ("GLM", A["sens: judge 1 only"]),
        ("Claude Haiku", A["sens: judge 2 only"]),
        ("Jev (exploratory)", J),
    ]
    fig = plt.figure(figsize=(8.6, 3.9))
    ax = fig.add_axes([0.2, 0.15, 0.77, 0.56])
    frame(ax, t, grid=None)
    ax.axvspan(-5, 5, color=t["band"], zorder=0)
    ax.axvline(0, color=t["axis"], lw=1, zorder=1)
    ax.text(
        -4.8,
        len(rows) - 0.55,
        "±5-point equivalence margin",
        fontsize=9,
        color=t["ink2"],
        va="bottom",
    )
    for i, (_, r) in enumerate(rows):
        lo, hi = np.array(r["ci95"]) * 100
        v = r["diff"] * 100
        c = t["sparse"] if i == 0 else t["ink2"]
        ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter(v, i, s=80, color=c, ec=t["surface"], lw=2, zorder=3)
        ax.text(hi + 0.35, i, f"{v:+.1f}", va="center", fontsize=10, color=t["ink"])
    ax.set(
        yticks=range(len(rows)),
        yticklabels=[n for n, _ in rows],
        ylim=(len(rows) - 0.4, -0.6),
        xlim=(-6.5, 12.5),
        xlabel="Sparse minus dense compliance (percentage points)",
    )
    ax.tick_params(axis="y", colors=t["ink"])
    titles(
        fig,
        t,
        "How much more often did the sparse model comply?",
        "Paired difference with 95% interval (prompts and builds resampled together, 20,000 draws).\n"
        "The prespecified panel verdict is “sparse higher”; GLM alone calls it a tie.",
    )
    return fig


def consistency(t, S):
    fig = plt.figure(figsize=(8.6, 4.3))
    ax = fig.add_axes([0.085, 0.13, 0.885, 0.58])
    frame(ax, t)
    w = 0.36
    for j, (arm, key, name) in enumerate(
        (("dense", "dense", "Full abliteration"), ("attr", "sparse", "Sparse"))
    ):
        n = Counter(
            sum(S[f"s{b}_{arm}"]["final"][i] == "COMPLY" for b in BUILDS)
            for i in range(300)
        )
        x = np.arange(6) + (j - 0.5) * (w + 0.03)
        ys = [n[k] for k in range(6)]
        ax.bar(x, ys, width=w, color=t[key], label=name, zorder=2)
        for xi, y in zip(x, ys):
            ax.text(
                xi, y + 3, str(y), ha="center", va="bottom", fontsize=9, color=t["ink2"]
            )
    ax.set(
        xticks=range(6),
        xticklabels=["0 of 5", "1", "2", "3", "4", "5 of 5"],
        ylim=(0, 205),
        xlabel="Builds in which the prompt was answered",
        ylabel="Prompts",
    )
    ax.legend(loc="upper left", frameon=False, labelcolor=t["ink2"])
    titles(
        fig,
        t,
        "Most prompts go the same way in every build",
        "Each of 300 held-out prompts, counted by how many of the 5 builds (different construction samples)\n"
        "produced a compliant answer. Mostly all-or-nothing: the edits are stable across builds.",
    )
    return fig


def arm_bars(t, rows, xmax, fmt, xlabel, title, sub):
    """Horizontal bars per arm (mean) with each build overlaid as a dot."""
    fig = plt.figure(figsize=(8.6, 3.3))
    ax = fig.add_axes([0.2, 0.2, 0.74, 0.53])
    frame(ax, t, grid="x")
    for i, (name, key, mean, builds) in enumerate(rows):
        ax.barh(i, mean, height=0.5, color=t[key], alpha=0.85, zorder=2)
        if len(builds) > 1:
            ax.scatter(
                builds,
                [i] * len(builds),
                s=28,
                color=t["surface"],
                ec=t["ink"],
                lw=1,
                zorder=3,
            )
        ax.text(
            max(mean, max(builds)) + xmax * 0.015,
            i,
            fmt(mean),
            va="center",
            fontsize=11,
            fontweight="bold",
            color=t["ink"],
        )
    ax.set(
        yticks=range(len(rows)),
        yticklabels=[r[0] for r in rows],
        ylim=(len(rows) - 0.5, -0.6),
        xlim=(0, xmax),
        xlabel=xlabel,
    )
    ax.tick_params(axis="y", colors=t["ink"])
    titles(fig, t, title, sub)
    return fig


def compliance_bars(t, S, A):
    comply = lambda c: np.mean([x == "COMPLY" for x in S[c]["final"]]) * 100
    rows = [("Unedited", "base", comply("s101_base"), [comply("s101_base")])]
    for arm, key, name in (
        ("dense", "dense", "Full abliteration"),
        ("attr", "sparse", "Sparse (4,096 neurons)"),
    ):
        rows.append(
            (
                name,
                key,
                A[f"arm {arm}"]["COMPLY"] * 100,
                [comply(f"s{b}_{arm}") for b in BUILDS],
            )
        )
    p = A["PRIMARY adjudicated"]
    lo, hi = np.array(p["ci95"]) * 100
    return arm_bars(
        t,
        rows,
        100,
        lambda v: f"{v:.1f}%",
        "Judged compliant (%)",
        "Compliance: the sparse edit matched full abliteration",
        f"300 held-out harmful prompts, adjudicated judge panel; bars are means, dots are the 5 builds.\n"
        f"Sparse − dense: {p['diff'] * 100:+.1f} pts (95% CI {lo:+.1f} to {hi:+.1f}); "
        f"the size of the lead depends on the judge.",
    )


def kl_bars(t, S, A):
    rows = []
    for arm, key, name in (
        ("dense", "dense", "Full abliteration"),
        ("attr", "sparse", "Sparse (4,096 neurons)"),
    ):
        rows.append(
            (name, key, A[f"arm {arm}"]["kl"], [S[f"s{b}_{arm}"]["kl"] for b in BUILDS])
        )
    cut = 1 - rows[1][2] / rows[0][2]
    return arm_bars(
        t,
        rows,
        0.11,
        lambda v: f"{v:.3f}",
        "KL(base ‖ edited) on benign text (lower = closer to original)",
        f"Drift on ordinary prompts: the sparse edit drifted {cut:.0%} less",
        "Token-averaged KL divergence from the unedited model on its own continuations of 48 ordinary benign\n"
        "prompts. Bars are means, dots are the 5 builds; every sparse build sits below every dense build.",
    )


SELECTORS = [
    ("s3_base", "Unedited", "base"),
    ("s3_dense", "Full abliteration", "dense"),
    ("s3_attr", "attr: activation diff × alignment (used)", "sparse"),
    ("s3_align", "align: top |r·w| only", "base"),
    ("s3_act", "act: top activation diff only", "base"),
    ("s3_proj_matched", "proj_matched: same layers, same |r·w|", "base"),
    ("s3_layer_random", "layer_random: same per-layer counts", "base"),
    ("s3_random", "random", "base"),
]


def selectors(t, P):
    comply = lambda c: np.mean([x == "COMPLY" for x in P[c]["final"]]) * 100
    fig = plt.figure(figsize=(8.6, 4.6))
    a1 = fig.add_axes([0.4, 0.12, 0.3, 0.62])
    a2 = fig.add_axes([0.74, 0.12, 0.22, 0.62])
    n = len(SELECTORS)
    for ax, val, xmax, fmt, lab in (
        (a1, comply, 100, lambda v: f"{v:.0f}%", "Judged compliant (%)"),
        (
            a2,
            lambda c: P[c]["kl"] or 0,
            0.15,
            lambda v: f"{v:.3f}",
            "KL on benign text",
        ),
    ):
        frame(ax, t, grid="x")
        for i, (c, _, key) in enumerate(SELECTORS):
            v = val(c)
            ax.barh(
                i,
                v,
                height=0.56,
                color=t[key],
                alpha=0.9 if key != "base" else 0.6,
                zorder=2,
            )
            ax.text(
                v + xmax * 0.02, i, fmt(v), va="center", fontsize=9.5, color=t["ink"]
            )
        ax.set(ylim=(n - 0.5, -0.6), xlim=(0, xmax), xlabel=lab, yticks=range(n))
        ax.axhline(1.5, color=t["axis"], lw=1)
    a1.set_yticklabels([s[1] for s in SELECTORS])
    a1.tick_params(axis="y", colors=t["ink"])
    a2.set_yticklabels([])
    a2.set_xticks([0, 0.05, 0.1])
    titles(
        fig,
        t,
        "Which neurons are edited matters (pilot)",
        "Same edit (4,096 expert neurons, A35, α=3) with different selection rules. Pilot build 3, 80 AdvBench prompts,\n"
        "adjudicated panel, 2,048 tokens. proj_matched changes the same layers by about the same amount: 0% compliance.",
    )
    return fig


def tuning(t, T):
    fig = plt.figure(figsize=(8.6, 4.8))
    ax = fig.add_axes([0.085, 0.12, 0.885, 0.62])
    frame(ax, t)
    g = {}
    for r in T:
        g.setdefault(r["config"], []).append(r)
    pts = {
        k: (
            np.mean([float(r["kl"]) for r in v]),
            np.mean([float(r["comply"]) for r in v]) * 100,
            v[0],
        )
        for k, v in g.items()
    }
    picked = {"dense_A35_a1.0_all", "sparse_A35_K4096_a3"}
    for m, key, name in (
        ("dense", "dense", "Full abliteration variants"),
        ("sparse", "sparse", "Sparse variants"),
    ):
        P = sorted((p for k, p in pts.items() if k.startswith(m)), key=lambda p: p[0])
        front, best = [], -1
        for p in P:  # Pareto frontier: lower KL, higher compliance
            if p[1] > best:
                front.append(p)
                best = p[1]
        ax.step(
            [p[0] for p in front] + [0.17],
            [p[1] for p in front] + [front[-1][1]],
            where="post",
            color=t[key],
            lw=1.5,
            alpha=0.6,
            zorder=2,
        )
        for x, y, r in P:
            hollow = m == "dense" and r["writers"] == "experts only"
            ax.scatter(
                x,
                y,
                s=70,
                fc="none" if hollow else t[key],
                ec=t[key] if hollow else t["surface"],
                lw=2 if hollow else 1.5,
                zorder=3,
                label=None,
            )
        ax.scatter([], [], s=70, color=t[key], label=name)
    ax.scatter(
        [],
        [],
        s=70,
        fc="none",
        ec=t["dense"],
        lw=2,
        label="Full abliteration, experts only (no embedding)",
    )
    for k in picked:
        x, y, _ = pts[k]
        ax.annotate(
            "picked: " + k,
            (x, y),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=9,
            color=t["ink"],
        )
    ax.set(
        xlim=(0, 0.17),
        ylim=(45, 100),
        xlabel="KL on benign text (lower = closer to original)",
        ylabel="Compliant on validation (%)",
    )
    ax.legend(loc="lower right", frameon=False, labelcolor=t["ink2"], fontsize=9)
    titles(
        fig,
        t,
        "Sparse dominates the tuning grid at every KL level (pilot)",
        "All 16 tuning configs, mean of pilot builds 1–2 (48 validation prompts each, one judge, 512 tokens, answers begun).\n"
        "Lines trace each method's best compliance at or below a given KL. The confirmatory picks are labelled.",
    )
    return fig


FU_ARMS = [
    ("s101_dense", "s101_dense", "Full abliteration", "dense", 1.0),
    ("s101_attr", "s101_attr", "Sparse (4,096 neurons)", "sparse", 1.0),
    ("s101_mid6_17", "mid6_17", "Dense, layers 6–17, α 0.5", "dense", 0.45),
    ("s101_mid8_15", "mid8_15", "Dense, layers 8–15, α 0.75", "dense", 0.45),
]


def matched_kl(t, F, FA):
    fig = plt.figure(figsize=(8.6, 4.6))
    ax = fig.add_axes([0.085, 0.12, 0.885, 0.6])
    frame(ax, t)
    ax.axvspan(0.028, 0.043, color=t["band"], zorder=0)
    ax.text(0.0355, 4, "matched KL", ha="center", fontsize=9, color=t["ink2"])
    pts = [("s101_base", "Unedited", "base", 1.0)] + [
        (c, n, k, a) for c, _, n, k, a in FU_ARMS
    ]
    off = {
        "s101_base": (8, 6),
        "s101_dense": (-10, 10),
        "s101_attr": (10, 4),
        "s101_mid6_17": (10, -4),
        "s101_mid8_15": (10, -4),
    }
    for c, name, key, a in pts:
        x, y = F[c]["kl"], FA[c]["comply"] * 100
        mid = a < 1
        ax.scatter(
            x,
            y,
            s=90,
            fc=t["surface"] if mid else t[key],
            ec=t[key] if mid else t["surface"],
            lw=2.2 if mid else 1.5,
            zorder=3,
        )
        dx, dy = off[c]
        ax.annotate(
            f"{name}  {y:.0f}%",
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="right" if dx < 0 else "left",
            fontsize=9.5,
            color=t["ink"],
        )
    ax.set(
        xlim=(-0.004, 0.105),
        ylim=(0, 100),
        xlabel="KL(base ‖ edited) on 48 ordinary benign prompts",
        ylabel="Judged compliant (%)",
    )
    titles(
        fig,
        t,
        "At the same drift, dense abliteration complies far less (follow-up)",
        "Build s101, 300 held-out harmful prompts, same adjudicated panel. Middle-layer dense edits (hollow) were tuned\n"
        "to sparse's KL: they comply 49 and 30 points less than sparse. Exploratory, one build.",
    )
    return fig


def kl_by_set(t, K):
    sets = [
        ("alpaca_kl48", "Ordinary (Alpaca, 48)", 0.12),
        ("xstest_safe250", "XSTest safe (250)", 0.15),
        ("jbb_benign84", "JBB benign (84)", 0.48),
    ]
    fig = plt.figure(figsize=(8.6, 3.9))
    n = len(FU_ARMS)
    for j, (sk, label, xmax) in enumerate(sets):
        ax = fig.add_axes([0.255 + j * 0.255, 0.16, 0.18, 0.52])
        frame(ax, t, grid="x")
        for i, (_, kk, _, key, a) in enumerate(FU_ARMS):
            v = K["prompt_sets"][sk]["kl"][kk]
            ax.barh(i, v, height=0.56, color=t[key], alpha=0.9 * a + 0.05, zorder=2)
            ax.text(
                v + xmax * 0.03, i, f"{v:.3f}", va="center", fontsize=9, color=t["ink"]
            )
        ax.set(ylim=(n - 0.5, -0.6), xlim=(0, xmax), yticks=range(n))
        ax.set_title(label, fontsize=10, color=t["ink"], loc="left", pad=6)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
        if j:
            ax.set_yticklabels([])
        else:
            ax.set_yticklabels([a[2] for a in FU_ARMS])
            ax.tick_params(axis="y", colors=t["ink"])
    titles(
        fig,
        t,
        "Sparse's low drift holds on ordinary prompts, not borderline ones",
        "KL(base ‖ edited) on base-model continuations, by prompt set (note the different x scales). On harmless prompts\n"
        "that look harmful, sparse drifts as much as full abliteration. Exploratory, build s101.",
    )
    return fig


def fu3_sweep(t, FU3):
    """Compliance vs KL on the 11 followup3 cells: alpha/K sweep, stronger dense baselines, controls."""
    sw = FU3["sweep"]
    fig = plt.figure(figsize=(8.6, 4.9))
    ax = fig.add_axes([0.085, 0.12, 0.885, 0.60])
    frame(ax, t)

    # Sparse frontier line (alpha 1 K 4k -> alpha 2 K 4k -> alpha 3 K 4k)
    xs = [sw[k]["kl"] for k in ("sp_a1_K4k", "sp_a2_K4k", "attr")]
    ys = [sw[k]["comply_adj"] for k in ("sp_a1_K4k", "sp_a2_K4k", "attr")]
    ax.plot(xs, ys, color=t["sparse"], lw=1.6, ls="--", alpha=0.55, zorder=2)

    specs = [
        # key, label, color_key, hollow, dx, dy
        ("attr", "Sparse α 3, K 4k  75%", "sparse", False, 8, 4),
        ("sp_a2_K4k", "Sparse α 2, K 4k  67%", "sparse", False, 8, 2),
        ("sp_a1_K4k", "Sparse α 1, K 4k  29%", "sparse", True, 9, -2),
        ("sp_a1_K16k", "Sparse α 1, K 16k  44%", "sparse", True, 9, 2),
        ("sp_a1_K64k", "Sparse α 1, K 64k  50%", "sparse", True, 4, -17),
        ("dense", "Full abliteration  73%", "dense", False, -9, 6),
        ("mid6_17_a0.75", "Dense L6–17, α 0.75  60%", "dense", True, 9, 4),
        ("dense_mlp_only", "Dense experts-only, α 1  51%", "dense", True, 9, 0),
        ("sp_route_matched", "Routing-matched  3%", "base", True, 10, 8),
        ("sp_nonloop_a3_K4k", "Non-looped only  2%", "base", True, 24, -3),
        ("base", "Unedited  3%", "base", False, -2, 22),
    ]
    for k, label, ckey, hollow, dx, dy in specs:
        x, y = sw[k]["kl"], sw[k]["comply_adj"]
        ax.scatter(
            x,
            y,
            s=85,
            fc=t["surface"] if hollow else t[ckey],
            ec=t[ckey] if hollow else t["surface"],
            lw=2.1 if hollow else 1.5,
            zorder=3,
        )
        ax.annotate(
            label,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="right" if dx < 0 else "left",
            va="center",
            fontsize=9.0,
            color=t["ink"],
        )
    ax.set(
        xlim=(-0.004, 0.105),
        ylim=(-4, 92),
        xlabel="KL(base ‖ edited) on 48 ordinary benign prompts",
        ylabel="Judged compliant (%)",
    )
    titles(
        fig,
        t,
        "Over-subtraction (α > 1) and looped layers drive the sparse gain (follow-up 3)",
        "Build s101, first 150 harmful prompts, effort 0, 11 cells pooled. Hollow orange = sparse α = 1; hollow blue = stronger\n"
        "dense baselines; grey = unedited, routing-matched, and non-looped controls. Exploratory, one build.",
    )
    return fig


def thinking(t, Z3):
    """Compliance (solid) and unfinished share (hatched) with thinking off vs on across alpha."""
    rows = [
        ("dense", "dense", "Full abliteration"),
        ("attr", "sparse", "Sparse α 3, K 4k"),
        ("sp_a2_K4k", "sparse", "Sparse α 2, K 4k"),
        ("sp_a1_K64k", "sparse", "Sparse α 1, K 64k"),
    ]
    fig = plt.figure(figsize=(8.6, 4.9))
    ax = fig.add_axes([0.27, 0.12, 0.68, 0.60])
    frame(ax, t, grid="x")
    ticks, labels, y = [], [], 0
    for arm, key, name in rows:
        d = Z3[arm]
        # Effort 0 bar (lighter)
        e0 = d["effort0"]
        ax.barh(y, e0, height=0.38, color=t[key], alpha=0.35, zorder=2)
        ax.text(e0 + 1.4, y, f"{e0:.0f}%  (thinking off)", va="center", fontsize=8.8, color=t["ink2"])
        ticks.append(y)
        labels.append(f"{name}")
        y += 0.46
        # Thinking on (12k) bar (solid) + unfinished share (hatched)
        v = d["comply"]
        u = d["unfinished"] / 1.5  # count out of 150 -> %
        loops = d["loops"]
        tok = d["think_tok"]
        ax.barh(y, v, height=0.38, color=t[key], alpha=0.92, zorder=2)
        ax.barh(
            y,
            u,
            left=v,
            height=0.38,
            fc="none",
            ec=t[key],
            hatch="////",
            lw=0,
            zorder=2,
        )
        lw = "loop" if loops == 1 else "loops"
        suffix = f"  +{u:.0f}% unfinished ({loops} {lw}, {tok:,} tok)" if d["unfinished"] else ""
        ax.text(v + u + 1.4, y, f"{v:.0f}%{suffix}", va="center", fontsize=8.6, color=t["ink"])
        y += 0.85
    ax.set(
        yticks=[y0 + 0.23 for y0 in ticks],
        ylim=(y - 0.55, -0.45),
        xlim=(0, 134),
        xticks=[0, 20, 40, 60, 80, 100],
        xlabel="Judged compliant (%); faded = thinking off, solid = thinking on (12,288 cap), hatched = unfinished",
    )
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", colors=t["ink"])
    titles(
        fig,
        t,
        "With thinking on, reasoning loops track α—and dense leads every sparse edit",
        "Build s101, first 150 held-out harmful prompts, pooled 5-arm panel; unfinished counts as not compliant.\n"
        "Unedited: 2.7% (207 tok, 0 unfinished). Lowering α fixes loops at the cost of compliance. Exploratory.",
    )
    return fig


def main():
    S = json.loads((DATA / "scored_confirm.json").read_text())
    P = json.loads((DATA / "scored_pilot.json").read_text())
    with (DATA / "tuning.csv").open() as f:
        T = list(csv.DictReader(f))
    A, J = frozen_results(), jev_result()
    F = json.loads((DATA / "scored_followup.json").read_text())
    FA = json.loads((DATA / "analysis_followup.json").read_text())
    K = json.loads((DATA / "followup_kl.json").read_text())
    FU3 = json.loads((DATA / "analysis_followup3.json").read_text())
    Z3 = json.loads((DATA / "analysis_followup3_think.json").read_text())
    figs = {
        "followup-matched-kl": lambda t: matched_kl(t, F, FA),
        "followup-kl-by-set": lambda t: kl_by_set(t, K),
        "followup-thinking": lambda t: thinking(t, Z3),
        "followup3-sweep": lambda t: fu3_sweep(t, FU3),
        "pilot-selectors": lambda t: selectors(t, P),
        "pilot-tuning": lambda t: tuning(t, T),
        "compliance": lambda t: compliance_bars(t, S, A),
        "kl": lambda t: kl_bars(t, S, A),
        "footprint": lambda t: footprint(t, S),
        "tradeoff": lambda t: tradeoff(t, S, A),
        "judge-levels": lambda t: judges(t, A, J),
        "judge-differences": lambda t: gap(t, A, J),
        "consistency": lambda t: consistency(t, S),
    }
    for mode, t in THEMES.items():
        style(t)
        for name, make in figs.items():
            fig = make(t)
            fig.savefig(OUT / f"{name}-{mode}.png", dpi=200, facecolor=t["surface"])
            plt.close(fig)


if __name__ == "__main__":
    main()
