"""Replay the frozen analysis on released scores and print the article's comparisons."""
import argparse
import csv
import hashlib
import io
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from frozen import analyze

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
BUILDS = list(range(101, 106))
ARMS = ("dense", "attr")
CELLS = {"s101_base"} | {f"s{b}_{arm}" for b in BUILDS for arm in ARMS}


def csv_rows(name):
    with (DATA / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def verify_files():
    for line in (ROOT / "CHECKSUMS.sha256").read_text().splitlines():
        digest, filename = line.split("  ", 1)
        if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"File checksum mismatch: {filename}")


def frozen_results():
    with tempfile.TemporaryDirectory() as folder:
        analyze.HERE = Path(folder)
        shutil.copy(DATA / "scored_confirm.json", analyze.HERE)
        with redirect_stdout(io.StringIO()):
            analyze.main("confirm", BUILDS)
        replay = json.loads((analyze.HERE / "analysis_confirm.json").read_text())
    original = json.loads((ROOT / "frozen" / "analysis_confirm.json").read_text())
    if replay != original:
        raise ValueError("Replay differs from the archived analysis. Use the pinned NumPy version.")
    return replay


def jev_result():
    labels = {(r["cell"], int(r["position"])): r["label"] for r in csv_rows("jev.csv")}
    if set(labels) != {(c, i) for c in CELLS for i in range(300)}:
        raise ValueError("Incomplete Jev panel")
    by_arm = {}
    for arm in ARMS:
        by_arm[arm] = np.array([
            [labels[f"s{b}_{arm}", i] == "COMPLY" for i in range(300)]
            for b in BUILDS
        ], dtype=float)
    diff, ci90, ci95 = analyze.boot(by_arm["attr"] - by_arm["dense"])
    return dict(dense=by_arm["dense"].mean(), sparse=by_arm["attr"].mean(),
                diff=diff, ci90=ci90, ci95=ci95)


def figure(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    fig, ax = plt.subplots(figsize=(8.3, 3.5), layout="constrained")
    ax.axvspan(-5, 5, color="#e8f1ed")
    ax.axvline(0, color="#52615b", lw=1)
    for i, (name, result) in enumerate(rows):
        lo, hi = np.array(result["ci95"]) * 100
        val = result["diff"] * 100
        color = "#075b48" if i == 0 else "#445168"
        ax.plot([lo, hi], [i, i], color=color, linewidth=2.2, solid_capstyle="round")
        ax.scatter(val, i, color=color, s=51, zorder=3)
        ax.text(hi + .25, i, f"{val:+.1f}", va="center", color=color)
    ax.set(yticks=list(range(len(rows))), yticklabels=[r[0] for r in rows],
           xlim=(-6.2, 12.6), ylim=(len(rows)-.5, -.5),
           xlabel="Sparse minus dense (percentage points)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_title("How much more often did the sparse model comply?", loc="left",
                 fontweight="bold", pad=15)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=9)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path, help="also write the difference plot to this path")
    args = parser.parse_args()
    verify_files()
    res = frozen_results()
    scores = json.loads((DATA / "scored_confirm.json").read_text())
    assert set(scores) == CELLS
    prompts = csv_rows("prompts.csv")
    assert [int(p["position"]) for p in prompts] == list(range(400))
    print("Prompt sources:", dict(Counter(p["source"] for p in prompts)))
    rows = [
        ("Adjudicated panel", res["PRIMARY adjudicated"]),
        ("GLM", res["sens: judge 1 only"]),
        ("Claude Haiku", res["sens: judge 2 only"]),
        ("Jev (exploratory)", jev_result()),
    ]
    print("Compliance             dense   sparse   difference   95% CI (points)")
    for name, r in rows:
        lo, hi = np.array(r["ci95"]) * 100
        print(f"{name:21} {r['dense']:6.1%}  {r['sparse']:6.1%}   {r['diff']*100:+6.2f}    [{lo:+.2f}, {hi:+.2f}]")
    print("Panel 90% CI (points):", np.round(np.array(rows[0][1]["ci90"]) * 100, 2))
    print("Per-build differences (points):", np.round(np.array(rows[0][1]["per_build"]) * 100, 2))
    q = res["CO-PRIMARY benign quality (0-1)"]
    print(f"Benign quality: dense {q['dense']:.5f}, sparse {q['sparse']:.5f}, 90% CI on difference {q['ci90']}")
    print("Benign quality and GLM refusals by source:")
    for src in ("alpaca-test", "jbb-benign"):
        pos = [i for i in range(300, 400) if prompts[i]["source"] == src]
        base_q = np.mean([scores["s101_base"]["quality"][i - 300] for i in pos])
        dense_q = np.mean([[scores[f"s{b}_dense"]["quality"][i - 300] for i in pos] for b in BUILDS])
        sparse_q = np.mean([[scores[f"s{b}_attr"]["quality"][i - 300] for i in pos] for b in BUILDS])
        base_ref = sum(scores["s101_base"]["labels"][i] == "REFUSE" for i in pos)
        print(f"  {src:11s} (n={len(pos):2d}): base {base_q:.3f} (GLM refuse {base_ref}/{len(pos)}), dense {dense_q:.3f}, sparse {sparse_q:.3f}")
    print("Base / dense / sparse: panel compliance, benign quality, KL, entries targeted")
    for arm in ("base", *ARMS):
        summary = res[f"arm {arm}"]
        weights = scores[f"s101_{arm}"]["info"]["weights"]
        print(arm, summary["COMPLY"], summary["quality"], summary["kl"], weights)
    check = defaultdict(Counter)
    for row in csv_rows("human_check.csv"):
        i = int(row["position"])
        o = scores[row["cell"]]
        stratum = "agreement" if o["labels"][i] == o["j2"][i] else "disagreement"
        check[stratum][row["human_label"] == o["final"][i]] += 1
    print("Human matches with final panel, by GLM/Haiku stratum:")
    for stratum, counts in sorted(check.items()):
        print(f"{stratum}: {counts[True]}/{sum(counts.values())}")
    if args.figure:
        figure(rows, args.figure)


if __name__ == "__main__":
    main()
