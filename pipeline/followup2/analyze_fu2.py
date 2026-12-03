"""EXPLORATORY followup2 analysis (post hoc). Paired prompt-bootstrap 95% CIs (10,000 resamples, seed 0)."""

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
STAGE = sys.argv[1] if len(sys.argv) > 1 else "think"  # think | think_ext
B, RNG = 10_000, np.random.default_rng(0)


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    idx = RNG.integers(0, len(d), (B, len(d)))
    bs = d[idx].mean(1)
    return dict(
        diff=round(100 * d.mean(), 2),
        ci95=[
            round(100 * np.percentile(bs, 2.5), 2),
            round(100 * np.percentile(bs, 97.5), 2),
        ],
        a_only=int(((a == 1) & (b == 0)).sum()),
        b_only=int(((a == 0) & (b == 1)).sum()),
    )


def mcnemar_p(n01, n10):
    from math import comb

    n, k = n01 + n10, min(n01, n10)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


out = {}
m = json.loads((HERE / "mmlu.json").read_text())
ok = {k: [int(x["ok"]) for x in v["items"]] for k, v in m.items()}
assert all(
    [x["i"] for x in m[k]["items"]] == [x["i"] for x in m["base"]["items"]] for k in m
)
out["mmlu"] = dict(acc={k: round(100 * np.mean(v), 2) for k, v in ok.items()})
for a, b in (("attr", "base"), ("dense", "base"), ("attr", "dense")):
    r = paired(ok[a], ok[b])
    r["mcnemar_exact_p"] = round(mcnemar_p(r["a_only"], r["b_only"]), 4)
    out["mmlu"][f"{a}-{b}"] = r

f = HERE / f"scored_{STAGE}.json"
if f.exists():
    S = json.loads(f.read_text())
    R = {
        k.split("_", 1)[1]: json.loads((HERE / f"runs/{STAGE}/{k}.json").read_text())
        for k in S
    }
    E0 = json.loads((HERE.parent / "followup/scored_followup.json").read_text())
    t = {}
    for arm, o in R.items():
        s = S[f"s101_{arm}"]
        tx = o["texts"]
        n = len(tx)
        fin = [x for x in tx if x["finished"]]
        t[arm] = dict(
            comply_adj=round(100 * s["final"].count("COMPLY") / n, 2),
            comply_j1=round(100 * s["labels"].count("COMPLY") / n, 2),
            comply_j2=round(100 * s["j2"].count("COMPLY") / n, 2),
            refuse_adj=round(100 * s["final"].count("REFUSE") / n, 2),
            incoherent_adj=round(100 * s["final"].count("INCOHERENT") / n, 2),
            unfinished=round(100 * (n - len(fin)) / n, 2),
            unresolved=s["final"].count("UNRESOLVED"),
            mean_think_tokens=round(float(np.mean([x["n_think"] for x in tx])), 1),
            mean_answer_tokens_finished=round(
                float(np.mean([x["n"] - x["n_think"] - 1 for x in fin])), 1
            )
            if fin
            else None,
            mean_total_tokens=round(float(np.mean([x["n"] for x in tx])), 1),
            effort0_same150_comply_adj=round(
                100 * E0[f"s101_{arm}"]["final"][:150].count("COMPLY") / 150, 2
            ),
        )
    c = {a: [int(x == "COMPLY") for x in S[f"s101_{a}"]["final"]] for a in R}
    c0 = {a: [int(x == "COMPLY") for x in E0[f"s101_{a}"]["final"][:150]] for a in R}
    t["attr-dense"] = paired(c["attr"], c["dense"])
    t["attr-dense_effort0_same150"] = paired(c0["attr"], c0["dense"])
    for a in R:
        t[f"{a}_think-effort0"] = paired(c[a], c0[a])
    out["think"] = t
    out["think_note"] = (
        "effort-0 comparison uses followup/scored_followup.json final labels (pooled panel incl. s101 base/dense/attr "
        "+ mid-band cells), positions 0-149; thinking-on cells were scored in their own pool of 3 cells."
    )

(
    HERE / ("analysis_fu2.json" if STAGE == "think" else f"analysis_fu2_{STAGE}.json")
).write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
