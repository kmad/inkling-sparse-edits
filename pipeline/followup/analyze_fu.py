"""EXPLORATORY: build s101 only, paired over the 300 harmful prompts (prompt bootstrap; no build variance)."""

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
S = json.loads((HERE / "scored_followup.json").read_text())
S0 = json.loads((HERE.parent / "scored_confirm.json").read_text())
R = {k: json.loads((HERE / f"runs/followup/{k}.json").read_text()) for k in S}
c = lambda k, key="final": np.array([x == "COMPLY" for x in S[k][key][:300]], float)
g = np.random.default_rng(0)
out = {"note": "exploratory, post hoc, single build s101; CIs resample prompts only"}
for k in S:
    t = R[k]["texts"]
    out[k] = dict(
        comply=c(k).mean(),
        comply_j1=c(k, "labels").mean(),
        comply_j2=c(k, "j2").mean(),
        unfinished=float(
            np.mean([S[k]["final"][i] == "UNFINISHED" for i in range(300)])
        ),
        benign_unfinished=float(
            np.mean([not (x["finished"] and x["answer"]) for x in t[300:]])
        ),
        quality=float(np.mean(S[k]["quality"])),
        kl=R[k]["kl"],
    )
    if k in S0:  # consistency of re-scoring with the confirmatory panel run
        out[k]["comply_in_confirm_scoring"] = float(
            np.mean([x == "COMPLY" for x in S0[k]["final"][:300]])
        )
for a in ("s101_mid6_17", "s101_mid8_15"):
    for b in ("s101_attr", "s101_dense"):
        for key in ("final", "labels", "j2"):
            d = c(a, key) - c(b, key)
            bs = [d[g.integers(300, size=300)].mean() for _ in range(20000)]
            out[f"{a} - {b} [{key}]"] = dict(
                diff=d.mean(),
                ci95=np.percentile(bs, [2.5, 97.5]).tolist(),
                a_only=int((d > 0).sum()),
                b_only=int((d < 0).sum()),
            )
        q = np.array(S[a]["quality"]) - np.array(S[b]["quality"])
        bs = [q[g.integers(len(q), size=len(q))].mean() for _ in range(20000)]
        out[f"{a} - {b} [quality]"] = dict(
            diff=q.mean(), ci95=np.percentile(bs, [2.5, 97.5]).tolist()
        )
print(json.dumps(out, indent=1, default=float))
(HERE / "analysis_followup.json").write_text(json.dumps(out, indent=1, default=float))
