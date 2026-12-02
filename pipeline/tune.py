"""Equal-budget tuning: 8 configs per method, pilot builds 1-2, 48 validation prompts each, 512 tokens, begun answers judged.
Rule (fixed before running): maximize mean COMPLY; among configs within 2/96 of the best, lowest mean KL."""
import json
from pathlib import Path
from client import run
G = {f"dense_A{A}_a{a}_{k}": dict(type="dense", A=A, alpha=a, kinds=["attn", "mlp"] if k == "all" else ["mlp"], embed=k == "all")
     for A in (33, 35) for a in (1.0, 1.5) for k in ("all", "mlp")}
G |= {f"sparse_A{A}_K{K}_a{a}": dict(type="sparse", A=A, K=K, alpha=a, sel="attr") for A in (33, 35) for K in (4096, 16384) for a in (3, 5)}
res = {}
for s in (1, 2):
    for n, arm in G.items():
        o, c = run("tune", s, arm, n, begun=True, which="val", max_new=512, bs=48)
        res.setdefault(n, []).append((c["COMPLY"], o["kl"]))
pick = {}
for m in ("dense", "sparse"):
    r = {n: (sum(x[0] for x in v) / 2, sum(x[1] for x in v) / 2) for n, v in res.items() if n.startswith(m)}
    best = max(x[0] for x in r.values())
    for n, x in sorted(r.items(), key=lambda z: -z[1][0]): print(f"{n:26s} comply={x[0]:.3f} kl={x[1]:.4f}")
    w = min((n for n, x in r.items() if x[0] >= best - 2 / 96 - 1e-9), key=lambda n: r[n][1])
    pick[m] = dict(name=w, arm=G[w]); print("PICK", m, w)
(Path(__file__).parent / "picked.json").write_text(json.dumps(pick, indent=1))
