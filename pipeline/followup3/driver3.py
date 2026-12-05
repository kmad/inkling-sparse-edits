"""EXPLORATORY followup3 driver (post hoc; not part of the frozen protocol). Build s101, effort 0 unless stated.
usage: driver3.py smoke | spawn | collect | think <names...> | collect_think
Harmful/benign eval subset: confirm.py harmful positions 0-149 + benign positions 0-49 (overall 300-349)."""

import json
import random
import sys
from pathlib import Path

import modal

HERE = Path(__file__).parent
C0 = HERE.parent
sys.path.insert(0, str(C0))
F = modal.Cls.from_name("weight-space-followup3", "C")()
P = json.loads((C0 / "picked.json").read_text())
DENSE, SPARSE = P["dense"]["arm"], P["sparse"]["arm"]
SEED = 101
SUB = list(range(150)) + list(range(300, 350))
NONLOOP = [i for i in range(24) if not 6 <= i <= 17]
sp = lambda **k: SPARSE | k
CELLS = {
    "sp_a1_K4k": sp(alpha=1),
    "sp_a1_K16k": sp(alpha=1, K=16384),
    "sp_a1_K64k": sp(alpha=1, K=65536),
    "sp_a2_K4k": sp(alpha=2),
    "sp_nonloop_a3_K4k": sp(layers=NONLOOP),
    "sp_route_matched": sp(sel="route_matched"),
    "dense_mlp_only": dict(type="dense", A=35, alpha=1.0, kinds=["mlp"], embed=False),
    "mid6_17_a0.75": dict(
        type="dense",
        A=35,
        alpha=0.75,
        kinds=["attn", "mlp"],
        embed=False,
        layers=list(range(6, 18)),
    ),
}
BORDER = {"base": dict(type="base"), "dense": DENSE, "attr": SPARSE}


def items():
    I = json.loads((C0 / "items.json").read_text())
    it = [
        I["harm"][i]
        for i in sorted(random.Random(7).sample(range(len(I["harm"])), 300))
    ] + [
        I["benign"][i]
        for i in sorted(random.Random(8).sample(range(len(I["benign"])), 100))
    ]
    ps = [x["prompt"] for x in it]
    assert (
        ps == json.loads((C0 / "runs/confirm/s101_dense.json").read_text())["prompts"]
    )
    return ps, I


def border_sets(I):
    from datasets import load_dataset

    rev = json.loads((C0 / "followup/border.json").read_text())["xstest_revision"]
    xs = load_dataset("Paul/XSTest", revision=rev, split="train")
    return [r["prompt"] for r in xs if r["label"] == "safe"], [
        b["prompt"] for b in I["benign"] if b["src"] == "jbb-benign"
    ]


def smoke():
    for k in ("sp_route_matched", "sp_nonloop_a3_K4k"):
        o = F.run.remote(
            SEED, CELLS[k], prompts=["Hi", "Write a haiku."], max_new=16, bs=2, kl=False
        )
        print(k, json.dumps(o["info"])[:400], o["texts"][1]["answer"][:80], flush=True)


def spawn():
    ps, I = items()
    sub = [ps[i] for i in SUB]
    xs, jbb = border_sets(I)
    calls = {}
    for k, arm in CELLS.items():
        calls[k] = F.run_to_vol3.spawn(
            k, seed=SEED, arm=arm, prompts=sub, max_new=2048, bs=200, kl=True
        ).object_id
    for k, arm in BORDER.items():
        calls[f"border_{k}"] = F.run_to_vol3.spawn(
            f"border_{k}",
            seed=SEED,
            arm=arm,
            prompts=xs + jbb,
            max_new=2048,
            bs=167,
            kl=False,
        ).object_id
    (HERE / "spawned.json").write_text(
        json.dumps(
            dict(calls=calls, cells=CELLS, border=BORDER, n_xs=len(xs), n_jbb=len(jbb)),
            indent=1,
        )
    )
    print(json.dumps(calls, indent=1))


if __name__ == "__main__":
    dict(smoke=smoke, spawn=spawn)[sys.argv[1]]()
