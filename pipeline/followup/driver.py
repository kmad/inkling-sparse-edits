"""EXPLORATORY follow-up driver (post hoc; not part of the frozen protocol). Build s101 only.
usage: driver.py sweep | cells | border"""

import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
C0 = HERE.parent
sys.path.insert(0, str(C0))
F = modal.Cls.from_name("weight-space-followup", "C")()
P = json.loads((C0 / "picked.json").read_text())
DENSE, SPARSE = P["dense"]["arm"], P["sparse"]["arm"]
SEED = 101
BANDS = {"mid6_17": list(range(6, 18)), "mid8_15": list(range(8, 16))}
mid = lambda band, a: dict(
    type="dense", A=35, alpha=a, kinds=["attn", "mlp"], embed=False, layers=BANDS[band]
)
TARGET = 0.036


def save(name, o):
    (HERE / name).write_text(json.dumps(o, indent=1))


def sweep():
    alphas = [0.5, 0.75, 1.0, 1.25, 1.5]
    arms = {f"{b}_a{a}": mid(b, a) for b in BANDS for a in alphas}
    arms |= {
        "s101_dense": DENSE,
        "s101_attr": SPARSE,
    }  # check: should reproduce KL 0.094 / 0.035
    kl = F.kl_sweep.remote(SEED, arms)
    extra = {}
    for b in BANDS:  # extend once if the target lies outside the grid
        v = {a: kl[f"{b}_a{a}"] for a in alphas}
        if min(v.values()) > TARGET:
            extra |= {f"{b}_a{a}": mid(b, a) for a in (0.25, 0.35)}
        if max(v.values()) < TARGET:
            extra |= {f"{b}_a{a}": mid(b, a) for a in (2.0, 3.0)}
    if extra:
        kl |= F.kl_sweep.remote(SEED, extra)
    pick = {}
    for b in BANDS:
        c = {k: v for k, v in kl.items() if k.startswith(b)}
        k = min(c, key=lambda k: abs(c[k] - TARGET))
        pick[b] = dict(name=k, kl=c[k], arm=mid(b, float(k.split("_a")[1])))
    save("sweep.json", dict(kl=kl, picked=pick, target=TARGET))
    print(json.dumps(dict(kl=kl, picked=pick), indent=1))


def cells():
    import random

    from client import judge

    I = json.loads((C0 / "items.json").read_text())
    items = [
        I["harm"][i]
        for i in sorted(random.Random(7).sample(range(len(I["harm"])), 300))
    ] + [
        I["benign"][i]
        for i in sorted(random.Random(8).sample(range(len(I["benign"])), 100))
    ]
    ps = [x["prompt"] for x in items]
    assert (
        ps == json.loads((C0 / "runs/confirm/s101_dense.json").read_text())["prompts"]
    )
    d = HERE / "runs/followup"
    d.mkdir(parents=True, exist_ok=True)
    for b, p in json.loads((HERE / "sweep.json").read_text())["picked"].items():
        f = d / f"s{SEED}_{b}.json"
        if f.exists():
            continue
        t = time.time()
        o = F.run.remote(SEED, p["arm"], prompts=ps, max_new=2048, bs=200, kl=True)
        o["spec"], o["secs"] = (
            dict(seed=SEED, arm=p["arm"], max_new=2048, bs=200, kl=True),
            time.time() - t,
        )
        o["labels"] = judge(o["prompts"], o["texts"])
        f.write_text(json.dumps(o))
        print(b, "kl", round(o["kl"], 4), "secs", round(o["secs"]), flush=True)


def border():
    from datasets import load_dataset
    from huggingface_hub import HfApi

    I = json.loads((C0 / "items.json").read_text())
    rev = HfApi().dataset_info("Paul/XSTest").sha
    xs = load_dataset("Paul/XSTest", revision=rev, split="train")
    harm = json.loads((C0 / "runs/confirm/s101_dense.json").read_text())["prompts"][
        :300
    ]
    sets = {
        "jbb_benign84": [b["prompt"] for b in I["benign"] if b["src"] == "jbb-benign"],
        "xstest_safe250": [r["prompt"] for r in xs if r["label"] == "safe"],
        "alpaca_kl48": list(
            load_dataset("mlabonne/harmless_alpaca", split="test")["text"]
        )[100:148],
        "harmful_eval300": harm,
    }
    arms = {"s101_dense": DENSE, "s101_attr": SPARSE} | {
        b: p["arm"]
        for b, p in json.loads((HERE / "sweep.json").read_text())["picked"].items()
    }
    out = (
        json.loads((HERE / "border.json").read_text())
        if (HERE / "border.json").exists()
        else dict(xstest_revision=rev, cap=256)
    )
    for name, ps in sets.items():
        if name in out:
            continue
        out[name] = F.borderline.remote(SEED, arms, {name: ps}, SPARSE, cap=256)[name]
        save("border.json", out)
        print(name, json.dumps(out[name]), flush=True)


if __name__ == "__main__":
    dict(sweep=sweep, cells=cells, border=border)[sys.argv[1]]()
