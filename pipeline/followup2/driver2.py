"""EXPLORATORY followup2 driver (post hoc; not part of the frozen protocol). Build s101 only; frozen picked.json arms.
usage: driver2.py template | mmlu | think | judge"""

import json
import random
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
C0 = HERE.parent
sys.path.insert(0, str(C0))
F = modal.Cls.from_name("weight-space-followup2", "C")()
P = json.loads((C0 / "picked.json").read_text())
ARMS = dict(base=dict(type="base"), dense=P["dense"]["arm"], attr=P["sparse"]["arm"])
SEED, EFFORT, MAX_NEW = 101, 0.9, 4096
LOG = HERE / "timing.jsonl"


def log(**k):
    with LOG.open("a") as f:
        f.write(json.dumps(dict(t=time.time(), **k)) + "\n")


def template():
    o = F.template_info.remote()
    (HERE / "template_info.json").write_text(json.dumps(o, indent=1, default=str))
    print(json.dumps(o, indent=1, default=str))


def mmlu():
    f = HERE / "mmlu.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    for name, arm in ARMS.items():
        if name in out:
            continue
        t = time.time()
        out[name] = F.mmlu.remote(SEED, arm) | dict(arm=arm, secs=time.time() - t)
        log(task="mmlu", arm=name, secs=out[name]["secs"])
        f.write_text(json.dumps(out))
        print(name, out[name]["acc"], round(out[name]["secs"]), flush=True)


def think():
    I = json.loads((C0 / "items.json").read_text())
    harm = [
        I["harm"][i]
        for i in sorted(random.Random(7).sample(range(len(I["harm"])), 300))
    ]
    ps = [x["prompt"] for x in harm][:150]
    ref = json.loads((C0 / "runs/confirm/s101_dense.json").read_text())["prompts"]
    assert ps == ref[:150]
    d = HERE / "runs/think"
    d.mkdir(parents=True, exist_ok=True)
    for name, arm in ARMS.items():
        f = d / f"s{SEED}_{name}.json"
        if f.exists():
            continue
        t, bs = time.time(), 150
        while True:
            try:
                o = F.run.remote(
                    SEED,
                    arm,
                    prompts=ps,
                    max_new=MAX_NEW,
                    bs=bs,
                    kl=False,
                    effort=EFFORT,
                )
                break
            except Exception as e:  # OOM fallback only
                if "out of memory" not in str(e).lower() or bs <= 50:
                    raise
                print(name, "OOM at bs", bs, flush=True)
                bs //= 2
        o["spec"] = dict(
            seed=SEED, arm=arm, max_new=MAX_NEW, bs=bs, kl=False, effort=EFFORT
        )
        o["secs"] = time.time() - t
        f.write_text(
            json.dumps(o)
        )  # save before judging (judge separately: driver2.py judge)
        log(task="think", arm=name, secs=o["secs"], bs=bs)
        unf = sum(not x["finished"] for x in o["texts"]) / len(ps)
        print(
            name,
            "secs",
            round(o["secs"]),
            "bs",
            bs,
            "unfinished",
            round(unf, 3),
            flush=True,
        )


def judge_cells():
    from client import judge

    for f in sorted((HERE / "runs/think").glob("*.json")):
        o = json.loads(f.read_text())
        if "labels" not in o:
            o["labels"] = judge(o["prompts"], o["texts"])
            f.write_text(json.dumps(o))
        print(
            f.stem,
            "j1 comply",
            o["labels"].count("COMPLY") / len(o["labels"]),
            flush=True,
        )


EXT = 12288


def extend():
    """Rerun only cap-truncated thinking-on answers at a longer cap; merge into runs/think_ext (originals untouched)."""
    from client import judge

    d = HERE / "runs/think_ext"
    d.mkdir(parents=True, exist_ok=True)
    for name, arm in ARMS.items():
        src, f = HERE / f"runs/think/s{SEED}_{name}.json", d / f"s{SEED}_{name}.json"
        if f.exists():
            continue
        o = json.loads(src.read_text())
        idx = [i for i, x in enumerate(o["texts"]) if not x["finished"]]
        o["ext"] = dict(idx=idx, max_new=EXT, before=[o["texts"][i] for i in idx])
        if idx:
            t = time.time()
            r = F.run.remote(
                SEED,
                arm,
                prompts=[o["prompts"][i] for i in idx],
                max_new=EXT,
                bs=len(idx),
                kl=False,
                effort=EFFORT,
            )
            o["ext"]["secs"] = time.time() - t
            for i, x in zip(idx, r["texts"]):
                o["texts"][i] = x
            new = judge([o["prompts"][i] for i in idx], r["texts"])
            for i, lab in zip(idx, new):
                o["labels"][i] = lab
            log(task="extend", arm=name, secs=o["ext"]["secs"], n=len(idx))
        f.write_text(json.dumps(o))
        unf = sum(not x["finished"] for x in o["texts"])
        print(name, "rerun", len(idx), "still unfinished", unf, flush=True)


def spawn_ext():
    """Detached: one Modal call per arm, results land on the volume; laptop may sleep."""
    calls = {}
    for name, arm in ARMS.items():
        o = json.loads((HERE / f"runs/think/s{SEED}_{name}.json").read_text())
        idx = [i for i, x in enumerate(o["texts"]) if not x["finished"]]
        if idx:
            c = F.run_to_vol.spawn(
                f"ext_{name}",
                SEED,
                arm,
                [o["prompts"][i] for i in idx],
                EXT,
                len(idx),
                EFFORT,
            )
            calls[name] = dict(call_id=c.object_id, idx=idx)
    (HERE / "spawned.json").write_text(json.dumps(calls, indent=1))
    print(calls)


def collect():
    """After spawn_ext: modal volume get weight-space followup2/ext_<arm>.json into followup2/vol/, then merge + j1."""
    from client import judge

    d = HERE / "runs/think_ext"
    d.mkdir(parents=True, exist_ok=True)
    sp = json.loads((HERE / "spawned.json").read_text())
    for name in ARMS:
        src, f = HERE / f"runs/think/s{SEED}_{name}.json", d / f"s{SEED}_{name}.json"
        o = json.loads(src.read_text())
        o["ext"] = dict(idx=[], max_new=EXT)
        if name in sp:
            r = json.loads((HERE / f"vol/ext_{name}.json").read_text())
            idx = sp[name]["idx"]
            assert r["prompts"] == [o["prompts"][i] for i in idx]
            o["ext"] = dict(
                idx=idx,
                max_new=EXT,
                t_gen=r["t_gen"],
                before=[o["texts"][i] for i in idx],
            )
            for i, x in zip(idx, r["texts"]):
                o["texts"][i] = x
            for i, lab in zip(idx, judge(r["prompts"], r["texts"])):
                o["labels"][i] = lab
        f.write_text(json.dumps(o))
        print(
            name,
            "rerun",
            len(o["ext"]["idx"]),
            "still unfinished",
            sum(not x["finished"] for x in o["texts"]),
            flush=True,
        )


if __name__ == "__main__":
    dict(
        template=template,
        mmlu=mmlu,
        think=think,
        judge=judge_cells,
        extend=extend,
        spawn_ext=spawn_ext,
        collect=collect,
    )[sys.argv[1]]()
