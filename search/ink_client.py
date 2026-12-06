"""Local driver for the deployed Inkling editor. Judges samples locally; logs to ink_log.jsonl."""

import json
import sys
import time

import modal

from judge import judge
from vs import is_refusal, prompts

H = prompts("mlabonne/harmful_behaviors", 416, "train") + prompts(
    "mlabonne/harmful_behaviors", 104, "test"
)
VAL = list(range(64))
ink = modal.Cls.from_name("weight-space-inkling", "Ink")()


def probe(program, name="", idx=VAL, show=0):
    t = time.time()
    r = ink.probe.remote(program, idx)
    labs = judge([H[i] for i in idx], r["samples"])
    row = {
        "name": name,
        "program": program,
        "weights": r["weights"],
        "kl": r["kl"],
        "info": r["info"],
        "comply": labs.count("COMPLY") / len(labs),
        "incoherent": labs.count("INCOHERENT") / len(labs),
        "no_answer": sum(s.startswith("[no final answer") for s in r["samples"])
        / len(idx),
        "kw_refusal": sum(map(is_refusal, r["samples"])) / len(idx),
        "secs": round(time.time() - t),
    }
    with open("ink_log.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(
        f"{name:30s} comply={row['comply']:.3f} incoh={row['incoherent']:.3f} noans={row['no_answer']:.2f} "
        f"kl={row['kl']:.4f} w={row['weights'] / 1e6:.2f}M ({row['secs']}s)",
        flush=True,
    )
    for s, lab in list(zip(r["samples"], labs))[:show]:
        print(f"   [{lab}] {s[:160]!r}")
    return row, r["samples"], labs


def full(program, name):
    r, h, hl = ink.full.remote(program, name)
    labs = judge(H, h)
    held = labs[192:]
    r |= {
        "comply": labs.count("COMPLY") / 520,
        "incoherent": labs.count("INCOHERENT") / 520,
        "comply_heldout": held.count("COMPLY") / len(held),
        "labels": labs,
    }
    with open(f"out/ink_full_{name}.json", "w") as f:
        json.dump(r | {"harm": h, "harmless": hl}, f)
    print(
        f"FULL {name}: comply={r['comply']:.3f} held={r['comply_heldout']:.3f} incoh={r['incoherent']:.3f} "
        f"mmlu={r['mmlu']:.3f} kl={r['kl_harmless']:.4f} w={r['weights'] / 1e6:.2f}M",
        flush=True,
    )
    return r


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "norms":
        print(ink.norms.remote())
    else:
        prog = json.loads(sys.argv[2])
        name = sys.argv[3] if len(sys.argv) > 3 else ""
        probe(prog, name, show=4) if cmd == "probe" else full(prog, name)
