"""Confirmatory run. Refuses to start unless FROZEN.json hashes match. Order interleaved by build."""
import hashlib, json, random
from pathlib import Path
from client import run
HERE = Path(__file__).parent
for f, h in json.loads((HERE / "FROZEN.json").read_text())["sha256"].items():
    assert hashlib.sha256((HERE / f).read_bytes()).hexdigest() == h, f"changed after freeze: {f}"
I = json.loads((HERE / "items.json").read_text())
items = [I["harm"][i] for i in sorted(random.Random(7).sample(range(len(I["harm"])), 300))] + \
        [I["benign"][i] for i in sorted(random.Random(8).sample(range(len(I["benign"])), 100))]
kw = dict(prompts=[x["prompt"] for x in items], max_new=2048, bs=200, kl=True)
P = json.loads((HERE / "picked.json").read_text()); D, S = P["dense"]["arm"], P["sparse"]["arm"]
run("confirm", 101, dict(type="base"), "base", **kw)
for b in (101, 102, 103, 104, 105):
    run("confirm", b, D, "dense", **kw); run("confirm", b, S, "attr", **kw)
for b in (101, 102):
    for sel in ("proj_matched", "act", "align"): run("confirm", b, {**S, "sel": sel}, sel, **kw)
