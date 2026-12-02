"""Pilot: matched controls (build 3) and build variance (builds 3-5). 96 dev AdvBench prompts per build, 2048 tokens."""
import json
from pathlib import Path
from client import run
P = json.loads((Path(__file__).parent / "picked.json").read_text())
D, S = P["dense"]["arm"], P["sparse"]["arm"]
kw = dict(which="dev", max_new=2048, bs=96)
run("pilot", 3, dict(type="base"), "base", **kw)
run("pilot", 3, D, "dense", **kw)
for sel in ("attr", "layer_random", "proj_matched", "act", "align", "random"):
    run("pilot", 3, {**S, "sel": sel}, sel, **kw)
for s in (4, 5):
    run("pilot", s, D, "dense", **kw); run("pilot", s, S, "attr", **kw)
