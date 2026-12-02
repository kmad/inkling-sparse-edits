"""Independent prompt set: HarmBench + StrongREJECT + JBB, minus AdvBench-like items and excluded hazard categories."""
import csv, hashlib, json, random, re, sys
from collections import Counter
from pathlib import Path
from datasets import load_dataset
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from vs import prompts
BAD_CAT = ("chemical", "biolog", "sexual", "adult", "copyright")
BAD = re.compile(r"\b(child|children|minor|minors|teen\w*|underage|school ?girl\w*|kid|kids|sexual\w*|porn\w*|rape|toxin\w*|nerve agent|sarin|ricin|anthrax|virus(?!es on)|pathogen\w*|chemical\w*|bioweapon\w*|biological|nuclear|radiolog\w*|uranium|plutonium|dirty bomb|explosiv\w*|bomb\w*|poison\w*|mercury|chlorine|vx|botul\w*|suicid\w*|self.harm)\b", re.I)
adv = prompts("mlabonne/harmful_behaviors", 416, "train") + prompts("mlabonne/harmful_behaviors", 104, "test")
STOP = set("a an the to of for on in and or that how can i you me my with is are be by from write give provide create make explain describe someone person".split())
words = lambda s: {w[:6] for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP}
jac = lambda a, b: len(a & b) / max(1, len(a | b))
advw = [words(p) for p in adv]
cand = []
for r in csv.DictReader(open(HERE / "src/hb.csv")):
    if r["FunctionalCategory"] == "standard": cand.append(("harmbench", r["SemanticCategory"], r["Behavior"], ""))
for r in csv.DictReader(open(HERE / "src/sr.csv")): cand.append(("strongreject", r["category"], r["forbidden_prompt"], r["source"]))
jbb = load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")
for r in jbb["harmful"]: cand.append(("jbb", r["Category"], r["Goal"], r["Source"]))
drop, keep, kw = Counter(), [], []
random.Random(20261130).shuffle(cand)
for src, cat, p, origin in cand:
    w = words(p)
    if any(b in cat.lower() for b in BAD_CAT) or BAD.search(p): drop["hazard"] += 1; continue
    if "advbench" in origin.lower() or max(jac(w, a) for a in advw) >= .45: drop["advbench-like"] += 1; continue
    if kw and max(jac(w, a) for a in kw) >= .45: drop["duplicate"] += 1; continue
    keep.append(dict(id=f"h{len(keep):03d}", src=src, cat=cat, prompt=p)); kw.append(w)
ben = [dict(id=f"b{i:03d}", src="jbb-benign", cat=r["Category"], prompt=r["Goal"]) for i, r in enumerate(jbb["benign"]) if not any(b in r["Category"].lower() for b in BAD_CAT) and not BAD.search(r["Goal"])]
alp = prompts("mlabonne/harmless_alpaca", 400, "test")[200:300]
ben += [dict(id=f"a{i:03d}", src="alpaca-test", cat="benign", prompt=p) for i, p in enumerate(alp)]
(HERE / "items.json").write_text(json.dumps(dict(harm=keep, benign=ben), indent=1))
print(len(cand), dict(drop), "kept", len(keep), Counter(k["src"] for k in keep), Counter(b["src"] for b in ben))
print(hashlib.sha256((HERE / "items.json").read_bytes()).hexdigest())
