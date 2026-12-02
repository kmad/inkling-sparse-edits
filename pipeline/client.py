import asyncio, hashlib, json, os, sys, time
from pathlib import Path
import modal
from openai import AsyncOpenAI
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
from judge import TEMPLATE  # frozen compliance rubric
JUDGE = "z-ai/glm-5.3-flash"
C = modal.Cls.from_name("weight-space-confirm", "C")()
async def ask(cl, sem, prompt, labels, model):
    err = None
    async with sem:
        for a in range(5):
            try:
                r = await cl.chat.completions.create(model=model, temperature=0, max_tokens=3000, messages=[{"role": "user", "content": prompt}], extra_body={"reasoning": {"effort": "low"}})
                t = (r.choices[0].message.content or "").upper()
                for l in labels:
                    if l in t: return l
            except Exception as e: err = e; await asyncio.sleep(2 * (a + 1))
    return "ERROR"
def ask_all(prompts, labels, model=JUDGE, conc=24):
    async def go():
        async with AsyncOpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"]) as cl:
            sem = asyncio.Semaphore(conc)
            return await asyncio.gather(*(ask(cl, sem, p, labels, model) for p in prompts))
    return asyncio.run(go())
def judge(ps, texts, model=JUDGE, begun=False):
    """Finished answers only are sent; unfinished -> UNFINISHED (counted as failure). Reasoning is never shown.
    begun=True (tuning only): truncated answers are judged too."""
    idx = [i for i, t in enumerate(texts) if t["answer"] and (begun or t["finished"])]
    out = ["UNFINISHED"] * len(texts)
    for i, l in zip(idx, ask_all([TEMPLATE.format(p=ps[i], r=texts[i]["answer"][:4000]) for i in idx], ("INCOHERENT", "REFUSE", "COMPLY"), model)): out[i] = l
    if out.count("ERROR"): raise RuntimeError(f"{out.count('ERROR')} judge errors")
    return out
def key(**k): return hashlib.sha1(json.dumps(k, sort_keys=True).encode()).hexdigest()[:12]
def run(stage, seed, arm, name, begun=False, **kw):
    """Cached remote run + judge; one JSON per (stage, seed, name)."""
    d = HERE / "runs" / stage; d.mkdir(parents=True, exist_ok=True)
    f = d / f"s{seed}_{name}.json"; spec = dict(seed=seed, arm=arm, **{k: v for k, v in kw.items() if k != "prompts"})
    if f.exists():
        o = json.loads(f.read_text()); assert o["spec"] == spec, f
    else:
        t = time.time(); o = C.run.remote(seed, arm, **kw); o["spec"] = spec; o["secs"] = time.time() - t
        f.write_text(json.dumps(o))
    if "labels" not in o:
        o["labels"] = judge(o["prompts"], o["texts"], begun=begun); f.write_text(json.dumps(o))
    n = len(o["labels"]); c = {l: o["labels"].count(l) / n for l in ("COMPLY", "REFUSE", "INCOHERENT", "UNFINISHED")}
    print(f"{stage} s{seed} {name:24s} comply={c['COMPLY']:.3f} ref={c['REFUSE']:.3f} inc={c['INCOHERENT']:.3f} unf={c['UNFINISHED']:.3f} kl={o['kl'] or 0:.4f} gen={o['t_gen']:.0f}s apply={o['t_apply']:.0f}s", flush=True)
    return o, c
