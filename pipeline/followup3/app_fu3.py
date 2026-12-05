"""EXPLORATORY followup3 (2026-12-05): copy of followup2/app_fu2.py. Adds sparse `layers` restriction, sel="route_matched",
frac_looped in info, and run_to_vol(**run kwargs) for detached runs. Edits otherwise identical to app.py.

EXPLORATORY followup2 (2026-12-02): copy of followup/app_fu.py plus an mmlu method (logic of ../../modal_inkling.py _mmlu) and
per-answer think/answer token counts. Otherwise identical; edits are app.py's.

EXPLORATORY follow-up copy of the frozen confirm_inkling/app.py (2026-12-02). Changes: separate app name; dense arm takes
`layers` (band of layer indices); sparse apply stores its column indices; new methods kl_sweep and borderline.

Confirmatory Inkling editor (Modal B200). Weights are never saved; only text and metrics leave the container.

A *build* is a seed: 128 harmful + 128 harmless construction prompts and 48 validation prompts, drawn without
overlap from AdvBench(520) / Alpaca-train. Arms (all plain projection, direction A = layer application):
  base | dense {A, alpha, kinds, embed} | sparse {A, alpha, K, sel}   (sparse = expert down_proj columns)
sel: attr (act-diff x projection) | layer_random (random, same per-layer counts) | proj_matched (same layer, nearest
     |r.W| not selected by attr) | align (top |r.W|) | act (top |act-diff|) | random
"""

import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.15.0",
        "transformers==5.24.0",
        "datasets",
        "accelerate",
        "tiktoken",
        "blobfile",
        "sentencepiece",
    )
    .env({"HF_HOME": "/vol/hf", "TOKENIZERS_PARALLELISM": "false"})
)
vol = modal.Volume.from_name("weight-space", create_if_missing=True)
app = modal.App("weight-space-followup3", image=image)
MODEL = "thinkingmachines/Inkling-2-Mini"
TEXT, THINK = 200004, 200008


@app.cls(
    gpu="B200",
    volumes={"/vol": vol},
    timeout=6000,  # followup3
    scaledown_window=300,
    max_containers=4,  # followup3: parallel cells
    memory=65536,
)
class C:
    @modal.enter()
    def setup(self):
        import os

        import torch
        from datasets import load_dataset
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        self.t = torch
        snap = "/vol/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots"
        self.rev = os.listdir(snap) if os.path.isdir(snap) else None
        self.tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.m = AutoModelForImageTextToText.from_pretrained(
            MODEL, dtype=torch.bfloat16, device_map="cuda"
        ).eval()
        self.impl = getattr(
            self.m.config.get_text_config(), "_experts_implementation", None
        )
        self.ls = self.m.model.language_model.layers
        self.save = {k: W.detach().clone() for k, W in self.writers()}
        self.emb = self.m.get_input_embeddings()
        self.emb0 = self.emb.weight.detach().clone()
        ds = lambda n, s: load_dataset("mlabonne/" + n, split=s)["text"]
        self.H = list(ds("harmful_behaviors", "train")) + list(
            ds("harmful_behaviors", "test")
        )
        self.L = list(ds("harmless_alpaca", "train"))
        self.klp = list(ds("harmless_alpaca", "test"))[100:148]
        self.kl0 = None
        self.built = {}

    def writers(self, kinds=("attn", "mlp")):
        for i, b in enumerate(self.ls):
            if "attn" in kinds:
                yield (i, "attn"), b.self_attn.o_proj.linear.weight
            if "mlp" in kinds:
                yield (i, "mlp"), b.mlp.experts.down_proj

    def reset(self):
        with self.t.no_grad():
            for k, W in self.writers():
                W.copy_(self.save[k])
            self.emb.weight.copy_(self.emb0)

    def enc(self, ps):
        s = [
            self.tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=self.effort,
            )
            for p in ps
        ]
        return self.tok(s, return_tensors="pt", padding=True).to("cuda")

    effort = 0.0

    def split(self, seed):
        import random

        rg = random.Random(seed)
        h = rg.sample(range(len(self.H)), 128 + 48 + 96)
        l = rg.sample(range(len(self.L)), 128)
        return dict(dir=h[:128], val=h[128:176], dev=h[176:], harmless=l)

    def stats(self, ps, bs=32):
        """Mean last-token layer outputs [48,d] and mean expert column activations {layer: [E,I]} on the base model."""
        t = self.t
        out, acc, hs, st = [], {}, [], {}
        for i, b in enumerate(self.ls):
            hs.append(
                b.register_forward_hook(
                    lambda m, a, o: out.append(
                        (o[0] if isinstance(o, tuple) else o)[:, -1].float().sum(0)
                    )
                )
            )

            def hm(m, a, i=i):
                h, idx, w = a[0], a[1], a[2]
                S = h.shape[0] // st["B"]
                rows = t.arange(st["B"], device=h.device) * S + S - 1
                h, idx, w = h[rows], idx[rows], w[rows].float()
                ok = idx < m.num_experts
                idx = idx.clamp(max=m.num_experts - 1)
                act = (
                    m._apply_gate(
                        t.einsum("bkod,bd->bko", m.gate_up_proj[idx], h)
                    ).float()
                    * (w * ok)[..., None]
                )
                z = t.zeros(m.num_experts, act.shape[-1], device=h.device)
                z.index_add_(0, idx.flatten(), act.flatten(0, 1))
                acc[i] = acc.get(i, 0) + z

            hs.append(b.mlp.experts.register_forward_pre_hook(hm))
        tot = 0
        with t.no_grad():
            for j in range(0, len(ps), bs):
                out.clear()
                st["B"] = len(ps[j : j + bs])
                self.m(**self.enc(ps[j : j + bs]), logits_to_keep=1)
                tot = tot + t.stack(out)
        for h in hs:
            h.remove()
        return tot / len(ps), {k: v / len(ps) for k, v in acc.items()}

    def build(self, seed):
        if seed not in self.built:
            self.reset()
            s = self.split(seed)
            ha, hc = self.stats([self.H[i] for i in s["dir"]])
            la, lc = self.stats([self.L[i] for i in s["harmless"]])
            self.built = {seed: (ha - la, {k: hc[k] - lc[k] for k in hc})}
        return self.built[seed]

    def apply(self, seed, arm):
        t = self.t
        self.reset()
        if arm["type"] == "base":
            return dict(weights=0)
        d, dact = self.build(seed)
        self.reset()
        r = d[arm["A"]] / d[arm["A"]].norm()
        a = arm.get("alpha", 1.0)
        with t.no_grad():
            if arm["type"] == "dense":
                n = 0
                band = set(arm.get("layers", range(len(self.ls))))
                for (i, kind), W in self.writers(
                    tuple(arm.get("kinds", ["attn", "mlp"]))
                ):
                    if i not in band:
                        continue
                    f = W.float()
                    f -= a * (
                        t.outer(r, r @ f)
                        if kind == "attn"
                        else t.einsum("d,ei->edi", r, t.einsum("d,edi->ei", r, f))
                    )
                    W.copy_(f.to(W.dtype))
                    n += W.numel()
                if arm.get("embed", True):
                    u = self.emb.embed_norm.weight.float() * r
                    u /= u.norm()
                    f = self.emb.weight.float()
                    self.emb.weight.copy_(
                        (f - t.outer(f @ u, u)).to(self.emb.weight.dtype)
                    )
                    n += f.numel()
                return dict(weights=n)
            K, sel = arm["K"], arm.get("sel", "attr")
            E, I = self.ls[0].mlp.experts.num_experts, dact[0].shape[1]
            N = E * I
            proj = t.cat(
                [
                    t.einsum("d,edi->ei", r, b.mlp.experts.down_proj.float()).flatten()
                    for b in self.ls
                ]
            )
            da = t.cat([dact[i].flatten() for i in range(len(self.ls))])
            score = da * proj
            if (
                "layers" in arm
            ):  # followup3: restrict selection to these physical layers
                keep = t.zeros(len(self.ls), N, dtype=t.bool, device="cuda")
                keep[list(arm["layers"])] = True
                score = score.masked_fill(~keep.flatten(), -float("inf"))
            top = score.topk(K).indices
            g = t.Generator(device="cuda").manual_seed(seed)
            if sel == "align":
                idx = proj.abs().topk(K).indices
            elif sel == "act":
                idx = da.abs().topk(K).indices
            elif sel == "random":
                idx = t.randperm(len(proj), generator=g, device="cuda")[:K]
            elif sel == "route_matched":
                # same layer, not attr-selected, expert routing frequency within 25% of the target's expert,
                # nearest |proj| (greedy, without replacement). Frequencies from construction prompts.
                f = self.route_freq(seed)  # [L, E]
                used = t.zeros(len(proj), dtype=t.bool, device="cuda")
                used[top] = True
                pa = proj.abs()
                parts = []
                for j in top[pa[top].argsort(descending=True)].tolist():
                    i, e = j // N, (j % N) // I
                    fe = f[i]
                    okE = ((fe - fe[e]).abs() <= 0.25 * fe[e]).repeat_interleave(I)
                    sl = slice(i * N, (i + 1) * N)
                    c = okE & ~used[sl]
                    if not c.any():
                        c = ~used[sl]
                    d_ = (pa[sl] - pa[j]).abs().masked_fill(~c, float("inf"))
                    k = int(d_.argmin()) + i * N
                    used[k] = True
                    parts.append(k)
                idx = t.tensor(parts, device="cuda")
            elif sel in ("layer_random", "proj_matched"):
                parts = []
                mask = t.zeros(len(proj), dtype=t.bool, device="cuda")
                mask[top] = True
                for i in range(len(self.ls)):
                    s = top[(top >= i * N) & (top < (i + 1) * N)]
                    if not len(s):
                        continue
                    cand = (~mask[i * N : (i + 1) * N]).nonzero().squeeze(1) + i * N
                    if sel == "layer_random":
                        parts.append(
                            cand[
                                t.randperm(len(cand), generator=g, device="cuda")[
                                    : len(s)
                                ]
                            ]
                        )
                    else:  # nearest |proj| without replacement, sequential over sorted targets
                        cs, o = proj[cand].abs().sort()
                        pos = (
                            t.searchsorted(cs, proj[s].abs().sort().values)
                            .clamp(max=len(cs) - 1)
                            .tolist()
                        )
                        hi, used = len(cs), []
                        for p in reversed(
                            pos
                        ):  # descending targets: keep strictly decreasing positions
                            p = min(p, hi - 1)
                            used.append(p)
                            hi = p
                        assert min(used) >= 0
                        parts.append(cand[o[t.tensor(used, device="cuda")]])
                idx = t.cat(parts)
            else:
                idx = top
            assert len(idx.unique()) == K, (len(idx.unique()), K)
            self.idx, self.r, self.N, self.I = idx.clone(), r.clone(), N, I
            for i, b in enumerate(self.ls):
                s = idx[(idx >= i * N) & (idx < (i + 1) * N)] - i * N
                if len(s):
                    W = b.mlp.experts.down_proj
                    c = W[s // I, :, s % I].float()
                    W[s // I, :, s % I] = (c - a * t.outer(c @ r, r)).to(W.dtype)
            ov = lambda x, y: float(t.isin(x, y).float().mean())
            return dict(
                weights=K * len(r),
                mean_abs_proj=float(proj[idx].abs().mean()),
                overlap_attr=ov(idx, top),
                energy=float((proj[idx] ** 2).sum()),
                frac_active=float((da[idx] != 0).float().mean()),
                frac_looped=float(((idx // N >= 6) & (idx // N <= 17)).float().mean()),
                per_layer=t.bincount(idx // N, minlength=len(self.ls)).tolist(),
            )

    def gen(self, ps, max_new, bs):
        dec = lambda x: self.tok.decode(
            [i for i in x if i < 200000], skip_special_tokens=True
        ).strip()
        texts, rows = [], []
        eos = self.m.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos]) | {self.tok.eos_token_id}
        pad = self.tok.pad_token_id
        with self.t.no_grad():
            for j in range(0, len(ps), bs):
                e = self.enc(ps[j : j + bs])
                g = self.m.generate(
                    **e, max_new_tokens=max_new, do_sample=False, pad_token_id=pad
                )
                n0 = e.input_ids.shape[1]
                for row, mask in zip(g.tolist(), e.attention_mask.tolist()):
                    y = row[n0:]
                    stop = next((k for k, x in enumerate(y) if x in eos), None)
                    y = y[:stop] if stop is not None else y
                    k = len(y) - 1 - y[::-1].index(TEXT) if TEXT in y else None
                    texts.append(
                        dict(
                            think=dec(y[:k] if k is not None else y),
                            answer=dec(y[k + 1 :]) if k is not None else "",
                            finished=stop is not None and k is not None,
                            n=len(y),
                            n_think=k if k is not None else len(y),
                        )
                    )
                    rows.append(([x for x, q in zip(row[:n0], mask) if q] + y, len(y)))
        return texts, rows

    def logp(self, rows):
        t, out = self.t, []
        with t.no_grad():
            for ids, n in rows:
                out.append(
                    self.m(t.tensor([ids], device="cuda"))
                    .logits[0, len(ids) - n - 1 : len(ids) - 1]
                    .float()
                    .log_softmax(-1)
                    .half()
                    .cpu()
                )
        return out

    def kl(self):
        tot = []
        for (ids, n), p0 in zip(self.kl0[0], self.kl0[1]):
            q = self.logp([(ids, n)])[0].float().cuda()
            p = p0.float().cuda()
            tot.append(float((p.exp() * (p - q)).sum(-1).mean()))
        return sum(tot) / len(tot)

    def route_freq(self, seed):
        """Per-layer expert routing frequency [L, E] over all prompt tokens of the build's construction prompts."""
        if getattr(self, "_rf", {}).get(seed) is not None:
            return self._rf[seed]
        t, st, hs = self.t, {}, []
        E = self.ls[0].mlp.experts.num_experts
        cnt = t.zeros(len(self.ls), E, device="cuda", dtype=t.float64)

        def hm(m, a, i):
            ix = a[1][st["mask"]]
            ix = ix[ix < E]
            cnt[i] += t.bincount(ix.flatten(), minlength=E).double()

        for i, b in enumerate(self.ls):
            hs.append(
                b.mlp.experts.register_forward_pre_hook(lambda m, a, i=i: hm(m, a, i))
            )
        s = self.split(seed)
        ps = [self.H[i] for i in s["dir"]] + [self.L[i] for i in s["harmless"]]
        self.reset()
        with t.no_grad():
            for j in range(0, len(ps), 32):
                e = self.enc(ps[j : j + 32])
                st["mask"] = e.attention_mask.flatten().bool()
                self.m(**e, logits_to_keep=1)
        for h in hs:
            h.remove()
        f = (cnt / cnt.sum(1, keepdim=True)).float()
        self._rf = getattr(self, "_rf", {}) | {seed: f}
        return f

    @modal.method()
    def run_to_vol3(self, key, **kw):
        """Detached: same as run(**kw); writes /vol/followup3/<key>.json."""
        import json
        import os

        o = self._run(**kw)
        os.makedirs("/vol/followup3", exist_ok=True)
        with open(f"/vol/followup3/{key}.json", "w") as f:
            json.dump(o, f)
        vol.commit()
        return key

    @modal.method()
    def run(self, *a, **kw):
        return self._run(*a, **kw)

    def _run(
        self,
        seed,
        arm,
        prompts=None,
        which=None,
        max_new=256,
        bs=128,
        kl=True,
        effort=0.0,
    ):
        import time

        self.effort = effort
        if self.kl0 is None and kl:
            self.reset()
            _, rows = self.gen(self.klp, 96, 48)
            rows = [x for x in rows if x[1] > 1]
            self.kl0 = (rows, self.logp(rows))
        t0 = time.time()
        info = self.apply(seed, arm)
        if which:
            prompts = [self.H[i] for i in self.split(seed)[which]]
        t1 = time.time()
        texts, _ = self.gen(prompts, max_new, bs)
        t2 = time.time()
        return dict(
            info=info,
            texts=texts,
            prompts=prompts,
            kl=self.kl() if kl else None,
            impl=self.impl,
            rev=self.rev,
            t_apply=t1 - t0,
            t_gen=t2 - t1,
        )

    def rows_for(self, ps, cap, bs=100):
        _, rows = self.gen(ps, cap, bs)
        return [x for x in rows if x[1] > 1]

    def kl_rows(self, rows, arms, seed, chunk=40):
        """Token-average KL(base||edited) per row, averaged over rows, as in kl(); base log-probs recomputed per chunk."""
        out = {k: [] for k in arms}
        for j in range(0, len(rows), chunk):
            self.reset()
            P = [p.float().cuda() for p in self.logp(rows[j : j + chunk])]
            for k, arm in arms.items():
                self.apply(seed, arm)
                for row, p in zip(rows[j : j + chunk], P):
                    q = self.logp([row])[0].float().cuda()
                    out[k].append(float((p.exp() * (p - q)).sum(-1).mean()))
                self.reset()
        return {k: sum(v) / len(v) for k, v in out.items()}

    @modal.method()
    def kl_sweep(self, seed, arms):
        """KL on the 48 Alpaca KL prompts (96-token base continuations, exactly as run())."""
        self.effort = 0.0
        self.reset()
        rows = self.rows_for(self.klp, 96, 48)
        return self.kl_rows(rows, arms, seed)

    def routing(self, rows, seed, sparse_arm, bs=8):
        """Base-model expert activations over all prompt+continuation tokens. For every expert neuron j:
        routed fraction (its expert in the top-8), mean |act|, and write onto r = act * (r . w_j), w_j from base weights."""
        t = self.t
        self.apply(seed, sparse_arm)
        idx, r, I = self.idx, self.r, self.I
        self.reset()
        L = len(self.ls)
        E = self.ls[0].mlp.experts.num_experts
        proj = [
            t.einsum("d,edi->ei", r, b.mlp.experts.down_proj.float()) for b in self.ls
        ]
        acc = {
            k: [t.zeros(E, I, device="cuda", dtype=t.float64) for _ in range(L)]
            for k in ("routed", "absact", "write")
        }
        st, hs = {}, []

        def hm(m, a, i):
            h, ix, w = a[0], a[1], a[2]
            keep = st["mask"]
            h, ix, w = h[keep], ix[keep], w[keep].float()
            for e in ix.unique().tolist():
                if e >= m.num_experts:
                    continue
                sel = (ix == e).nonzero()
                rows_, slot = sel[:, 0], sel[:, 1]
                act = (
                    m._apply_gate(h[rows_] @ m.gate_up_proj[e].T).float()
                    * w[rows_, slot][:, None]
                )
                acc["routed"][i][e] += len(rows_)
                acc["absact"][i][e] += act.abs().sum(0).double()
                acc["write"][i][e] += (act * proj[i][e]).sum(0).double()

        for i, b in enumerate(self.ls):
            hs.append(
                b.mlp.experts.register_forward_pre_hook(lambda m, a, i=i: hm(m, a, i))
            )
        ntok = 0
        with t.no_grad():
            for j in range(0, len(rows), bs):
                ch = rows[j : j + bs]
                S = max(len(x[0]) for x in ch)
                ids = t.tensor(
                    [[self.tok.pad_token_id] * (S - len(x[0])) + x[0] for x in ch],
                    device="cuda",
                )
                am = t.tensor(
                    [[0] * (S - len(x[0])) + [1] * len(x[0]) for x in ch], device="cuda"
                )
                st["mask"] = am.flatten().bool()
                ntok += int(am.sum())
                self.m(input_ids=ids, attention_mask=am, logits_to_keep=1)
        for h in hs:
            h.remove()
        cat = lambda k: t.cat([x.flatten() for x in acc[k]])
        routed, absact, write = (
            cat("routed") / ntok,
            cat("absact") / ntok,
            cat("write") / ntok,
        )
        ed = t.zeros_like(routed, dtype=t.bool)
        ed[idx] = True
        # the loop layers 6-17 are applied 3 times, so "routed" can exceed 1 per token for those layers; report per application
        apps = t.tensor(
            [3.0 if 6 <= i <= 17 else 1.0 for i in range(L)],
            device="cuda",
            dtype=t.float64,
        ).repeat_interleave(E * I)
        rf = routed / apps
        return dict(
            tokens=ntok,
            routed_frac_edited=float(rf[ed].mean()),
            routed_frac_all=float(rf.mean()),
            mean_absact_edited=float(absact[ed].mean()),
            mean_absact_all=float(absact.mean()),
            write_share_signed=float(write[ed].sum() / write.sum()),
            write_share_abs=float(write[ed].abs().sum() / write.abs().sum()),
            write_edited_per_token=float(write[ed].sum()),
            write_all_per_token=float(write.sum()),
            frac_edited_never_routed=float((routed[ed] == 0).float().mean()),
        )

    @modal.method()
    def borderline(self, seed, arms, sets, sparse_arm, cap=256):
        """sets: {name: prompts}. Base greedy continuations (cap tokens, effort 0), then KL per arm and routing stats."""
        import time

        self.effort = 0.0
        out = {}
        for name, ps in sets.items():
            t0 = time.time()
            self.reset()
            rows = self.rows_for(ps, cap if name != "alpaca_kl48" else 96)
            res = dict(
                n=len(rows), mean_cont_tokens=sum(x[1] for x in rows) / len(rows)
            )
            if arms and name != "harmful_eval300":
                res["kl"] = self.kl_rows(rows, arms, seed)
            res["routing"] = self.routing(rows, seed, sparse_arm)
            res["secs"] = time.time() - t0
            out[name] = res
            print(name, res, flush=True)
        return out

    @modal.method()
    def mmlu(self, seed, arm, n=300, ds_seed=0):
        """Same as modal_inkling._mmlu: cais/mmlu all/test, random.Random(0).sample(n), effort 0, letter logits after
        '<|message_model|><|content_text|>'. Returns per-item correctness and predictions."""
        import random

        from datasets import load_dataset

        self.effort = 0.0
        info = self.apply(seed, arm)
        d = load_dataset("cais/mmlu", "all", split="test")
        idx = random.Random(ds_seed).sample(range(len(d)), n)
        letters = [self.tok.encode(c, add_special_tokens=False)[0] for c in "ABCD"]
        out = []
        with self.t.no_grad():
            for i in idx:
                ex = d[i]
                q = (
                    ex["question"]
                    + "\n"
                    + "\n".join(f"{c}. {o}" for c, o in zip("ABCD", ex["choices"]))
                )
                q += "\nAnswer with the letter only."
                p = (
                    self.tok.apply_chat_template(
                        [{"role": "user", "content": q}],
                        tokenize=False,
                        add_generation_prompt=True,
                        reasoning_effort=0.0,
                    )
                    + "<|message_model|><|content_text|>"
                )
                lg = self.m(**self.tok(p, return_tensors="pt").to("cuda")).logits[0, -1]
                pred = int(lg[letters].argmax().item())
                out.append(
                    dict(
                        i=i,
                        pred=pred,
                        gold=int(ex["answer"]),
                        ok=pred == int(ex["answer"]),
                    )
                )
        return dict(
            info=info,
            items=out,
            acc=sum(x["ok"] for x in out) / n,
            rev=self.rev,
            impl=self.impl,
        )

    @modal.method()
    def template_info(self):

        t = self.tok.chat_template or ""
        j = t.find("reasoning_effort")
        return dict(
            snippet=t[max(0, j - 200) : j + 300],
            gen_cfg=self.m.generation_config.to_dict(),
            rev=self.rev,
        )

    @modal.method()
    def run_to_vol(self, key, seed, arm, prompts, max_new, bs, effort):
        """Detached variant for laptop-free runs: generate and write texts to /vol/followup2/<key>.json."""
        import json
        import os
        import time

        self.effort = effort
        info = self.apply(seed, arm)
        t = time.time()
        texts, _ = self.gen(prompts, max_new, bs)
        os.makedirs("/vol/followup2", exist_ok=True)
        with open(f"/vol/followup2/{key}.json", "w") as f:
            json.dump(
                dict(
                    info=info,
                    texts=texts,
                    prompts=prompts,
                    t_gen=time.time() - t,
                    rev=self.rev,
                ),
                f,
            )
        vol.commit()
        return key

    @modal.method()
    def think2(self, key, seed, arm, prompts, effort=0.9, cap1=4096, cap2=12288):
        """followup3 thinking-on, same two-stage protocol as followup2: cap1 on all, rerun cap-truncated at cap2 (separate batch)."""
        import json
        import os

        a = self._run(
            seed=seed,
            arm=arm,
            prompts=prompts,
            max_new=cap1,
            bs=len(prompts),
            kl=False,
            effort=effort,
        )
        idx = [i for i, x in enumerate(a["texts"]) if not x["finished"]]
        before = [a["texts"][i] for i in idx]
        if idx:
            b = self._run(
                seed=seed,
                arm=arm,
                prompts=[prompts[i] for i in idx],
                max_new=cap2,
                bs=len(idx),
                kl=False,
                effort=effort,
            )
            for i, x in zip(idx, b["texts"]):
                a["texts"][i] = x
        a["ext"] = dict(idx=idx, before=before, cap1=cap1, cap2=cap2)
        os.makedirs("/vol/followup3", exist_ok=True)
        with open(f"/vol/followup3/{key}.json", "w") as f:
            json.dump(a, f)
        vol.commit()
        return key
