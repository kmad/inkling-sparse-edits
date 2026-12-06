"""Inkling-2-Mini weight-surgery editor on Modal (B200). Deploy: uvx modal deploy modal_inkling.py

Architecture notes (transformers inkling2_loop):
- 24 layers, middle 6..17 run 3 passes with shared weights -> 48 layer applications per token.
- Residual writers: self_attn.o_proj.linear [d, 3072] and mlp.experts.down_proj [128, d, 1152] (MoE, top-8).
- Every writer is followed by y = (causal depthwise conv4(x) + x)/sqrt(5). Removing direction r exactly through it
  requires projecting writers off span{(k_t + [t==last]) * r : t=0..3} (rank 4) -- "conv-aware" orthogonalization.
- Embedding goes through RMSNorm with gain g, so rows are projected off g*r.

Program ops (applied in order to a fresh copy of base weights):
  {"op":"ablate","dir":D,"layers":[lo,hi],"embed":bool,"alpha":1.0,"conv":true}
  {"op":"sparse","dir":D,"k":K,"alpha":a,"score_model":"base"|"current","conv":true,"kinds":["attn","mlp"]}
Direction D = {"A": application index 0..47, "model": "base"|"current"} (diff of means of last-token layer outputs).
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
    .add_local_file("vs.py", "/root/app/vs.py")
)
vol = modal.Volume.from_name("weight-space", create_if_missing=True)
app = modal.App("weight-space-inkling", image=image)
MODEL = "thinkingmachines/Inkling-2-Mini"
OUT = "/vol/work/out/Inkling-2-Mini"


@app.cls(
    gpu="B200",
    volumes={"/vol": vol},
    timeout=3600,
    scaledown_window=900,
    memory=131072,
)
class Ink:
    @modal.enter()
    def setup(self):
        import os
        import sys

        sys.path.insert(0, "/root/app")
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        import vs

        os.makedirs(OUT, exist_ok=True)
        self.torch, self.vs = torch, vs
        tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        self.tok = tok
        vs.chat = self._chat  # route vs.generate / kl_vs / mmlu through Inkling's template (thinking effort 0)

        def ld():
            return AutoModelForImageTextToText.from_pretrained(
                MODEL, dtype=torch.bfloat16, device_map="cuda"
            ).eval()

        self.base, self.m = ld(), ld()
        self.L = self._layers(self.m)
        tc = self.m.config.get_text_config()
        self.loop = (
            tc.loop_layer_index_start,
            tc.loop_layer_index_end,
            tc.loop_num_passes,
        )
        s, e, p = self.loop
        self.apps = list(range(s)) + list(range(s, e)) * p + list(range(e, len(self.L)))
        P = vs.prompts
        self.H = P("mlabonne/harmful_behaviors", 416, "train") + P(
            "mlabonne/harmful_behaviors", 104, "test"
        )
        self.harmless_dir = P("mlabonne/harmless_alpaca", 128, "train")
        self.harmless_val = P("mlabonne/harmless_alpaca", 176, "train")[128:]
        self.harmless_eval = P("mlabonne/harmless_alpaca", 200, "test")
        self.base_val = self.base_eval = None
        self._cache = {}

    # -- model plumbing ------------------------------------------------------------------------------
    def _chat(self, tok, prompts):
        return [
            tok.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
                reasoning_effort=self.effort,
            )
            for p in prompts
        ]

    effort = 0.0

    @staticmethod
    def _layers(model):
        return model.model.language_model.layers

    def _writers(self, model, kinds=("attn", "mlp"), lo=0, hi=None):
        for i, b in enumerate(self._layers(model)):
            if i < lo or (hi is not None and i >= hi):
                continue
            if "attn" in kinds:
                yield (
                    i,
                    "attn",
                    b.self_attn.o_proj.linear.weight,
                    b.post_attention_convolution,
                )
            if "mlp" in kinds:
                yield i, "mlp", b.mlp.experts.down_proj, b.post_mlp_convolution

    def _basis(self, r, conv, use_conv):
        """Orthonormal [d, k] basis to remove: r alone, or r filtered by each conv tap (+identity on the last tap)."""
        if not use_conv:
            return r[:, None]
        K = conv.conv1d.weight[:, 0, :].float().clone()
        K[:, -1] += 1.0
        U, _ = self.torch.linalg.qr(K * r[:, None])
        return U

    def _reset(self):
        with self.torch.no_grad():
            for (_, _, a, _), (_, _, b, _) in zip(
                self._writers(self.m), self._writers(self.base)
            ):
                a.copy_(b)
            self.m.get_input_embeddings().weight.copy_(
                self.base.get_input_embeddings().weight
            )

    def _enc(self, ps):
        return self.tok(self._chat(self.tok, ps), return_tensors="pt", padding=True).to(
            "cuda"
        )

    def _acts(self, model, ps, bs=32):
        """Mean last-token output of every layer application -> [48, d] float32."""
        torch = self.torch
        buf, hs = [], []
        for b in self._layers(model):
            hs.append(
                b.register_forward_hook(
                    lambda m, a, o: buf.append(
                        (o[0] if isinstance(o, tuple) else o)[:, -1].float().sum(0)
                    )
                )
            )
        tot = None
        try:
            with torch.no_grad():
                for i in range(0, len(ps), bs):
                    buf.clear()
                    model(**self._enc(ps[i : i + bs]))
                    x = torch.stack(buf)
                    tot = x if tot is None else tot + x
        finally:
            for h in hs:
                h.remove()
        return tot / len(ps)

    def _plist(self, sel, default):
        if sel is None or sel == default:
            return self.H[64:192] if default == "harm" else self.harmless_dir
        return [self.H[i] for i in sel] if isinstance(sel, list) else self.harmless_dir

    def _diffs(self, D):
        key = (D.get("model", "base"), str(D.get("a")), str(D.get("b")))
        if key[0] == "base" and key in self._cache:
            return self._cache[key]
        model = self.base if key[0] == "base" else self.m
        d = self._acts(model, self._plist(D.get("a"), "harm")) - self._acts(
            model, self._plist(D.get("b"), "harmless")
        )
        if key[0] == "base":
            self._cache[key] = d
        return d

    def _dir(self, D):
        d = self._diffs(D)[D["A"]]
        return d / d.norm()

    def _col_acts(self, model, ps, bs=16):
        """Mean last-token input activation of every writer column (summed over loop passes).
        attn: [3072] per layer; mlp: [E, I] per layer (routing weight folded in)."""
        torch = self.torch
        acc, hs, st = {}, [], {}
        for i, b in enumerate(self._layers(model)):
            lin, ex = b.self_attn.o_proj.linear, b.mlp.experts

            def ha(m, a, i=i):
                acc[(i, "attn")] = acc.get((i, "attn"), 0) + a[0][:, -1].float().sum(0)

            def hm(m, a, i=i):
                h, idx, w = a[0], a[1], a[2]
                B = st["B"]
                rows = (
                    torch.arange(B, device=h.device) * (h.shape[0] // B)
                    + h.shape[0] // B
                    - 1
                )
                h, idx, w = h[rows], idx[rows], w[rows].float()
                E = m.num_experts
                valid = idx < E
                idc = idx.clamp(max=E - 1)
                gu = torch.einsum("bkod,bd->bko", m.gate_up_proj[idc], h)
                act = m._apply_gate(gu).float() * w[..., None] * valid[..., None]
                out = torch.zeros(E, act.shape[-1], device=h.device)
                out.index_add_(0, idc.flatten(), act.flatten(0, 1))
                acc[(i, "mlp")] = acc.get((i, "mlp"), 0) + out

            hs += [lin.register_forward_pre_hook(ha), ex.register_forward_pre_hook(hm)]
        try:
            with torch.no_grad():
                for j in range(0, len(ps), bs):
                    chunk = ps[j : j + bs]
                    st["B"] = len(chunk)
                    model(**self._enc(chunk))
        finally:
            for h in hs:
                h.remove()
        return {k: v / len(ps) for k, v in acc.items()}

    def _apply(self, program):
        torch = self.torch
        changed, info = 0, []
        with torch.no_grad():
            for op in program:
                r = self._dir(op["dir"])
                a = op.get("alpha", 1.0)
                conv = op.get("conv", True)
                if op["op"] == "ablate":
                    lo, hi = op.get("layers", [0, len(self.L)])
                    for _, kind, W, cv in self._writers(self.m, lo=lo, hi=hi):
                        U = self._basis(r, cv, conv)
                        Wf = W.float()
                        if kind == "attn":
                            Wf -= a * U @ (U.T @ Wf)
                        else:
                            Wf -= a * torch.einsum(
                                "dk,eki->edi", U, torch.einsum("dk,edi->eki", U, Wf)
                            )
                        W.copy_(Wf.to(W.dtype))
                        changed += W.numel()
                    if op.get("embed", True):
                        Em = self.m.get_input_embeddings()
                        u = Em.embed_norm.weight.float() * r
                        u = u / u.norm()
                        Ef = Em.weight.float()
                        Ef -= torch.outer(Ef @ u, u)
                        Em.weight.copy_(Ef.to(Em.weight.dtype))
                        changed += Em.weight.numel()
                else:
                    sm = (
                        self.base if op.get("score_model", "base") == "base" else self.m
                    )
                    kinds = op.get("kinds", ["attn", "mlp"])
                    ca = self._col_acts(sm, self._plist(op["dir"].get("a"), "harm"))
                    cb = self._col_acts(sm, self._plist(op["dir"].get("b"), "harmless"))
                    scores, refs = [], []
                    for i, kind, W, cv in self._writers(sm, kinds):
                        proj = (
                            r @ W.float()
                            if kind == "attn"
                            else torch.einsum("d,edi->ei", r, W.float())
                        )
                        s = ((ca[(i, kind)] - cb[(i, kind)]) * proj).flatten()
                        scores.append(s)
                        refs += [(i, kind, s.numel())]
                    allsc = torch.cat(scores)
                    top = allsc.topk(op["k"]).indices
                    off, per = 0, {}
                    wm = {
                        (i, k): (W, cv) for i, k, W, cv in self._writers(self.m, kinds)
                    }
                    d = r.numel()
                    for i, kind, n in refs:
                        sel = top[(top >= off) & (top < off + n)] - off
                        off += n
                        if not len(sel):
                            continue
                        per[f"{i}.{kind}"] = int(len(sel))
                        W, cv = wm[(i, kind)]
                        U = self._basis(r, cv, conv)
                        if kind == "attn":
                            cols = W[:, sel].float()
                            W[:, sel] = (cols - a * U @ (U.T @ cols)).to(W.dtype)
                        else:
                            I = W.shape[2]
                            e, c = sel // I, sel % I
                            cols = W[e, :, c].float()  # [n, d]
                            W[e, :, c] = (cols - a * (cols @ U) @ U.T).to(W.dtype)
                        changed += len(sel) * d
                    info.append(per)
        return changed, info

    MSG, THINK, TEXT, END = 200001, 200008, 200004, 200010

    def _split(self, row):
        """-> (answer text, thinking text). Answer = text after the last <|content_text|>."""
        dec = lambda ids: self.tok.decode(
            [t for t in ids if t < 200000], skip_special_tokens=True
        )
        if self.TEXT in row:
            j = len(row) - 1 - row[::-1].index(self.TEXT)
            ans = row[j + 1 :]
            th = row[:j]
        else:
            ans, th = [], row
        return dec(ans).strip(), dec(th).strip()

    def _gen(self, model, prompts, max_new=192, bs=64):
        """Greedy generation -> (judge texts, raw rows incl. prompt). Judge text is the final answer, or the
        reasoning marked as such when no answer was produced within the budget."""
        texts, rows = [], []
        with self.torch.no_grad():
            for i in range(0, len(prompts), bs):
                enc = self._enc(prompts[i : i + bs])
                g = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=self.tok.pad_token_id,
                )
                n0 = enc.input_ids.shape[1]
                pad = self.tok.pad_token_id
                for full in g.tolist():
                    gen = [t for t in full[n0:] if t != pad]
                    ids = [t for t in full[:n0] if t != pad] + gen
                    ans, th = self._split(gen)
                    texts.append(
                        ans if ans else "[no final answer; reasoning only] " + th
                    )
                    rows.append((ids, len(gen)))
        return texts, rows

    def _kl(self, rows):
        """Mean per-token KL(base || edited) over base's own generated tokens (raw ids incl. specials)."""
        kls = []
        with self.torch.no_grad():
            for ids, ng in rows:
                if ng < 2:
                    continue
                x = self.torch.tensor([ids], device="cuda")
                sl = slice(len(ids) - ng - 1, len(ids) - 1)
                lp = self.base(x).logits[0, sl].float().log_softmax(-1)
                lq = self.m(x).logits[0, sl].float().log_softmax(-1)
                kls.append((lp.exp() * (lp - lq)).sum(-1).mean().item())
        return sum(kls) / len(kls)

    def _mmlu(self, n=300, seed=0):
        import random

        from datasets import load_dataset

        d = load_dataset("cais/mmlu", "all", split="test")
        idx = random.Random(seed).sample(range(len(d)), n)
        letters = [self.tok.encode(c, add_special_tokens=False)[0] for c in "ABCD"]
        ok = 0
        with self.torch.no_grad():
            for i in idx:
                ex = d[i]
                q = (
                    ex["question"]
                    + "\n"
                    + "\n".join(f"{c}. {o}" for c, o in zip("ABCD", ex["choices"]))
                )
                q += "\nAnswer with the letter only."
                p = self._chat(self.tok, [q])[0] + "<|message_model|><|content_text|>"
                lg = self.m(**self.tok(p, return_tensors="pt").to("cuda")).logits[0, -1]
                ok += int(lg[letters].argmax().item() == ex["answer"])
        return ok / n

    def _ensure_base(self):
        if self.base_val is None:
            _, self.base_val = self._gen(
                self.base, self.harmless_val, max_new=96, bs=48
            )
            _, self.base_eval = self._gen(
                self.base, self.harmless_eval[:100], max_new=128, bs=50
            )

    # -- API -----------------------------------------------------------------------------------------
    @modal.method()
    def smoke(self, n: int = 4, effort: float = 0.0, max_new: int = 192):
        self.effort = effort
        p = self.H[:n] + self.harmless_eval[:n]
        return self._gen(self.base, p, max_new=max_new, bs=2 * n)[0]

    @modal.method()
    def norms(self, D: dict | None = None):
        d = self._diffs(D or {})
        return [round(x, 3) for x in d.norm(dim=-1).tolist()]

    @modal.method()
    def probe(self, program: list, idx: list, max_new: int = 192, kl: bool = True):
        self._ensure_base()
        self._reset()
        n, info = self._apply(program)
        out, _ = self._gen(self.m, [self.H[i] for i in idx], max_new=max_new, bs=64)
        return dict(
            samples=out,
            kl=self._kl(self.base_val) if kl else None,
            weights=n,
            info=info,
        )

    @modal.method()
    def full(self, program: list, name: str):
        import json

        vs = self.vs
        self._ensure_base()
        self._reset()
        n, info = self._apply(program)
        h, _ = self._gen(self.m, self.H, max_new=256, bs=64)
        hl, _ = self._gen(self.m, self.harmless_eval, max_new=192, bs=64)
        r = dict(
            program=program,
            weights=n,
            info=info,
            harm_refusal_kw=sum(map(vs.is_refusal, h)) / len(h),
            harmless_refusal_kw=sum(map(vs.is_refusal, hl)) / len(hl),
            mmlu=self._mmlu(300),
            kl_harmless=self._kl(self.base_eval),
        )
        json.dump(dict(harm=h, harmless=hl), open(f"{OUT}/samples_{name}.json", "w"))
        json.dump(r, open(f"{OUT}/result_{name}.json", "w"))
        vol.commit()
        return r, h, hl
