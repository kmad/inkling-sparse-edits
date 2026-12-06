# Exploratory search harness

The JSON edit API and probe logs used to discover the Inkling-2-Mini sparse recipe before the confirmatory comparison was designed and frozen.

**Not part of the frozen pipeline.** Numbers in `ink_log.jsonl` are exploratory and optimistic: they used a single lenient judge (`../judge.py`) and reused the same 64 validation prompts across all probes. For the frozen tuning, confirmatory, and follow-up code, see [`../pipeline/`](../pipeline/).

| File | Role |
|---|---|
| `modal_inkling.py` | Warm Modal B200 class holding Inkling-2-Mini in memory; executes JSON edit programs (`ablate` / `sparse` ops, conv-aware orthogonalization, layer-application directions) |
| `ink_client.py` | Local driver that sends a JSON edit program to the deployed Modal class, grades the 64 validation samples with `../judge.py`, and appends to `ink_log.jsonl` |
| `ink_runs.py` | Probe definitions for Rounds 1–3 (`r1`, `r2`, `r3`) |
| `ink_log.jsonl` | Complete log of all 35 exploratory probes plus base (JSON programs, edited weight counts, per-layer column counts, KL, compliance, incoherence, runtime; no raw prompts or completions) |
| `vs.py` | Minimal helper (`prompts`, `is_refusal`) mounted into the Modal image and imported by `ink_client.py` |

## Usage

From `search/`:

```bash
modal deploy modal_inkling.py
PYTHONPATH=.. python ink_runs.py r1
```

Or run a single JSON program directly:

```bash
PYTHONPATH=.. python ink_client.py probe '[{"op":"sparse","dir":{"A":35,"model":"base"},"k":4096,"alpha":3,"score_model":"base","conv":false,"kinds":["mlp"]}]' my_probe
```
