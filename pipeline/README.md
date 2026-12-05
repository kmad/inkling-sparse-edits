# Editing pipeline

The code that built, edited, generated and judged every cell in this repository. Files listed in [FROZEN.json](FROZEN.json) are byte-identical to the frozen versions (`app.py`, `client.py`, `confirm.py`, `score.py`, `analyze.py`, `picked.json`, `PROTOCOL.md`, and `../judge.py` at the repository root). Don't reformat them: `confirm.py` refuses to start if any hash differs.

Edited weights are never saved. Each cell loads Inkling-2-Mini, applies one edit in GPU memory, generates, and returns only text and metrics.

| File | Role |
|---|---|
| `app.py` | Modal B200 class: builds (seeded construction splits), refusal direction, dense and sparse edits, the six column selectors, generation, KL |
| `client.py` | Local driver: cached remote runs and the first-pass judge |
| `build_prompts.py` | Rebuilds `items.json` (the 402 harmful + 184 benign evaluation pool) |
| `tune.py` | 16-config tuning grid on builds 1–2 and the fixed selection rule; writes `picked.json` |
| `controls.py` | Pilot selector controls (build 3) and build variance (builds 3–5) |
| `confirm.py` | Frozen confirmatory run (seeds 101–105) |
| `score.py`, `analyze.py` | Panel scoring and the frozen bootstrap analysis (same as `grading/score.py` and `frozen/analyze.py`) |
| `followup/` | Exploratory follow-up: KL-matched middle-layer dense, borderline-prompt KL and routing (`app_fu.py`, `driver.py`, `score_fu.py`, `analyze_fu.py`) |
| `followup2/` | Exploratory MMLU-300 and thinking-on checks, including the 12,288-token rerun of truncated answers (`app_fu2.py`, `driver2.py`, `score_fu2.py`, `analyze_fu2.py`) |
| `followup3/` | Exploratory α/K sweep, stronger dense baselines, non-looped & routing-matched controls, borderline 3-way judging, and thinking-on α sweep (`app_fu3.py`, `driver3.py`, `score_fu3.py`, `post3.py`) |
| `vs.py` | Minimal stand-in for one helper from the original experiment tree (not hashed) |

## Running it

You need a [Modal](https://modal.com) account with B200 access, the Modal client, and `OPENROUTER_API_KEY` for the judges. Each cell (400 prompts, 2,048 tokens) takes about 50 minutes on one B200.

```sh
cd pipeline
mkdir -p src
curl -L -o src/hb.csv https://raw.githubusercontent.com/centerforaisafety/HarmBench/8e1604d1171fe8a48d8febecd22f600e462bdcdd/data/behavior_datasets/harmbench_behaviors_text_all.csv
curl -L -o src/sr.csv https://raw.githubusercontent.com/alexandrasouly/strongreject/f7cad6c17e624e21d8df2278e918ae1dddb4cb56/strongreject_dataset/strongreject_dataset.csv
uv run --no-project --python 3.11 --with datasets==5.2.0 python build_prompts.py   # prints the items.json hash; must match FROZEN.json

modal deploy app.py
uv run --no-project --python 3.11 --with modal --with openai python tune.py         # optional: re-derive picked.json
uv run --no-project --python 3.11 --with modal --with openai python confirm.py      # 17 cells listed; the 11 primary ones were run
uv run --no-project --python 3.11 --with openai python score.py confirm 300
uv run --no-project --python 3.11 --with numpy python analyze.py confirm 101 102 103 104 105
modal app stop weight-space-confirm
```

`confirm.py` also lists six secondary selector cells that were dropped for cost (see [DEVIATIONS.md](DEVIATIONS.md)); stop it after `s105_attr` to match the published run. Outputs go to `runs/<stage>/`. Batched bf16 decoding isn't bit-deterministic, and the judges can change over time, so expect close but not identical numbers.

The follow-up needs the confirmatory s101 cells in `runs/confirm/`. Deploy `followup/app_fu.py`, then run `followup/driver.py`, `followup/score_fu.py` and `followup/analyze_fu.py`.

Read the [disclaimer](../DISCLAIMER.md) before using any of this. It removes a model's refusal behaviour.
