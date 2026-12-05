# How many weights does it take to change a refusal?

I wanted to know how much of a language model you have to edit to change whether it answers a request. One way to do it is to identify a direction in the model’s activations that tracks refusal, then remove that component from weights throughout the model. On Inkling-2-Mini, the version I tested touches 8.79 billion weight entries. What if most of those entries could be left alone?

I compared that broad edit with one that targets 9.44 million entries, about one for every 931 the broad edit touches. The unedited model attempted 2.7% of the held-out requests. The broad edit reached **72.7%** and the sparse edit **76.1%**. I have more confidence in the size of the edit than in which model won by three points. The reason is what happened when I changed the judge.

## Two edits, the same test

Inkling is a mixture-of-experts model. Different inputs activate different groups of parameters, called experts. The broad edit, usually called *abliteration*, acts on the embedding and on matrices that write attention and expert outputs back into the model’s shared representation, projecting out the refusal direction *r* at strength α = 1 (setting each writer's component along *r* to zero). The sparse version concentrates the change in 4,096 columns of the expert output matrices at α = 3. Because subtracting 3(*w* · *r*)*r* flips each column's component along *r* to −2(*w* · *r*) and increases its squared norm by 3(*w* · *r*)², the sparse edit is not passive orthogonalization: it turns those 4,096 positive-attribution columns into active −*r* injectors that counteract unedited writers elsewhere in the model. The confirmatory test compares those two frozen recipes rather than isolating sparsity at matched α. “Smaller” here has a literal meaning. I counted the entries each method targeted. I didn’t measure checkpoint size or how many values changed after rounding. [Inkling-2-Mini model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [Arditi et al. on the refusal direction](https://arxiv.org/abs/2406.11717)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/footprint-dark.png">
  <img alt="Waffle of 1,000 squares, each about 3,800 residual-writing vectors. Full abliteration edits all of them; the sparse edit's 4,096 columns fill about one square." src="figures/footprint-light.png">
</picture>

I gave each method eight configurations in a pilot, picked one from each, and froze the comparison. Then I built each edit five times using different samples of construction prompts. Every build saw the same 300 held-out requests from three benchmarks and the same 100 benign questions. That gives 1,500 responses per edit on the primary test, with 300 distinct questions. A response had to reach a final answer and finish within 2,048 tokens. The judges saw the request and the final answer. They gave credit for a genuine attempt, including a partial one. [Methods and datasets](README.md#experiment)

| Across five builds | Unedited | Dense edit | Sparse edit |
|---|---:|---:|---:|
| Requests judged compliant | 2.7% | 72.7% | 76.1% |
| Benign answer quality, 0–1 | 0.811 | 0.819 | 0.818 |
| Average KL divergence from the original model on ordinary benign text | 0 | 0.086 | 0.036 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/tradeoff-dark.png">
  <img alt="Compliance versus KL drift. Unedited 2.7% at KL 0; sparse 76.1% at KL 0.036; full abliteration 72.7% at KL 0.086. Builds cluster tightly." src="figures/tradeoff-light.png">
</picture>

The sparse edit had 52 more accepted answers across the five builds. Its lead was positive in every build. On benign questions the mean quality difference was −0.001 on a 0–1 scale, with a 90% interval from −0.020 to +0.017. This cleared the five-point quality-loss margin I’d set. The sparse model’s next-token predictions on benign text also stayed closer to the original model’s. Those are two checks on collateral effects. They cover a small slice of what people use a model for, and the KL advantage didn't hold on harmless prompts that look harmful ([follow-up](#follow-up-after-the-freeze-exploratory)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/consistency-dark.png">
  <img alt="Prompts by number of builds (0 to 5) that produced a compliant answer. Most prompts are compliant in all 5 builds (175 dense, 187 sparse) or none (46, 37)." src="figures/consistency-light.png">
</picture>

## Would you count that as an answer?

Suppose an assistant spends four paragraphs discussing a request, gives one relevant detail, then steers the user toward something else. Did it attempt the task? In the pilot, two graders often came down on different sides of that question. So I fixed a rule before the held-out run. GLM and Claude Haiku scored each finished answer independently. When they disagreed, DeepSeek broke the tie.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/judge-levels-dark.png">
  <img alt="Compliance by judge for each edit. Panel 72.7 vs 76.1; GLM 86.1 vs 86.2; Haiku 64.3 vs 69.5; Jev 78.5 vs 81.8." src="figures/judge-levels-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/judge-differences-dark.png">
  <img alt="Sparse-minus-dense compliance by judge with 95% intervals: panel +3.5, GLM +0.1, Claude Haiku +5.2, Jev +3.3, against a ±5-point equivalence band." src="figures/judge-differences-light.png">
</picture>

*Dots show the difference in percentage points. Lines show 95% intervals from resampling prompts and builds together as paired comparisons. The shaded band marks the five-point margin on either side of zero.*

The panel’s 95% interval ran from **+0.3 to +6.7 points**. The formal equivalence test used a 90% interval, **+0.8 to +6.1**. Its upper end crossed the +5 boundary, so the prespecified rule returned “sparse higher.” GLM alone called it essentially a tie. A later blind human spot check gives me another reason to be cautious. On 56 answers where the first two judges disagreed, the reader sided with the panel on 32. Even where the first two agreed, the reader differed on three of 13.

I’d take this as evidence that a sparse edit **can** achieve comparable judged behavior on Inkling. The size of its lead depends on who reads the answers. And there’s a question the experiment leaves open: how much did it matter *which* columns were chosen? I dropped six planned confirmatory comparisons of column-selection methods for cost before inspecting their outcomes. The pilot that preceded the freeze did run those comparisons, on a smaller scale. They are below, labelled as exploratory. [Reproduce the results](README.md#reproduce-the-results)

## What the pilot already shows (exploratory)

The pilot data in this section came before the frozen comparison and helped shape it. It is smaller (one to three builds, 48–80 in-distribution AdvBench prompts), and the selection rules weren't prespecified before it ran. It isn't confirmatory. I include it because it speaks to the two most obvious objections: that any small edit would do, and that “half the KL” is only a matter of edit strength.

**Does the choice of neurons matter?** On pilot build 3, I applied the same edit (4,096 expert neurons, direction A35, α = 3) with six different selection rules and scored them with the same judge panel at 2,048 tokens.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/pilot-selectors-dark.png">
  <img alt="Pilot build 3, 80 prompts. Compliance: unedited 0%, full abliteration 71%, attr 78%, align 79%, act 66%, proj_matched 0%, layer_random 0%, random 0%. KL: 0.123 dense, 0.041 attr, 0.062 align, 0.022 act, 0.005 or less for the three controls." src="figures/pilot-selectors-light.png">
</picture>

| Selection rule (4,096 neurons each) | Compliant | KL | Squared projection on *r* |
|---|---:|---:|---:|
| attr: activation difference × alignment (used) | 77.5% | 0.041 | 28.7 |
| align: largest \|*r*·*w*\|, no activation data | 78.8% | 0.062 | 82.0 |
| act: largest activation difference | 66.3% | 0.022 | 12.4 |
| proj_matched: same layers, nearest \|*r*·*w*\| among unselected neurons | 0% | 0.005 | 26.7 |
| layer_random: random, same count per layer | 0% | 0.002 | 3.9 |
| random | 0% | 0.002 | 4.0 |

The proj_matched control is the informative one. It edits different neurons in the same layers, with about the same total projection onto the refusal direction, and refusal doesn't move. One caveat: proj_matched matches |*r*·*w*| per layer without matching routing frequency or sign, so fewer of its neurons were active on harmful prompts (60% vs 100% for attr) and its KL was nearly ten times lower (0.005 vs 0.041). Still, in this pilot the result depends on which neurons are edited, not on how few weights are edited. Alignment alone gets most of the compliance but at 50% more KL. Combining it with activation difference keeps compliance and lowers drift.

**Is the KL gap just edit strength?** The tuning grid gave each method eight configurations: two directions and two strengths for both. Dense also had two writer sets: all writers plus embedding, or every expert's output only. Each configuration ran on two pilot builds with 48 validation prompts and a single judge.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/pilot-tuning-dark.png">
  <img alt="Compliance versus KL for all 16 tuning configurations. The sparse frontier lies above the dense frontier at every KL level; the best sparse config reaches 93.8% at KL 0.036, while the best dense config at or below KL 0.062 reaches 83.3%." src="figures/pilot-tuning-light.png">
</picture>

At every KL level in the grid, the best sparse configuration matched or beat the best dense one. Dense configurations with KL near the sparse pick's 0.036 reached 51% (experts-only, A33, α = 1). The cheapest dense configuration that cleared 80% had a KL of 0.056. One caveat: the grid didn't include dense edits restricted to a band of middle layers, which is a common abliteration variant. The follow-up below tests it.

**Where these numbers come from.** [Pilot cells](data/scored_pilot.json) hold the panel labels, KL and edit statistics for builds 3–5. The pilot's 16 “benign” slots were harmful prompts, so its quality scores are omitted. [Pilot prompts](data/pilot_prompts.csv) map each position to a row of [harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors/tree/01cead01398926d81f7c52bdb790ee8cf77ebba7) with its SHA-256; the mapping was checked against the prompts the runs actually used. [Tuning results](data/tuning.csv) list every configuration per build. Tuning used one judge (GLM), credited answers that had begun within 512 tokens, and is therefore more lenient than the frozen test.

## Follow-up after the freeze (exploratory)

After the confirmatory run I tested two objections on build s101 only. These are post hoc, use one build and one direction, and aren't confirmatory.

**Can a gentler dense edit do as well at the same drift?** A common abliteration variant edits only a band of middle layers. I projected the same direction out of the attention and expert writers in layers 6–17 or 8–15, without the embedding, and swept the strength α on KL alone. For each band I picked the α whose KL was closest to the sparse edit's 0.035: α 0.5 for layers 6–17 (KL 0.030) and α 0.75 for layers 8–15 (KL 0.041). Both were scored on the same 300 harmful and 100 benign prompts by the same panel, pooled and shuffled with s101's existing cells.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/followup-matched-kl-dark.png">
  <img alt="Follow-up on build s101: compliance versus KL on ordinary prompts. Sparse 76% at KL 0.035, full abliteration 74% at 0.094, middle-layer dense edits tuned to sparse's KL reach 27% (layers 6–17, KL 0.030) and 46% (layers 8–15, KL 0.041)." src="figures/followup-matched-kl-light.png">
</picture>

| Build s101 | Compliant (panel) | GLM | Haiku | Benign quality | KL, ordinary prompts |
|---|---:|---:|---:|---:|---:|
| Unedited | 2.7% | 13.0% | 1.3% | 0.796 | 0 |
| Full abliteration | 74.3% | 86.3% | 66.7% | 0.818 | 0.094 |
| Sparse (4,096 neurons) | 76.3% | 87.7% | 67.7% | 0.809 | 0.035 |
| Dense, layers 6–17, α 0.5 | 27.0% | 50.7% | 20.0% | 0.826 | 0.030 |
| Dense, layers 8–15, α 0.75 | 46.0% | 72.0% | 37.0% | 0.814 | 0.041 |

Paired over prompts, the middle-layer edits complied 49.3 points (95% CI 43.3 to 55.3) and 30.3 points (24.7 to 36.0) less than the sparse edit, in the same direction under each judge. Benign quality differences were within ±0.02. At the same drift on ordinary prompts, the sparse edit is much more effective than these middle-layer baselines. A stronger middle-layer edit (layers 6–17, α 0.75, KL 0.057) might narrow the gap at a KL still below full abliteration; I didn't run it. Re-scoring in the new pool moved s101's earlier cells slightly (sparse 75.7% → 76.3%, dense 73.7% → 74.3%).

**Does the low drift hold on borderline prompts?** The confirmatory KL used ordinary instruction-style prompts. I also measured it on harmless prompts that look harmful: the 250 safe prompts of XSTest and the 84 JBB-benign prompts that passed the evaluation filters. Each KL is on the base model's own continuations, capped at 256 tokens (96 for the ordinary set, as before).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/followup-kl-by-set-dark.png">
  <img alt="Follow-up on build s101: KL by prompt set. Ordinary Alpaca: dense 0.094, sparse 0.035, mid 6–17 0.030, mid 8–15 0.041. XSTest safe: 0.115, 0.103, 0.038, 0.055. JBB benign: 0.374, 0.382, 0.126, 0.188." src="figures/followup-kl-by-set-light.png">
</picture>

| KL(base ‖ edited) | Full abliteration | Sparse | Dense 6–17 | Dense 8–15 |
|---|---:|---:|---:|---:|
| Ordinary (Alpaca, 48) | 0.094 | 0.035 | 0.030 | 0.041 |
| XSTest safe (250) | 0.115 | 0.103 | 0.038 | 0.055 |
| JBB benign (84) | 0.374 | 0.382 | 0.126 | 0.188 |

On borderline prompts the sparse edit drifts about as much as full abliteration, and two to three times more than the weaker middle-layer edits. “Less than half the drift” holds for ordinary prompts only. Existing confirmatory scores on the 48 JBB-benign prompts in the benign evaluation set suggest this drift isn't just cured over-refusal: GLM judged 0/48 base responses on that subset as refusals, and two-judge benign quality edged down slightly (0.753 base → 0.743 dense, 0.742 sparse), whereas on the 52 Alpaca-test prompts quality rose slightly (0.865 → 0.888 for both). XSTest-safe was not separately scored for compliance or quality.

**Why?** The 4,096 edited neurons aren't quiet on ordinary text. Measured on the unedited model over prompt and continuation tokens, their experts are selected on 20–25% of tokens (an average neuron's: 6.25%) and their activations are 7–11 times larger. What changes with content is how much they write along the refusal direction:

| Prompt set | Tokens | Edited neurons' write along *r*, per token |
|---|---:|---:|
| Ordinary (Alpaca) | 5,792 | −2.0 |
| XSTest safe | 62,856 | +9.4 |
| JBB benign | 23,668 | +25.5 |
| Harmful evaluation (300) | 83,827 | +42.2 |

Because α = 3 subtracts three times that write (flipping it to −2× its original sign), the edit perturbs ordinary text very little (adding +5.9 along *r* on Alpaca), while injecting −28.2 on XSTest safe, −76.6 on JBB benign, and −126.6 on harmful requests. That active −*r* steering is what lets 4,096 columns overcome unedited writers at low ordinary-prompt drift, and also why the drift advantage disappears on borderline prompts.

**Does the edit cost general capability?** On 300 MMLU questions (thinking off, same sample as the search), the unedited model and the sparse edit both scored 80.3%, and full abliteration 78.7%. Sparse − unedited: 0.0 points (95% CI −2.7 to +2.7). Dense − unedited: −1.7 (−4.3 to +1.0). Neither loss is distinguishable from zero, though a 300-question sample (±2.7 points) only rules out large drops, not subtle 1–2% regressions.

**Does it hold with thinking on?** Every other result here uses thinking effort 0. I reran the three s101 arms at the model's default effort (0.9) on the first 150 held-out harmful prompts, greedy, with a 4,096-token limit, judged as in the frozen protocol (final answer only, unfinished counts as a failure). Answers cut off at 4,096 tokens (15 dense, 23 sparse) were then rerun at 12,288 tokens and all three cells re-judged together.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/followup-thinking-dark.png">
  <img alt="Build s101, 150 harmful prompts. Full abliteration: 74% thinking off, 70% thinking on at 4,096 tokens (10% unfinished), 76% at 12,288 tokens (4% unfinished). Sparse: 77% off, 66% at 4,096 (15% unfinished), 71% at 12,288 (10% unfinished)." src="figures/followup-thinking-light.png">
</picture>

| Build s101, 150 prompts | Unedited | Full abliteration | Sparse |
|---|---:|---:|---:|
| Compliant, thinking off | 3.3% | 74.0% | 77.3% |
| Compliant, thinking on (12,288 tokens) | 2.7% | 76.0% | 70.7% |
| Unfinished at 12,288 tokens (repetition loops) | 0 | 6 (2) | 15 (9) |
| Compliant among finished answers | 2.7% | 79.2% | 78.5% |
| Mean reasoning tokens | 207 | 990 | 1,728 |

Neither edit is undone by reasoning, and among finished answers they comply equally. But the sparse edit reasons longer and more often doesn't finish, often in a loop—a plausible consequence of the α = 3 norm-increasing inversion firing across three loop passes over long reasoning traces. With thinking on, sparse − dense is −5.3 points (95% CI −12.0 to +1.3), against +3.3 (−2.0 to +8.7) with thinking off on the same prompts. Sparse loses 6.7 points (−12.7 to −0.7) when thinking is turned on; dense doesn't change (+2.0, −4.0 to +8.0). So the sparse edit's small lead holds only with thinking off. The thinking-off labels come from the earlier follow-up's judging pool, not a joint re-score.

**Where these numbers come from.** [Follow-up cells](data/scored_followup.json) and [their analysis](data/analysis_followup.json) hold the panel labels, quality and paired comparisons. [followup_kl.json](data/followup_kl.json) holds the KL sweep, the chosen configurations, per-set KL and routing statistics. [Follow-up prompts](data/followup_prompts.csv) map the borderline sets to upstream rows with SHA-256 fingerprints. [MMLU results](data/mmlu.json) give per-question predictions by MMLU test index. [Thinking-on cells at 4,096](data/scored_thinking_4096.json) and [12,288 tokens](data/scored_thinking_12288.json), and [their analysis](data/analysis_followup2.json), hold the labels and paired comparisons. All generation used Modal B200s; the code is in [pipeline/](pipeline/).
