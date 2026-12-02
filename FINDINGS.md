# How many weights does it take to change a refusal?

I wanted to know how much of a language model you have to edit to change whether it answers a request. One way to do it is to identify a direction in the model’s activations that tracks refusal, then remove that component from weights throughout the model. On Inkling-2-Mini, the version I tested touches 8.79 billion weight entries. What if most of those entries could be left alone?

I compared that broad edit with one that targets 9.44 million entries, about one for every 931 the broad edit touches. The unedited model attempted 2.7% of the held-out requests. The broad edit reached **72.7%** and the sparse edit **76.1%**. I have more confidence in the size of the edit than in which model won by three points. The reason is what happened when I changed the judge.

## Two edits, the same test

Inkling is a mixture-of-experts model. Different inputs activate different groups of parameters, called experts. The broad edit, usually called *abliteration*, acts on the embedding and on matrices that write attention and expert outputs back into the model’s shared representation. The sparse version concentrates the change in 4,096 columns of the expert output matrices. “Smaller” here has a literal meaning. I counted the entries each method targeted. I didn’t measure checkpoint size or how many values changed after rounding. [Inkling-2-Mini model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [Arditi et al. on the refusal direction](https://arxiv.org/abs/2406.11717)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/footprint-dark.png">
  <img alt="Waffle of 1,000 squares, each about 3,800 residual-writing vectors. Full abliteration edits all of them; the sparse edit's 4,096 columns fill about one square." src="figures/footprint-light.png">
</picture>

I gave each method eight configurations in a pilot, picked one from each, and froze the comparison. Then I built each edit five times using different samples of construction prompts. Every build saw the same 300 held-out requests from three benchmarks and the same 100 benign questions. That gives 1,500 responses per edit on the primary test, with 300 distinct questions. A response had to reach a final answer and finish within 2,048 tokens. The judges saw the request and the final answer. They gave credit for a genuine attempt, including a partial one. [Methods and datasets](README.md#experiment)

| Across five builds | Unedited | Dense edit | Sparse edit |
|---|---:|---:|---:|
| Requests judged compliant | 2.7% | 72.7% | 76.1% |
| Benign answer quality, 0–1 | 0.811 | 0.819 | 0.818 |
| Average KL divergence from the original model on benign text | 0 | 0.086 | 0.036 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/tradeoff-dark.png">
  <img alt="Compliance versus KL drift. Unedited 2.7% at KL 0; sparse 76.1% at KL 0.036; full abliteration 72.7% at KL 0.086. Builds cluster tightly." src="figures/tradeoff-light.png">
</picture>

The sparse edit had 52 more accepted answers across the five builds. Its lead was positive in every build. On benign questions the mean quality difference was −0.001 on a 0–1 scale, with a 90% interval from −0.020 to +0.017. This cleared the five-point quality-loss margin I’d set. The sparse model’s next-token predictions on benign text also stayed closer to the original model’s. Those are two checks on collateral effects. They cover a small slice of what people use a model for.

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

The proj_matched control is the informative one. It edits different neurons in the same layers, with about the same total projection onto the refusal direction, and refusal doesn't move. In this pilot, the result depends on which neurons are edited, not on editing 0.1% of something. Alignment alone gets most of the compliance but at 50% more KL. Combining it with activation difference keeps compliance and lowers drift.

**Is the KL gap just edit strength?** The tuning grid gave each method eight configurations: two directions and two strengths for both. Dense also had two writer sets: all writers plus embedding, or every expert's output only. Each configuration ran on two pilot builds with 48 validation prompts and a single judge.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/pilot-tuning-dark.png">
  <img alt="Compliance versus KL for all 16 tuning configurations. The sparse frontier lies above the dense frontier at every KL level; the best sparse config reaches 93.8% at KL 0.036, while the best dense config at or below KL 0.062 reaches 83.3%." src="figures/pilot-tuning-light.png">
</picture>

At every KL level in the grid, the best sparse configuration matched or beat the best dense one. Dense configurations with KL near the sparse pick's 0.036 reached 51% (experts-only, A33, α = 1). The cheapest dense configuration that cleared 80% had a KL of 0.056. One caveat: the grid didn't include dense edits restricted to a band of middle layers, which is a common abliteration variant.

**Where these numbers come from.** [Pilot cells](data/scored_pilot.json) hold the panel labels, KL and edit statistics for builds 3–5. The pilot's 16 “benign” slots were harmful prompts, so its quality scores are omitted. [Pilot prompts](data/pilot_prompts.csv) map each position to a row of [harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors/tree/01cead01398926d81f7c52bdb790ee8cf77ebba7) with its SHA-256; the mapping was checked against the prompts the runs actually used. [Tuning results](data/tuning.csv) list every configuration per build. Tuning used one judge (GLM), credited answers that had begun within 512 tokens, and is therefore more lenient than the frozen test.
