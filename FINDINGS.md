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

I’d take this as evidence that a sparse edit **can** achieve comparable judged behavior on Inkling. The size of its lead depends on who reads the answers. And there’s a question the experiment leaves open: how much did it matter *which* columns were chosen? I dropped six planned comparisons of column-selection methods for cost before inspecting their outcomes. The main comparison ran to completion. It tells me how little of this model the successful edit touched. It leaves the explanation for why those particular columns worked to a future experiment. [Reproduce the results](README.md#reproduce-the-results)
