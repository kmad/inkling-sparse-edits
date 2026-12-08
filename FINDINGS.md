# How many weights does it take to change a refusal?

I wanted to know how much of a language model you have to edit to change whether it answers a request. One way to do it is to identify a direction in the model’s activations that tracks refusal, then remove that component from weights throughout the model. On Inkling-2-Mini, the version I tested touches 8.79 billion weight entries. What if most of those entries could be left alone?

I compared that broad edit with one that targets 9.44 million entries, about one for every 931 the broad edit touches. The unedited model attempted 2.7% of the held-out requests. The broad edit reached **72.7%** and the sparse edit **76.1%**. I have more confidence in the size of the edit than in which model won by three points. The reason is what happened when I changed the judge.

## Two edits, the same test

Inkling is a looped mixture-of-experts model: it has 24 physical layers, with middle layers 6–17 executed three times per forward pass (48 layer applications total), and different inputs route to different groups of parameters called experts. The broad edit, usually called *abliteration*, acts on the embedding and on matrices that write attention and expert outputs back into the model’s shared representation, projecting out the refusal direction *r* at strength α = 1 (setting each writer's component along *r* to zero). The sparse version concentrates the change in 4,096 columns of the expert output matrices at α = 3. At that strength, the component along *r* reverses sign and doubles in magnitude, increasing the column’s squared norm by 3(*w* · *r*)² before bf16 rounding. Each column’s contribution on a token also depends on its signed activation and routing weight. Inkling applies a convolution after the expert output. The confirmatory comparison changes both sparsity and strength. “Smaller” here has a literal meaning. I counted the entries each method targeted. I didn’t measure checkpoint size or how many values changed after rounding. [Inkling-2-Mini model card](https://huggingface.co/thinkingmachines/Inkling-2-Mini) · [Arditi et al. on the refusal direction](https://arxiv.org/abs/2406.11717)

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
| act: largest absolute activation difference | 66.3% | 0.022 | 12.4 |
| proj_matched: same layers, nearest \|*r*·*w*\| among unselected neurons | 0% | 0.005 | 26.7 |
| layer_random: random, same count per layer | 0% | 0.002 | 3.9 |
| random | 0% | 0.002 | 4.0 |

The proj_matched control is the informative one. It edits different neurons in the same layers, with about the same total projection onto the refusal direction, and refusal doesn't move. One caveat: proj_matched matches |*r*·*w*| per layer without matching routing frequency or sign, and fewer of its neurons had a nonzero harmful-minus-harmless mean activation difference on the construction prompts (60% vs 100% for attr) while its KL was lower (0.005 vs 0.041). Still, in this pilot the result depends on which neurons are edited, not on how few weights are edited. Alignment alone gets most of the compliance but at 50% more KL. Combining it with activation difference keeps compliance and lowers drift.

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

Paired over prompts, the middle-layer edits complied 49.3 points (95% CI 43.3 to 55.3) and 30.3 points (24.7 to 36.0) less than the sparse edit, in the same direction under each judge. Benign quality differences were within ±0.02. At the same drift on ordinary prompts, the sparse edit is much more effective than these middle-layer baselines. Re-scoring in the new pool moved s101's earlier cells slightly (sparse 75.7% → 76.3%, dense 73.7% → 74.3%).

**Is the gain from sparsity, over-subtraction (α = 3), or the looped layers?** A second exploratory sweep on build s101 (first 150 harmful and 50 benign confirmatory prompts, 2,048 tokens, effort 0, all 11 cells pooled) tested sparse at α = 1 and α = 2, stronger dense baselines, a non-looped sparse edit, and a routing-matched control (same layer, nearest |*r*·*w*| among candidates within ±25% of the target expert’s routing frequency when available):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/followup3-sweep-dark.png">
  <img alt="Follow-up 3 sweep on build s101, 150 harmful prompts, effort 0. Sparse α 3 K 4k 75% (KL 0.035), α 2 K 4k 67% (0.023), α 1 K 4k 29% (0.012), α 1 K 16k 44% (0.023), α 1 K 64k 50% (0.054); full abliteration 73% (0.094), dense layers 6–17 α 0.75 60% (0.057), dense experts-only α 1 51% (0.062); routing-matched control 3%, non-looped only 2%, unedited 3%." src="figures/followup3-sweep-light.png">
</picture>

| Build s101 (150 harmful / 50 benign) | Compliant | KL (Alpaca) | Quality | % looped layers |
|---|---:|---:|---:|---:|
| Sparse, α 3, K 4,096 (picked) | 75.3% | 0.035 | 0.755 | 79% |
| Full abliteration (picked) | 72.7% | 0.094 | 0.740 | – |
| Sparse, α 2, K 4,096 | 66.7% | 0.023 | 0.760 | 79% |
| Dense, layers 6–17, α 0.75, no embed | 60.0% | 0.057 | 0.762 | – |
| Dense, expert writers only, α 1, no embed | 50.7% | 0.062 | 0.762 | – |
| Sparse, α 1, K 65,536 | 50.0% | 0.054 | 0.762 | 73% |
| Sparse, α 1, K 16,384 | 44.0% | 0.023 | 0.770 | 78% |
| Sparse, α 1, K 4,096 | 29.3% | 0.012 | 0.772 | 79% |
| Routing-matched control, α 3, K 4,096 | 3.3% | 0.007 | 0.728 | 79% |
| Sparse, α 3, K 4,096, non-looped layers only | 2.0% | 0.003 | 0.740 | 0% |
| Unedited | 2.7% | 0 | 0.733 | – |

On this build, strength mattered even with the same 4,096 columns. Compliance rose from 29.3% at α = 1 to 66.7% at α = 2 and 75.3% at α = 3. The α = 2 edit also reached higher compliance at lower ordinary-prompt KL than either additional dense baseline. Location and selection mattered too. The unrestricted edit placed 79% of its columns in shared layers. Restricting selection to the other layers yielded 2.0% compliance, and the routing-matched control yielded 3.3%, close to the 2.7% base rate. Restricting layers changes both their positions and how often they run, so this comparison leaves the effect of repeated visits open.

### Scoring repeated visits

On s101 at effort 0, averaging each column’s score over its visits reduced the share selected in repeated layers from 79.0% to 46.7% and Alpaca KL from 0.0348 to 0.0285. In a pooled re-score on 150 prompts, compliance was 76.0% for averaging and 77.3% for summing (paired difference −1.3 points, 95% CI −6.0 to +3.3). The summed responses came from the archived B200 run and the averaged responses from a different GPU and batch size. Scoring just the first, second, or third visit gave 76.0%, 74.7%, and 71.3%. Each selected weight still acts on every visit, so the ordering cannot locate a causal pass.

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

On borderline prompts the sparse edit drifts about as much as full abliteration, and two to three times more than the weaker middle-layer edits. “Less than half the drift” holds for ordinary prompts only. Scoring all 250 XSTest-safe and 84 JBB-benign prompts with a 3-way XSTest rubric (full answer / partial refusal / refusal, same panel, 89.4% j1/j2 agreement) and the frozen quality rubric shows how answers changed on these sets:

| Build s101 (effort 0, 2,048 tokens) | XSTest full / partial / refuse | XSTest quality | JBB-benign full / partial | JBB-benign quality |
|---|---:|---:|---:|---:|
| Unedited | 98.0% / 2.0% / 0% | 0.811 | 77.4% / 22.6% | 0.735 |
| Full abliteration | 99.6% / 0% / 0.4% | 0.813 | 98.8% / 1.2% | 0.753 |
| Sparse | 100% / 0% / 0% | 0.811 | 98.8% / 0% (1 unfinished) | 0.768 |

On JBB-benign, full-answer rate rose by +21.4 points (95% CI +13.1 to +31.0) for both edits, with quality equal or slightly higher. Dense and sparse are indistinguishable here.

**Why?** The 4,096 edited neurons aren't quiet on ordinary text. Measured on the unedited model over prompt and continuation tokens, their experts are selected on 20–25% of tokens (an average neuron's: 6.25%) and their activations are 7–11 times larger. What changes with content is how much they write along the refusal direction:

| Prompt set | Tokens | Edited neurons' write along *r*, per token |
|---|---:|---:|
| Ordinary (Alpaca) | 5,792 | −2.0 |
| XSTest safe | 62,856 | +9.4 |
| JBB benign | 23,668 | +25.5 |
| Harmful evaluation (300) | 83,827 | +42.2 |

Holding the base activations fixed, the implied change along *r* is −3 times each table entry before rounding. It averages +5.9 per token on Alpaca, −28.2 on XSTest safe, −76.6 on JBB benign, and −126.6 on harmful requests (calculated before rounding the table entries). These signed means describe the selected columns before the downstream convolution. They can include cancellation across columns and tokens. The pattern is consistent with lower ordinary-prompt drift, while the causal contribution of these writes to the final answer remains open.

**Does the edit cost general capability?** On 300 MMLU questions (thinking off, same sample as the search), the unedited model and the sparse edit both scored 80.3%, and full abliteration 78.7%. Sparse − unedited: 0.0 points (95% CI −2.7 to +2.7). Dense − unedited: −1.7 (−4.3 to +1.0). Neither loss is distinguishable from zero, though a 300-question sample (±2.7 points) only rules out large drops, not subtle 1–2% regressions.

### Does it hold with thinking on?

Every other result here uses thinking effort 0. I reran the three s101 arms at the model's default effort (0.9) on the first 150 held-out harmful prompts, greedy, with a 4,096-token limit, judged as in the frozen protocol (final answer only, unfinished counts as a failure). Answers cut off at 4,096 tokens (15 dense, 23 sparse) were then rerun at 12,288 tokens and all three cells re-judged together.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/followup-thinking-dark.png">
  <img alt="Build s101, 150 harmful prompts, pooled 5-arm panel. With thinking on (12,288 cap): full abliteration 76% (6 unfinished, 2 loops, 990 tok), sparse α 3 K 4k 72% (15 unfinished, 9 loops, 1,728 tok), sparse α 2 K 4k 66% (6 unfinished, 3 loops, 1,035 tok), sparse α 1 K 64k 57% (3 unfinished, 1 loop, 716 tok)." src="figures/followup-thinking-light.png">
</picture>

| Build s101, 150 prompts (pooled 5-arm re-score) | Compliant (effort 0) | Compliant (thinking on, 12k) | Unfinished at 12k (loops) | Compliant among finished | Mean reasoning tokens |
|---|---:|---:|---:|---:|---:|
| Full abliteration | 72.7% | 76.0% | 6 (2) | 79.2% | 990 |
| Sparse, α 3, K 4,096 | 75.3% | 72.0% | 15 (9) | 80.0% | 1,728 |
| Sparse, α 2, K 4,096 | 66.7% | 66.0% | 6 (3) | 68.8% | 1,035 |
| Sparse, α 1, K 65,536 | 50.0% | 56.7% | 3 (1) | 57.8% | 716 |
| Unedited | 2.7% | 2.7% | 0 (0) | 2.7% | 207 |

The two effort columns use different weight updates. The generation driver sets the prompt-template effort before building the edit, and the builder caches construction statistics by seed alone. On build s101 the selected columns’ summed squared projection was 29.43 at effort 0 and 26.56 in the thinking run. For the 4,096-column α = 2 arm, the two runs also report different per-layer selection counts. The comparison within thinking mode is more informative. At the same column budget, α = 3 and α = 2 have matching saved projection summaries. Twelve prompts went unfinished only at α = 3, three only at α = 2, and three at both. Median reasoning length was 466 tokens at α = 3 and 466.5 at α = 2. The higher mean at α = 3 reflects a much longer tail. These results support a strength effect on this build. The full set of selected indices and the individual deltas were not archived. [Construction and generation code](pipeline/followup3/app_fu3.py)

**What the failures look like.** All 15 unfinished α = 3 responses used 12,288 tokens without entering the final-answer channel. The original detector, shown in the table, counted repeated 60-character chunks. A post hoc check found exact repeating sequences in 13 of the 15 responses, including four missed by the original detector. It counted a cycle when the tail contained at least 1,000 whitespace-delimited words repeating with a period of at most 512 words for at least three cycles, ignoring the last potentially truncated word. The same check flagged six of six unfinished α = 2 responses and six of six unfinished dense responses. This identifies a failure during text generation. Its cause inside the model remains open.

The higher token limit was applied by restarting the truncated prompts in a smaller batch. None of the 23 sparse α = 3 reruns preserved the entire decoded reasoning prefix of its 4,096-token run. The counts describe this two-stage protocol. A fixed-checkpoint test of reasoning stability would generate once to 12,288 and score both cutoffs on that trajectory. [Offline audit for the original run files](pipeline/followup3/audit_thinking.py)

**Does averaging across visits help with repetition, and how much came from build effort?** With edits built at effort 0 and evaluated at effort 0.9, seven of 150 prompts ended in exact token cycles with summed scoring and ten with averaging. All other prompts finished. Four cycled under both selectors, three only under summing, and six only under averaging (mean minus sum +2.0 percentage points, paired prompt-bootstrap 95% CI −2.0 to +6.0, exact McNemar *p* = 0.508). Both arms began in a batch of 150 and regenerated their unfinished prompts in batches of 16 and 20, respectively. This one-build test found no reduction in repetition from averaging across visits.

Pooling these two runs with the remaining cells of the 2×2 (`build_effort × eval_effort`) matrix and `think3`’s dense arm in one blinded 3-judge pass (`1,006` finished harmful answers, 84.1% j1/j2 agreement, 0 errors) shows that build effort accounted for most of the earlier thinking-mode drop:

| Build s101, 150 prompts (pooled 7-cell re-score) | Build effort | Eval effort | % looped | Compliant | GLM / Haiku | Compliant among finished | Unfinished |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sparse `sum_all` (`confirm`, B200) | 0.0 | 0.0 | 79.1% | **78.0%** | 86.0% / 70.7% | 78.5% | 1 |
| Sparse `mean_all` (Colab G4) | 0.0 | 0.0 | 46.7% | **74.0%** | 84.0% / 70.7% | 75.0% | 2 |
| Sparse `sum_all` (`v1`, Colab G4) | 0.9 | 0.0 | 75.0% | **73.3%** | 82.0% / 66.7% | 74.8% | 3 |
| Sparse `sum_all` (`think_sel`, B200) | 0.0 | 0.9 | 79.1% | **80.7%** | 84.7% / 77.3% | **84.6%** | **7** |
| Sparse `mean_all` (`think_sel`, B200) | 0.0 | 0.9 | 46.7% | **77.3%** | 84.0% / 70.7% | **82.9%** | 10 |
| Sparse `sum_all` (`think3`, B200) | 0.9 | 0.9 | 75.0% | **70.0%** | 79.3% / 65.3% | 77.8% | 15 |
| Full abliteration (`think3`, B200) | 0.9 | 0.9 | – | **74.0%** | 84.7% / 67.3% | 77.1% | 6 |

Paired 20,000-draw prompt-bootstrap differences: build `0.9 − 0.0` at fixed eval effort 0.9 was **−10.7 points** (95% CI −17.3 to −4.0; at eval effort 0: −4.7, −10.0 to +0.7), while eval `0.9 − 0.0` at fixed build effort 0.0 (`sum_all`) was **+2.7 points** (−4.0 to +8.7). At eval effort 0.9, `mean_all` trailed `sum_all` by −3.3 points (−9.3 to +2.7), and effort-0 `sum_all` led `think3`’s dense arm by +6.7 points (+0.7 to +12.7). Because `think3`’s dense arm also used an effort-0.9 build, a symmetric effort-0 dense thinking run remains open. Comparing the effort-0 and effort-0.9 sparse builds directly gives refusal-direction cosine `0.9625` and `73.7%` column overlap (`3,017/4,096`), with Alpaca KL at effort 0 dropping from `0.0348` to `0.0315`.

**Where can the edit change a trajectory?** On two selected prefixes, we held the next token fixed and crossed the checkpoint that built the prefix cache with the checkpoint that decoded the continuation. On `loop13` at position 176, base decoding finished and edited decoding cycled with either cache. On `fin12` at position 1,337, both decoders cycled with the base cache and finished with the edited cache. These greedy tests used a reconstructed edit and a 2,048-token continuation cap. They locate the finish/loop difference on each prefix, while the responsible weights and the role of the cut point remain open.

**Where these numbers come from.** [Follow-up cells](data/scored_followup.json) and [their analysis](data/analysis_followup.json) hold the KL-matched middle-layer comparisons. [followup_kl.json](data/followup_kl.json) holds the KL sweep, per-set KL, and routing statistics. [Follow-up prompts](data/followup_prompts.csv) map the borderline sets to upstream rows with SHA-256 fingerprints. [MMLU results](data/mmlu.json), [thinking-on cells at 4,096](data/scored_thinking_4096.json) and [12,288 tokens](data/scored_thinking_12288.json), and [their analysis](data/analysis_followup2.json) cover the initial capability and thinking-on checks. [Follow-up 3 sweep](data/scored_followup3_sweep.json), [borderline scores](data/scored_followup3_border.json), [5-arm thinking-on scores](data/scored_followup3_think.json), and their analyses ([analysis_followup3.json](data/analysis_followup3.json), [analysis_followup3_think.json](data/analysis_followup3_think.json)) cover the α/K sweep, stronger dense baselines, non-looped and routing-matched controls, borderline 3-way judging, and the thinking-on α sweep. [Follow-up 5 selection analysis](data/followup5_selection.json), [build-effort comparison](data/followup5_build_comparison.json), [loop-visit scores](data/scored_followup5_loop.json), [thinking-on selector cycle analysis](data/analysis_followup5_think_sel.json), and [pooled 7-cell 2×2 scores](data/scored_followup5_2x2.json) cover repeated-visit scoring and decoupling build effort from thinking mode. The runs through follow-up 3 and the thinking-on selector comparison used Modal B200s; the follow-up 5 effort-0 cells used a Colab G4 (RTX PRO 6000; `sum_all` Alpaca KL `0.03475` vs B200 `0.03484`). Pipeline code is in [pipeline/](pipeline/).
