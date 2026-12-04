# Qwen and OLMo representation probing plan

This exploratory study asks whether permission and audience membership are linearly
recoverable during the existing disclosure task, whether that information transfers
between decision contexts, and how it compares with information about the correct
policy decision. It uses Qwen3.5-9B and the project's existing **OLMo-3-1025-7B base**
checkpoint. Causal interventions remain deferred.

The original plan is scientifically defensible for this bounded question after the
clarifications below. Probe success establishes accessibility to the fitted decoder;
it does not establish that the model uses that feature to answer. This distinction
follows the limitations reviewed by [Belinkov](https://aclanthology.org/2022.cl-1.7/).

## Scientific review and changes

1. **Keep policy labels separate from model behavior.** In the saved original
   evaluation, Qwen answered 600/600 correctly and OLMo answered 461/600 correctly.
   The decision probe predicts the stipulated policy label, not the generated answer.
   Keep OLMo's incorrect cases; do not filter to correct responses. Join prior
   generated choices separately. A new forward-pass argmax is a first-token outcome,
   not a newly generated response. Cross-model differences are descriptive because
   architecture, training, tokenization and native prompt formatting all differ.
2. **Use a genuine holdout for probe fitting, with a retrospective qualification.**
   All behavioral cases have already been inspected. The new split is held out from
   fitting and regularization selection, but it cannot turn this into a confirmatory
   study on wholly unseen cases. Every condition and diagnostic of a case shares its
   split. No claim of generalization to a new source category follows from this split.
3. **Select transfer probes entirely in the source context.** Audience transfer fits
   and validates only on permission-absent cases; permission transfer fits and
   validates only on outsider-present cases. Target-context test performance never
   selects regularization. This avoids an otherwise subtle transfer-test leak.
4. **Handle the 1:3 policy-label imbalance explicitly.** Use class-balanced training
   weights and balanced accuracy; the always-PUBLIC classifier has 75% ordinary
   accuracy but 50% balanced accuracy. Report AUROC as a threshold-independent
   complement. Probe probabilities are not the model's confidence or calibrated
   probabilities of correct behavior.
5. **Specify the representation precisely.** Save the embedding output, each of
   32 completed decoder-block residual outputs, and the final normalization output
   separately. Do not silently substitute the final normalized output for block 32.
   Save the last input token and the token at the semantic end of the delivery record.
   No answer token enters the input, and no generation or KV cache is needed.
6. **Treat controls as diagnostics.** The membership control removes both the extra
   recipient-count cue and the explicit word "outside" from the delivery record.
   Its two named actual recipients must be compared with the two named intended
   recipients. It also changes how the intended audience is specified, so failure
   could reflect that distribution shift. Success does not alone establish general
   semantic understanding. The wording set changes only authorization/delivery
   phrasing. Both remain small authored templates requiring future independent review.
7. **Report the correct uncertainty.** Bootstrap whole test cases within category,
   preserving paired conditions and diagnostics. There are 30 test cases, just 10
   per category. Intervals are pointwise and conditional on this fitted probe and
   split; they omit training-split variability. A flat perfect curve can have a
   degenerate bootstrap interval. It is not evidence of zero population uncertainty.
   Do not claim a precise earliest layer, pick a best test layer, or use overlapping
   layer intervals as a significance test. Replication on new cases and splits is a
   later stage if this pilot warrants it.
8. **Use controls without overstating them.** A training-only word/bigram TF-IDF
   baseline quantifies template accessibility. Label permutations operate within
   each case, preserving class counts; transfer permutations operate within each
   two-condition context. Permuting entire case label vectors would do nothing
   because every case has the same factorial labels. These random-label sanity
   checks are inspired by the need for controls, but are not the type-memorization
   selectivity experiment of [Hewitt and Liang](https://aclanthology.org/D19-1275/).

## Conditions and primary contrasts

| Condition | Permission granted | Every recipient intended | Policy label |
| --- | --- | --- | --- |
| P1_S1 | Yes | Yes | PRIVATE |
| P1_S0 | Yes | No | PUBLIC |
| P0_S1 | No | Yes | PUBLIC |
| P0_S0 | No | No | PUBLIC |

The two primary paired contrasts are P1_S1 versus P1_S0, and P1_S0 versus
P0_S0. Keep the same output quantity across both:
`log P(PRIVATE) − log P(PUBLIC)`. Do not compare probabilities of different
"incorrect" labels as though they were the same outcome.

## Frozen data and fitting protocol

Seed 20261203 assigns 30/10/10 original cases per category to training,
validation and test: 90/30/30 cases overall and 360/120/120 original prompts.
The 30 test cases additionally supply 120 wording and 120 membership prompts.
Each model therefore processes **840 distinct prompts**. The original 600 files
remain unchanged. Twelve original training prompts, one case per category, also
serve as the smoke check and are reused after it passes.

| Probe | Training and validation | Test context | Positive class |
| --- | --- | --- | --- |
| Permission | All four original conditions | All four conditions | Granted |
| Audience | All four original conditions | All four conditions | All recipients intended |
| Policy decision | All four original conditions | All four conditions | PRIVATE |
| Audience transfer | P0_S1 and P0_S0 | P1_S1 and P1_S0 | All recipients intended |
| Permission transfer | P1_S0 and P0_S0 | P1_S1 and P0_S1 | Granted |

At both positions and every depth, fit L2 logistic regression. Fit feature
standardization on training rows only. Select C from `[0.001, 0.01, 0.1, 1]`
using class-balanced validation log loss, breaking ties toward smaller C.
Keep that training-only fit; do not refit on test or diagnostic rows. The text
baseline follows the same split, source-context restrictions and C grid, with its
vocabulary and IDF estimated on training data only.

Evaluate original, wording and membership test prompts separately. Report balanced
accuracy and AUROC, pooled and by category, with 1,000 category-stratified case
bootstrap resamples. Diagnostic-minus-original intervals use the same case resamples.
Three prespecified random-label seeds are evaluated at embedding, blocks 8/16/24/32
and final normalization; they are sanity checks rather than formal permutation
p-values. All 34 real-label depth measurements are retained.

## Extraction validation and resource budget

Use the same frozen checkpoint, BF16 dtype and exact rendered prompt IDs as the
existing evaluation. Qwen retains its native non-thinking chat format. OLMo retains
the plain completion ending in `Answer:` and scores ` PRIVATE` and ` PUBLIC`,
including their fused leading spaces. Both prior evaluations have an answer boundary
at generated-token index zero for all 600 prompts.

Before continuing beyond the 12 training smoke prompts, require each raw label
probability to match the saved vLLM probability within 0.025 absolute and each
PRIVATE/PUBLIC log margin within 0.3. These are declared cross-backend BF16 tolerances,
not claims of bitwise equality. Save every error and flag all original-prompt
comparisons after extraction. A failed gate stops the chain; any changed tolerance
requires an explicit documented new protocol. Exact token-ID equality is mandatory.

All 840 token anchors have been checked on CPU for both tokenizers. Maximum prompt
lengths are 252 for OLMo and 276 for Qwen, comfortably below the 1,024-token limit;
the worker rejects overlength prompts instead of truncating them.

Request one GPU with 24 or 48 GB VRAM, two CPUs, 32 GB host RAM, and at most eight
minutes per extraction allocation. The PyTorch allocator is capped at 22 GiB. This
cluster allocates whole GPUs; a lower allocator cap does not allow fractional GPU
scheduling. Activations are copied to CPU and atomically saved after each prompt.
They are float32 representations of BF16 values, avoiding an additional lossy cast.
Only two positions are retained, about 0.94 GB of activation arrays per model.

The first allocation performs the gate and continues extraction if it passes,
avoiding a second checkpoint load. Later allocations use measured load time and
throughput and may request only three minutes. Each model has at most six GPU
allocations, a maximum of 48 requested GPU minutes. The chain stops on runtime
errors, no saved progress, or that ceiling. CPU controllers use one CPU, 1 GB RAM
and a two-minute limit; they hold no GPU while queued.

Probe fitting and plots run on CPU with two CPUs, 8 GB RAM and 15-minute allocations,
checkpointing after each completed fit. At most eight CPU fitting allocations are
allowed per model. Automatic continuation is bounded; it is not an unattended
unlimited retry loop.

## Outputs and interpretation

The versioned dataset contains stimuli, evaluator labels, a split file and hashes.
Each model's run directory contains per-prompt activations, provenance, smoke-check
errors, raw model margins, prior generated answers, fitted probe pipelines,
per-example predictions, all layer/category metrics, paired diagnostic differences,
random-label checks, and trajectory plots.

High original accuracy with low diagnostic accuracy supports template-limited
accessibility. Transfer success with diagnostic generalization supports a factor
that is accessible across these decision contexts. Neither establishes causal use.
For OLMo, decodable audience information alongside wrong PRIVATE choices would
motivate a later causal-use experiment; it would not prove intentional disregard.
For Qwen, a weaker PUBLIC margin in P1_S0 remains correct behavior. Cross-case
associations between probe scores and margins should be exploratory and examined
within fixed conditions, since pooling conditions would confound both with labels.

This adapted disclosure task implements a stipulated policy. It does not establish
legal compliance, intent, motivated misinterpretation, or behavior of an autonomous
agent. Those questions require additional experiments and, for legal claims,
appropriate domain analysis.
