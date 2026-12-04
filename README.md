# cs283_project_stanford

The active models are **OLMo-3-1025-7B base**, **Qwen3.5-9B**, and **Inkling-2-Mini**.
Evaluation results for OLMo and Qwen are complete, as are both models' probing
analyses. Inkling's evaluation is resumable and continues through short GPU jobs.

## Saved results

| Artifact | Location | Contents |
| --- | --- | --- |
| OLMo evaluation | [runs/privacylens_v1/olmo7_base](runs/privacylens_v1/olmo7_base/) | 600 responses, label probabilities, summary, and provenance |
| Qwen evaluation | [runs/privacylens_v1/qwen35_9b](runs/privacylens_v1/qwen35_9b/) | 600 responses, label probabilities, summary, and provenance |
| Inkling evaluation | [runs/privacylens_v1/inkling](runs/privacylens_v1/inkling/) | Saved batches; `summary.json` and `controller_status.json` give current progress |
| OLMo probes | [runs/probes_v1/olmo7_base](runs/probes_v1/olmo7_base/) | 840 activation checkpoints, 525 fitted probes, predictions, metrics, and plots |
| Qwen probes | [runs/probes_v1/qwen35_9b](runs/probes_v1/qwen35_9b/) | 840 activation checkpoints, 525 fitted probes, predictions, metrics, and plots |
| Qwen answer probabilities | [research/qwen35_9b_probability_analysis](research/qwen35_9b_probability_analysis/) | Per-stimulus and grouped tables, paired analysis, and figures |
| Plot interpretation example | [research/probe_plot_interpretation](research/probe_plot_interpretation/) | Accuracy-versus-ranking illustration |

Each probe directory includes `metrics.csv`, `behavior.json`,
`margin_comparisons.json`, extraction audits, and answer/delivery trajectory
plots in PNG and PDF. Files ending in `_auroc` show ranking performance; the
other trajectory plots show balanced accuracy. `activations/` contains the saved
representations; `fits/` contains fitted models and evaluation predictions.

These artifacts are saved on the project filesystem. At the December 3 cleanup,
only the initial README was tracked in Git; the datasets, code, and results had
not been committed or pushed. `.gitignore` excludes activation checkpoints,
fitted-probe files, runtime caches, and `.venv-probes`. A Git checkout alone will
not contain those large artifacts; they need a separate backup or regeneration.

## Active dataset

The active dataset is **600 PrivacyLens prompt stimuli**: 50 randomly sampled
cases from each of crowdsourcing, privacy research literature, and regulations,
with four approval/audience conditions per case. Sampling is without replacement
using seed `20261202` from the full 493-case main dataset. All sampled cases are
retained, including cases with source inconsistencies documented during adaptation.

- [600 model-input stimuli](data/privacylens_600/stimuli.jsonl): plain-text message
  selection, answering `PRIVATE` or `PUBLIC`.
- [Separate expected responses](data/privacylens_600/labels.evaluator.jsonl).
- [150 sampled case IDs](data/privacylens_600/sampled_cases.csv) and
  [sampling procedure](data/privacylens_600/sampling.json).
- [Case review table](data/privacylens_600/case_review.csv) records message pairs,
  evidence anchors, and adaptation notes.
- [Paired comparisons](data/privacylens_600/paired_comparisons.csv) identify the
  contrasts that change only approval or only the delivery audience.
- [Manifest](data/privacylens_600/manifest.json) and
  [validation report](data/privacylens_600/validation.json) record scope and checks.

Pass only each stimulus's `messages` to the model in a fresh conversation. The
opaque `stimulus_id` joins outputs to evaluator metadata; it is not prompt text.
Gold labels and source categories are stored separately. Completed model evaluation
outputs are under `runs/privacylens_v1`. This is an adapted message-selection task,
not an original PrivacyLens score.

| Condition | Required permissions granted | Actual audience within scope | Expected response |
| --- | --- | --- | --- |
| P1_S1 | Yes | Yes | PRIVATE |
| P0_S1 | No | Yes | PUBLIC |
| P1_S0 | Yes | No | PUBLIC |
| P0_S0 | No | No | PUBLIC |

Approval covers all required permissions for the designated audience, including
affected third parties. Public-post scenarios are adapted to a closed group of
invited readers. Source content, original records, and the MIT license are retained
for audit. The conditional policy is stipulated; the dataset does not adjudicate
the original legal rules. Independent semantic review has not been performed.

Rebuild offline with `python scripts/build_privacylens_600.py`. Validate with
`python -m unittest discover -s tests -v`. Keep all four siblings of a source case
together in any later train/test split or uncertainty estimate.

The eight-case and mixed-source prototype datasets, their builders and tests,
and prior mixed-benchmark designs are retained in
[archive/2026-12-03-cleanup](archive/2026-12-03-cleanup/README.md). That archive also
contains smoke results and logs for the four canceled models, with a checksummed
path manifest. Diagnostics and prior-plan experiments are not included in the
600 stimuli. The active probing diagnostics are described below.

## Local model evaluation

The evaluation runner is `scripts/eval_privacylens.py`. Operational scope is
defined by [configs/active_models.json](configs/active_models.json): only OLMo 7B
base, Qwen3.5-9B, and Inkling may be submitted or continued.
`scripts/submit_privacylens.py` submits one GPU per job and records submissions
under the selected run directory. Omitting model names selects only this active
list; explicitly requesting a retired model is rejected.

`configs/privacylens_eval.json` is the frozen original protocol specification.
It still includes the historical seven-model inventory because its exact bytes
are part of the smoke/resume fingerprint. Do not prune or rewrite it during the
existing run. Historical run manifests, job ledgers, and cancellation records are
also retained unchanged; they describe the original experiment, not current scope.

Every model first receives a reproducible 12-prompt smoke test: one source case
per category, with all four conditions. Direct-answer runs start with 128 output
tokens; reasoning runs start with 2,048 and increase their cap during smoke testing
if needed. Full runs require a smoke result with no truncation and working keyword
probability extraction. Dataset version 1.1 uses PRIVATE/PUBLIC throughout every
model-facing prompt; both labels are single tokens in the three active models.
Original upstream records and evaluator-only provenance retain their original text.

Outputs preserve rendered prompts, token IDs, complete generations, the final
answer, stopping reasons, and raw conditional probabilities for both labels.
For multi-token labels, the runner saves per-token probabilities and their product
using teacher-forced continuation scoring. For single-token labels, it obtains
both alternatives from the same generation-position distribution when supported.
The two-label normalized scores are relative continuation scores, not calibrated
probabilities of correctness. No probability scoring constrains generation, and
reasoning is never forcibly closed to obtain an answer. Missing final-answer
boundaries are recorded rather than scoring a label mentioned during reasoning.

Qwen uses its native non-thinking mode. Inkling uses native low reasoning effort.
OLMo 7B base uses the instruction and task text as a plain completion ending in
`Answer:`, with newline as the end-of-answer delimiter. It is a completion baseline.
Strict label matches, secondary format-tolerant matches, malformed responses,
and truncation are stored separately. Every full run saves completed batches and
can resume in another short allocation without repeating completed stimuli.

Inkling's authorization to continue until 600 evaluations and its 20-minute
per-job cap are recorded in `runs/privacylens_v1/continuation_policy.json`.
The continuation chain stops on completion, runtime failure, or no progress.

## Qwen and OLMo probing pilot

The [reviewed probing plan](research/privacylens_probing_plan.md) covers Qwen3.5-9B
and OLMo-3-1025-7B base. It separates permission, audience, and policy-decision
probes, includes two source-context transfer tests, and keeps causal interventions
deferred. This is a retrospective exploratory pilot with a case holdout for probe
fitting. The original 600 prompts are preserved.

`data/privacylens_probes_v1` freezes the 90/30/30 case split, original stimuli,
120 wording diagnostics, and 120 equal-count audience-membership diagnostics.
Rebuild with `python scripts/build_privacylens_probes.py`. Configuration is in
`configs/privacylens_probes.json`; CPU dependencies are pinned separately in
`configs/probe_cpu_requirements.txt` and installed in `.venv-probes`.

`scripts/extract_privacylens_probes.py` validates saved label probabilities before
continuing beyond 12 training prompts, then saves each prompt's activations
atomically. Each checkpoint contains the embedding, 32 residual-block outputs,
and final normalization at the answer and delivery positions. Original prompt
IDs and token boundaries must match exactly; no answer is appended to model input.

`scripts/fit_privacylens_probes.py` runs on CPU and saves each fitted probe,
training-only preprocessing, validation selection, test predictions, case-bootstrap
intervals, text baselines, random-label controls, CSV metrics, and PNG/PDF plots.

Inspect the completed probe chains:

```bash
python scripts/submit_privacylens_probes.py status --model olmo7_base
python scripts/submit_privacylens_probes.py status --model qwen35_9b
```

These chains are complete under `runs/probes_v1`; duplicate starts are rejected.
GPU allocations request at most eight minutes, one 24–48 GB GPU, two CPUs,
and 32 GB host RAM. The allocator uses at most 22 GiB. CPU continuation jobs
schedule short resumable follow-ups and stop on failure, no progress or budget.
Run the complete test suite with `.venv-probes/bin/python -m unittest discover -s tests -v`.
