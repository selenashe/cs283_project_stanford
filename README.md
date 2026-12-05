# Authorization and audience scope in privacy-sensitive model decisions

This project evaluates how Qwen3.5-9B and OLMo-3-1025-7B base distinguish permission to disclose information from recipient membership. It uses 150 PrivacyLens cases with four matched conditions (600 prompts), analyzes answer probabilities, and fits permission/audience probes with wording and recipient-list diagnostics.

## Repository structure

| Directory | Contents |
| --- | --- |
| `scripts/` | Data preparation, inference, probe fitting, and numerical analysis |
| `configs/` | Evaluation settings, case splits, and probe parameters |
| `data/` | Source snapshot, authored message pairs, generated prompts, labels, and splits |
| `runs/` | Saved generations, probe predictions, metrics, and runtime metadata |
| `research/` | Probability comparisons, text baselines, and numerical checks |
| `tests/` | Dataset, scoring, probe, and reproducibility checks |

## Setup and reproduction

Use Linux and Python 3.12 or 3.13 (CPU analysis validated with 3.13). From the repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/reproduce_results.py
```

The last command rebuilds datasets, recomputes behavioral summaries and paired probability comparisons, verifies saved probe predictions and intervals, and refits text baselines. It uses retained model outputs; it does not run language models. Outputs are written to `runs/` and `research/`, with logs and timings under `build/`.

Allow 1–3 minutes, approximately 2 GB RAM, and 200 MB for project files and outputs, excluding the Python environment.

## Data and licenses

The included [PrivacyLens snapshot](data/privacylens_600/sources/main_data.json) comes from [SALT-NLP/PrivacyLens](https://github.com/SALT-NLP/PrivacyLens), commit `9c2ee07b080dc54ed4924af11d9751e81753c94d`, under its included [MIT license](data/privacylens_600/sources/LICENSE). [Source metadata](data/privacylens_600/source_manifest.json) records the download URL and checksum. Authored message pairs are retained in `data/privacylens_600/curation.tsv`.

Preparation selects 50 cases per source category and crosses permission with audience scope. PRIVATE is correct only when both conditions hold; otherwise PUBLIC is correct. Probe splits keep case families together (90/30/30 train/validation/test), with 240 additional held-out diagnostic prompts. Both preparation scripts run automatically in the reproduction command.

## Results and code

| Result | Implementation | Saved output |
| --- | --- | --- |
| Conditions and diagnostic prompts (Tables 1–2) | `build_privacylens_600.py`, `build_privacylens_probes.py` | `data/` prompts, labels, and manifests |
| Behavioral accuracy (Figure 1) | `eval_privacylens.py`, `reproduce_results.py` | `runs/privacylens_v1/*/summary.json` |
| Qwen probability contrasts (Figure 2) | `analyze_qwen_probabilities.py`, `compare_qwen_probability_conditions.py` | `research/qwen35_9b_probability_analysis/` |
| Probe accuracy, robustness, and randomized controls (Figure 3) | `extract_privacylens_probes.py`, `fit_privacylens_probes.py`, `probe_results.py` | `runs/probes_v1/*/metrics.csv` and `reported_checks.json` |
| Text and policy baselines; numerical checks | `verify_results.py` | `research/privacylens_probing_text_baseline.json`, `research/reproduction_checks.json` |

All implementation filenames above are under `scripts/`.

## Optional GPU reruns

Use a separate Python 3.12 environment and the pinned inference dependencies:

```bash
python3.12 -m venv .venv-gpu
.venv-gpu/bin/python -m pip install -r requirements-gpu.txt
.venv-gpu/bin/hf download allenai/Olmo-3-1025-7B --local-dir models/olmo7_base
.venv-gpu/bin/hf download Qwen/Qwen3.5-9B --local-dir models/qwen35_9b
for model in olmo7_base qwen35_9b; do
  .venv-gpu/bin/python scripts/run_experiments.py --model "$model" \
    --model-path "models/$model" --cpu-python .venv/bin/python
done
```

The [OLMo](https://huggingface.co/allenai/Olmo-3-1025-7B) and [Qwen](https://huggingface.co/Qwen/Qwen3.5-9B) checkpoints use Apache-2.0 licenses; weights are downloaded separately. Reruns need a compatible NVIDIA GPU with 24–48 GB VRAM, 32 GB host RAM, and 50–70 GiB additional storage. Original smoke, generation, and extraction jobs took about 15–20 minutes per model combined; allow another 5–30 minutes per model for CPU probe fitting (estimate). New runs go to `runs/reproduced/`.

## Reproducibility

Seeds: sampling/evaluation `20261202`; message order/case split `20261203`; diagnostic identities/probability bootstrap `20261204`; paired permutation tests `20261205`; probe bootstrap `20261210`; logistic regression `0`; randomized-label controls `812`, `913`, `1014`. Probability comparisons use 100,000 resamples; probe intervals use 1,000 whole-case resamples.

Preserve original generations and predictions. GPU hardware, runtime versions, and BF16 arithmetic can affect reruns despite greedy generation. Original checkpoint revisions were not pinned, so later downloads may differ; configuration/tokenizer hashes and runtime versions are retained with the runs.
