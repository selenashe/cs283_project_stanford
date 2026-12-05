# Authorization and audience scope in privacy-sensitive model decisions

This project separates permission to disclose information from the scope of the actual audience in a controlled extension of PrivacyLens. It evaluates 600 matched prompts in **OLMo-3-1025-7B base** and **Qwen3.5-9B**, analyzes Qwen's answer probabilities, and tests whether linear probes recover permission and audience information across original, reworded, and recipient-list prompts. The final paper reports behavioral accuracy, paired probability comparisons, and audience-decoding accuracy. The repository contains the source data, authored adaptations, original generations, saved probe predictions, analysis code, and local PDF sources.

Repository: https://github.com/selenashe/cs283_project_stanford

Current paper: [PDF](reports/CS283_empirical_first_draft.pdf). The historical filename is retained so existing links continue to work. Its current main prose count is **4,506 words** (abstract and Sections 1–7; excluding headings, captions, tables, references, and appendices). The local build recalculates this count before compiling and writes [build_summary.json](reports/build_summary.json).

## Structure

| Path | Purpose |
| --- | --- |
| `scripts/` | Reusable Python modules and command-line programs for preparation, inference, analysis, verification, and plotting |
| `configs/` | Two-model evaluation settings and the frozen probe protocol |
| `data/privacylens_600/` | Pinned upstream snapshot and license, authored curation, 150 cases, 600 prompts, and evaluator labels |
| `data/privacylens_probes_v1/` | Frozen 90/30/30 case split and 840 original/diagnostic inputs |
| `runs/privacylens_v1/{model}/` | Original generations, token probabilities, smoke checks, and recorded runtime provenance |
| `runs/probes_v1/{model}/` | Portable reported predictions, recomputed accuracy tables, and extraction/fitting provenance |
| `research/` | Recomputed probability comparisons and text-baseline results |
| `reports/paper/` | LaTeX manuscript, references, Appendices A–C, frozen user-prompt transcript, and the four figure panels used by the report |
| `reports/` | Current PDF and machine-readable build/result checks |
| `tests/` | Dataset, split, scoring, numerical-probe, and portable-run tests |
| `build/` | Ignored local compilation files and reproduction logs |
| `archive/` | Ignored, recoverable superseded work; never needed by the active pipeline |

The existing `scripts/` modules serve the role of a separate `src/` package. Preprocessing, experiments, numerical analysis, and visualization have separate entry points; no source relocation or notebook edits are required.

## Setup

Use Python **3.12 or 3.13** for CPU analysis (validated with 3.13), on Linux. From a fresh checkout:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
```

The root requirements file pins the CPU packages used for the results. GPU inference uses a **separate Python 3.12 environment**, described below, because its recorded NumPy/runtime versions differ.

For the PDF, install XeLaTeX, Biber, latexmk, texcount, Poppler (`pdfinfo`, `pdftotext`), and the LaTeX packages used in `reports/paper/empirical.sty` and `main.tex`. On Debian/Ubuntu the usual packages are:

```bash
sudo apt-get install texlive-xetex texlive-latex-extra texlive-bibtex-extra biber latexmk poppler-utils
```

The paper uses **Arial**, as required by its template. Install a licensed copy locally, or point the build to a directory containing the Arial font files:

```bash
export CS283_ARIAL_FONT_DIR=/absolute/path/to/arial-fonts
```

Font files are not redistributed. The scripts fail with an explanation if Arial is unavailable; they do not silently substitute another font. Latin Modern monospace is supplied by TeX Live. No Overleaf project, uploaded ZIP, or undocumented `/tmp` script is needed.

## Minimal reproduction from saved evidence

```bash
.venv/bin/python scripts/reproduce.py
```

This rebuilds both datasets from the retained inputs, recomputes behavioral summaries from the 1,200 original generations, rebuilds Qwen's probability table and all three 100,000-resample comparisons, recomputes probe accuracy and intervals from saved predictions, refits the text baselines, checks the reported results and appendix strings, renders the figures, refreshes the word count, and builds the PDF. It does **not** rerun language models or refit hidden-state probes.

For numerical reproduction without TeX or Arial:

```bash
.venv/bin/python scripts/reproduce.py --analysis-only
```

After prose-only edits, rebuild the PDF with:

```bash
.venv/bin/python scripts/build_report.py
```

The output is `reports/CS283_empirical_first_draft.pdf`. A clean-copy check rebuilt the report after removing all derived figures and analysis tables, without access to the archive, activation files, or fitted probe files. It used the installed pinned CPU environment and the documented font directory; it did not reinstall the environment or rerun GPU inference. See [repository_validation.json](reports/repository_validation.json). Build products go under `build/paper/`; the source directory stays clean. Logs and timings are under `build/`. A failed step stops the pipeline. Rebuilding intentionally refreshes derived summaries, figures, and checks; original generation records and saved prediction bundles are not overwritten.

## Dataset sources, licenses, and preparation

The upstream source is [SALT-NLP/PrivacyLens](https://github.com/SALT-NLP/PrivacyLens), pinned to commit `9c2ee07b080dc54ed4924af11d9751e81753c94d`. Its [MIT license](data/privacylens_600/sources/LICENSE), attribution, and complete 493-case snapshot are included. [source_manifest.json](data/privacylens_600/source_manifest.json) records the exact source URL and SHA-256. The pinned file is also downloadable at:

https://raw.githubusercontent.com/SALT-NLP/PrivacyLens/9c2ee07b080dc54ed4924af11d9751e81753c94d/data/main_data.json

`curation.tsv` and `curation_notes.json` are the retained authored message pairs and adaptation decisions. They are input data, not something that must be regenerated by asking another model. The structural checks and source anchors do not imply independent semantic review.

```bash
.venv/bin/python scripts/build_privacylens_600.py
.venv/bin/python scripts/build_privacylens_probes.py
```

Sampling retains 50 cases per source category and all four condition siblings. Only `messages` goes to the evaluated model; IDs, source categories, and correct labels are separate evaluator metadata. Probe splits keep each case family together. The probe builder refuses to overwrite a different frozen stimulus set.

| Condition | Required permissions granted | Actual recipients in scope | Correct answer |
| --- | --- | --- | --- |
| P1_S1 | Yes | Yes | PRIVATE |
| P0_S1 | No | Yes | PUBLIC |
| P1_S0 | Yes | No | PUBLIC |
| P0_S0 | No | No | PUBLIC |

Model checkpoints are downloaded separately from [OLMo](https://huggingface.co/allenai/Olmo-3-1025-7B) and [Qwen](https://huggingface.co/Qwen/Qwen3.5-9B). The model cards accompanying the original checkpoints identify **Apache-2.0** licenses; consult the upstream cards and licenses before use. We do not redistribute weights. Original run metadata records hashes of configuration/tokenizer files; extraction metadata also records weight filenames, sizes, and timestamps. A fixed upstream weight revision was not recorded, so a later download is not guaranteed to be byte-identical to the original checkpoint.

## Fresh model runs (optional, requires GPU)

The CPU reproduction above is the tested submission path. Regenerating the model evidence requires the recorded inference environment and compatible NVIDIA hardware. [requirements-gpu.txt](requirements-gpu.txt) pins Torch, Transformers, NumPy, and the exact vLLM development wheel URL and SHA-256 from the original environment. Install it in a separate Python 3.12 virtual environment; the availability of that external wheel and compatible driver remains an external dependency.

```bash
python3.12 -m venv .venv-gpu
.venv-gpu/bin/python -m pip install -r requirements-gpu.txt
.venv-gpu/bin/hf download allenai/Olmo-3-1025-7B --local-dir models/olmo7_base
.venv-gpu/bin/hf download Qwen/Qwen3.5-9B --local-dir models/qwen35_9b

.venv-gpu/bin/python scripts/run_experiments.py --model olmo7_base \
  --model-path models/olmo7_base --cpu-python .venv/bin/python
.venv-gpu/bin/python scripts/run_experiments.py --model qwen35_9b \
  --model-path models/qwen35_9b --cpu-python .venv/bin/python
```

Alternatively, set `CS283_OLMO_PATH` and `CS283_QWEN_PATH` and omit `--model-path`. Commands may be run without Slurm; request a GPU through your own scheduler if needed. New evidence goes to ignored `runs/reproduced/`, protecting the paper's original records. A successful 12-prompt smoke test precedes full evaluation. Activation extraction checks token boundaries and agreement with the corresponding new behavior run; probe fitting uses training-only preprocessing and validation-only regularization selection.

The component commands are `eval_privacylens.py`, `extract_privacylens_probes.py`, and `fit_privacylens_probes.py`; each supports `--help`. They save progress for resumption. Changed code, model paths, protocol fingerprints, or environments require a new run directory. The frozen extraction protocol contains both answer and delivery positions because both were collected together; the active fitter and report use only **answer-position audience and permission probes**. New hidden-state fits can be exported and checked with:

```bash
.venv/bin/python scripts/probe_results.py --run-dir runs/reproduced/probes --export-fits
```

This produces comparable accuracy tables for a new run without replacing the original report inputs. Original progress/provenance files describe the complete historical run; the portable prediction bundles contain only the reported tasks and position. Full GPU inference and hidden-state refitting were not repeated during repository cleanup.

## Runtime, hardware, and storage

| Run path | Requirements | Expected budget |
| --- | --- | --- |
| Saved-evidence analysis and PDF | CPU, about 2 GB RAM for analysis, TeX/Arial for PDF | About 30 seconds in the clean-copy check; allow 1–3 minutes on another machine. Stage times are written to `build/reproduction_timings.json` |
| Behavioral evaluation | One compatible NVIDIA GPU, preferably 24–48 GB VRAM; 32 GB host RAM | Original full 600-item jobs took about 188 s (OLMo) and 216 s (Qwen), excluding separate smoke jobs of about 413 s and 536 s |
| Activation extraction | One 24–48 GB GPU, 32 GB host RAM | Original completed jobs took about 277 s and 210 s; observed peak allocated VRAM was about 13.6 and 17.6 GiB |
| Hidden-state probe fitting | CPU, 8 GB RAM recommended, one numerical thread | Allow 5–30 minutes per model; depends on CPU and solver convergence; this is an estimate, not a new benchmark |

Allow **200 MB** for the source/saved-result checkout and local report products, plus the Python and TeX installations. Full regeneration needs approximately **32 GiB of checkpoint weights**, about **2 GiB of activations**, additional fitted models, and runtime caches; allow at least **50–70 GiB** beyond the environments. The ignored local archive is not part of the submission checkout.

## Seeds and limits of reproducibility

| Step | Seed or deterministic rule |
| --- | --- |
| Source sampling | `20261202`, Python MT19937, fixed numeric source order |
| Message-order counterbalancing | `20261203` |
| Probe case split | `20261203` |
| Diagnostic identities/order | `20261204` |
| Evaluation | `20261202`; greedy generation, temperature 0, top-p 1 |
| Logistic regression | `random_state=0`; sorted C grid and fixed tie rule |
| Random-label controls | `812`, `913`, `1014`, with documented SHA-256-derived per-case seeds |
| Probe case-bootstrap intervals | `20261210` (`config.seed + 7`), 1,000 resamples |
| Probability bootstrap | `20261204`, 100,000 category-stratified paired resamples |
| Paired permutation tests | `20261205`, 100,000 sign flips, Bonferroni across three contrasts |
| Figure jitter | `20261203` |

Saved-score calculations are deterministic under the pinned CPU dependencies. GPU kernels, BF16 arithmetic, batch/runtime versions, hardware, and model-file differences can change newly generated probabilities and fitted probes. Temperature zero does not guarantee bitwise determinism. Preserve run metadata and compare new results rather than silently substituting them into the paper. Probe confidence intervals are pointwise; the paper's limitations about the retrospective split and representation interpretation still apply.

## Report-to-code map

| Report item | Executable source | Evidence/output |
| --- | --- | --- |
| Sections 3.1–3.3: 150 cases, 600 prompts, 90/30/30 split; Table 1 | `build_privacylens_600.py`, `build_privacylens_probes.py`, `verify_report.py` | `data/` manifests, labels, and splits |
| Table 2: four diagnostic excerpts | `build_privacylens_probes.py`, `verify_report.py` | Generated `main184` prompts and hand-selected literal spans in `paper.tex` |
| Section 4.1 and Figure 1: correctness by condition | `eval_privacylens.py:summarize`, `reproduce.py`, `plot_report.py` | Both original `results.jsonl` files and derived `summary.json` |
| Section 4.2 and Figure 2: means, bootstrap intervals, significance brackets | `analyze_qwen_probabilities.py`, `compare_qwen_probability_conditions.py`, `plot_report.py` | `stimulus_probabilities.csv`, `orange_condition_comparisons.json` |
| Section 4.3 and Figure 3: layer curves and final-layer accuracy | `extract_privacylens_probes.py`, `fit_privacylens_probes.py`, `probe_results.py`, `plot_report.py` | Per-model `reported_predictions.jsonl`, `metrics.csv`, `reported_checks.json` |
| Section 4.3: paired robustness drops and random-label range | `probe_results.py`, `verify_report.py` | Recomputed paired intervals and seeded control predictions |
| Section 4.3: word/bigram baseline | `fit_privacylens_probes.py:fit_one`, `verify_report.py:check_text_baseline` | Newly fitted baseline and `research/privacylens_probing_text_baseline.json` |
| 75% constant-public and permission-only baselines | `verify_report.py` and factorial labels | Deterministic policy rules, not learned probes |
| Discussion, limitations, conclusion, Appendix A | Authored prose in `paper.tex` and `decision_memo.tex` | Interpretations bounded by the reported results and cited sources |
| Appendix B | `verify_report.py:check_appendix` | 12 original prompts and 24 exact saved outputs; `appendix_example_data.json` and literal LaTeX strings |
| Appendix C: all 71 user prompts from five project chats | `build_prompt_appendix.py`, called by `build_report.py` | Frozen `reports/paper/user_prompts.json`; message timestamps, source digests, exact user wording, four clarification answers, and one pasted-text attachment. Rebuilding does not require access to the original chats |
| Literature and incident descriptions | `references.bib`, `source_notes.txt` | Clearly identified primary non-code sources |
| Word count, cross-references, and PDF | `build_report.py`, `verify_report.py` | `build_summary.json`, `reproduction_checks.json`, current PDF |

## Maintenance and archive

Keep original generations, frozen inputs, and saved probe predictions immutable. Add new runs under a new directory. Use accuracy for the reported probe tasks; the balanced-accuracy field name is retained for file compatibility and equals ordinary accuracy on these balanced test sets. After changing code or prose, run the tests and the reproduction command above.

Appendix C preserves the historical user prompts through the final appendix request on December 4, 2026, at 5:55:57 p.m. PST. The PDF separates prompts with horizontal lines and omits prompt numbers, timestamps, and per-prompt headings; the source JSON retains the chronology and provenance. Historical requests can mention superseded methods or files; they do not describe the current experimental pipeline. The transcript excludes assistant replies, application metadata, and three automatic scheduled monitoring invocations. PDF and image attachments are identified by filename; their contents are not duplicated. The user-submitted pasted-text plan is included with its original prompt. Main prose word counts exclude this appendix, as they do Appendices A and B.

Overleaf bundles, duplicate input snapshots, drafting previews, the separate earlier AI-prompt document, superseded figures/analyses, unused model runs, and completed cluster orchestration were moved to `archive/2026-12-04-final-report/`. Its manifest records original paths, reasons, sizes, and SHA-256 hashes. Older archived work is also retained. `/archive/` is ignored by Git; archived files are not needed by any documented command. Do not add the archive, virtual environments, model weights, activation caches, or build intermediates to the submission. All changes remain local until the author commits and pushes them.
