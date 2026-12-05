#!/usr/bin/env python3
"""CPU probes with case holdout, validation selection and paired uncertainty."""
import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import time
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from eval_privacylens import read_jsonl, write_json

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("permission", "audience")
STOP = False


def stop_requested(*_):
    global STOP
    STOP = True


def target(row, task):
    if task == "permission":
        return int(row["release_approved"])
    if task == "audience":
        return int(row["audience_within_scope"])
    raise ValueError(f"Unknown reported probe task: {task}")


def select_indices(rows, split, variant="original"):
    return np.array([i for i, r in enumerate(rows)
                     if r["split"] == split and r["variant"] == variant], dtype=int)


def random_labels(rows, task, seed):
    """Permute within each case; preserve sibling labels and class counts.

    This is a random-label sanity check, not a type-memorization selectivity test.
    """
    result = np.array([target(r, task) for r in rows])
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row["variant"] == "original":
            # Retain the seed key used for the original all-condition fits.
            groups[(row["case_id"], True)].append(i)
    mapping = {}
    for key, indices in sorted(groups.items()):
        indices.sort(key=lambda i: rows[i]["condition"])
        local_seed = int(hashlib.sha256(f"{seed}:{key}:{task}".encode()).hexdigest()[:8], 16)
        shuffled = np.random.default_rng(local_seed).permutation(result[indices])
        for index, value in zip(indices, shuffled):
            mapping[rows[index]["original_stimulus_id"]] = int(value)
    return np.array([mapping[r["original_stimulus_id"]] for r in rows])


def choose_probe(xtrain, ytrain, xval, yval, grid, prefer_primal=False):
    """Select regularization by validation loss, retrying equivalent solvers if needed."""
    trials = []
    best = None
    for c in sorted(grid):
        attempts = []
        # Primal and dual solve the same L2 objective, including liblinear's
        # intercept penalty. No labels, C values, weights or tolerances change.
        # Random-label controls are ill-conditioned for dual coordinate descent;
        # start those with the primal solver, independently of validation/test scores.
        for dual in [not prefer_primal, prefer_primal]:
            probe = LogisticRegression(C=c, solver="liblinear", dual=dual, class_weight="balanced",
                                       max_iter=3000, tol=1e-5, random_state=0)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                probe.fit(xtrain, ytrain)
            converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
            attempts.append(dict(dual=dual, converged=converged, iterations=int(probe.n_iter_.max())))
            if converged:
                break
        else:
            raise RuntimeError(f"Neither formulation converged at C={c}; do not publish unchecked estimates")
        probabilities = probe.predict_proba(xval)[:, 1]
        loss = log_loss(yval, probabilities, sample_weight=compute_sample_weight("balanced", yval), labels=[0, 1])
        trials.append(dict(C=c, validation_balanced_log_loss=float(loss), solver_attempts=attempts))
        if best is None or loss < best[0] - 1e-12:
            best = (loss, probe)
    return best[1], trials


def bootstrap_metrics(y, scores, rows, samples, seed):
    """Stratified case resampling with vectorized weighted balanced accuracy."""
    cases = sorted({r["case_id"] for r in rows})
    case_index = {c: i for i, c in enumerate(cases)}
    categories = {r["case_id"]: r["source_category"] for r in rows}
    rng = np.random.default_rng(seed)
    counts = np.zeros((samples, len(cases)), dtype=np.float64)
    for category in sorted(set(categories.values())):
        ids = [case_index[c] for c in cases if categories[c] == category]
        counts[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=samples)
    weights = counts[:, [case_index[r["case_id"]] for r in rows]]
    positive, negative = y == 1, y == 0
    pos = weights[:, positive].sum(1)
    neg = weights[:, negative].sum(1)
    predicted = scores >= .5
    with np.errstate(divide="ignore", invalid="ignore"):
        ba = .5 * (weights[:, positive & predicted].sum(1) / pos + weights[:, negative & ~predicted].sum(1) / neg)
    return dict(balanced_accuracy=ba)


def evaluate(y, scores, rows, config):
    """Return held-out accuracy and category-stratified case-bootstrap intervals."""
    distribution = bootstrap_metrics(y, scores, rows, config["bootstrap_samples"], config["seed"] + 7)
    metrics = dict(balanced_accuracy=float(balanced_accuracy_score(y, scores >= .5)),
                   n=len(rows), cases=len({r["case_id"] for r in rows}))
    metrics["pointwise_95_ci"] = {k: np.nanquantile(v, [.025, .975]).tolist() for k, v in distribution.items()}
    return metrics, distribution


def fit_one(features, rows, task, config, random_seed=None, text=False):
    """Fit training-only preprocessing and a linear probe; evaluate held-out formats."""
    train = select_indices(rows, "train")
    val = select_indices(rows, "validation")
    assert {rows[i]["case_id"] for i in train}.isdisjoint({rows[i]["case_id"] for i in val})
    y = np.array([target(r, task) for r in rows]) if random_seed is None else random_labels(rows, task, random_seed)
    if text:
        transform = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, sublinear_tf=True, max_features=20000)
        xtrain = transform.fit_transform([features[i] for i in train])
        xval = transform.transform([features[i] for i in val])
        allx = transform.transform(features)
    else:
        transform = StandardScaler()
        xtrain = transform.fit_transform(features[train])
        xval = transform.transform(features[val])
        allx = transform.transform(features)
    probe, trials = choose_probe(xtrain, y[train], xval, y[val], config["C_grid"],
                                 prefer_primal=random_seed is not None)
    result = dict(task=task, randomization_seed=random_seed, selected_C=probe.C, validation_trials=trials,
                  n_train=len(train), n_validation=len(val), validation_only_for_selection=True,
                  train_balanced_accuracy=float(balanced_accuracy_score(y[train], probe.predict(xtrain))), evaluations={})
    distributions = {}
    for variant in ["original", "wording", "membership"]:
        idx = select_indices(rows, "test", variant)
        scores = probe.predict_proba(allx[idx])[:, 1]
        subset = [rows[i] for i in idx]
        metrics, distributions[variant] = evaluate(y[idx], scores, subset, config)
        categories = {}
        for category in sorted({r["source_category"] for r in subset}):
            mask = np.array([r["source_category"] == category for r in subset])
            categories[category], _ = evaluate(y[idx][mask], scores[mask], [r for r in subset if r["source_category"] == category], config)
        result["evaluations"][variant] = dict(metrics, by_category=categories,
            predictions=[dict(stimulus_id=r["stimulus_id"], original_stimulus_id=r["original_stimulus_id"],
                              case_id=r["case_id"], condition=r["condition"], source_category=r["source_category"],
                              label=int(label), probability=float(score)) for r, label, score in zip(subset, y[idx], scores)])
    result["paired_diagnostic_differences"] = {}
    for variant in ["wording", "membership"]:
        result["paired_diagnostic_differences"][variant] = {
            k: dict(difference=result["evaluations"][variant][k] - result["evaluations"]["original"][k],
                    pointwise_95_ci=np.nanquantile(distributions[variant][k] - distributions["original"][k], [.025, .975]).tolist())
            for k in ["balanced_accuracy"]}
    # No refit on validation or test; the fitted training-only pipeline is saved.
    return result, transform, probe


def plots(out, layer_names):
    """Export predictions and accuracy tables; report figures use plot_report.py."""
    from probe_results import export_fits, recompute_metrics
    export_fits(out)
    recompute_metrics(out)


def main():
    """Fit the two reported tasks at the answer boundary and save predictions for audit."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["qwen35_9b", "olmo7_base"])
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/reproduced/probes")
    parser.add_argument("--text-only", action="store_true")
    args = parser.parse_args()
    start = time.monotonic()
    config = json.loads((ROOT / "configs/privacylens_probes.json").read_text())
    manifest = json.loads((ROOT / config["dataset"] / "manifest.json").read_text())
    if manifest["protocol"] != config:
        raise RuntimeError("Config differs from the frozen dataset manifest")
    for filename, expected in manifest["dataset_sha256"].items():
        if hashlib.sha256((ROOT / config["dataset"] / filename).read_bytes()).hexdigest() != expected:
            raise RuntimeError("Frozen analysis dataset was modified")
    out = args.run_dir.resolve() / args.model
    fits = out / "fits"
    fits.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(ROOT / config["dataset"] / "labels.evaluator.jsonl")
    prompts = read_jsonl(ROOT / config["dataset"] / "stimuli.jsonl")
    assert [r["stimulus_id"] for r in rows] == [r["stimulus_id"] for r in prompts]
    texts = ["\n\n".join(m["content"] for m in r["messages"]) for r in prompts]
    signal.signal(signal.SIGTERM, stop_requested)
    deadline = start + float(os.environ.get("PROBE_WALLTIME_SECONDS", config["cpu_minutes"] * 60)) - 45
    provenance = dict(config=config, analysis_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        dataset_sha256={f: hashlib.sha256((ROOT / config["dataset"] / f).read_bytes()).hexdigest() for f in ["stimuli.jsonl", "labels.evaluator.jsonl"]},
        versions={x: importlib.metadata.version(x) for x in ["numpy", "scipy", "scikit-learn"]})
    if not args.text_only:
        extraction = json.loads((out / "extraction_metadata.json").read_text())
        if extraction["config"] != config or extraction["dataset"] != manifest["dataset_sha256"]:
            raise RuntimeError("Extraction and analysis protocols differ")
        provenance["extraction_identity_hash"] = extraction["identity_hash"]
    metadata_file = out / "analysis_metadata.json"
    if metadata_file.exists() and json.loads(metadata_file.read_text()) != provenance:
        raise RuntimeError("Analysis provenance changed; use a new run directory")
    write_json(metadata_file, provenance)
    import joblib

    def run_fit(name, features, task, seed=None, text=False, **metadata):
        path = fits / (name + ".json")
        if path.exists():
            return
        if STOP or time.monotonic() >= deadline:
            raise TimeoutError("Saved completed fits; resume in the next CPU allocation")
        result, transform, probe = fit_one(features, rows, task, config, seed, text)
        result.update(metadata)
        result["analysis_code_sha256"] = provenance["analysis_code_sha256"]
        tmp = fits / (name + ".joblib.tmp")
        joblib.dump(dict(transform=transform, probe=probe), tmp)
        tmp.replace(fits / (name + ".joblib"))
        write_json(path, result)
        print(json.dumps(dict(event="fit_saved", name=name, C=result["selected_C"])), flush=True)

    try:
        with threadpool_limits(limits=1):
            for task in TASKS:
                run_fit("text_" + task, texts, task, text=True)
            if args.text_only:
                return
            extraction = json.loads((out / "extraction_metadata.json").read_text())
            if not json.loads((out / "smoke.json").read_text())["passed"]:
                raise RuntimeError("Extraction smoke gate has not passed")
            layer_names = extraction["layer_names"]
            states, records = [], []
            for row in rows:
                with np.load(out / "activations" / (row["stimulus_id"] + ".npz"), allow_pickle=False) as f:
                    record = json.loads(str(f["record"]))
                    if record["identity_hash"] != extraction["identity_hash"] or record["stimulus_id"] != row["stimulus_id"]:
                        raise RuntimeError("Activation provenance mismatch")
                    states.append(f["states"])
                    records.append(record)
            states = np.stack(states)
            reference_flags = [r["stimulus_id"] for r in records if "reference_comparison" in r and not r["reference_comparison"]["passed"]]
            write_json(out / "extraction_audit.json", dict(n=len(records), reference_probability_flags=reference_flags,
                max_probability_abs_error=max(max(r["reference_comparison"]["probability_abs_errors"].values()) for r in records if "reference_comparison" in r),
                max_margin_abs_error=max(r["reference_comparison"]["margin_abs_error"] for r in records if "reference_comparison" in r)))
            # Real-label curves first; controls at predeclared depths, no test-driven selection.
            for seed in [None] + config["randomization_seeds"]:
                for layer, layer_name in enumerate(layer_names):
                    if seed is not None and layer not in config["randomization_layers"]:
                        continue
                    for position, position_name in enumerate(config["positions"]):
                        if position_name != "answer":
                            continue
                        features = states[:, layer, position, :]
                        for task in TASKS:
                            name = f"{position_name}_{layer:02d}_{task}_" + ("real" if seed is None else f"random{seed}")
                            run_fit(name, features, task, seed, layer=layer, layer_name=layer_name, position=position_name)
            plots(out, layer_names)
        write_json(out / "analysis_progress.json", dict(complete=True, fits=sum(
            json.loads(p.read_text())["task"] in TASKS for p in fits.glob("*.json")), elapsed_seconds=time.monotonic() - start))
    except TimeoutError:
        write_json(out / "analysis_progress.json", dict(complete=False, fits=len(list(fits.glob("*.json"))), elapsed_seconds=time.monotonic() - start))


if __name__ == "__main__":
    main()
