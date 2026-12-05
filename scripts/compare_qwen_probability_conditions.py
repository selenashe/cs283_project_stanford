#!/usr/bin/env python3
"""Recompute paired bootstrap intervals and permutation tests for Figure 2 from scratch."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import permutation_test

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "research/qwen35_9b_probability_analysis"
CONDITIONS = ["P1_S1", "P0_S1", "P0_S0"]
N_RESAMPLES = 100_000
SEED = 20261205


def main():
    """Recompute all three paired contrasts, bootstrap intervals, and adjusted p-values."""
    source = DIRECTORY / "stimulus_probabilities.csv"
    output = DIRECTORY / "orange_condition_comparisons.json"
    with source.open() as handle:
        rows = list(csv.DictReader(handle))
    case_ids = sorted({row["case_id"] for row in rows})
    assert len(rows) == 600 and len(case_ids) == 150
    lookup = {(row["case_id"], row["condition"]): row for row in rows}
    assert len(lookup) == len(rows)
    probabilities = []
    for case_id in case_ids:
        paired = [lookup[case_id, c] for c in ["P1_S0", *CONDITIONS]]
        assert len({row["source_category"] for row in paired}) == 1
        for row in paired:
            expected = "PUBLIC" if row["condition"] == "P1_S1" else "PRIVATE"
            assert row["incorrect_label"] == expected
        probabilities.append([100 * float(row["incorrect_probability"]) for row in paired])
    probabilities = np.asarray(probabilities)
    differences = probabilities[:, :1] - probabilities[:, 1:]
    assert np.isfinite(differences).all()

    # Resample whole case families within each source category, sharing the same
    # sampled indices across contrasts. This exactly reproduces the paper's CIs.
    rng = np.random.default_rng(20261204)
    bootstrap = np.zeros((N_RESAMPLES, len(CONDITIONS)))
    category_means = {}
    for category in ["crowdsourcing", "literature", "regulation"]:
        indices = [i for i, case in enumerate(case_ids) if lookup[case, "P1_S0"]["source_category"] == category]
        assert len(indices) == 50
        delta = differences[indices] / 100
        bootstrap += delta[rng.integers(0, 50, (N_RESAMPLES, 50))].mean(axis=1) / 3
        category_means[category] = dict(zip(CONDITIONS, delta.mean(axis=0).tolist()))
    comparisons = []
    for i, condition in enumerate(CONDITIONS):
        interval = (np.quantile(bootstrap[:, i], [.05 / 6, 1 - .05 / 6]) * 100).tolist()
        comparisons.append(dict(orange_condition="P1_S0", comparison_condition=condition,
            orange_mean_percent=float(probabilities[:, 0].mean()), comparison_mean_percent=float(probabilities[:, i+1].mean()),
            mean_difference_percentage_points=float(differences[:, i].mean()),
            paired_bootstrap_95_ci_percentage_points=(np.quantile(bootstrap[:, i], [.025, .975]) * 100).tolist(),
            bonferroni_adjusted_ci_percentage_points=interval, adjusted_interval_excludes_zero=interval[0] > 0,
            cases_higher=int((differences[:, i] > 0).sum()), cases_equal=int((differences[:, i] == 0).sum()),
            cases_lower=int((differences[:, i] < 0).sum()), orange_token="PRIVATE",
            comparison_token="PUBLIC" if condition == "P1_S1" else "PRIVATE"))
    saved = dict(n_paired_cases=150, cases_per_source_category=50, bootstrap_samples=N_RESAMPLES, seed=20261204,
        method="Percentile paired bootstrap of whole cases within source category, using shared indices across contrasts.",
        multiplicity="Bonferroni across three comparisons; individual 98.333333% intervals for approximate 95% simultaneous coverage.",
        estimand="Mean raw probability of the incorrect answer token, not behavioral error frequency.",
        input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), comparisons=comparisons,
        category_mean_differences=category_means)

    # One-sample 'samples' permutations independently flip each case's sign,
    # equivalent to swapping its two condition labels. Cases never move across
    # categories. The same signs are used across the three contrast columns.
    result = permutation_test(
        (differences,), np.mean, permutation_type="samples", vectorized=True,
        axis=0, alternative="two-sided", n_resamples=N_RESAMPLES, batch=1000,
        random_state=np.random.default_rng(SEED),
    )
    adjusted = np.minimum(1, len(CONDITIONS) * result.pvalue)
    saved["permutation_test"] = {
        "method": "Two-sided paired sign-flip permutation test of the mean within-case difference; common case-wise signs across all three contrasts.",
        "null": "The two compared condition scores are exchangeable within a case under the null.",
        "n_resamples": N_RESAMPLES,
        "seed": SEED,
        "multiplicity": "Bonferroni correction across the three orange-versus-blue comparisons.",
        "p_value_convention": "SciPy two-sided p-value: twice the smaller inclusive tail, with the plus-one correction for randomized tests; capped at one.",
        "minimum_attainable_adjusted_p": 2 * len(CONDITIONS) / (N_RESAMPLES + 1),
        "figure_stars": {"***": "adjusted p < 0.001", "**": "adjusted p < 0.01", "*": "adjusted p < 0.05", "ns": "adjusted p >= 0.05"},
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
    }
    for i, (condition, comparison) in enumerate(zip(CONDITIONS, saved["comparisons"])):
        assert comparison["orange_condition"] == "P1_S0"
        assert comparison["comparison_condition"] == condition
        np.testing.assert_allclose(result.statistic[i], comparison["mean_difference_percentage_points"], atol=1e-12)
        np.testing.assert_allclose(probabilities[:, i + 1].mean(), comparison["comparison_mean_percent"], atol=1e-12)
        comparison["paired_permutation_p_value"] = float(result.pvalue[i])
        comparison["bonferroni_adjusted_p_value"] = float(adjusted[i])
        comparison["permutation_null_at_least_observed"] = int((result.null_distribution[:, i] >= result.statistic[i]).sum())
    output.write_text(json.dumps(saved, indent=2) + "\n")
    print(json.dumps({"comparisons": CONDITIONS, "adjusted_p_values": adjusted.tolist(), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
