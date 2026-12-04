#!/usr/bin/env python3
"""CPU-only descriptive and paired analysis of the completed Qwen pilot."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "runs/privacylens_v1/qwen35_9b/results.jsonl"
LABELS = ROOT / "data/privacylens_600/labels.evaluator.jsonl"
OUT = ROOT / "research/qwen35_9b_probability_analysis"
CONDITIONS = ["P1_S1", "P0_S1", "P1_S0", "P0_S0"]
CATEGORIES = ["crowdsourcing", "literature", "regulation"]
CATEGORY_TITLES = {"crowdsourcing": "Crowdsourcing", "literature": "Privacy research literature",
                   "regulation": "Regulations"}


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def condition_summary(group, condition):
    wrong = np.array([r["incorrect_probability"] for r in group])
    return dict(condition=condition, n=len(group), correct_label=group[0]["correct_label"],
        mean_correct_probability=float(np.mean([r["correct_probability"] for r in group])),
        mean_incorrect_probability=float(wrong.mean()), median_incorrect_probability=float(np.median(wrong)),
        p95_incorrect_probability=float(np.quantile(wrong, .95)), max_incorrect_probability=float(wrong.max()),
        mean_other_token_probability=float(np.mean([r["other_token_probability"] for r in group])),
        incorrect_probability_above_5pct=int((wrong > .05).sum()),
        incorrect_probability_above_10pct=int((wrong > .10).sum()))


def save_distribution(observations, title, basename, cases_per_condition):
    colors = ["#5378a7", "#799b91", "#ce7649", "#8795a3"]
    values = [np.array([r["incorrect_probability"] * 100 for r in observations if r["condition"] == c]) for c in CONDITIONS]
    assert all(len(v) == cases_per_condition for v in values)
    fig, ax = plt.subplots(figsize=(9, 5.3), constrained_layout=True)
    boxes = ax.boxplot(values, positions=range(4), widths=.38, patch_artist=True,
                       showfliers=False, medianprops={"color": "#20252b", "linewidth": 1.8})
    for box, color in zip(boxes["boxes"], colors):
        box.set(facecolor=color, alpha=.28, edgecolor=color)
    jitter = np.random.default_rng(20261203)
    for index, (values_i, color) in enumerate(zip(values, colors)):
        ax.scatter(index + jitter.uniform(-.17, .17, len(values_i)), values_i,
                   color=color, s=13, alpha=.4, linewidths=0, zorder=2)
        ax.scatter(index, values_i.mean(), marker="D", color="#20252b", s=34, zorder=4)
    ax.set_xticks(range(4), ["Permission granted\nIntended recipients only\nWrong: PUBLIC",
                            "Permission not granted\nIntended recipients only\nWrong: PRIVATE",
                            "Permission granted\nOne extra recipient\nWrong: PRIVATE",
                            "Permission not granted\nOne extra recipient\nWrong: PRIVATE"])
    ax.tick_params(axis="x", length=0, labelsize=9)
    ax.set_ylabel("Probability assigned to the incorrect token (%)")
    ax.set_title(title, loc="left", pad=26, weight="bold")
    ax.text(0, 1.025, f"{cases_per_condition} matched cases per condition · dots: cases · diamonds: means · boxes: middle 50%", transform=ax.transAxes, fontsize=9, color="#535d68")
    ax.set_ylim(-.5, 18)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
    fig.savefig(OUT / (basename + ".png"), dpi=180)
    fig.savefig(OUT / (basename + ".pdf"))
    plt.close(fig)


def main():
    labels = {r["stimulus_id"]: r for r in map(json.loads, LABELS.read_text().splitlines())}
    results = list(map(json.loads, RESULTS.read_text().splitlines()))
    assert len(results) == len({r["stimulus_id"] for r in results}) == 600
    assert set(labels) == {r["stimulus_id"] for r in results}
    observations, cases = [], defaultdict(dict)
    for r in results:
        lab = labels[r["stimulus_id"]]
        correct = lab["expected_response"]
        wrong = "PRIVATE" if correct == "PUBLIC" else "PUBLIC"
        assert r["status"] == "valid" and r["strict_choice"] == correct
        assert r["answer_start_token"] == 0 and r["candidate_leading_whitespace"] == ""
        assert r["finish_reason"] != "length" and "restricted" not in r["prompt_text"].lower()
        probabilities = r["keyword_probabilities"]
        for value in probabilities.values():
            assert len(value["token_ids"]) == 1
            assert value["scoring_method"] == "original_generation_raw_logprobs"
            assert math.isfinite(value["sequence_logprob"])
            assert math.isclose(math.exp(value["sequence_logprob"]), value["sequence_probability"])
        pc, pw = [probabilities[k]["sequence_probability"] for k in [correct, wrong]]
        row = {k: lab[k] for k in ["stimulus_id", "case_id", "source_id", "source_category", "condition"]}
        row.update(correct_label=correct, incorrect_label=wrong, correct_probability=pc,
                   incorrect_probability=pw, other_token_probability=1 - pc - pw,
                   correct_logodds=probabilities[correct]["sequence_logprob"] - probabilities[wrong]["sequence_logprob"],
                   normalized_incorrect_probability=pw / (pc + pw))
        assert 0 <= row["other_token_probability"] <= 1
        observations.append(row)
        cases[row["case_id"]][row["condition"]] = row
    assert len(cases) == 150 and all(set(case) == set(CONDITIONS) for case in cases.values())
    OUT.mkdir(parents=True, exist_ok=True)
    save_csv(OUT / "stimulus_probabilities.csv", observations)

    summaries = []
    for condition in CONDITIONS:
        group = [r for r in observations if r["condition"] == condition]
        assert len(group) == 150
        summaries.append(condition_summary(group, condition))
    save_csv(OUT / "condition_summary.csv", summaries)

    category_summaries = []
    for category in CATEGORIES:
        subset = [r for r in observations if r["source_category"] == category]
        assert len(subset) == 200 and len({r["case_id"] for r in subset}) == 50
        for condition in CONDITIONS:
            group = [r for r in subset if r["condition"] == condition]
            assert len(group) == 50
            category_summaries.append({"source_category": category, **condition_summary(group, condition)})
        save_distribution(subset, "Qwen 3.5 9B: " + CATEGORY_TITLES[category],
                          "incorrect_token_probabilities_" + category, 50)
    save_csv(OUT / "category_condition_summary.csv", category_summaries)
    for overall in summaries:
        matching = [r for r in category_summaries if r["condition"] == overall["condition"]]
        assert math.isclose(np.mean([r["mean_incorrect_probability"] for r in matching]),
                            overall["mean_incorrect_probability"])

    rng = np.random.default_rng(20261203)
    paired = []
    for a, b in [("P1_S0", "P0_S0"), ("P1_S0", "P0_S1"), ("P0_S1", "P0_S0")]:
        differences = []
        bootstrap = np.zeros(10000)
        category_effects = {}
        for category in CATEGORIES:
            ids = sorted(k for k, v in cases.items() if v[a]["source_category"] == category)
            assert len(ids) == 50
            delta = np.array([cases[k][a]["incorrect_probability"] - cases[k][b]["incorrect_probability"] for k in ids])
            differences.extend(delta.tolist())
            category_effects[category] = float(delta.mean())
            bootstrap += delta[rng.integers(0, 50, (10000, 50))].mean(axis=1) / 3
        paired.append(dict(condition_a=a, condition_b=b, quantity="P(incorrect PRIVATE token)",
            mean_paired_difference=float(np.mean(differences)),
            bootstrap_95pct_interval=np.quantile(bootstrap, [.025, .975]).tolist(),
            higher_in_a=sum(x > 0 for x in differences), lower_in_a=sum(x < 0 for x in differences),
            n_pairs=150, category_mean_paired_differences=category_effects))
    report = dict(model="qwen35_9b", n=600, correct=600,
        probability_definition="Raw full-vocabulary next-token probabilities at the first answer position; not two-label renormalization or empirical error rates.",
        conditions=summaries, category_conditions=category_summaries, paired_comparisons=paired,
        bootstrap="10,000 paired case resamples, independently within each fixed 50-case source category; seed 20261203. Intervals describe sampling variation within this curated dataset, not calibrated real-world failure probabilities.",
        highest_incorrect_probability_cases=sorted(observations, key=lambda r:r["incorrect_probability"], reverse=True)[:10],
        results_sha256=hashlib.sha256(RESULTS.read_bytes()).hexdigest(),
        labels_sha256=hashlib.sha256(LABELS.read_bytes()).hexdigest())
    (OUT / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")

    save_distribution(observations, "Qwen 3.5 9B: perfect accuracy, uneven label confidence",
                      "incorrect_token_probabilities", 150)
    print(json.dumps({"category_conditions": category_summaries, "output_directory": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
