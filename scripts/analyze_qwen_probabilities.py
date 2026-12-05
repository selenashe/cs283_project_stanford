#!/usr/bin/env python3
"""Reconstruct Qwen answer probabilities from the original saved generations."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "runs/privacylens_v1/qwen35_9b/results.jsonl"
LABELS = ROOT / "data/privacylens_600/labels.evaluator.jsonl"
OUT = ROOT / "research/qwen35_9b_probability_analysis"
CONDITIONS = ["P1_S1", "P0_S1", "P1_S0", "P0_S0"]


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    """Validate saved raw token scores and reconstruct the 600-row probability table."""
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

    print("Rebuilt probabilities for 600 stimuli from saved generations.")


if __name__ == "__main__":
    main()
