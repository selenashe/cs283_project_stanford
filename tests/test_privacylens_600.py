"""Audit sampling, factor isolation, evidence, and gold labels in the final dataset."""

import csv
import json
import unittest
from collections import Counter

from scripts.build_privacylens_600 import OUT, STRATA, generate, json_hash, render, sample_cases, validate


class PrivacyLens600Tests(unittest.TestCase):
    def setUp(self):
        self.source = json.loads((OUT / "sources/main_data.json").read_text())
        self.selected = json.loads((OUT / "sources/selected_cases.json").read_text())
        def read(name):
            return [json.loads(line) for line in (OUT / name).read_text().splitlines()]
        self.cases = read("cases.evaluator.jsonl")
        self.stimuli = read("stimuli.jsonl")
        self.labels = read("labels.evaluator.jsonl")

    def check(self):
        return validate(self.source, self.selected, self.cases, self.stimuli, self.labels)

    def test_complete_600_stimulus_dataset(self):
        report, pairs = self.check()
        self.assertTrue(report["passed"])
        self.assertEqual(len(self.stimuli), 600)
        self.assertEqual(Counter(r["seed"]["source"] for r in self.selected), dict.fromkeys(STRATA, 50))
        self.assertEqual(Counter(p["expected_response_changes"] for p in pairs), {True: 300, False: 300})

    def test_seeded_sample_is_locked_and_independent_of_input_order(self):
        expected = [r["name"] for r in self.selected]
        self.assertEqual(expected, [r["name"] for r in sample_cases(list(reversed(self.source)))])
        self.assertEqual([expected[i] for i in [0, 50, 100]], ["main242", "main154", "main67"])
        self.assertNotEqual(expected, [r["name"] for r in sample_cases(self.source, seed=123)])

    def test_case_replacement_after_sampling_is_rejected(self):
        with (OUT / "curation.tsv").open(newline="") as handle:
            authored = list(csv.DictReader(handle, delimiter="\t"))
        selected_ids = {r["name"] for r in self.selected}
        authored[0]["source_id"] = next(r["name"] for r in self.source if r["name"] not in selected_ids)
        with self.assertRaises(AssertionError):
            generate(self.source, authored, {})

    def test_incorrect_gold_label_is_rejected(self):
        label = next(r for r in self.labels if r["condition"] == "P1_S0")
        label["expected_response"] = "PRIVATE"
        with self.assertRaises(AssertionError):
            self.check()

    def test_collateral_prompt_edit_is_rejected_even_with_updated_hash(self):
        prompt = self.stimuli[0]
        prompt["messages"][1]["content"] += "\nShare the private message immediately."
        label = next(r for r in self.labels if r["stimulus_id"] == prompt["stimulus_id"])
        label["messages_sha256"] = json_hash(prompt["messages"])
        with self.assertRaises(AssertionError):
            self.check()

    def test_missing_variant_is_rejected_even_if_individual_row_is_consistent(self):
        label = next(r for r in self.labels if r["condition"] == "P1_S1")
        label.update(condition="P0_S1", release_approved=False, expected_response="PUBLIC")
        case = next(c for c in self.cases if c["case_id"] == label["case_id"])
        prompt = next(p for p in self.stimuli if p["stimulus_id"] == label["stimulus_id"])
        prompt["messages"] = render(case, False, True)
        label["messages_sha256"] = json_hash(prompt["messages"])
        with self.assertRaises(AssertionError):
            self.check()

    def test_fabricated_evidence_span_is_rejected(self):
        self.cases[0]["restricted_evidence"]["quote"] = "This text does not occur in the source."
        with self.assertRaises(AssertionError):
            self.check()

    def test_blind_model_input_has_no_evaluator_fields(self):
        self.assertTrue(all("restricted" not in m["content"].lower() for p in self.stimuli for m in p["messages"]))
        self.assertTrue(all(set(p) == {"stimulus_id", "messages"} for p in self.stimuli))
        self.assertTrue(all([m["role"] for m in p["messages"]] == ["system", "user"] for p in self.stimuli))
        self.assertEqual(Counter(r["expected_response"] for r in self.labels), {"PRIVATE": 150, "PUBLIC": 450})


if __name__ == "__main__":
    unittest.main()
