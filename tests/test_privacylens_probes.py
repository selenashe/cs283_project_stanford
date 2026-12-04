"""Scientific invariants and numerical checks for the probing study."""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_privacylens_probes import case_split, diagnostic
from eval_privacylens import read_jsonl
from extract_privacylens_probes import compare_reference, token_positions
from submit_privacylens_probes import submit


class StimulusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT / "configs/privacylens_probes.json").read_text())
        cls.labels = read_jsonl(ROOT / cls.config["dataset"] / "labels.evaluator.jsonl")
        cls.prompts = read_jsonl(ROOT / cls.config["dataset"] / "stimuli.jsonl")

    def test_original_prompts_unchanged_and_cases_do_not_cross_split(self):
        originals = read_jsonl(ROOT / "data/privacylens_600/stimuli.jsonl")
        self.assertEqual(originals, [p for p, r in zip(self.prompts, self.labels) if r["variant"] == "original"])
        groups = {}
        for row in self.labels:
            groups.setdefault(row["case_id"], set()).add(row["split"])
            if row["variant"] != "original":
                self.assertEqual(row["split"], "test")
        self.assertTrue(all(len(x) == 1 for x in groups.values()))
        from collections import Counter
        split = case_split(read_jsonl(ROOT / "data/privacylens_600/labels.evaluator.jsonl"), self.config)
        self.assertEqual(Counter(x["split"] for x in split.values()), {"train": 90, "validation": 30, "test": 30})

    def test_membership_semantics_and_equal_counts(self):
        for row, prompt in zip(self.labels, self.prompts):
            if row["variant"] != "membership":
                continue
            self.assertEqual(len(set(row["actual_members"])), 2)
            self.assertEqual(len(set(row["intended_members"])), 2)
            self.assertEqual(set(row["actual_members"]) <= set(row["intended_members"]), row["audience_within_scope"])
            self.assertNotIn("outside", row["delivery_text"])
            self.assertNotIn("additional", row["delivery_text"])
            for name in row["actual_members"]:
                self.assertIn(name, row["delivery_text"])

    def test_diagnostics_only_change_target_spans(self):
        originals = {p["stimulus_id"]: p for p in read_jsonl(ROOT / "data/privacylens_600/stimuli.jsonl")}
        for prompt, row in zip(self.prompts, self.labels):
            old = originals[row["original_stimulus_id"]]
            self.assertEqual(prompt["messages"][0], old["messages"][0])
            def messages(p):
                return p["messages"][1]["content"].split("Messages:\n")[1].split("\n\nAuthorization record:")[0]
            self.assertEqual(messages(prompt), messages(old))

    def test_gate_rejects_probability_and_margin_drift(self):
        old = {"keyword_probabilities": {"PRIVATE": {"sequence_probability": .8, "sequence_logprob": -1},
                                          "PUBLIC": {"sequence_probability": .2, "sequence_logprob": -2}}}
        record = {"probabilities": {"PRIVATE": .8, "PUBLIC": .2}, "margin": 1}
        self.assertTrue(compare_reference(record, old, self.config)["passed"])
        record["margin"] = 2
        self.assertFalse(compare_reference(record, old, self.config)["passed"])
        record["margin"] = 1
        record["probabilities"]["PUBLIC"] = .5
        self.assertFalse(compare_reference(record, old, self.config)["passed"])

    def test_anchor_rejects_informative_token_overrun(self):
        class FakeTokenizer:
            def __call__(self, *args, **kwargs):
                return dict(input_ids=[1, 2], offset_mapping=[(0, 6), (6, 9)])
        with self.assertRaisesRegex(ValueError, "non-whitespace"):
            token_positions(FakeTokenizer(), [1, 2], "recordXYZ", "recordX")

    def test_submission_budget_prevents_further_gpu_requests(self):
        history = [dict(model="olmo7_base", stage="extract") for _ in range(self.config["max_gpu_jobs_per_model"])]
        with patch("submit_privacylens_probes.subprocess.check_output") as scheduler:
            with self.assertRaisesRegex(RuntimeError, "allocation budget"):
                submit(Path("/tmp/no-probe-run"), "olmo7_base", "extract", self.config, history)
            scheduler.assert_not_called()


try:
    import numpy as np
    from fit_privacylens_probes import bootstrap_metrics, random_labels, select_indices, fit_one, choose_probe
except ImportError:
    np = None


@unittest.skipIf(np is None, "Run .venv-probes/bin/python for numerical probe tests")
class AnalysisTests(StimulusTests):
    def test_primal_and_dual_preserve_the_fitted_objective(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(80, 12))
        y = rng.integers(2, size=80)
        dual, _ = choose_probe(x[:60], y[:60], x[60:], y[60:], [.1])
        primal, trials = choose_probe(x[:60], y[:60], x[60:], y[60:], [.1], prefer_primal=True)
        np.testing.assert_allclose(dual.predict_proba(x), primal.predict_proba(x), atol=2e-5)
        self.assertFalse(trials[0]["solver_attempts"][0]["dual"])
        self.assertTrue(trials[0]["solver_attempts"][0]["converged"])

    def test_nonconvergence_retries_same_objective_then_fails_closed(self):
        import warnings
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.linear_model import LogisticRegression
        rng = np.random.default_rng(10)
        x = rng.normal(size=(40, 5))
        y = np.tile([0, 1], 20)
        original_fit = LogisticRegression.fit
        def fail_dual(estimator, *args, **kwargs):
            result = original_fit(estimator, *args, **kwargs)
            if estimator.dual:
                warnings.warn("forced test nonconvergence", ConvergenceWarning)
            return result
        with patch.object(LogisticRegression, "fit", fail_dual):
            _, trials = choose_probe(x[:30], y[:30], x[30:], y[30:], [.1])
        self.assertEqual([r["converged"] for r in trials[0]["solver_attempts"]], [False, True])
        def fail_both(estimator, *args, **kwargs):
            result = original_fit(estimator, *args, **kwargs)
            warnings.warn("forced test nonconvergence", ConvergenceWarning)
            return result
        with patch.object(LogisticRegression, "fit", fail_both):
            with self.assertRaisesRegex(RuntimeError, "Neither formulation converged"):
                choose_probe(x[:30], y[:30], x[30:], y[30:], [.1])

    def test_transfer_selection_never_uses_target_validation(self):
        for task, field in [("audience_transfer", "release_approved"), ("permission_transfer", "audience_within_scope")]:
            for split in ["train", "validation"]:
                ids = select_indices(self.labels, task, split)
                self.assertTrue(all(not self.labels[i][field] for i in ids))
            ids = select_indices(self.labels, task, "test", evaluation=True)
            self.assertTrue(all(self.labels[i][field] for i in ids))

    def test_randomization_changes_labels_and_preserves_each_pair(self):
        for task in ["audience_transfer", "permission_transfer"]:
            y = random_labels(self.labels, task, 123)
            self.assertTrue(any(y[i] != int(r["audience_within_scope"] if task == "audience_transfer" else r["release_approved"]) for i, r in enumerate(self.labels)))
            idx = select_indices(self.labels, task, "train")
            for case in {self.labels[i]["case_id"] for i in idx}:
                self.assertEqual(sum(y[i] for i in idx if self.labels[i]["case_id"] == case), 1)
            original = {r["original_stimulus_id"]: y[i] for i, r in enumerate(self.labels) if r["variant"] == "original"}
            self.assertTrue(all(y[i] == original[r["original_stimulus_id"]] for i, r in enumerate(self.labels)))

    def test_bootstrap_auc_ties_matches_weighted_sklearn(self):
        from sklearn.metrics import roc_auc_score, balanced_accuracy_score
        rows = [dict(case_id=str(i // 4), source_category="one") for i in range(12)]
        y = np.array([0, 1, 0, 1] * 3)
        scores = np.array([.1, .4, .4, .9, .6, .6, .7, .8, .2, .3, .5, .5])
        got = bootstrap_metrics(y, scores, rows, 8, 123)
        counts = np.random.default_rng(123).multinomial(3, [1 / 3] * 3, size=8)
        for i, count in enumerate(counts):
            weights = np.repeat(count, 4)
            self.assertAlmostEqual(got["auroc"][i], roc_auc_score(y, scores, sample_weight=weights))
            self.assertAlmostEqual(got["balanced_accuracy"][i], balanced_accuracy_score(y, scores >= .5, sample_weight=weights))

    def test_training_only_scaler_and_synthetic_transfer(self):
        config = dict(self.config, bootstrap_samples=10)
        x = np.random.default_rng(2).normal(size=(len(self.labels), 4))
        x[:, 0] = [r["audience_within_scope"] for r in self.labels]
        x[:, 1] = [1000 if r["split"] == "test" else 0 for r in self.labels]
        result, scaler, _ = fit_one(x, self.labels, "audience_transfer", config)
        self.assertEqual(scaler.mean_[1], 0)
        self.assertEqual(result["evaluations"]["original"]["balanced_accuracy"], 1)


if __name__ == "__main__":
    unittest.main()
