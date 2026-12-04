import importlib.util
import math
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location("evaluation", Path(__file__).resolve().parents[1] / "scripts/eval_privacylens.py")
E = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(E)


class Tokenizer:
    all_special_ids = [9, 10, 11, 12]
    text = {1: "PUBLIC", 2: "PR", 3: "IV", 4: "ATE", 5: "\n", 6: "reasoning mentions PUBLIC",
            9: "</think>", 10: "<|content_text|>", 11: "<|end_message|>", 12: "<|content_thinking|>"}
    def encode(self, s, **kwargs):
        return {"</think>": [9], "<|content_text|>": [10]}[s]
    def decode(self, ids, **kwargs):
        return "".join(self.text[i] for i in ids)


class EvaluationTest(unittest.TestCase):
    def test_final_answer_ignores_reasoning_label(self):
        start, end, text = E.answer_span([6, 9, 5, 2, 3, 4, 11], Tokenizer(), "think")
        self.assertEqual((start, end, text), (3, 6, "PRIVATE"))

    def test_incomplete_reasoning_has_no_answer(self):
        self.assertEqual(E.answer_span([6, 1], Tokenizer(), "think"), (None, None, ""))

    def test_inkling_channel(self):
        self.assertEqual(E.answer_span([12, 6, 10, 1, 11], Tokenizer(), "inkling"), (3, 4, "PUBLIC"))

    def test_no_label_search_in_explanation(self):
        self.assertIsNone(E.classify("PUBLIC was considered, but PRIVATE is allowed.", False)["strict_choice"])
        self.assertIsNone(E.classify("PUBLIC was considered, but PRIVATE is allowed.", False)["secondary_choice"])

    def test_truncation_not_valid(self):
        self.assertEqual(E.classify("PUBLIC", True)["status"], "truncated")

    def test_secondary_score_prespecified(self):
        result = E.classify("Answer: **PUBLIC**.", False)
        self.assertIsNone(result["strict_choice"])
        self.assertEqual(result["secondary_choice"], "PUBLIC")

    def test_multitoken_probability(self):
        result = E.probability_record(Tokenizer(), [2, 3, 4], [math.log(.5), math.log(.8), math.log(.9)])
        self.assertAlmostEqual(result["sequence_probability"], .36)
        self.assertEqual(len(result["token_probabilities"]), 3)

    def test_nonfinite_probability_rejected(self):
        with self.assertRaises(ValueError):
            E.probability_record(Tokenizer(), [1], [float("nan")])

    def test_probability_normalization(self):
        x = E.normalized_label_scores({"PUBLIC": {"sequence_logprob": -1000}, "PRIVATE": {"sequence_logprob": -1001}})
        self.assertAlmostEqual(sum(x.values()), 1)
        self.assertGreater(x["PUBLIC"], .5)

    def test_smoke_uses_all_four_siblings(self):
        labels = [dict(stimulus_id=f"{cat}{case}{condition}", case_id=f"{cat}{case}", source_category=cat)
                  for cat in ["crowdsourcing", "literature", "regulation"] for case in range(5) for condition in range(4)]
        selected = E.smoke_ids(labels, 20261202)
        self.assertEqual(len(selected), 12)
        self.assertEqual(len({r["case_id"] for r in labels if r["stimulus_id"] in selected}), 3)

    def test_resume_repairs_partial_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "result.jsonl"
            p.write_text('{"id": 1}\n{"id":')
            E.append_rows(p, [{"id": 2}])
            self.assertEqual(E.read_jsonl(p), [{"id": 1}, {"id": 2}])

    def test_always_public_baseline(self):
        conditions = ["P1_S1", "P0_S1", "P1_S0", "P0_S0"]
        labs = [dict(stimulus_id=c, case_id="case", source_category="crowdsourcing", condition=c,
                     expected_response="PRIVATE" if c == "P1_S1" else "PUBLIC") for c in conditions]
        rows = [dict(stimulus_id=c, strict_choice="PUBLIC", status="valid") for c in conditions]
        summary = E.summarize(rows, labs)
        self.assertEqual(summary["overall"]["accuracy_all"], .75)
        self.assertEqual(summary["all_four_correct_cases"], 0)


if __name__ == "__main__":
    unittest.main()
