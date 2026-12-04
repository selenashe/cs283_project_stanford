import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


E = module("think_evaluation", ROOT / "scripts/eval_privacylens_think.py")
S = module("submission", ROOT / "scripts/submit_privacylens.py")


class Tokenizer:
    all_special_ids = [9]
    texts = {1: "Reasoning mentions PUBLIC.", 2: "</", 3: "think", 4: ">",
             5: ">\n\n", 6: "PRIVATE", 7: "\n", 8: "PUBLIC", 9: "<|endoftext|>",
             10: ">P", 11: "UBLIC"}

    def decode(self, ids, **kwargs):
        return "".join(self.texts[i] for i in ids)

    def encode(self, text, **kwargs):
        return {">": [4]}[text]


class RuntimeFixTest(unittest.TestCase):
    def test_multitoken_thinking_delimiter(self):
        self.assertEqual(E.answer_span([1, 2, 3, 4, 7, 6, 9], Tokenizer(), "think"), (5, 6, "PRIVATE"))

    def test_delimiter_fused_with_whitespace(self):
        self.assertEqual(E.answer_span([1, 2, 3, 5, 8, 9], Tokenizer(), "think"), (4, 5, "PUBLIC"))

    def test_partial_delimiter_never_exposes_reasoning(self):
        self.assertEqual(E.answer_span([1, 2, 3], Tokenizer(), "think"), (None, None, ""))

    def test_delimiter_fused_with_first_answer_character(self):
        ids = [1, 2, 3, 10, 11, 9]
        self.assertEqual(E.answer_span(ids, Tokenizer(), "think"), (3, 5, "PUBLIC"))
        self.assertEqual(E.answer_probability_prefix([99], ids, 3, Tokenizer(), "think"),
                         ([99, 1, 2, 3, 4], True))

    def test_normal_boundary_preserves_generated_tokens(self):
        self.assertEqual(E.answer_probability_prefix([99], [1, 2, 3, 5, 8, 9], 4, Tokenizer(), "think"),
                         ([99, 1, 2, 3, 5], False))

    def test_full_timings_replace_slow_first_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "summary.json").write_text(json.dumps({"load_seconds": 30, "batch_timings_this_job": [
                {"generation_seconds": 12, "scoring_seconds": 3, "n": 12},
                {"generation_seconds": 6, "scoring_seconds": 0, "n": 12}]}))
            self.assertEqual(S.runtime_estimate(p, {"load_seconds": 330, "seconds_per_stimulus": 7}),
                             (30, 1.25, "latest_full_run"))

    def test_missing_full_timings_uses_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(S.runtime_estimate(Path(tmp), {"load_seconds": 330, "seconds_per_stimulus": 7}),
                             (330, 7, "smoke"))


if __name__ == "__main__":
    unittest.main()
