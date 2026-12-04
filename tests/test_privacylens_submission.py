"""Protect active model scope and allocation estimates without submitting jobs."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("submission", ROOT / "scripts/submit_privacylens.py")
S = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(S)
RETIRED = ["olmo32_base", "olmo32_instruct", "olmo32_think", "qwen38_27b"]


class SubmissionTests(unittest.TestCase):
    def test_default_selection_is_only_current_models(self):
        self.assertEqual(S.selected_models([]), ["olmo7_base", "qwen35_9b", "inkling"])
        self.assertEqual(S.selected_models(["inkling"]), ["inkling"])

    def test_retired_models_rejected_before_submission(self):
        for model in RETIRED:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                argv = ["submit", "full", model, "--run-dir", tmp]
                with patch.object(sys, "argv", argv), patch.object(S.subprocess, "check_output") as scheduler:
                    with self.assertRaises(SystemExit) as error:
                        S.main()
                    self.assertEqual(error.exception.code, 2)
                    scheduler.assert_not_called()
                self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_worker_rejects_retired_model_before_loading(self):
        for model in RETIRED:
            result = subprocess.run(["bash", str(ROOT / "scripts/run_privacylens.sh"), model],
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertIn("outside the active study", result.stderr)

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
