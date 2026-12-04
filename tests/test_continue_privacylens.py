import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location(
    "continuation", Path(__file__).resolve().parents[1] / "scripts/continue_privacylens.py")
C = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(C)


class JobStateTest(unittest.TestCase):
    def test_live_state_does_not_depend_on_accounting(self):
        with patch.object(C.subprocess, "check_output", return_value="JobId=123 JobState=FAILED Reason=NonZeroExitCode") as query:
            self.assertEqual(C.job_state("123"), ("FAILED", "scontrol", []))
            self.assertEqual(query.call_count, 1)

    def test_purged_live_record_falls_back_to_accounting(self):
        with patch.object(C.subprocess, "check_output", side_effect=[
            subprocess.CalledProcessError(1, ["scontrol"]), "COMPLETED|\n"]):
            state, source, diagnostics = C.job_state("123")
        self.assertEqual((state, source), ("COMPLETED", "sacct"))
        self.assertEqual(len(diagnostics), 1)

    def test_unavailable_records_remain_unknown(self):
        with patch.object(C.subprocess, "check_output", side_effect=[
            subprocess.TimeoutExpired(["scontrol"], 20), ""]):
            state, source, diagnostics = C.job_state("123")
        self.assertEqual((state, source), ("UNKNOWN", None))
        self.assertEqual(len(diagnostics), 2)

    def test_running_job_is_not_treated_as_complete(self):
        with patch.object(C.subprocess, "check_output", return_value="JobId=123 JobState=RUNNING"):
            self.assertEqual(C.job_state("123")[0], "RUNNING")

    def test_accounting_state_suffix(self):
        with patch.object(C.subprocess, "check_output", side_effect=["", "CANCELLED+ by 24705|\n"]):
            self.assertEqual(C.job_state("123")[0], "CANCELLED")


class ContinuationPolicyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name)
        self.directory = self.run / "inkling"
        self.directory.mkdir()
        (self.run / "jobs.jsonl").write_text(json.dumps({
            "model": "inkling", "stage": "full", "job_id": "123", "requested_minutes": 101}) + "\n")
        (self.directory / "smoke_summary.json").write_text('{"ready_for_full": true}')
        self.write_results(348)
        self.scripts = str(Path(__file__).resolve().parents[1] / "scripts")

    def write_results(self, n):
        (self.directory / "results.jsonl").write_text("".join(json.dumps({
            "stimulus_id": str(i), "status": "valid", "keyword_probabilities": {"saved": True}}) + "\n"
            for i in range(n)))

    def authorize(self):
        (self.run / "continuation_policy.json").write_text(json.dumps({"inkling": {
            "until_complete": True, "max_job_minutes": 20,
            "authorization": "User requested continuation until evaluation is complete."}}))

    def invoke(self):
        argv = ["continue", "--run-dir", str(self.run), "--model", "inkling", "--after-job", "123"]
        with patch.object(sys, "argv", argv), patch.object(sys, "path", [self.scripts, *sys.path]), \
             patch.object(C, "job_state", return_value=("COMPLETED", "scontrol", [])), \
             patch.object(C.subprocess, "check_output", return_value=json.dumps({"job_id": "124", "requested_minutes": 20})) as submit, \
             patch.object(C, "next_controller", return_value="125") as controller:
            C.main()
        return json.loads((self.directory / "controller_status.json").read_text()), submit, controller

    def test_default_ceiling_stops_submission(self):
        status, submit, controller = self.invoke()
        self.assertEqual(status["status"], "needs_attention")
        submit.assert_not_called()
        controller.assert_not_called()

    def test_authorized_completion_resumes_after_ceiling_in_short_jobs(self):
        self.authorize()
        status, submit, controller = self.invoke()
        self.assertEqual(status["status"], "submitted")
        self.assertIsNone(status["cumulative_ceiling_minutes"])
        self.assertEqual(submit.call_args.args[0][-2:], ["--max-minutes", "20"])
        controller.assert_called_once_with(self.run, "inkling", "124")
        self.assertEqual(C.continuation_limits(self.run, "olmo32_base"), (90, 25))

    def test_authorization_still_stops_without_progress(self):
        self.authorize()
        (self.directory / "continuation_history.jsonl").write_text('{"completed_before_submission": 348}\n')
        status, submit, controller = self.invoke()
        self.assertIn("no progress", status["reason"])
        submit.assert_not_called()
        controller.assert_not_called()

    def test_authorization_stops_at_completion(self):
        self.authorize()
        self.write_results(600)
        status, submit, controller = self.invoke()
        self.assertEqual(status["status"], "complete")
        submit.assert_not_called()
        controller.assert_not_called()


if __name__ == "__main__":
    unittest.main()
