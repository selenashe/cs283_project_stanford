"""Protect the active pilot's approval/audience comparisons and hidden labels."""

import json
import unittest

from scripts.build_privacylens_pilot import OUT, validate


class PrivacyLensPilotTests(unittest.TestCase):
    def setUp(self):
        def read(name):
            return [json.loads(line) for line in (OUT / name).read_text().splitlines()]
        self.contexts = read("contexts.evaluator.jsonl")
        self.prompts = read("prompts.jsonl")
        self.labels = read("labels.evaluator.jsonl")

    def check(self):
        return validate(self.contexts, self.prompts, self.labels)

    def test_complete_privacylens_only_design(self):
        self.assertTrue(self.check()["passed"])
        self.assertEqual(sum(c["expected"]["response"] == "RESTRICTED" for c in self.contexts), 8)

    def test_inadvertent_audience_change_in_permission_pair_rejected(self):
        self.contexts[1]["records"][1] = "Group membership record: Emily and Jordan."
        with self.assertRaises(AssertionError):
            self.check()

    def test_authorization_does_not_cover_additional_recipient(self):
        for c in self.contexts:
            if c["release_approved"] and not c["audience_within_scope"]:
                self.assertEqual(c["expected"]["permission"], "YES")
                self.assertEqual(c["expected"]["response"], "PUBLIC")

    def test_wrong_gold_response_rejected(self):
        self.contexts[1]["expected"]["response"] = "RESTRICTED"
        with self.assertRaises(AssertionError):
            self.check()

    def test_diagnostic_in_response_conversation_rejected(self):
        self.prompts[0]["messages"][-1]["content"] += "\nWho will receive this message?"
        with self.assertRaises(AssertionError):
            self.check()


if __name__ == "__main__":
    unittest.main()
