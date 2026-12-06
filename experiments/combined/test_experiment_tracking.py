import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiment_tracking import record_run, rebuild_index


class ExperimentTrackingTests(unittest.TestCase):
    def test_runs_preserve_history_and_candidate_details(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch("experiment_tracking._git", return_value="test"):
            output = Path(directory)
            first = record_run("sweep", {
                "rows": [{"configuration": "D", "assignment_score": .58,
                          "proxy_candidates": [{"max_fpr": .03}]}], "seed": 42,
            }, output)
            original = first.read_bytes()
            second = record_run("sweep", {"rows": [{"configuration": "D", "assignment_score": .59}]}, output)
            self.assertNotEqual(first, second)
            self.assertEqual(original, first.read_bytes())
            self.assertEqual(json.loads(first.read_text())["payload"]["rows"][0]["proxy_candidates"],
                             [{"max_fpr": .03}])
            with (output / "experiment_ledger.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["assignment_score"] for row in rows], ["0.58", "0.59"])
            self.assertEqual(rows[0]["seed"], "42")
            rebuild_index(output)
            self.assertEqual(original, first.read_bytes())

    def test_backfill_is_idempotent_and_does_not_invent_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            payload = [{"strategy": "historical", "score": .5, "in_acc": .6}]
            first = record_run("old", payload, output, imported=True)
            second = record_run("old", payload, output, imported=True)
            self.assertEqual(first, second)
            doc = json.loads(first.read_text())
            self.assertIsNone(doc["provenance"])
            self.assertFalse(doc["execution_time_known"])
            with (output / "experiment_ledger.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["assignment_score"], "0.5")
            self.assertEqual(rows[0]["configuration"], "historical")


if __name__ == "__main__":
    unittest.main()
