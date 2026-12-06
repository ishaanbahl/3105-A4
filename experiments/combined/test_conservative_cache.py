"""Fast tests for the experiment cache and training-only budget selection."""
from pathlib import Path
import csv
import json
import tempfile
import unittest
from unittest.mock import patch

import torch

import A4codes as a
import sweep_conservative_budgets as sweep


class ConservativeCacheTests(unittest.TestCase):
    def test_cache_hit_skips_builder(self):
        events = []
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.pt"
            first = sweep.cached(path, lambda: {"x": torch.tensor([1.])}, events)
            second = sweep.cached(path, lambda: self.fail("cache retrained"), events)
            self.assertTrue(torch.equal(first["x"], second["x"]))
            self.assertEqual([event["hit"] for event in events], [False, True])
            self.assertFalse(path.with_suffix(".tmp").exists())

    def test_committee_expansion_only_trains_new_seeds(self):
        images = torch.rand(4, 3, 8, 8)
        labels = torch.tensor([0, 0, 1, 1])
        settings = dict(a.OBJECT_SETTINGS, n_models=2)
        def fake_fit(*args, **kwargs):
            return a.ObjectClassifier(
                [torch.nn.Linear(1, 2)], torch.zeros(1, 3, 1, 1),
                torch.ones(1, 3, 1, 1), 64, "squish", ["a", "b"],
            )
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(a, "get_device", return_value=torch.device("cpu")), \
             patch.object(a, "train_object_classifier", side_effect=fake_fit) as fit:
            sweep.object_committee(images, labels, ["a", "b"], settings, 42, Path(directory), [])
            settings["n_models"] = 3
            result, _ = sweep.object_committee(
                images, labels, ["a", "b"], settings, 42, Path(directory), []
            )
            self.assertEqual([call.kwargs["seed"] for call in fit.call_args_list], [42, 43, 44])
            self.assertEqual(len(result.nets), 3)

    def test_conservative_selection_is_training_only(self):
        train = {
            "scores_in": torch.tensor([0., .1, .2, .3]),
            "scores_out": torch.tensor([.7, .8, .9, 1.]),
            "labels": torch.tensor([0, 1, 0, 1]),
            "held_in": torch.tensor([[.9, .1], [.2, .8], [.8, .2], [.4, .6]]),
            "held_out": torch.full((4, 2), .5),
            "disabled": False,
        }
        for mode, expected in (("D", (0., .01, .02, .03, .05)),
                               ("E", (0., .01, .02, .03, .05, .075, .1))):
            _, budget, rows = sweep.select_threshold(mode, train)
            self.assertIn(budget, expected)
            self.assertEqual(tuple(row["max_fpr"] for row in rows), expected)
            self.assertEqual(rows[0]["tau"], float("inf"))
        train["disabled"] = True
        tau, budget, _ = sweep.select_threshold("E", train)
        self.assertEqual(tau, float("inf"))
        self.assertEqual(budget, 0.)

    def test_data_fingerprint_detects_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = root / "example.png"
            image.write_bytes(b"first")
            first = sweep.dataset_signature(root)
            image.write_bytes(b"second")
            self.assertNotEqual(first, sweep.dataset_signature(root))

    def test_recorded_cold_warm_and_abc_reproducibility(self):
        output = sweep.ROOT / "results" / "combined"
        cold_path = output / "calibration_abcde.json"
        warm_path = output / "calibration_abcde_warm.json"
        baseline_path = output / "calibration_abc.csv"
        if not all(path.exists() for path in (cold_path, warm_path, baseline_path)):
            self.skipTest("Run the cold and warm experiments first")
        cold, warm = json.loads(cold_path.read_text()), json.loads(warm_path.read_text())
        self.assertEqual(cold["cache_key"], warm["cache_key"])
        self.assertTrue(all(event["hit"] for event in warm["cache_events"]))
        fields = ("in_accuracy", "out_accuracy", "assignment_score", "fpr", "fnr",
                  "tau", "selected_fpr_budget")
        for first, second in zip(cold["rows"], warm["rows"]):
            for field in fields:
                self.assertEqual(first[field], second[field])
        with baseline_path.open() as stream:
            baseline = {row["configuration"]: row for row in csv.DictReader(stream)}
        for row in cold["rows"][:3]:
            for field in fields:
                self.assertEqual(row[field], float(baseline[row["configuration"]][field]))


if __name__ == "__main__":
    unittest.main()
