from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
import torch

import A4codes as a
from audit_domain_errors import (
    feature_contrast, group_summary, image_statistics, select_pairs, white_padding_probe, wilson,
)


class DomainErrorAuditTests(unittest.TestCase):
    def test_statistics_exclude_artificial_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wide.png"
            Image.new("RGB", (128, 64), "white").save(path)
            stats = image_statistics(path)
        self.assertAlmostEqual(stats["padding_fraction"], .5)
        self.assertAlmostEqual(stats["brightness"], 1.)
        self.assertAlmostEqual(stats["white_fraction"], 1.)
        self.assertAlmostEqual(stats["border_white_fraction"], 1.)
        self.assertEqual(stats["saturation"], 0.)
        self.assertAlmostEqual(stats["contrast"], 0.)
        self.assertEqual(stats["edge_energy"], 0.)

    def test_same_class_contrast_removes_class_mix_effect(self):
        rows = [
            {"class_name": "A", "domain_error": True, "brightness": .9, "domain_score": .9},
            {"class_name": "A", "domain_error": True, "brightness": .9, "domain_score": .8},
            {"class_name": "A", "domain_error": False, "brightness": .9, "domain_score": .5},
            *[{"class_name": "B", "domain_error": False, "brightness": .1, "domain_score": .1}
              for _ in range(3)],
        ]
        result = feature_contrast(rows, "brightness")
        self.assertGreater(result["standardized_mean_difference"], 0.)
        self.assertAlmostEqual(result["same_class_adjusted_mean_difference"], 0.)
        self.assertEqual(result["class_adjustment_coverage"], 1.)

    def test_summary_separates_damage_and_rescue(self):
        rows = [
            {"domain_error": True, "flagged": True, "object_correct": True, "gated_correct": False},
            {"domain_error": True, "flagged": True, "object_correct": False, "gated_correct": True},
            {"domain_error": False, "flagged": False, "object_correct": True, "gated_correct": True},
        ]
        result = group_summary(rows)
        self.assertEqual(result["errors"], 2)
        self.assertEqual(result["correct_destroyed"], 1)
        self.assertEqual(result["mistakes_rescued"], 1)
        self.assertEqual(result["errors_object_correct"], 1)
        self.assertEqual(result["errors_gated_correct"], 1)
        self.assertEqual(result["object_correct"], result["gated_correct"])

    def test_controls_match_class_and_are_not_reused(self):
        def row(path, name, score, error):
            return {"path": path, "class_name": name, "domain_score": score,
                    "domain_error": error, "domain": "in"}
        rows = [row("bad1", "A", .99, True), row("bad2", "A", .9, True),
                row("good", "A", .1, False), row("wrong-class", "B", .1, False)]
        pairs = select_pairs(rows)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0][0]["path"], "bad1")
        self.assertEqual(pairs[0][1]["path"], "good")

    def test_empty_groups_and_constant_features(self):
        self.assertEqual(wilson(0, 0), [None, None])
        lo, hi = wilson(0, 10)
        self.assertAlmostEqual(lo, 0.)
        self.assertGreater(hi, .2)
        self.assertIsNone(feature_contrast([{"domain_error": False}], "brightness"))
        rows = [{"domain_error": error, "class_name": "A", "brightness": .5, "domain_score": .5}
                for error in (True, False)]
        result = feature_contrast(rows, "brightness")
        self.assertIsNone(result["standardized_mean_difference"])
        self.assertIsNone(result["spearman_with_out_score"])

    def test_unlabelled_out_training_does_not_invent_object_correctness(self):
        rows = [{"domain_error": error, "class_name": "__unlabelled__", "flagged": not error,
                 "object_correct": None, "gated_correct": None, "brightness": .5, "domain_score": .5}
                for error in (True, False)]
        summary = group_summary(rows)
        self.assertEqual(summary["error_rate"], .5)
        self.assertEqual(summary["n_with_object_labels"], 0)
        self.assertIsNone(summary["object_correct"])
        self.assertIsNone(summary["correct_destroyed"])
        contrast = feature_contrast(rows, "brightness")
        self.assertEqual(contrast["class_adjustment_coverage"], 0.)
        self.assertIsNone(contrast["same_class_adjusted_mean_difference"])

    def test_padding_probe_uses_holdout_only_and_preserves_content_and_network_states(self):
        net = a.SmallCNN(2, width=1, num_blocks=1, pool_size=2)
        model = a.DomainClassifier(torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1),
                                   64, "pad", .4, net=net)
        rows = [{"partition": "eval", "domain": "in", "path": "must-not-open.png"}]
        with tempfile.TemporaryDirectory() as directory:
            for kind, size in (("in", (128, 64)), ("out", (64, 64))):
                path = Path(directory) / f"{kind}.png"
                Image.new("RGB", size, "black").save(path)
                score = a._to_tensor([a._load_image(path, 64, "pad")]).mean()
                rows.append({"partition": "heldout", "domain": kind, "path": str(path),
                             "domain_score": float(score)})
            with patch.object(a, "get_device", return_value=torch.device("cpu")), \
                 patch.object(a, "predict_domain_score",
                              side_effect=lambda model, images: images.mean((1, 2, 3))):
                result = white_padding_probe(model, rows)
        self.assertTrue(result["trainable_parameters_and_bn_unchanged"])
        self.assertEqual(result["domains"]["in"]["kept_to_flagged"], 1)
        self.assertEqual(result["domains"]["out"]["n_with_padding"], 0)
        self.assertIsNone(result["domains"]["out"]["mean_score_delta_padded_images"])
        self.assertTrue(result["domains"]["out"]["square_images_unchanged"])


if __name__ == "__main__":
    unittest.main()
