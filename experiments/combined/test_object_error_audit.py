from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

from audit_object_errors import image_properties, pick_examples, property_comparison, summarize_objects


class ObjectErrorAuditTests(unittest.TestCase):
    def test_separates_ensemble_errors_from_all_member_argmax_errors(self):
        probabilities = torch.tensor([
            [[.4, .6, 0.], [.1, .8, .1], [.05, .05, .9], [.6, .3, .1]],
            [[.4, 0., .6], [.1, .8, .1], [.05, .05, .9], [.4, .5, .1]],
        ])
        labels = torch.tensor([0, 0, 1, 1])
        summary, arrays = summarize_objects(probabilities, labels, ["A", "B", "C"])
        self.assertEqual(summary["correct"], 1)
        self.assertEqual(summary["errors"], 3)
        self.assertEqual(summary["errors_all_members_wrong"], 2)
        self.assertEqual(summary["errors_some_member_correct"], 1)
        self.assertEqual(summary["errors_unanimous_wrong_prediction"], 2)
        self.assertEqual(summary["ensemble_correct_all_member_argmax_wrong"], 1)
        self.assertEqual(summary["correct_member_count_histogram"], [3, 1, 0])
        self.assertEqual(summary["top_k_accuracy"], {"1": .25, "2": .75, "3": 1.})
        self.assertEqual(arrays["rank"].tolist(), [1, 2, 3, 2])
        self.assertIsNone(summary["mean_error_correlation"])
        self.assertEqual(sum(r["n"] for r in summary["confidence_buckets"]), 4)
        self.assertEqual(sum(r["count"] for r in summary["confusions"]), 3)

    def test_no_errors_do_not_create_spurious_examples_or_confidence(self):
        summary, _ = summarize_objects(
            torch.tensor([[[.9, .1], [.1, .9]], [[.8, .2], [.2, .8]]]),
            torch.tensor([0, 1]), ["A", "B"])
        self.assertEqual(summary["errors"], 0)
        self.assertIsNone(summary["mean_confidence_wrong"])
        self.assertEqual(pick_examples([], []), {"common_confusions": [], "unanimous_errors": []})
        self.assertIsNone(property_comparison([{"object_correct": True}], "brightness"))

    def test_class_adjustment_does_not_confuse_class_mix_with_image_property(self):
        rows = [
            {"actual": "A", "object_correct": False, "brightness": .9},
            {"actual": "A", "object_correct": True, "brightness": .9},
            {"actual": "B", "object_correct": True, "brightness": .1},
        ]
        result = property_comparison(rows, "brightness")
        self.assertGreater(result["standardized_difference"], 0)
        self.assertAlmostEqual(result["within_class_mean_difference"], 0)
        self.assertEqual(result["class_adjustment_coverage"], 1)

    def test_properties_measure_actual_squished_input_without_padding(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wide.png"
            Image.new("RGB", (192, 64), "white").save(path)
            result = image_properties(path)
        self.assertEqual(result["original_width"], 192)
        self.assertEqual(result["original_height"], 64)
        self.assertEqual(result["aspect_distortion"], 3)
        self.assertAlmostEqual(result["brightness"], 1.)
        self.assertAlmostEqual(result["contrast"], 0.)
        self.assertEqual(result["edge_energy"], 0.)
        self.assertEqual(result["laplacian_variance"], 0.)

    def test_example_selection_uses_confusions_and_avoids_repeating_common_images(self):
        rows = [
            {"path": "common", "actual": "A", "predicted": "B", "object_correct": False,
             "confidence": .99, "votes_for_prediction": 7},
            {"path": "hard", "actual": "A", "predicted": "B", "object_correct": False,
             "confidence": .95, "votes_for_prediction": 7},
        ]
        selected = pick_examples(rows, [{"actual": "A", "predicted": "B", "count": 2}])
        self.assertEqual(selected["common_confusions"][0]["path"], "common")
        self.assertEqual(selected["unanimous_errors"][0]["path"], "hard")


if __name__ == "__main__":
    unittest.main()
