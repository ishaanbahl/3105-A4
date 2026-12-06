import unittest
from unittest.mock import patch

import torch

import A4codes as a
from anti_weight_sweep import (
    anti_training_subset, least_likely_accuracy, promotions, zero_weight_source_proof,
)


class AntiWeightTests(unittest.TestCase):
    def test_corrected_temporary_anti_loss_excludes_out_validation(self):
        images = torch.arange(24.).reshape(6, 1, 2, 2)
        split = tuple(torch.tensor(v) for v in ([0, 1], [2], [0, 2, 4], [1, 3, 5]))
        torch.testing.assert_close(
            anti_training_subset(images, split, "temporary", "corrected"), images[[0, 2, 4]])
        self.assertIs(anti_training_subset(images, split, "temporary", "legacy"), images)
        self.assertIs(anti_training_subset(images, split, "full", "corrected"), images)

    def test_zero_weight_checkpoint_source_equivalence(self):
        self.assertTrue(zero_weight_source_proof()["ast_equivalent"])

    def test_gating_matches_current_prediction_strategy(self):
        probabilities = torch.tensor([[.8, .15, .05], [.1, .2, .7], [.3, .6, .1]])
        labels, scores = torch.tensor([2, 0, 1]), torch.tensor([.9, .8, .1])
        obj = a.ObjectClassifier([], torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1),
                                 64, "squish", ["a", "b", "c"])
        dom = a.DomainClassifier(obj.mean, obj.std, 64, "pad", .5)
        with patch.object(a, "load_labelled_folder",
                          return_value=(torch.zeros(3, 3, 64, 64), labels, obj.class_names)), \
             patch.object(a, "predict_proba", return_value=probabilities), \
             patch.object(a, "predict_domain_score", return_value=scores):
            actual = a.compute_accuracy("eval", a.A4Model(obj, dom))
        self.assertEqual(actual, least_likely_accuracy(probabilities, labels, scores, .5))
        self.assertEqual(actual, 1.)

    def test_confidence_alone_cannot_earn_promotion(self):
        rows = [
            {"anti_weight": .3, "calibration": "corrected", "heldout_in_accuracy": .7,
             "selected_proxy_score": .55},
            {"anti_weight": 1., "calibration": "corrected", "heldout_in_accuracy": .69,
             "selected_proxy_score": .99},
            {"anti_weight": .1, "calibration": "corrected", "heldout_in_accuracy": .71,
             "selected_proxy_score": .54},
        ]
        self.assertEqual(promotions(rows), [.1])

    def test_lower_confidence_is_not_necessarily_lower_accuracy(self):
        labels = torch.tensor([0, 1])
        confident = torch.tensor([[.9, .1], [.2, .8]])
        uncertain = torch.tensor([[.51, .49], [.49, .51]])
        self.assertTrue(torch.equal(confident.argmax(1), uncertain.argmax(1)))
        self.assertTrue(torch.equal(confident.argmax(1), labels))
        self.assertLess(float(uncertain.max(1).values.mean()), float(confident.max(1).values.mean()))

    def test_zero_weight_does_not_execute_anti_loss(self):
        with patch.object(a, "get_device", return_value=torch.device("cpu")), \
             patch.object(a, "_anti_top_class_loss", side_effect=AssertionError("inactive loss executed")):
            a.train_object_classifier(
                torch.rand(4, 3, 32, 32), torch.tensor([0, 1, 0, 1]), ["a", "b"],
                width=2, epochs=1, batch_size=2, anti_weight=0.,
                out_images=torch.rand(3, 3, 32, 32))


if __name__ == "__main__":
    unittest.main()
