import unittest

import torch

from audit_score_bottleneck import details_for_class, gate_details, score


class BottleneckAuditTests(unittest.TestCase):
    def setUp(self):
        self.probabilities = torch.tensor([[.8, .15, .05], [.7, .2, .1], [.1, .8, .1]])
        self.labels = torch.tensor([0, 2, 1])
        self.scores = torch.tensor([.8, .9, .1])

    def test_gate_counts_boundary_damage_and_rescue(self):
        row = gate_details(self.probabilities, self.labels, self.scores, .8)
        self.assertEqual(row["flagged"], 2)
        self.assertEqual(row["correct_destroyed"], 1)
        self.assertEqual(row["mistakes_rescued"], 1)
        self.assertEqual(row["object_correct"], 2)
        self.assertEqual(row["gated_correct"], 2)
        self.assertEqual(row["object_correct"] - row["correct_destroyed"] + row["mistakes_rescued"],
                         row["gated_correct"])

    def test_disabled_gate_preserves_predictions(self):
        row = gate_details(self.probabilities, self.labels, self.scores, float("inf"))
        self.assertEqual(row["flagged"], 0)
        self.assertEqual(row["object_correct"], row["gated_correct"])

    def test_penalty_applies_on_both_sides_of_target(self):
        self.assertAlmostEqual(score(.7, .02), .668)
        self.assertAlmostEqual(score(.7, .18), .668)
        self.assertEqual(score(.7, .1), .7)

    def test_loss_decomposition_is_additive(self):
        raw_in, gated_in, gated_out = .71, .68, .28
        losses = (1 - raw_in) + (raw_in - gated_in) + .4 * abs(gated_out - .1)
        self.assertAlmostEqual(losses, 1 - score(gated_in, gated_out))

    def test_per_class_mask_matches_gate_decisions(self):
        mask = torch.tensor([True, False, False])
        self.assertEqual(details_for_class(
            self.probabilities, self.labels, self.scores, .8, mask), 0.)


if __name__ == "__main__":
    unittest.main()
