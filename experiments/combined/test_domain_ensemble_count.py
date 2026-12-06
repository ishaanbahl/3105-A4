import unittest
from unittest.mock import patch

import torch

import A4codes as a
from domain_ensemble_count import TRAINING, fit_extra_member, nested_backbone


class DomainEnsembleCountTests(unittest.TestCase):
    def setUp(self):
        self.nets = [a.SmallCNN(2) for _ in range(7)]
        self.baseline = a.DomainClassifier(
            torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1),
            64, "pad", float("inf"), net=self.nets[0],
            ensemble_nets=tuple(self.nets[1:3]),
            candidate_rows=[{"candidate": "original"}],
            selection_metrics={"roc_auc": .8})

    def test_committees_are_nested_and_do_not_mutate_baseline_metadata(self):
        for count in (3, 5, 7):
            model = nested_backbone(self.baseline, self.nets[3:], count)
            self.assertEqual(list(model.all_nets()), self.nets[:count])
            self.assertIsNot(model.candidate_rows, self.baseline.candidate_rows)
            self.assertIsNot(model.selection_metrics, self.baseline.selection_metrics)
            model.threshold = 123.
        self.assertEqual(len(self.baseline.all_nets()), 3)
        self.assertEqual(self.baseline.threshold, float("inf"))
        with self.assertRaises(ValueError):
            nested_backbone(self.baseline, [], 5)

    def test_extra_member_uses_original_recipe_and_only_fitting_indices(self):
        images = torch.rand(5, 3, 64, 64)
        out = torch.rand(4, 3, 64, 64)
        split = tuple(torch.tensor(v) for v in ([0, 2, 4], [1, 3], [0, 3], [1, 2]))
        with patch.object(a, "get_device", return_value=torch.device("cpu")), \
             patch.object(a, "_train_one_domain_net", return_value=self.nets[3]) as fit:
            result = fit_extra_member(self.baseline, images, out, split, 45)
        self.assertEqual(result["seed"], 45)
        self.assertIs(result["net"], self.nets[3])
        torch.testing.assert_close(fit.call_args.args[2], torch.tensor([0, 2, 4, 5, 8]))
        self.assertEqual(fit.call_args.kwargs, {"seed": 45, **TRAINING})
        torch.testing.assert_close(fit.call_args.args[0], torch.cat([images, out]))


if __name__ == "__main__":
    unittest.main()
