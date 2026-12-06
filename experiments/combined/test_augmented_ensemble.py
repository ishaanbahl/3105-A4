import unittest

import torch

from augment_strong_ensemble import combine, recipes


class AugmentedEnsembleTests(unittest.TestCase):
    def test_fixed_memberships(self):
        configs, groups = recipes()
        self.assertEqual(len(configs), 15)
        self.assertEqual([len(s) + len(d) for s, d, _ in groups.values()], [7, 10, 15, 15])
        self.assertEqual(groups["C"][:2], groups["D"][:2])
        self.assertEqual(groups["B"][1], ["sgd43", "crop44", "resnet46"])
        self.assertTrue(all(groups["A"][0] == s for s, _, _ in groups.values()))

    def test_group_weights_not_per_member_weights(self):
        _, groups = recipes()
        standard, diverse, _ = groups["C"]
        predictions = {m: torch.tensor([[.9, .1]]) for m in standard}
        predictions.update({m: torch.tensor([[.1, .9]]) for m in diverse})
        for mode, expected in (("A", .9), ("B", .66), ("C", 7.1 / 15), ("D", .74)):
            s, d, w = groups[mode]
            actual = combine(predictions, s, d, w)
            self.assertAlmostEqual(float(actual[0, 0]), expected, places=6)
            self.assertAlmostEqual(float(actual.sum()), 1., places=6)

    def test_invalid_group_weight_rejected(self):
        predictions = {"a": torch.tensor([[.5, .5]])}
        with self.assertRaises(ValueError):
            combine(predictions, ["a"], [], .8)


if __name__ == "__main__":
    unittest.main()
