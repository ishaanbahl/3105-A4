import unittest

import torch

from experiment_heterogeneous_objects import diversity, specifications


class HeterogeneousObjectTests(unittest.TestCase):
    def test_seven_is_nested_baseline_with_two_new_seeds(self):
        configs, ensembles = specifications(7)
        self.assertEqual(len(configs), 7)
        self.assertEqual(ensembles["A"], ensembles["N7"][:5])
        self.assertEqual(ensembles["N7"][5:], ["base47", "base48"])
        self.assertTrue(all(config == {"seed": seed}
                            for config, seed in zip(configs.values(), range(42, 49))))
        with self.assertRaises(ValueError):
            specifications(5)

    def test_fixed_five_members_and_consistent_seeds(self):
        configs, ensembles = specifications()
        for members in ensembles.values():
            self.assertEqual(len(members), 5)
            self.assertEqual(len(set(members)), 5)
            self.assertEqual([configs[member]["seed"] for member in members], list(range(42, 47)))
        self.assertTrue(all(configs[member].get("arch", "small") == "small"
                            for member in ensembles["B"]))
        self.assertIn("resnet46", ensembles["C"])
        self.assertIn("sgd43", ensembles["D"])

    def test_complementary_predictions_have_unique_rescues(self):
        labels = torch.tensor([0, 0, 1, 1])
        predictions = torch.tensor([[0, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 1]])
        probs = torch.nn.functional.one_hot(predictions, 2).float()
        summary, pairs, members = diversity(probs, labels, ["a", "b", "c"])
        self.assertEqual(summary["oracle_accuracy"], 1.)
        self.assertEqual([row["unique_rescues"] for row in members], [1, 1, 2])
        self.assertEqual(len(pairs), 3)
        self.assertEqual(pairs[0]["agreement"], .5)

    def test_identical_models_do_not_gain_from_diversity(self):
        probs = torch.tensor([[[.9, .1], [.9, .1], [.1, .9], [.1, .9]]] * 5)
        summary, pairs, members = diversity(probs, torch.tensor([0, 1, 0, 1]), list("abcde"))
        self.assertEqual(summary["mean_agreement"], 1.)
        self.assertAlmostEqual(summary["mean_error_correlation"], 1.)
        self.assertTrue(all(row["unique_rescues"] == 0 for row in members))
        self.assertTrue(all(row["adding_member_accuracy_delta"] == 0 for row in members))

    def test_constant_errors_have_undefined_correlation(self):
        probs = torch.tensor([[[.9, .1], [.1, .9]]] * 5)
        summary, pairs, _ = diversity(probs, torch.tensor([0, 1]), list("abcde"))
        self.assertIsNone(summary["mean_error_correlation"])
        self.assertTrue(all(row["error_correlation"] is None for row in pairs))


if __name__ == "__main__":
    unittest.main()
