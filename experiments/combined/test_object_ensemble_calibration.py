import copy
import unittest
from unittest.mock import patch

import numpy as np
import torch

import object_ensemble_calibration as c


class ObjectCalibrationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        p = rng.random((7, 40, 2)).astype(np.float32)
        self.p = p/p.sum(2, keepdims=True)
        self.y = np.array([0, 1]*20)

    def test_baseline_bitwise_preserves_production_averaging(self):
        parameters = c.fit_calibrator(self.p, self.y, "baseline")
        expected = torch.from_numpy(self.p).mean(0).numpy()
        np.testing.assert_array_equal(c.combine(self.p, parameters), expected)

    def test_temperature_is_shared_bounded_and_does_not_mutate_predictions(self):
        original = self.p.copy()
        parameters = c.fit_calibrator(self.p, self.y, "shared_temperature")
        self.assertGreaterEqual(parameters["temperature"], c.TEMPERATURE_BOUNDS[0])
        self.assertLessEqual(parameters["temperature"], c.TEMPERATURE_BOUNDS[1])
        np.testing.assert_array_equal(self.p, original)
        predicted = c.combine(self.p, parameters)
        np.testing.assert_allclose(predicted.sum(1), 1., atol=1e-6)
        objective = (c.nll(predicted, self.y)
                     + c.TEMPERATURE_PENALTY*np.log(parameters["temperature"])**2)
        baseline = c.nll(c.combine(self.p, c.fit_calibrator(self.p, self.y, "baseline")), self.y)
        self.assertLessEqual(objective, baseline+1e-7)
        self.assertEqual(len(set(parameters["weights"])), 1)

    def test_weights_stay_near_uniform_and_favor_lower_training_nll(self):
        probabilities = np.array([[[.9, .1]]*10, [[.1, .9]]*10], dtype=np.float32)
        parameters = c.fit_calibrator(probabilities, np.zeros(10, dtype=int), "shrunk_weights")
        weights = parameters["weights"]
        self.assertGreater(weights[0], weights[1])
        self.assertAlmostEqual(sum(weights), 1.)
        self.assertTrue(all(.375 <= w <= .625 for w in weights))
        self.assertEqual(parameters["temperature"], 1.)

    def test_fold_fits_never_include_their_scored_images_or_labels(self):
        fit = c.fit_calibrator
        with patch.object(c, "fit_calibrator", wraps=fit) as observed:
            _, fold_rows, folds, outputs = c.cross_validate(self.p, self.y)
        self.assertEqual(observed.call_count, 15)
        self.assertEqual(sorted(i for f in folds for i in f["test"]), list(range(len(self.y))))
        for index, call in enumerate(observed.call_args_list):
            fold = folds[index//3]
            row = fold_rows[index]
            fit_indices, test_indices = fold["fit"], fold["test"]
            self.assertFalse(set(fit_indices) & set(test_indices))
            np.testing.assert_array_equal(call.args[0], self.p[:, fit_indices])
            np.testing.assert_array_equal(call.args[1], self.y[fit_indices])
            np.testing.assert_array_equal(
                outputs[row["method"]][test_indices],
                c.combine(self.p[:, test_indices], row["parameters"]))

    def test_cross_validation_is_deterministic(self):
        one = c.cross_validate(self.p, self.y)
        two = c.cross_validate(self.p, self.y)
        self.assertEqual(one[:3], two[:3])
        for method in c.METHODS:
            np.testing.assert_array_equal(one[3][method], two[3][method])

    def test_tau_inputs_use_oof_predictions_not_resubstitution(self):
        _, folds, _, oof = c.cross_validate(self.p, self.y)
        probabilities = {"in": self.p, "out": self.p[:, :10]}
        for method in c.METHODS:
            val = c.gate_validation_probabilities(method, probabilities, oof, folds)
            np.testing.assert_array_equal(val["in"].numpy(), oof[method])
            if method == "baseline":
                expected = torch.from_numpy(probabilities["out"]).mean(0).numpy()
            else:
                expected = np.stack([
                    c.combine(probabilities["out"], row["parameters"])
                    for row in folds if row["method"] == method]).mean(0)
            np.testing.assert_array_equal(val["out"].numpy(), expected)

    def test_single_flip_is_not_promotion_evidence(self):
        baseline = {"method": "baseline", "nll": 1., "correct": 90}
        lucky = {"method": "shared_temperature", "nll": .9, "correct": 91,
                 "net_correct_gain": 1, "positive_folds": 1, "one_sided_exact_p": .5}
        self.assertEqual(c.select_method([baseline, lucky]), "baseline")

    def test_selection_requires_accuracy_nll_and_consistency(self):
        baseline = {"method": "baseline", "nll": 1., "correct": 90}
        good = {"method": "shared_temperature", "nll": .9, "correct": 96,
                "net_correct_gain": 6, "positive_folds": 4, "one_sided_exact_p": .015625}
        self.assertEqual(c.select_method([baseline, good]), "shared_temperature")
        for field, value in (("positive_folds", 2), ("nll", 1.01),
                             ("one_sided_exact_p", .04), ("net_correct_gain", 1)):
            self.assertEqual(c.select_method([baseline, {**good, field: value}]), "baseline")
        poisoned = copy.deepcopy(good)
        poisoned["assignment_score"] = -100.
        self.assertEqual(c.select_method([baseline, poisoned]), "shared_temperature")

    def test_paired_comparison_counts_corrections_and_regressions(self):
        base = np.array([[.9, .1], [.9, .1], [.1, .9], [.9, .1]])
        new = np.array([[.1, .9], [.1, .9], [.9, .1], [.9, .1]])
        result = c.paired_comparison(base, new, np.zeros(4, dtype=int))
        self.assertEqual((result["wins"], result["losses"], result["net_correct_gain"]), (1, 2, -1))
        same = c.paired_comparison(base, base, np.zeros(4, dtype=int))
        self.assertEqual(same["one_sided_exact_p"], 1.)

    def test_invalid_cached_probabilities_and_too_small_folds_fail(self):
        for probabilities in (self.p*2, self.p*np.nan, self.p[:, :0]):
            with self.assertRaises(ValueError):
                c.fit_calibrator(probabilities, self.y[:probabilities.shape[1]], "shrunk_weights")
        with self.assertRaises(ValueError):
            c.cross_validate(self.p[:, :2], self.y[:2])

    def test_combination_is_batch_independent_and_json_handles_disabled_gate(self):
        for method in c.METHODS:
            parameters = c.fit_calibrator(self.p, self.y, method)
            np.testing.assert_allclose(
                c.combine(self.p, parameters),
                np.concatenate([c.combine(self.p[:, :20], parameters),
                                c.combine(self.p[:, 20:], parameters)]), atol=2e-7, rtol=0.)
        self.assertEqual(c.json_safe({"tau": float("inf")}), {"tau": "inf"})


if __name__ == "__main__":
    unittest.main()
