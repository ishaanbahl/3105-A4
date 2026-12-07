from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import domain_low_fpr_pooling as experiment

a = experiment.a


def candidate(name, tprs, gap=0., auc=.8):
    return {
        "model": SimpleNamespace(candidate_name=name),
        "selection_row": {"auc_gap": gap},
        "metrics": {**{f"tpr_at_fpr_{k}": value
                        for k, value in zip((1, 2, 3, 5), tprs)}, "roc_auc": auc},
    }


class DomainLowFprPoolingTests(unittest.TestCase):
    def test_selection_prioritizes_low_fpr_over_auc(self):
        strong_auc = candidate("auc", (.1, .2, .3, .4), auc=.95)
        strong_low = candidate("low", (.2, .3, .4, .5), auc=.8)
        bundle = {"candidates": [strong_auc, strong_low], "native_name": "auc"}
        self.assertIs(experiment.select_candidate(bundle, "native"), strong_auc)
        self.assertIs(experiment.select_candidate(bundle, "low_fpr"), strong_low)

    def test_retains_original_gap_penalty_and_auc_tie_break(self):
        overfit = candidate("overfit", (.4,) * 4, gap=.43)
        general = candidate("general", (.3,) * 4, gap=.03)
        self.assertGreater(experiment.low_fpr_key(general), experiment.low_fpr_key(overfit))
        stronger_auc = candidate("tie", (.3,) * 4, gap=.03, auc=.9)
        self.assertGreater(experiment.low_fpr_key(stronger_auc), experiment.low_fpr_key(general))
        self.assertAlmostEqual(experiment.low_fpr_key(overfit)[0], .2)

    def test_unknown_selector_fails(self):
        with self.assertRaises(ValueError):
            experiment.select_candidate({}, "evaluation_accuracy")

    def test_weak_separation_stays_disabled_and_copy_is_independent(self):
        model = a.DomainClassifier(torch.zeros(3), torch.ones(3), 64, "pad", .5)
        row = {"roc_auc": .51, "tpr_at_fpr_5": .01, "auc_gap": .2}
        record = {"model": model, "selection_row": row}
        with patch.object(a, "auto_select_fpr_budget_domain", side_effect=AssertionError("weak gate recalibrated")):
            result = experiment.configure_candidate(record, [row])
        self.assertTrue(result.gating_disabled)
        self.assertEqual(result.threshold, float("inf"))
        self.assertEqual(result.selected_max_fpr, 0)
        self.assertEqual(model.threshold, .5)
        self.assertFalse(model.gating_disabled)

    def test_zero_budget_retains_infinite_threshold(self):
        model = a.DomainClassifier(torch.zeros(3), torch.ones(3), 64, "pad", .5)
        row = {"roc_auc": .8, "tpr_at_fpr_5": .3, "auc_gap": .1}
        record = {"model": model, "selection_row": row,
                  "scores_in": torch.tensor([2., 3.]), "scores_out": torch.tensor([1., 2.])}
        with patch.object(a, "auto_select_fpr_budget_domain", return_value=(float("inf"), 0., [])):
            result = experiment.configure_candidate(record, [row])
        self.assertTrue(result.gating_disabled)
        self.assertEqual(result.threshold, float("inf"))

    def test_pooling_fit_preserves_indices_hyperparameters_embeddings_and_production(self):
        settings = deepcopy(a.OBJECT_SETTINGS)
        architecture = a.SmallCNN
        x, out = torch.rand(6, 3, 16, 16), torch.rand(4, 3, 16, 16)
        split = tuple(torch.tensor(v) for v in ([0, 2, 4], [1, 3, 5], [0, 3], [1, 2]))
        backbone = SimpleNamespace(mean=torch.zeros(1, 3, 1, 1), std=torch.ones(1, 3, 1, 1))

        def fake_fit(inputs, labels, indices, device, **kwargs):
            self.assertTrue(torch.equal(indices, torch.tensor([0, 2, 4, 6, 9])))
            self.assertTrue(torch.equal(labels[indices], torch.tensor([0, 0, 0, 1, 1])))
            self.assertEqual(kwargs, {**experiment.TRAINING, "seed": 42})
            return a.SmallCNN(num_classes=2, width=32, num_blocks=3, dropout=.3)

        with patch.object(a, "get_device", return_value=torch.device("cpu")), \
             patch.object(a, "_train_one_domain_net", side_effect=fake_fit) as fit:
            result = experiment.fit_pool2_member(backbone, x, out, split, 42)
        self.assertEqual(fit.call_count, 1)
        self.assertIs(a.SmallCNN, architecture)
        self.assertEqual(a.OBJECT_SETTINGS, settings)
        net = result["net"].eval()
        self.assertEqual(net.head[-1].in_features, 512)
        with torch.no_grad():
            self.assertEqual(net.embed(x).shape, (6, 128))
            self.assertEqual(net(x).shape, (6, 2))
        self.assertEqual(architecture(num_classes=2, num_blocks=3).head[-1].in_features, 128)


if __name__ == "__main__":
    unittest.main()
