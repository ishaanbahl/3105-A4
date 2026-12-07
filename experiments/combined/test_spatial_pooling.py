import unittest
from unittest.mock import patch

import torch
from torch import nn

import A4codes as a
from bn_recalibration import state_hash
from spatial_pooling import (
    baseline_pooling_proof, choose_pool, parameter_counts, study_plan, train_spatial_member,
)


class SpatialPoolingTests(unittest.TestCase):
    def test_baseline_and_domain_are_bitwise_unchanged(self):
        proof = baseline_pooling_proof()
        self.assertTrue(proof["default_forward_bitwise_identical"])
        self.assertTrue(proof["domain_initial_state_and_embeddings_identical"])

    def test_feature_dimensions_and_parameter_counts(self):
        body_hash = None
        totals = []
        heads = []
        for pool, dimension, head_count in ((1, 256, 2570), (2, 1024, 10250), (4, 4096, 40970)):
            torch.manual_seed(42)
            net = a.SmallCNN(10, pool_size=pool).eval()
            counts = parameter_counts(net)
            self.assertEqual(counts["head_feature_dimension"], dimension)
            self.assertEqual(counts["head_parameters_per_model"], head_count)
            with torch.no_grad():
                images = torch.rand(2, 3, 64, 64)
                self.assertEqual(tuple(net.features(images).shape), (2, 256, 4, 4))
                self.assertEqual(tuple(net(images).shape), (2, 10))
                self.assertEqual(tuple(net.embed(images).shape), (2, 256))
            if body_hash is None:
                body_hash = state_hash(net.features)
            self.assertEqual(state_hash(net.features), body_hash)
            totals.append(counts["total_parameters_per_model"])
            heads.append(head_count)
        self.assertEqual([total - head for total, head in zip(totals, heads)], [1173216] * 3)
        domain = a.SmallCNN(2, num_blocks=3).eval()
        self.assertEqual(domain.head[-1].in_features, 128)
        with torch.no_grad():
            self.assertEqual(tuple(domain.embed(torch.rand(2, 3, 64, 64)).shape), (2, 128))

    def test_invalid_pool_rejected(self):
        for pool in (0, -1, 1.5, None):
            with self.assertRaises(ValueError):
                a.SmallCNN(2, pool_size=pool)

    def test_original_trainer_and_mixed_bn_behavior_are_retained(self):
        original_factory = a.ARCHITECTURES["small"]
        settings = {
            "epochs": 1, "batch_size": 4, "width": 2, "n_models": 7,
            "augment": ("flip", "color"), "augmentation_settings": {"color_jitter": .15},
            "anti_weight": .3, "label_smoothing": .1, "tta": True,
        }
        with patch.object(a, "get_device", return_value=torch.device("cpu")):
            clf = train_spatial_member(
                torch.rand(8, 3, 64, 64), torch.tensor([0, 1] * 4),
                ["first", "second"], torch.rand(8, 3, 64, 64), settings, 2, 42)
        self.assertIs(a.ARCHITECTURES["small"], original_factory)
        self.assertEqual(len(clf.nets), 1)
        self.assertEqual(clf.nets[0].head[0].output_size, 2)
        self.assertTrue(all(int(layer.num_batches_tracked) == 4 for layer in clf.nets[0].modules()
                            if isinstance(layer, nn.BatchNorm2d)))
        self.assertTrue(all(layer.p == .3 for layer in clf.nets[0].modules()
                            if isinstance(layer, nn.Dropout)))

    def test_promotion_ignores_evaluation_metrics(self):
        screen = [
            {"pool_size": 1, "heldout_in_accuracy": .8, "selected_proxy_score": .6},
            {"pool_size": 2, "heldout_in_accuracy": .71, "selected_proxy_score": .5,
             "assignment_score": .1},
            {"pool_size": 4, "heldout_in_accuracy": .70, "selected_proxy_score": .9,
             "assignment_score": .99},
        ]
        self.assertEqual(choose_pool(screen), 2)
        screen[2]["heldout_in_accuracy"] = .71
        self.assertEqual(choose_pool(screen), 4)
        screen[2]["selected_proxy_score"] = .5
        self.assertEqual(choose_pool(screen), 2)

    def test_followup_does_not_rewrite_original_promotion(self):
        screen = [
            {"pool_size": 1, "heldout_in_accuracy": .68, "selected_proxy_score": .6},
            {"pool_size": 2, "heldout_in_accuracy": .65, "selected_proxy_score": .5,
             "assignment_score": .619},
            {"pool_size": 4, "heldout_in_accuracy": .68, "selected_proxy_score": .6,
             "assignment_score": .598},
        ]
        original, original_full = study_plan(screen)
        followup, followup_full = study_plan(screen, followup_pool2=True)
        self.assertEqual(original_full, [(1, 7), (4, 7)])
        self.assertEqual(followup_full, [(1, 7), (4, 7), (2, 7)])
        self.assertNotIn("followup", original)
        self.assertEqual(followup["promoted_pool_size"], original["promoted_pool_size"])
        self.assertEqual(followup["screen_training_only"], original["screen_training_only"])
        self.assertIn("observed", followup["followup"]["motivation"])
        self.assertEqual(followup["followup"]["seeds"], list(range(42, 49)))

    def test_followup_does_not_duplicate_a_predeclared_pool2(self):
        screen = [
            {"pool_size": 1, "heldout_in_accuracy": .7, "selected_proxy_score": .6},
            {"pool_size": 2, "heldout_in_accuracy": .8, "selected_proxy_score": .6},
            {"pool_size": 4, "heldout_in_accuracy": .6, "selected_proxy_score": .6},
        ]
        selection, full = study_plan(screen, followup_pool2=True)
        self.assertEqual(selection["promoted_pool_size"], 2)
        self.assertEqual(full, [(1, 7), (2, 7)])


if __name__ == "__main__":
    unittest.main()
