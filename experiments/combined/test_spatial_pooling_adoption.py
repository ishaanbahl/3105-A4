from copy import deepcopy
import io
import unittest
from unittest.mock import patch

import torch

import A4codes as a
from bn_recalibration import state_hash
from spatial_pooling import train_spatial_member


class SpatialPoolingAdoptionTests(unittest.TestCase):
    def test_object_factory_is_spatial_but_domain_default_is_unchanged(self):
        self.assertEqual(a.OBJECT_SETTINGS["arch"], "small_pool2")
        self.assertEqual(a.OBJECT_SETTINGS["n_models"], 7)
        obj = a.ARCHITECTURES[a.OBJECT_SETTINGS["arch"]](num_classes=3)
        domain = a.SmallCNN(num_classes=2, num_blocks=3)
        self.assertEqual(obj.head[0].output_size, 2)
        self.assertEqual(obj.head[-1].in_features, 1024)
        self.assertEqual(obj.head[-1].out_features, 3)
        self.assertEqual(domain.head[0].output_size, 1)
        self.assertEqual(domain.head[-1].in_features, 128)
        self.assertEqual(a.ARCHITECTURES["small"](num_classes=3).head[0].output_size, 1)

    def test_trained_object_matches_experimental_factory_bit_for_bit(self):
        torch.manual_seed(101)
        images, out = torch.rand(8, 3, 64, 64), torch.rand(8, 3, 64, 64)
        labels, names = torch.tensor([0, 1] * 4), ["first", "second"]
        settings = {**deepcopy(a.OBJECT_SETTINGS), "epochs": 1, "batch_size": 4,
                    "width": 2, "n_models": 1}
        legacy = {key: value for key, value in settings.items() if key != "arch"}
        with patch.object(a, "get_device", return_value=torch.device("cpu")):
            expected = train_spatial_member(images, labels, names, out, legacy, 2, 42)
            actual = a.train_object_classifier(
                images, labels, names, out_images=out, seed=42, **settings)
        self.assertEqual(state_hash(expected.nets[0]), state_hash(actual.nets[0]))
        self.assertTrue(torch.equal(a.predict_proba(expected, images), a.predict_proba(actual, images)))
        buffer = io.BytesIO()
        torch.save(actual, buffer)
        buffer.seek(0)
        restored = torch.load(buffer, map_location="cpu", weights_only=False)
        self.assertEqual(restored.nets[0].head[0].output_size, 2)
        self.assertTrue(torch.equal(a.predict_proba(actual, images), a.predict_proba(restored, images)))

    def test_learn_uses_spatial_factory_for_temporary_and_final_ensembles(self):
        images, labels = torch.rand(20, 3, 64, 64), torch.tensor([0] * 10 + [1] * 10)
        with patch.object(a, "load_labelled_folder", return_value=(images, labels, ["a", "b"])), \
             patch.object(a, "load_unlabelled_folder", return_value=images[:10]), \
             patch.object(a, "train_object_classifier", side_effect=["temporary", "final"]) as train, \
             patch.object(a, "train_domain_adaptive", return_value="domain") as domain, \
             patch.object(a, "refine_domain_gate", return_value="calibrated") as refine:
            model = a.learn("in", "out")
        self.assertEqual(model.obj, "final")
        self.assertEqual(model.dom, "calibrated")
        self.assertEqual(len(train.call_args_list), 2)
        self.assertEqual([len(call.args[0]) for call in train.call_args_list], [16, 20])
        for call in train.call_args_list:
            self.assertEqual(call.kwargs["arch"], "small_pool2")
            self.assertEqual(call.kwargs["n_models"], 7)
            self.assertEqual(call.kwargs["anti_weight"], .3)
            self.assertEqual(call.kwargs["augmentation_settings"], {"color_jitter": .15})
        self.assertNotIn("arch", domain.call_args.kwargs)
        self.assertEqual(refine.call_args.args[1], "temporary")

    def test_no_holdout_fallback_also_uses_spatial_ensemble(self):
        images, labels = torch.rand(1, 3, 64, 64), torch.tensor([0])
        with patch.object(a, "load_labelled_folder", return_value=(images, labels, ["first"])), \
             patch.object(a, "load_unlabelled_folder", return_value=images), \
             patch.object(a, "train_object_classifier", return_value="final") as train, \
             patch.object(a, "train_domain_adaptive", side_effect=AssertionError("unexpected fit")):
            model = a.learn("in", "out")
        self.assertEqual(train.call_count, 1)
        self.assertEqual(train.call_args.kwargs["arch"], "small_pool2")
        self.assertEqual(train.call_args.kwargs["n_models"], 7)
        self.assertTrue(model.dom.gating_disabled)
        self.assertEqual(model.dom.threshold, float("inf"))


if __name__ == "__main__":
    unittest.main()
