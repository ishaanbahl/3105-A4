import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import A4codes as a


class DomainResolutionTests(unittest.TestCase):
    def test_learn_keeps_object_64_and_passes_domain_96(self):
        labels = torch.tensor([0] * 10 + [1] * 10)
        def labelled(folder, size, mode):
            return torch.zeros(20, 3, size, size), labels, ["a", "b"]
        def unlabelled(folder, size, mode):
            return torch.zeros(10, 3, size, size)
        with patch.dict(a.DOMAIN_SETTINGS, {"size": 96}), \
             patch.object(a, "load_labelled_folder", side_effect=labelled) as load, \
             patch.object(a, "load_unlabelled_folder", side_effect=unlabelled) as out, \
             patch.object(a, "train_object_classifier", side_effect=["temporary", "full"]) as obj, \
             patch.object(a, "train_domain_adaptive", return_value="domain") as dom, \
             patch.object(a, "refine_domain_gate", return_value="calibrated"):
            a.learn("in", "out")
        self.assertEqual([(c.args[1], c.args[2]) for c in load.call_args_list],
                         [(64, "squish"), (96, "pad")])
        self.assertEqual([call.args[1:] for call in out.call_args_list],
                         [(96, "pad"), (64, "squish")])
        self.assertEqual(dom.call_args.kwargs["size"], 96)
        self.assertEqual(dom.call_args.args[0].shape[-2:], (96, 96))
        for call in obj.call_args_list:
            self.assertEqual(call.kwargs["size"], 64)
            self.assertEqual(call.kwargs["n_models"], 7)
            self.assertEqual(call.kwargs["augmentation_settings"], {"color_jitter": .15})
            self.assertEqual(call.kwargs["out_images"].shape, (10, 3, 64, 64))

    def test_disabled_fallback_records_domain_resolution(self):
        x = torch.zeros(2, 3, 64, 64)
        with patch.dict(a.DOMAIN_SETTINGS, {"size": 128}), \
             patch.object(a, "load_labelled_folder", return_value=(x, torch.tensor([0, 1]), ["a", "b"])), \
             patch.object(a, "load_unlabelled_folder",
                          side_effect=lambda folder, size, mode: torch.zeros(1, 3, size, size)), \
             patch.object(a, "train_object_classifier", return_value="object"):
            model = a.learn("in", "out")
        self.assertEqual(model.dom.size, 128)
        self.assertEqual(model.dom.resize_mode, "pad")
        self.assertTrue(model.dom.gating_disabled)

    def test_inference_uses_stored_sizes_not_globals(self):
        mean, std = torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
        obj = a.ObjectClassifier([], mean, std, 64, "squish", ["a", "b"])
        dom = a.DomainClassifier(mean, std, 96, "pad", float("inf"))
        def labelled(folder, size, mode):
            return torch.zeros(2, 3, size, size), torch.tensor([0, 1]), ["a", "b"]
        with patch.dict(a.DOMAIN_SETTINGS, {"size": 128}), \
             patch.object(a, "load_labelled_folder", side_effect=labelled), \
             patch.object(a, "predict_proba", return_value=torch.eye(2)) as obj_score, \
             patch.object(a, "predict_domain_score", return_value=torch.zeros(2)) as dom_score:
            self.assertEqual(a.compute_accuracy("eval", a.A4Model(obj, dom)), 1.)
        self.assertEqual(obj_score.call_args.args[1].shape[-2:], (64, 64))
        self.assertEqual(dom_score.call_args.args[1].shape[-2:], (96, 96))

    def test_refinement_loads_native_domain_and_separate_object_sizes(self):
        mean, std = torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
        obj = a.ObjectClassifier([], mean, std, 64, "squish", ["a", "b"])
        dom = a.DomainClassifier(mean, std, 96, "pad", float("inf"))
        labels = torch.tensor([0] * 10 + [1] * 10)
        split = a.calibration_split(labels, 10)
        with patch.object(a, "load_labelled_folder",
                          return_value=(torch.zeros(20, 3, 96, 96), labels, ["a", "b"])) as load, \
             patch.object(a, "load_unlabelled_folder",
                          side_effect=[torch.zeros(10, 3, 96, 96),
                                       torch.zeros(10, 3, 64, 64)]) as out, \
             patch.object(a, "predict_proba", side_effect=[torch.ones(20, 2) / 2,
                                                         torch.ones(10, 2) / 2]), \
             patch.object(a, "predict_domain_score", side_effect=[torch.arange(20.), torch.arange(10.)]), \
             patch.object(a, "auto_select_fpr_budget", return_value=(1.234, .02, [])):
            result = a.refine_domain_gate(
                dom, obj, "in", "out", in_obj_images=torch.zeros(20, 3, 64, 64),
                in_obj_labels=labels, in_train_idx=split[0], in_val_idx=split[1],
                out_val_idx=split[3])
        self.assertEqual(load.call_args.args[1:], (96, "pad"))
        self.assertEqual([call.args[1:] for call in out.call_args_list],
                         [(96, "pad"), (64, "squish")])
        self.assertEqual(result.size, 96)
        self.assertEqual(result.threshold, 1.234)

    def test_folder_wrapper_passes_domain_size_metadata(self):
        with patch.object(a, "load_labelled_folder",
                          return_value=(torch.zeros(2, 3, 128, 128), torch.tensor([0, 1]), ["a", "b"])) as load, \
             patch.object(a, "load_unlabelled_folder", return_value=torch.zeros(2, 3, 128, 128)), \
             patch.object(a, "train_domain_adaptive", return_value="domain") as fit:
            a.train_domain_from_folders("in", "out", size=128)
        self.assertEqual(load.call_args.args[1:], (128, "pad"))
        self.assertEqual(fit.call_args.kwargs["size"], 128)
        self.assertEqual(fit.call_args.kwargs["resize_mode"], "pad")

    def test_original_file_loading_preserves_order_not_64px_upscale(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rng = np.random.default_rng(42)
            for name in ("b", "a"):
                (root / name).mkdir()
                for filename in ("z.png", "a.png"):
                    Image.fromarray(rng.integers(0, 256, (137, 211, 3), dtype=np.uint8)).save(root / name / filename)
            low, labels, names = a.load_labelled_folder(root, 64, "pad")
            high, high_labels, high_names = a.load_labelled_folder(root, 96, "pad")
            self.assertTrue(torch.equal(labels, high_labels))
            self.assertEqual(names, high_names)
            upscaled = a.F.interpolate(low, size=(96, 96), mode="bilinear", align_corners=False)
            self.assertFalse(torch.allclose(high, upscaled))

    def test_feature_dimensions_and_parameter_count(self):
        net = a.SmallCNN(2, width=32, num_blocks=3).eval()
        count = sum(p.numel() for p in net.parameters())
        for size, hog in ((64, 1764), (96, 4356), (128, 8100)):
            images = torch.zeros(1, 3, size, size)
            self.assertEqual(a.extract_color_features(images).shape[1], 192)
            self.assertEqual(a.extract_lbp_features(images).shape[1], 59)
            self.assertEqual(a.extract_hog_features(images).shape[1], hog)
            with torch.no_grad():
                self.assertEqual(net.embed(images).shape, (1, 128))
            self.assertEqual(sum(p.numel() for p in net.parameters()), count)

    def test_rejects_resolution_metadata_mismatch_before_training(self):
        images = torch.zeros(4, 3, 64, 64)
        with patch.object(a, "_train_one_domain_net", side_effect=AssertionError("must not fit")):
            for trainer in (a.train_domain_adaptive, a.train_domain_classifier):
                with self.assertRaisesRegex(ValueError, "96x96"):
                    trainer(images, images, size=96)
        dom = a.DomainClassifier(torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1),
                                 96, "pad", float("inf"))
        with self.assertRaisesRegex(ValueError, "96x96"):
            a.predict_domain_score(dom, images)


if __name__ == "__main__":
    unittest.main()
