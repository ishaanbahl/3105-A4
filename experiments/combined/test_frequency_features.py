import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

import A4codes as a


class FrequencyFeatureTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.images = torch.randint(0, 256, (4, 3, 64, 64)).float() / 255.

    def test_shapes_finite_and_dispatch(self):
        for kind, dimension in (("fft", 12), ("sharpness", 4), ("wavelet", 18)):
            features = a.extract_domain_features(self.images, (kind,))
            self.assertEqual(features.shape, (4, dimension))
            self.assertEqual(features.dtype, np.float32)
            self.assertTrue(np.isfinite(features).all())
        self.assertEqual(a.extract_domain_features(
            self.images, ("fft", "sharpness", "wavelet")).shape, (4, 34))

    def test_padding_width_has_no_effect(self):
        content = self.images[:2, :, :24, :40]
        padded = F.pad(content, (12, 12, 20, 20), value=128 / 255)
        larger = F.pad(content, (28, 28, 36, 36), value=128 / 255)
        for kind in ("fft", "sharpness", "wavelet"):
            expected = a.extract_domain_features(content, (kind,))
            np.testing.assert_array_equal(expected, a.extract_domain_features(padded, (kind,)))
            np.testing.assert_array_equal(expected, a.extract_domain_features(larger, (kind,)))

    def test_uniform_images_have_no_frequency_or_sharpness_signal(self):
        for value in (0., 128 / 255, 1.):
            image = torch.full((1, 3, 64, 64), value)
            np.testing.assert_allclose(
                a.extract_domain_features(image, ("fft", "sharpness", "wavelet")), 0., atol=1e-10)

    def test_fft_ratios_normalized_and_respond_to_frequency(self):
        yy, xx = np.mgrid[:64, :64]
        low = .5 + .4 * np.cos(2 * np.pi * xx / 32)
        high = .5 + .4 * (-1.) ** (xx + yy)
        images = torch.tensor(np.stack([low, high]), dtype=torch.float32)[:, None].repeat(1, 3, 1, 1)
        features = a.extract_fft_features(images)
        np.testing.assert_allclose(features[:, :8].sum(1), 1., atol=1e-6)
        np.testing.assert_allclose(features[:, 8:11].sum(1), 1., atol=1e-6)
        self.assertGreater(features[1, 10], features[0, 10] + .5)

    def test_sharpness_decreases_under_blur(self):
        image = self.images[0].numpy()
        blurred = gaussian_filter(image, sigma=(0, 2, 2))
        features = a.extract_sharpness_features(torch.tensor(np.stack([image, blurred])))
        self.assertGreater(features[0, 0], features[1, 0])
        self.assertGreater(features[0, 1], features[1, 1])

    def test_tiny_inputs_and_per_image_independence(self):
        for shape in ((1, 1), (2, 3), (3, 11)):
            result = a.extract_domain_features(torch.rand(2, 3, *shape),
                                               ("fft", "sharpness", "wavelet"))
            self.assertEqual(result.shape, (2, 34))
            self.assertTrue(np.isfinite(result).all())
        together = a.extract_domain_features(self.images, ("fft", "sharpness", "wavelet"))
        reversed_features = a.extract_domain_features(self.images.flip(0), ("fft", "sharpness", "wavelet"))
        np.testing.assert_array_equal(together, reversed_features[::-1])

    def test_opt_in_only_and_submission_unchanged(self):
        self.assertEqual(a.OBJECT_SETTINGS["n_models"], 7)
        self.assertEqual(a.OBJECT_SETTINGS["augmentation_settings"], {"color_jitter": .15})
        self.assertEqual(a.DOMAIN_SETTINGS, {"size": 64, "resize_mode": "pad", "pool_size": 2})
        self.assertEqual(a.GATE_FPR_BUDGETS, (0., .01, .02, .03, .05))

    def test_backbone_reuse_skips_cnn_fitting_and_keeps_train_only_statistics(self):
        images = self.images
        out = self.images.flip(0) * .8
        split = tuple(torch.tensor(v) for v in ([0, 1, 2], [3], [0, 1, 2], [3]))
        mean, std = a.channel_stats(torch.cat([images[:3], out[:3]]))
        nets = [a.SmallCNN(2) for _ in range(3)]
        backbone = a.DomainClassifier(mean, std, 64, "pad", float("inf"),
                                      net=nets[0], ensemble_nets=tuple(nets[1:]))
        with patch.object(a, "_train_one_domain_net", side_effect=AssertionError("retrained CNN")), \
             patch.object(a, "get_device", return_value=torch.device("cpu")):
            model = a.train_domain_adaptive(
                images, out, split_indices=split, reuse_backbone=backbone,
                sklearn_candidates=(("logreg", ("fft", "sharpness", "wavelet")),))
        self.assertEqual(len(model.candidate_rows), 2)
        self.assertFalse(any("error" in row for row in model.candidate_rows))
        np.testing.assert_array_equal(model.mean, mean)
        changed = out.clone()
        changed[3] = 1.  # held-out data must not change fitting normalization
        with patch.object(a, "_train_one_domain_net", side_effect=AssertionError("retrained CNN")), \
             patch.object(a, "get_device", return_value=torch.device("cpu")):
            a.train_domain_adaptive(
                images, changed, split_indices=split, reuse_backbone=backbone,
                sklearn_candidates=(("logreg", ("fft",)),))

    def test_backbone_reuse_rejects_mismatched_metadata(self):
        backbone = a.DomainClassifier(torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1),
                                      96, "pad", float("inf"))
        split = tuple(torch.tensor(v) for v in ([0, 1, 2], [3], [0, 1, 2], [3]))
        with self.assertRaisesRegex(ValueError, "metadata"):
            a.train_domain_adaptive(self.images, self.images, split_indices=split,
                                    reuse_backbone=backbone)

    def test_feature_scaler_sees_only_fitting_partition_and_inference_matches(self):
        images, out = self.images, self.images * .7
        split = tuple(torch.tensor(v) for v in ([0, 1, 2], [3], [0, 1, 2], [3]))
        mean, std = a.channel_stats(torch.cat([images[:3], out[:3]]))
        nets = [a.SmallCNN(2) for _ in range(3)]
        backbone = a.DomainClassifier(mean, std, 64, "pad", float("inf"),
                                      net=nets[0], ensemble_nets=tuple(nets[1:]))
        features = ("fft", "sharpness", "wavelet")
        # With no CNN candidate, the single new-feature model is returned even
        # if its small synthetic validation split disables gating.
        with patch.object(a, "_train_one_domain_net", side_effect=AssertionError("retrained CNN")), \
             patch.object(a, "get_device", return_value=torch.device("cpu")):
            model = a.train_domain_adaptive(
                images, out, split_indices=split, reuse_backbone=backbone,
                include_cnn_baseline=False, sklearn_candidates=(("logreg", features),))
        scaler = model.sk_model.named_steps["scaler"]
        expected = a.extract_domain_features(torch.cat([images[:3], out[:3]]), features)
        self.assertEqual(scaler.n_samples_seen_, 6)
        np.testing.assert_allclose(scaler.mean_, expected.mean(0, dtype=np.float64))
        raw = model.sk_model.predict_proba(a.extract_domain_features(images, features))[:, 1]
        predicted = a.predict_domain_score(model, images).numpy()
        np.testing.assert_allclose(predicted, -raw if model.invert_score else raw, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
