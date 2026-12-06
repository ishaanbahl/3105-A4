import unittest
from unittest.mock import patch

import torch

import A4codes as a
from screen_augmentation import configurations, promotions, ROOT


class AugmentationTests(unittest.TestCase):
    def test_existing_defaults_match_original_pixels_and_rng(self):
        snapshots = list((ROOT / "results/combined/.cache").glob("augmentation-baseline-*.pt"))
        if not snapshots:
            self.skipTest("Original source snapshot is local experiment provenance")
        snapshot = torch.load(snapshots[0], map_location="cpu", weights_only=False)
        namespace = dict(vars(a))
        exec(snapshot["baseline_augment_source"], namespace)
        old = namespace["augment_batch"]
        images = torch.rand(5, 3, 9, 13)
        for ops in ((), ("flip",), ("flip", "crop"), ("flip", "color"), ("flip", "crop", "color")):
            torch.manual_seed(73)
            expected = old(images, ops)
            rng = torch.get_rng_state()
            torch.manual_seed(73)
            actual = a.augment_batch(images, ops)
            self.assertTrue(torch.equal(actual, expected), ops)
            self.assertTrue(torch.equal(torch.get_rng_state(), rng), ops)

    def test_zero_spatial_strength_is_exact_identity(self):
        images = torch.rand(4, 3, 11, 17)
        output = a.augment_batch(images, ("rotation", "translation"),
                                 rotation_degrees=0, translation_fraction=(0, 0))
        self.assertTrue(torch.equal(images, output))

    def test_reflection_preserves_constant_edges_and_range(self):
        images = torch.ones(8, 3, 13, 19) * .7
        output = a.augment_batch(images, ("rotation", "translation"))
        self.assertEqual(output.shape, images.shape)
        self.assertTrue(torch.allclose(output, images, atol=1e-6))

    def test_translation_uses_image_fraction_not_half_fraction(self):
        images = torch.arange(20.).reshape(1, 1, 1, 20).expand(1, 3, 10, 20) / 20
        def maximum(n, low, high, device, cols=1):
            return torch.full((n, cols), high, device=device)
        with patch.object(a, "_uniform", side_effect=maximum):
            output = a.augment_batch(images, ("translation",), translation_fraction=(.1, 0))
        self.assertAlmostEqual(float(output[0, 0, 5, 5]), 7 / 20, places=6)

    def test_rotation_accounts_for_non_square_pixels(self):
        images = torch.rand(2, 3, 6, 10)
        def maximum(n, low, high, device, cols=1):
            return torch.full((n, cols), high, device=device)
        with patch.object(a, "_uniform", side_effect=maximum), \
             patch.object(a.F, "affine_grid", wraps=a.F.affine_grid) as grid:
            a.augment_batch(images, ("rotation",), rotation_degrees=90)
        theta = grid.call_args.args[0]
        self.assertAlmostEqual(float(theta[0, 0, 1]), -.6, places=6)
        self.assertAlmostEqual(float(theta[0, 1, 0]), 10 / 6, places=6)

    def test_strength_is_forwarded_to_trainer(self):
        settings = {"color_jitter": .15}
        with patch.object(a, "get_device", return_value=torch.device("cpu")), \
             patch.object(a, "_train_one_net", return_value=torch.nn.Identity()) as fit:
            a.train_object_classifier(torch.rand(4, 3, 8, 8), torch.tensor([0, 1, 0, 1]),
                                      ["first", "second"], augmentation_settings=settings)
        self.assertEqual(fit.call_args.args[-1], settings)

    def test_promotions_ignore_evaluation_metrics(self):
        rows = {"A": {"validation_accuracy": .6, "assignment_score": .1},
                "B": {"validation_accuracy": .61, "assignment_score": .99},
                "C": {"validation_accuracy": .7, "assignment_score": 0.},
                "D": {"validation_accuracy": .59, "assignment_score": 1.},
                "E": {"validation_accuracy": .8, "assignment_score": .2}}
        self.assertEqual(promotions(rows), ["E", "C"])
        self.assertEqual(configurations()["B"]["augmentation_settings"]["color_jitter"], .15)


if __name__ == "__main__":
    unittest.main()
