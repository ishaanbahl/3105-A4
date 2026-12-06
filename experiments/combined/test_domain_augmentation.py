import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

import A4codes as a


class DomainAugmentationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.content = torch.rand(3, 3, 24, 40)
        self.images = F.pad(self.content, (12, 12, 20, 20), value=128 / 255)

    def test_reflection_retains_content_and_restores_padding_for_each_operation(self):
        canvas, mask = a._domain_content_canvas(self.images)
        torch.testing.assert_close(canvas[:, :, 20:44, 12:52], self.content)
        expected_mask = torch.zeros(3, 1, 64, 64, dtype=torch.bool)
        expected_mask[:, :, 20:44, 12:52] = True
        self.assertTrue(torch.equal(mask, expected_mask))
        for ops, settings in (
            (("flip",), {}), (("rotation",), {"rotation_degrees": 10.}),
            (("translation",), {"translation_fraction": (.05, .05)}),
            (("color",), {"color_jitter": .1}),
        ):
            augmented = a.augment_domain_batch(self.images, ops, **settings)
            self.assertTrue(torch.isfinite(augmented).all())
            expanded = mask.expand_as(self.images)
            torch.testing.assert_close(augmented[~expanded], self.images[~expanded], rtol=0, atol=0)

    def test_geometry_does_not_drag_gray_padding_into_content(self):
        red = torch.zeros(2, 3, 24, 40)
        red[:, 0] = 1.
        padded = F.pad(red, (12, 12, 20, 20), value=128 / 255)
        for op in ("rotation", "translation"):
            result = a.augment_domain_batch(padded, (op,), rotation_degrees=10.,
                                            translation_fraction=(.05, .05))
            torch.testing.assert_close(result[:, :, 20:44, 12:52], red, atol=1e-6, rtol=0)

    def test_flat_and_single_pixel_content_and_no_padding(self):
        for images in (torch.full((2, 3, 64, 64), 128 / 255),
                       F.pad(torch.zeros(2, 3, 1, 1), (31, 32, 31, 32), value=128 / 255)):
            result = a.augment_domain_batch(images, ("rotation",))
            self.assertTrue(torch.isfinite(result).all())
        whole = torch.rand(2, 3, 64, 64)
        canvas, mask = a._domain_content_canvas(whole)
        torch.testing.assert_close(canvas, whole, rtol=0, atol=0)
        self.assertTrue(mask.all())

    def test_empty_augmentation_is_identity_and_unknown_op_rejected(self):
        with patch.object(a, "_domain_content_canvas", side_effect=AssertionError("unexpected work")):
            self.assertIs(a.augment_domain_batch(self.images, ()), self.images)
        with self.assertRaises(ValueError):
            a.augment_domain_batch(self.images, ("unknown",))

    def test_training_constructs_canvases_only_for_fitting_rows(self):
        images = torch.rand(8, 3, 16, 16)
        labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        indices = torch.tensor([0, 2, 4, 6])
        mean, std = a.channel_stats(images[indices])
        original = a._domain_content_canvas
        seen = []
        def capture(x):
            seen.append(x.clone())
            return original(x)
        with patch.object(a, "_domain_content_canvas", side_effect=capture):
            a._train_one_domain_net(
                a.normalize(images, mean, std), labels, indices, torch.device("cpu"),
                width=2, num_blocks=1, dropout=.3, epochs=1, batch_size=2,
                lr=.001, weight_decay=.0001, seed=42, augmentation=("flip",),
                mean=mean, std=std)
        self.assertEqual(len(seen), 1)
        torch.testing.assert_close(seen[0], images[indices], atol=1e-7, rtol=0)

    def test_default_trainer_matches_legacy_unaugmented_path_exactly(self):
        images, labels, indices = torch.rand(8, 3, 16, 16), torch.tensor([0, 1] * 4), torch.arange(6)
        settings = dict(width=2, num_blocks=1, dropout=.3, epochs=2, batch_size=3,
                        lr=.001, weight_decay=.0001, seed=42)
        with patch.object(a, "augment_domain_batch", side_effect=AssertionError("baseline changed")):
            actual = a._train_one_domain_net(images, labels, indices, torch.device("cpu"), **settings)
        torch.manual_seed(42)
        expected = a.SmallCNN(2, width=2, num_blocks=1, dropout=.3)
        optimizer = torch.optim.Adam(expected.parameters(), lr=.001, weight_decay=.0001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=4)
        expected.train()
        for _ in range(2):
            order = indices[torch.randperm(len(indices))]
            for start in range(0, len(order), 3):
                idx = order[start:start + 3]
                loss = F.cross_entropy(expected(images[idx]), labels[idx], weight=torch.ones(2))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
        for key, value in actual.state_dict().items():
            self.assertTrue(torch.equal(value, expected.state_dict()[key]), key)

    def test_adaptive_training_forwards_opt_in_settings_and_fitting_stats(self):
        images = torch.rand(8, 3, 64, 64)
        out = torch.rand(8, 3, 64, 64)
        split = tuple(torch.tensor(v) for v in ([0, 1, 2, 3, 4, 5], [6, 7],
                                                 [0, 1, 2, 3, 4, 5], [6, 7]))
        mean, std = a.channel_stats(torch.cat([images[:6], out[:6]]))
        with patch.object(a, "get_device", return_value=torch.device("cpu")), \
             patch.object(a, "_train_one_domain_net",
                          side_effect=[a.SmallCNN(2, width=2, num_blocks=1) for _ in range(3)]) as fit:
            a.train_domain_adaptive(
                images, out, split_indices=split, sklearn_candidates=(),
                augmentation=("rotation",), augmentation_settings={"rotation_degrees": 10.})
        self.assertEqual(fit.call_count, 3)
        for call in fit.call_args_list:
            self.assertEqual(call.kwargs["augmentation"], ("rotation",))
            self.assertEqual(call.kwargs["augmentation_settings"], {"rotation_degrees": 10.})
            torch.testing.assert_close(call.kwargs["mean"], mean)
            torch.testing.assert_close(call.kwargs["std"], std)


if __name__ == "__main__":
    unittest.main()
