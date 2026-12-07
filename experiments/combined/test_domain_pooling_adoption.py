import io
import unittest
from unittest.mock import patch

import torch

import A4codes as a


class DomainPoolingAdoptionTests(unittest.TestCase):
    def test_domain_and_object_production_settings(self):
        self.assertEqual(a.DOMAIN_SETTINGS, {"size": 64, "resize_mode": "pad", "pool_size": 2})
        self.assertEqual(a.OBJECT_SETTINGS["arch"], "small_pool2")
        self.assertEqual(a.OBJECT_SETTINGS["n_models"], 7)
        self.assertEqual(a.SmallCNN(2, num_blocks=3).head[-1].in_features, 128)
        self.assertEqual(a.GATE_FPR_BUDGETS, (0., .01, .02, .03, .05))

    def test_real_trainer_builds_spatial_head_and_preserves_legacy_default(self):
        images = torch.rand(8, 3, 16, 16)
        labels = torch.tensor([0] * 4 + [1] * 4)
        indices = torch.tensor([0, 1, 4, 5])
        settings = dict(width=2, num_blocks=2, dropout=.3, epochs=1,
                        batch_size=4, lr=.001, weight_decay=.0001, seed=42)
        for pool in (1, 2):
            kwargs = {"pool_size": pool} if pool == 2 else {}
            net = a._train_one_domain_net(
                images, labels, indices, torch.device("cpu"), **settings, **kwargs)
            self.assertEqual(net.head[0].output_size, pool)
            self.assertEqual(net.head[-1].in_features, 4 * pool**2)
            self.assertFalse(net.training)
            self.assertEqual(net.embed(images).shape, (8, 4))

    def test_adaptive_training_routes_pooling_and_shared_fitting_indices_to_all_seeds(self):
        images, out = torch.rand(4, 3, 64, 64), torch.rand(4, 3, 64, 64)
        split = tuple(torch.tensor(v) for v in ([0, 1], [2, 3], [0, 1], [2, 3]))

        def fake_fit(inputs, labels, indices, device, **kwargs):
            self.assertTrue(torch.equal(indices, torch.tensor([0, 1, 4, 5])))
            self.assertEqual(kwargs["pool_size"], 2)
            self.assertEqual(kwargs["epochs"], 30)
            self.assertEqual(kwargs["num_blocks"], 3)
            return a.SmallCNN(2, width=kwargs["width"], num_blocks=kwargs["num_blocks"],
                              dropout=kwargs["dropout"], pool_size=kwargs["pool_size"]).eval()

        with patch.object(a, "get_device", return_value=torch.device("cpu")), \
             patch.object(a, "_train_one_domain_net", side_effect=fake_fit) as fit:
            model = a.train_domain_adaptive(
                images, out, **a.DOMAIN_SETTINGS, split_indices=split, sklearn_candidates=())
        self.assertEqual([call.kwargs["seed"] for call in fit.call_args_list], [42, 43, 44])
        self.assertEqual(len(model.all_nets()), 3)
        self.assertTrue(all(net.head[-1].in_features == 512 for net in model.all_nets()))
        self.assertEqual(model.all_nets()[0].embed(images).shape, (4, 128))
        buffer = io.BytesIO()
        torch.save(model, buffer)
        buffer.seek(0)
        restored = torch.load(buffer, map_location="cpu", weights_only=False)
        self.assertTrue(torch.equal(a.predict_domain_score(model, images),
                                    a.predict_domain_score(restored, images)))

    def test_backbone_reuse_rejects_wrong_pooling(self):
        images, out = torch.rand(4, 3, 64, 64), torch.rand(4, 3, 64, 64)
        split = tuple(torch.tensor(v) for v in ([0, 1], [2, 3], [0, 1], [2, 3]))
        mean, std = a.channel_stats(torch.cat([images[:2], out[:2]]))
        nets = [a.SmallCNN(2, num_blocks=3) for _ in range(3)]
        backbone = a.DomainClassifier(mean, std, 64, "pad", float("inf"),
                                      net=nets[0], ensemble_nets=tuple(nets[1:]))
        with patch.object(a, "_train_one_domain_net", side_effect=AssertionError("unexpected fit")):
            with self.assertRaisesRegex(ValueError, "metadata"):
                a.train_domain_adaptive(images, out, **a.DOMAIN_SETTINGS,
                                        split_indices=split, reuse_backbone=backbone)

    def test_legacy_domain_trainer_accepts_configured_pooling(self):
        images, out = torch.rand(4, 3, 64, 64), torch.rand(4, 3, 64, 64)
        net = a.SmallCNN(2, num_blocks=3, pool_size=2).eval()
        with patch.object(a, "get_device", return_value=torch.device("cpu")), \
             patch.object(a, "_train_one_domain_net", return_value=net) as fit:
            model = a.train_domain_classifier(
                images, out, **a.DOMAIN_SETTINGS, ensemble_seeds=(42,))
        self.assertEqual(fit.call_args.kwargs["pool_size"], 2)
        self.assertIs(model.net, net)


if __name__ == "__main__":
    unittest.main()
