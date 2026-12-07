import unittest

import torch
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm

import A4codes as a
from bn_recalibration import recalibrate_object_bn, state_hash, tensor_hash


class BNRecalibrationTests(unittest.TestCase):
    def classifier(self):
        torch.manual_seed(7)
        net = nn.Sequential(
            nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4, momentum=.17),
            nn.ReLU(), nn.Dropout(.9), nn.Conv2d(4, 4, 3, padding=1),
            nn.BatchNorm2d(4), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2))
        net.register_buffer("sentinel", torch.tensor([123.]))
        for layer in net.modules():
            if isinstance(layer, _BatchNorm):
                layer.running_mean.fill_(4.)
                layer.running_var.fill_(9.)
                layer.num_batches_tracked.fill_(99)
        return a.ObjectClassifier(
            [net.eval()], torch.full((1, 3, 1, 1), .2),
            torch.full((1, 3, 1, 1), .3), 16, "squish", ["first", "second"], True)

    def test_only_bn_buffers_change_without_gradients_or_dropout(self):
        clf = self.classifier()
        original_hash = state_hash(clf.nets[0])
        visits = []

        def verify_mode(net, inputs):
            self.assertFalse(torch.is_grad_enabled())
            self.assertTrue(all(
                layer.training == isinstance(layer, _BatchNorm) for layer in net.modules()))
            visits.append(inputs[0].detach().cpu().clone())

        handle = clf.nets[0].register_forward_pre_hook(verify_mode)
        images = torch.rand(10, 3, 16, 16)
        saved_images = images.clone()
        result = recalibrate_object_bn(clf, images, batch_size=4, device="cpu")
        handle.remove()
        changed = result["model"]
        audit = result["audits"][0]
        self.assertIsNot(changed.nets[0], clf.nets[0])
        self.assertEqual(state_hash(clf.nets[0]), original_hash)
        self.assertEqual(audit["batch_sizes"], [4, 3, 3])
        self.assertEqual([len(batch) for batch in visits], [4, 3, 3])
        actual = torch.cat(visits)
        expected = a.normalize(images, clf.mean, clf.std)
        torch.testing.assert_close(
            actual[actual[:, 0, 0, 0].argsort()], expected[expected[:, 0, 0, 0].argsort()])
        self.assertTrue(torch.equal(images, saved_images))
        self.assertTrue(torch.equal(changed.mean, clf.mean))
        self.assertTrue(torch.equal(changed.std, clf.std))
        self.assertEqual(changed.class_names, clf.class_names)
        for before, after in zip(clf.nets[0].parameters(), changed.nets[0].parameters()):
            self.assertEqual(tensor_hash(before), tensor_hash(after))
            self.assertEqual(before.requires_grad, after.requires_grad)
            self.assertIsNone(after.grad)
        self.assertTrue(audit["parameters_bitwise_identical"])
        self.assertTrue(audit["only_bn_buffers_changed"])
        self.assertTrue(audit["bn_momenta_restored"])
        self.assertNotEqual(audit["source_state_hash"], audit["recalibrated_state_hash"])
        self.assertFalse(any(layer.training for layer in changed.nets[0].modules()))
        self.assertEqual(float(changed.nets[0].sentinel), 123.)

    def test_recalibration_is_reproducible(self):
        clf = self.classifier()
        images = torch.rand(11, 3, 16, 16)
        first = recalibrate_object_bn(clf, images, batch_size=4, seed=42, device="cpu")
        second = recalibrate_object_bn(clf, images, batch_size=4, seed=42, device="cpu")
        self.assertEqual(state_hash(first["model"].nets[0]), state_hash(second["model"].nets[0]))
        self.assertEqual(first["audits"][0]["batch_sizes"], [4, 4, 3])

    def test_invalid_fitting_input_rejected(self):
        clf = self.classifier()
        with self.assertRaises(ValueError):
            recalibrate_object_bn(clf, torch.empty(0, 3, 16, 16), device="cpu")
        with self.assertRaises(ValueError):
            recalibrate_object_bn(clf, torch.rand(2, 3, 16, 16), batch_size=0, device="cpu")

    def test_missing_tracked_batch_norm_rejected(self):
        clf = self.classifier()
        clf.nets = [nn.Identity()]
        with self.assertRaisesRegex(ValueError, "tracked batch normalization"):
            recalibrate_object_bn(clf, torch.rand(2, 3, 16, 16), device="cpu")


if __name__ == "__main__":
    unittest.main()
