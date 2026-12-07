import unittest
from unittest.mock import patch

import torch

import A4codes as a
from domain_checkpoints import EPOCHS, capture_trajectory, checkpoint_key, select_epoch


class DomainCheckpointTests(unittest.TestCase):
    def test_snapshot_observer_preserves_exact_native_training_results_and_rng(self):
        torch.manual_seed(7)
        images = torch.rand(8, 3, 16, 16)
        labels = torch.tensor([0] * 4 + [1] * 4)
        indices = torch.tensor([0, 1, 2, 4, 5, 6])
        settings = dict(width=2, num_blocks=2, dropout=.3, epochs=6, batch_size=4,
                        lr=.001, weight_decay=.0001)
        expected = a._train_one_domain_net(
            images, labels, indices, torch.device("cpu"), seed=42, pool_size=2, **settings)
        expected_rng = torch.get_rng_state().clone()
        observed = capture_trajectory(
            images, labels, indices, torch.device("cpu"), 42,
            training=settings, save_epochs=(2, 4, 6))
        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
        self.assertEqual(set(observed["snapshots"]), {2, 4, 6})
        self.assertEqual(observed["steps_per_epoch"], 2)
        for name, value in expected.state_dict().items():
            self.assertTrue(torch.equal(value, observed["snapshots"][6][name]), name)
        self.assertTrue(all(value.device.type == "cpu"
                            for state in observed["snapshots"].values() for value in state.values()))
        counters = [key for key in expected.state_dict() if key.endswith("num_batches_tracked")]
        for key in counters:
            self.assertEqual(int(observed["snapshots"][2][key]), 4)
            self.assertEqual(int(observed["snapshots"][6][key]), 12)

    def test_still_uses_entire_original_schedule_not_shorter_cosine_schedule(self):
        images = torch.rand(4, 3, 16, 16)
        labels, indices = torch.tensor([0, 0, 1, 1]), torch.arange(4)
        settings = dict(width=1, num_blocks=1, dropout=.3, epochs=6, batch_size=4,
                        lr=.001, weight_decay=.0001)
        actual = a._train_one_domain_net
        with patch.object(a, "_train_one_domain_net", wraps=actual) as fit:
            result = capture_trajectory(
                images, labels, indices, torch.device("cpu"), 42,
                training=settings, save_epochs=(2, 4))
        self.assertEqual(fit.call_args.kwargs["epochs"], 6)
        self.assertEqual(set(result["snapshots"]), {2, 4})

    def test_selection_uses_training_metrics_not_evaluation_score(self):
        rows = [
            {"epoch": 5, "selection_utility": .4, "heldout_roc_auc": .8, "evaluation_score": .1},
            {"epoch": 30, "selection_utility": .3, "heldout_roc_auc": .9, "evaluation_score": .9},
        ]
        self.assertEqual(select_epoch(rows), 5)
        rows[1]["selection_utility"] = .4
        self.assertEqual(select_epoch(rows), 30)
        rows[0]["heldout_roc_auc"] = .9
        self.assertEqual(select_epoch(rows), 30)
        self.assertEqual(checkpoint_key(rows[0]), (.4, .9, 5))

    def test_invalid_snapshot_epochs_fail_before_fitting(self):
        for epochs in ((), (0,), (31,)):
            with self.assertRaises(ValueError), \
                 patch.object(a, "_train_one_domain_net", side_effect=AssertionError("unexpected fit")):
                capture_trajectory(None, None, None, torch.device("cpu"), 42, save_epochs=epochs)
        self.assertEqual(EPOCHS, (5, 10, 15, 20, 25, 30))


if __name__ == "__main__":
    unittest.main()
