"""Fast regression tests: python -m unittest discover -s experiments/combined -p test_calibration.py"""
import unittest
from unittest.mock import patch

import torch
import A4codes as a


class CalibrationTests(unittest.TestCase):
    def test_signed_score_endpoints(self):
        scores = torch.tensor([-12., 0., 4., 200.])
        self.assertFalse(bool((scores >= a.calibrate_threshold(scores, 0)).any()))
        self.assertTrue(bool((scores >= a.calibrate_threshold(scores, 1)).all()))
        self.assertEqual(a.calibrate_threshold(torch.tensor([]), .05), float("inf"))

    def test_zero_candidate_is_really_disabled(self):
        _, budget, rows = a.auto_select_fpr_budget_domain(
            torch.tensor([2., 4., 8.]), torch.tensor([3., 5., 7.]), budgets=(0.,)
        )
        self.assertEqual(budget, 0.)
        self.assertEqual(rows[0]["fpr"], 0.)
        self.assertEqual(rows[0]["fnr"], 1.)

    def test_weak_fallback_returns_before_loading(self):
        for flag, metadata in ((True, {}), (False, {"gating_disabled": 1.})):
            dom = a.DomainClassifier(
                torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1),
                64, "pad", 1., gating_disabled=flag, selection_metrics=metadata,
            )
            with patch.object(a, "load_labelled_folder", side_effect=AssertionError("unexpected IO")):
                result = a.refine_domain_gate(
                    dom, None, "unused", "unused", in_obj_images=None,
                    in_obj_labels=None, in_train_idx=None, in_val_idx=None,
                )
            self.assertTrue(result.gating_disabled)
            self.assertEqual(result.threshold, float("inf"))
            result, rows = a.apply_auto_fpr_budget(
                result, torch.tensor([2., 3.]), torch.tensor([4., 5.])
            )
            self.assertEqual(result.threshold, float("inf"))
            self.assertEqual(rows, [])

    def test_stratified_partition_and_singletons(self):
        y = torch.tensor([0] * 10 + [1] * 10 + [2])
        tr, va, otr, ova = a.calibration_split(y, 10)
        self.assertEqual(len(torch.cat([tr, va]).unique()), len(y))
        self.assertFalse(bool(torch.isin(tr, va).any()))
        self.assertFalse(bool(torch.isin(otr, ova).any()))
        self.assertEqual(int((y[va] == 0).sum()), 2)
        self.assertEqual(int((y[va] == 1).sum()), 2)
        self.assertIn(20, tr.tolist())

    def test_learn_shares_split_and_refits_full_object(self):
        x = torch.arange(20.).reshape(20, 1, 1, 1).expand(-1, 3, 4, 4)
        y = torch.tensor([0] * 10 + [1] * 10)
        out = x[:10]
        split = a.calibration_split(y, len(out))
        with patch.object(a, "load_labelled_folder", return_value=(x, y, ["a", "b"])), \
             patch.object(a, "load_unlabelled_folder", return_value=out), \
             patch.object(a, "train_object_classifier", side_effect=["temporary", "final"]) as train, \
             patch.object(a, "train_domain_adaptive", return_value="domain") as domain, \
             patch.object(a, "refine_domain_gate", return_value="calibrated") as refine:
            model = a.learn_split_calibrated("in", "out")
        self.assertTrue(torch.equal(train.call_args_list[0].args[0], x[split[0]]))
        self.assertTrue(torch.equal(train.call_args_list[1].args[0], x))
        for call in train.call_args_list:
            self.assertEqual(call.kwargs["n_models"], 7)
            self.assertEqual(call.kwargs["augment"], ("flip", "color"))
            self.assertEqual(call.kwargs["augmentation_settings"], {"color_jitter": .15})
            self.assertTrue(call.kwargs["tta"])
            self.assertIsNone(call.kwargs["tta_crop_scale"])
        for actual, expected in zip(domain.call_args.kwargs["split_indices"], split):
            self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(refine.call_args.kwargs["in_val_idx"], split[1]))
        self.assertTrue(torch.equal(refine.call_args.kwargs["out_val_idx"], split[3]))
        self.assertEqual(model.obj, "final")

    def test_domain_rejects_overlapping_calibration_images(self):
        x = torch.zeros(4, 3, 16, 16)
        with patch.object(a, "_train_one_domain_net", side_effect=AssertionError("must not train")):
            with self.assertRaisesRegex(ValueError, "without overlap"):
                a.train_domain_adaptive(
                    x, x, split_indices=(
                        torch.tensor([0, 1, 2]), torch.tensor([2]),
                        torch.tensor([0, 1, 2]), torch.tensor([3]),
                    )
                )

    def test_tiny_dataset_disables_gate_without_reusing_holdout(self):
        x = torch.zeros(2, 3, 4, 4)
        with patch.object(a, "load_labelled_folder", return_value=(x, torch.tensor([0, 1]), ["a", "b"])), \
             patch.object(a, "load_unlabelled_folder", return_value=x[:1]), \
             patch.object(a, "train_object_classifier", return_value="object") as train, \
             patch.object(a, "train_domain_adaptive", side_effect=AssertionError("no valid holdout")):
            result = a.learn_split_calibrated("in", "out")
        self.assertTrue(result.dom.gating_disabled)
        self.assertEqual(result.dom.threshold, float("inf"))
        self.assertEqual(train.call_args.kwargs["n_models"], 7)
        self.assertEqual(train.call_args.kwargs["augment"], ("flip", "color"))
        self.assertEqual(train.call_args.kwargs["augmentation_settings"], {"color_jitter": .15})

    def test_refinement_uses_d_but_keeps_threshold_dynamic(self):
        labels = torch.tensor([0] * 10 + [1] * 10)
        tr, va, _, ova = a.calibration_split(labels, 10)
        images = torch.zeros(20, 3, 4, 4)
        dom = a.DomainClassifier(
            torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1), 64, "pad", float("inf")
        )
        obj = a.ObjectClassifier([], dom.mean, dom.std, 64, "squish", ["a", "b"])
        with patch.object(a, "load_labelled_folder", return_value=(images, labels, ["a", "b"])), \
             patch.object(a, "load_unlabelled_folder", return_value=images[:10]), \
             patch.object(a, "predict_proba", side_effect=[torch.full((20, 2), .5), torch.full((10, 2), .5)]), \
             patch.object(a, "predict_domain_score", side_effect=[torch.arange(20.), torch.arange(10.)]), \
             patch.object(a, "auto_select_fpr_budget", return_value=(1.234, .02, [])) as select:
            result = a.refine_domain_gate(
                dom, obj, "in", "out", in_obj_images=images, in_obj_labels=labels,
                in_train_idx=tr, in_val_idx=va, out_val_idx=ova,
            )
        self.assertEqual(select.call_args.kwargs["budgets"], (0., .01, .02, .03, .05))
        self.assertEqual(result.threshold, 1.234)
        self.assertEqual(result.selected_max_fpr, .02)
        self.assertEqual(a.FPR_BUDGETS, (0., .05, .1, .15, .2, .3))


if __name__ == "__main__":
    unittest.main()
