import ast
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from PIL import Image
import torch

import A4codes as a


ROOT = Path(__file__).resolve().parents[2]


class SubmissionCompatibilityTests(unittest.TestCase):
    def requirements(self):
        return {
            canonicalize_name(requirement.name): requirement
            for line in (ROOT / "requirements.txt").read_text().splitlines()
            if line.strip() and not line.startswith("#")
            for requirement in [Requirement(line)]
        }

    def test_all_direct_imports_are_declared(self):
        tree = ast.parse((ROOT / "A4codes.py").read_text())
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
        external = imports - sys.stdlib_module_names
        distribution = {"PIL": "pillow", "sklearn": "scikit-learn", "skimage": "scikit-image"}
        self.assertLessEqual(
            {distribution.get(name, name) for name in external}, self.requirements().keys())

    def test_versions_are_exact_public_pins(self):
        for requirement in self.requirements().values():
            specifiers = list(requirement.specifier)
            self.assertEqual(len(specifiers), 1)
            self.assertEqual(specifiers[0].operator, "==")
            self.assertNotIn("*", specifiers[0].version)
            self.assertNotIn("+", specifiers[0].version)
            self.assertIsNone(requirement.url)

    def test_colab_cuda_builds_already_satisfy_pins(self):
        requirements = self.requirements()
        self.assertIn("2.14.1+cu130", requirements["torch"].specifier)
        self.assertIn("0.29.1+cu130", requirements["torchvision"].specifier)

    def test_module_initialization_has_no_calls_outside_definitions(self):
        tree = ast.parse((ROOT / "A4codes.py").read_text())
        allowed = (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign,
                   ast.FunctionDef, ast.ClassDef)
        for statement in tree.body:
            self.assertIsInstance(statement, allowed)
            if isinstance(statement, (ast.Assign, ast.AnnAssign)):
                self.assertFalse([node for node in ast.walk(statement.value)
                                  if isinstance(node, ast.Call)], statement.lineno)

    def test_two_file_submission_imports_from_unrelated_directory(self):
        script = """
import contextlib
import io
from pathlib import Path
import sys
from unittest.mock import patch
from PIL import Image
import torch
from torchvision.transforms import v2

sys.path.insert(0, sys.argv[1])
output = io.StringIO()
with contextlib.redirect_stdout(output), \\
     patch.object(Image, "open", side_effect=AssertionError("import read an image")), \\
     patch.object(torch, "load", side_effect=AssertionError("import loaded a checkpoint")), \\
     patch.object(v2, "TrivialAugmentWide", side_effect=AssertionError("import built augmentation")):
    import A4codes
assert not output.getvalue(), output.getvalue()
assert Path(A4codes.__file__).resolve().parent == Path(sys.argv[1]).resolve()
assert callable(A4codes.learn) and callable(A4codes.compute_accuracy)
net = A4codes.ARCHITECTURES[A4codes.OBJECT_SETTINGS["arch"]](num_classes=3)
assert net.head[0].output_size == 2 and net.head[-1].out_features == 3
"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            submission = root / "submission with spaces"
            submission.mkdir()
            for name in ("A4codes.py", "requirements.txt"):
                shutil.copyfile(ROOT / name, submission / name)
            unrelated = root / "unrelated working directory"
            unrelated.mkdir()
            result = subprocess.run(
                [sys.executable, "-I", "-c", script, str(submission)],
                cwd=unrelated, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")

    def test_arbitrary_relative_and_absolute_dataset_paths_preserve_ordering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "renamed training bucket β"
            for class_index, name in enumerate(("Z widgets", "A different class")):
                folder = dataset / name
                folder.mkdir(parents=True)
                for index in range(2):
                    pixels = np.full((13 + index, 21, 3), class_index * 100 + index, dtype=np.uint8)
                    Image.fromarray(pixels).save(folder / f"picture {index}.PNG")
                (folder / "not an image.txt").write_text("ignored")
            absolute, labels, names = a.load_labelled_folder(dataset, 64, "squish")
            padded, padded_labels, padded_names = a.load_labelled_folder(dataset, 64, "pad")
            elsewhere = root / "another folder"
            elsewhere.mkdir()
            previous = Path.cwd()
            try:
                os.chdir(elsewhere)
                relative, relative_labels, relative_names = a.load_labelled_folder(
                    "../renamed training bucket β", 64, "squish")
                unlabelled = a.load_unlabelled_folder("../renamed training bucket β", 64, "squish")
            finally:
                os.chdir(previous)
        self.assertEqual(tuple(absolute.shape), (4, 3, 64, 64))
        self.assertEqual(absolute.shape, padded.shape)
        self.assertEqual(names, ["A different class", "Z widgets"])
        self.assertEqual(names, relative_names)
        self.assertEqual(names, padded_names)
        self.assertTrue(torch.equal(absolute, relative))
        self.assertTrue(torch.equal(absolute, unlabelled))
        self.assertTrue(torch.equal(labels, relative_labels))
        self.assertTrue(torch.equal(labels, padded_labels))

    def test_evaluation_root_name_does_not_change_prediction_or_class_mapping(self):
        obj = a.ObjectClassifier([], torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1),
                                 64, "squish", ["A class", "Z class"])
        dom = a.DomainClassifier(obj.mean, obj.std, 64, "pad", float("inf"), gating_disabled=True)
        with tempfile.TemporaryDirectory() as directory:
            for name in ("neutral bucket", "contains-in-domain", "contains-out-domain"):
                folder = Path(directory) / name / "Z class"
                folder.mkdir(parents=True)
                Image.fromarray(np.zeros((12, 19, 3), dtype=np.uint8)).save(folder / "image.png")
                with patch.object(a, "predict_proba", return_value=torch.tensor([[.1, .9]])):
                    self.assertEqual(a.compute_accuracy(str(folder.parent), a.A4Model(obj, dom)), 1.)

    def test_runtime_trivial_augmentation_preserves_pixels_and_rng(self):
        images = torch.rand(3, 3, 24, 32)
        original_transform = a.v2.TrivialAugmentWide()
        for _ in range(2):
            torch.manual_seed(73)
            u8 = (images.clamp(0, 1) * 255).round().to(torch.uint8)
            expected = torch.stack([original_transform(image) for image in u8]).float() / 255
            expected_rng = torch.get_rng_state()
            torch.manual_seed(73)
            actual = a._trivial_augment(images)
            self.assertTrue(torch.equal(expected, actual))
            self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))

    def test_public_training_and_accuracy_smoke(self):
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for dataset, count in (("in", 50), ("out", 50), ("eval", 2)):
                for name in ("first", "second"):
                    folder = root / dataset / name
                    folder.mkdir(parents=True)
                    for index in range(count):
                        pixels = rng.integers(0, 256, (16, 20, 3), dtype=np.uint8)
                        Image.fromarray(pixels).save(folder / f"{index:03d}.png")
            train_domain = a.train_domain_adaptive

            def fast_domain(*args, **kwargs):
                return train_domain(
                    *args, **kwargs, epochs=1, width=2, ensemble_seeds=(42,))

            original_settings = dict(a.OBJECT_SETTINGS)
            with patch.object(a, "get_device", return_value=torch.device("cpu")), \
                 patch.dict(a.OBJECT_SETTINGS, {"epochs": 1, "n_models": 1, "width": 2}), \
                 patch.object(a, "train_domain_adaptive", side_effect=fast_domain):
                model = a.learn(str(root / "in"), str(root / "out"))
                self.assertEqual(len(model.dom.candidate_rows), 8)
                self.assertFalse([row for row in model.dom.candidate_rows if "error" in row])
                threshold = model.dom.threshold
                accuracy = a.compute_accuracy(str(root / "eval"), model)
                self.assertIsInstance(accuracy, float)
                self.assertTrue(0 <= accuracy <= 1)
                self.assertEqual(model.dom.threshold, threshold)
                self.assertTrue(torch.isfinite(a.predict_proba(
                    model.obj, torch.rand(2, 3, 64, 64))).all())
            self.assertEqual(a.OBJECT_SETTINGS, original_settings)


if __name__ == "__main__":
    unittest.main()
