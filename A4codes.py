from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps


IMAGE_SIZE = 64
RANDOM_SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
RESIZE_MODES = ("squish", "pad", "crop")
PAD_COLOR = (128, 128, 128)  # mid-grey fill used by the "pad" resize mode


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _list_class_folders(data_dir: str | Path) -> list[Path]:
    root = Path(data_dir)
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))


def _collect_image_paths(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _resize(img: Image.Image, size: int, mode: str) -> Image.Image:
    # squish: stretch to size x size. pad: fit inside, fill borders grey. crop: fill, cut centre.
    if mode == "squish":
        return img.resize((size, size), Image.Resampling.BILINEAR)
    if mode == "pad":
        return ImageOps.pad(img, (size, size), Image.Resampling.BILINEAR, color=PAD_COLOR)
    if mode == "crop":
        return ImageOps.fit(img, (size, size), Image.Resampling.BILINEAR)
    raise ValueError(f"unknown resize mode {mode!r}, expected one of {RESIZE_MODES}")


def _load_image(path: Path, size: int, mode: str) -> np.ndarray:
    # Opens one image as RGB and resizes it with the given mode; returns a (size, size, 3) uint8 array.
    img = _resize(Image.open(path).convert("RGB"), size, mode)
    return np.asarray(img, dtype=np.uint8)


def _to_tensor(images: list[np.ndarray]) -> torch.Tensor:
    # Stacks (H, W, 3) uint8 arrays into one (N, 3, H, W) float tensor scaled to [0, 1].
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().float() / 255.0


def load_labelled_folder(
    data_dir: str | Path, size: int = IMAGE_SIZE, mode: str = "squish"
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    # Loads every image under data_dir/<class_name>/; the label is the class folder's sorted index.
    # Returns (images (N, 3, size, size) in [0, 1], labels (N,), class_names).
    class_dirs = _list_class_folders(data_dir)
    images, labels = [], []
    for label, class_dir in enumerate(class_dirs):
        for path in _collect_image_paths(class_dir):
            images.append(_load_image(path, size, mode))
            labels.append(label)
    return _to_tensor(images), torch.tensor(labels, dtype=torch.long), [d.name for d in class_dirs]


def load_unlabelled_folder(data_dir: str | Path, size: int = IMAGE_SIZE, mode: str = "squish") -> torch.Tensor:
    # Loads every image anywhere under data_dir as an (N, 3, size, size) tensor in [0, 1].
    paths = sorted(p for p in Path(data_dir).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    return _to_tensor([_load_image(p, size, mode) for p in paths])


def channel_stats(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Per-channel mean and std of an (N, 3, H, W) tensor, each shaped (1, 3, 1, 1).
    mean = images.mean(dim=(0, 2, 3), keepdim=True)
    std = images.std(dim=(0, 2, 3), keepdim=True)
    return mean, std


def normalize(images: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    # Shifts and scales each channel to zero mean and unit std.
    return (images - mean) / std


def get_device() -> torch.device:
    # Picks CUDA, then Apple MPS, then CPU.
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Object classifier
# ---------------------------------------------------------------------------

def _conv_block(c_in: int, c_out: int) -> nn.Sequential:
    # Two 3x3 conv + batchnorm + ReLU layers, then a 2x2 max-pool that halves height and width.
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    # Four conv blocks (32 -> 64 -> 128 -> 256 channels), global average pool, dropout, linear head.
    # Input (N, 3, H, W) normalized images; output (N, num_classes) logits.
    def __init__(self, num_classes: int, width: int = 32, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(3, width),
            _conv_block(width, width * 2),
            _conv_block(width * 2, width * 4),
            _conv_block(width * 4, width * 8),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width * 8, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


@dataclass
class ObjectClassifier:
    # A trained network plus the preprocessing settings it was trained with.
    net: SmallCNN
    mean: torch.Tensor
    std: torch.Tensor
    size: int
    resize_mode: str
    class_names: list[str]


def train_object_classifier(
    images: torch.Tensor,
    labels: torch.Tensor,
    class_names: list[str],
    size: int = IMAGE_SIZE,
    resize_mode: str = "squish",
    epochs: int = 40,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = RANDOM_SEED,
) -> ObjectClassifier:
    # Trains SmallCNN on (images in [0, 1], labels) with Adam, cross-entropy and a cosine LR schedule.
    # Returns the trained net bundled with its normalization stats and resize settings.
    torch.manual_seed(seed)
    device = get_device()
    mean, std = channel_stats(images)
    x_all = normalize(images, mean, std).to(device)
    y_all = labels.to(device)

    net = SmallCNN(num_classes=len(class_names)).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = (len(x_all) + batch_size - 1) // batch_size
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch)

    net.train()
    for _ in range(epochs):
        order = torch.randperm(len(x_all), device=device)
        for start in range(0, len(x_all), batch_size):
            idx = order[start:start + batch_size]
            loss = F.cross_entropy(net(x_all[idx]), y_all[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

    net.eval()
    return ObjectClassifier(net, mean, std, size, resize_mode, class_names)


@torch.no_grad()
def predict_proba(clf: ObjectClassifier, images: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    # Returns (N, num_classes) class probabilities for images in [0, 1], computed on CPU.
    device = next(clf.net.parameters()).device
    x = normalize(images, clf.mean, clf.std)
    out = [F.softmax(clf.net(x[i:i + batch_size].to(device)), dim=1).cpu() for i in range(0, len(x), batch_size)]
    return torch.cat(out)


def object_accuracy(clf: ObjectClassifier, data_dir: str | Path) -> float:
    # Accuracy of the object classifier alone on a labelled folder, loaded with clf's resize settings.
    images, labels, _ = load_labelled_folder(data_dir, clf.size, clf.resize_mode)
    preds = predict_proba(clf, images).argmax(dim=1)
    return (preds == labels).float().mean().item()


# ---------------------------------------------------------------------------
# Assignment entry points
# ---------------------------------------------------------------------------

def learn(path_to_in_domain: str, path_to_out_domain: str) -> Any:
    raise NotImplementedError("learn() is not implemented yet")


def compute_accuracy(path_to_eval_folder: str, model: Any) -> float:
    raise NotImplementedError("compute_accuracy() is not implemented yet")
