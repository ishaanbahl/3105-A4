from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision.transforms import v2


IMAGE_SIZE = 64
RANDOM_SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
RESIZE_MODES = ("squish", "pad", "crop")
PAD_COLOR = (128, 128, 128)  # mid-grey fill used by the "pad" resize mode
AUGMENTATIONS = ("flip", "crop", "color")
CROP_SCALE = (0.6, 1.0)  # fraction of width/height kept by the "crop" augmentation
COLOR_JITTER = 0.3  # brightness/contrast/saturation factors drawn from [1 - this, 1 + this]
_TRIVIAL_AUGMENT = v2.TrivialAugmentWide()  # torchvision's one-random-op-per-image augmentation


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
# Data augmentation
# ---------------------------------------------------------------------------

def _uniform(n: int, low: float, high: float, device: torch.device, cols: int = 1) -> torch.Tensor:
    # (n, cols) tensor of random values drawn uniformly from [low, high).
    return torch.empty(n, cols, device=device).uniform_(low, high)


def _trivial_augment(x: torch.Tensor) -> torch.Tensor:
    # Applies TrivialAugmentWide (one random op at a random strength) to each image, on CPU.
    u8 = (x.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    out = torch.stack([_TRIVIAL_AUGMENT(img) for img in u8])
    return out.to(x.device).float() / 255.0


def augment_batch(
    images: torch.Tensor, ops: tuple[str, ...], crop_scale: tuple[float, float] = CROP_SCALE
) -> torch.Tensor:
    # Applies a fresh random change to each image in an (N, 3, H, W) batch in [0, 1]. ops picks from
    # "trivial" (TrivialAugmentWide), "flip" (mirror), "crop" (random zoom and shift), "color" (jitter).
    x = images
    n, dev = x.shape[0], x.device
    if "trivial" in ops:
        x = _trivial_augment(x)
    if "flip" in ops:
        flip = torch.rand(n, 1, 1, 1, device=dev) < 0.5
        x = torch.where(flip, x.flip(3), x)
    if "crop" in ops:
        scale = _uniform(n, *crop_scale, dev, cols=2)
        shift = (torch.rand(n, 2, device=dev) * 2 - 1) * (1 - scale)
        theta = torch.zeros(n, 2, 3, device=dev)
        theta[:, 0, 0], theta[:, 1, 1], theta[:, :, 2] = scale[:, 0], scale[:, 1], shift
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    if "color" in ops:
        lo, hi = 1 - COLOR_JITTER, 1 + COLOR_JITTER
        x = x * _uniform(n, lo, hi, dev).view(n, 1, 1, 1)
        img_mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - img_mean) * _uniform(n, lo, hi, dev).view(n, 1, 1, 1) + img_mean
        gray = x.mean(dim=1, keepdim=True)
        x = (x - gray) * _uniform(n, lo, hi, dev).view(n, 1, 1, 1) + gray
        x = x.clamp(0, 1)
    return x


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


class _ResidualBlock(nn.Module):
    # Two 3x3 conv + batchnorm layers whose output is added to a shortcut copy of the input, then ReLU.
    # stride 2 halves height and width; the shortcut is a 1x1 conv when the shape changes.
    def __init__(self, c_in: int, c_out: int, stride: int):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.shortcut: nn.Module = nn.Identity()
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.main(x) + self.shortcut(x))


class SmallResNet(nn.Module):
    # 3x3 stem, then four stages of two residual blocks (width, 2w, 4w, 8w channels; stages 2-4 halve H, W),
    # global average pool, dropout, linear head. Input normalized (N, 3, H, W); output (N, num_classes) logits.
    def __init__(self, num_classes: int, width: int = 32, dropout: float = 0.3):
        super().__init__()
        widths = [width, width * 2, width * 4, width * 8]
        layers: list[nn.Module] = [
            nn.Conv2d(3, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
        ]
        c_in = width
        for i, w in enumerate(widths):
            layers += [_ResidualBlock(c_in, w, 1 if i == 0 else 2), _ResidualBlock(w, w, 1)]
            c_in = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(widths[-1], num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


ARCHITECTURES = {"small": SmallCNN, "resnet": SmallResNet}


@dataclass
class ObjectClassifier:
    # One or more trained networks plus the preprocessing and prediction settings they share.
    nets: list[nn.Module]
    mean: torch.Tensor
    std: torch.Tensor
    size: int
    resize_mode: str
    class_names: list[str]
    tta: bool = False  # also predict on the mirrored image and average


def _train_one_net(
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    num_classes: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    augment: tuple[str, ...],
    crop_scale: tuple[float, float],
    label_smoothing: float,
    mixup_alpha: float,
    arch: str,
    width: int,
    optimizer_name: str,
    seed: int,
) -> nn.Module:
    # Trains one network (ARCHITECTURES[arch]) with Adam or SGD, cross-entropy and a cosine LR schedule.
    # Batches are augmented, then optionally mixed up (blended in pairs with a Beta(alpha, alpha) weight).
    torch.manual_seed(seed)
    device = x_all.device
    net = ARCHITECTURES[arch](num_classes=num_classes, width=width).to(device)
    optimizer: torch.optim.Optimizer
    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = (len(x_all) + batch_size - 1) // batch_size
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch)
    beta = torch.distributions.Beta(mixup_alpha, mixup_alpha) if mixup_alpha > 0 else None

    net.train()
    for _ in range(epochs):
        order = torch.randperm(len(x_all), device=device)
        for start in range(0, len(x_all), batch_size):
            idx = order[start:start + batch_size]
            xb, yb = x_all[idx], y_all[idx]
            if augment:
                xb = augment_batch(xb, augment, crop_scale)
            xb = normalize(xb, mean, std)
            if beta is not None:
                lam = float(beta.sample())
                perm = torch.randperm(len(xb), device=device)
                logits = net(lam * xb + (1 - lam) * xb[perm])
                loss = (lam * F.cross_entropy(logits, yb, label_smoothing=label_smoothing)
                        + (1 - lam) * F.cross_entropy(logits, yb[perm], label_smoothing=label_smoothing))
            else:
                loss = F.cross_entropy(net(xb), yb, label_smoothing=label_smoothing)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

    net.eval()
    return net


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
    augment: tuple[str, ...] = (),
    crop_scale: tuple[float, float] = CROP_SCALE,
    label_smoothing: float = 0.0,
    mixup_alpha: float = 0.0,
    n_models: int = 1,
    tta: bool = False,
    arch: str = "small",
    width: int = 32,
    optimizer: str = "adam",
    seed: int = RANDOM_SEED,
) -> ObjectClassifier:
    # Trains n_models networks (seeds seed, seed+1, ...) on images in [0, 1] of shape (N, 3, size, size).
    # Returns them bundled with the normalization stats, resize settings and the tta flag.
    device = get_device()
    mean, std = channel_stats(images)
    x_all, y_all = images.to(device), labels.to(device)
    nets = [
        _train_one_net(x_all, y_all, mean.to(device), std.to(device), len(class_names), epochs, batch_size,
                       lr, weight_decay, augment, crop_scale, label_smoothing, mixup_alpha, arch, width,
                       optimizer, seed + i)
        for i in range(n_models)
    ]
    return ObjectClassifier(nets, mean, std, size, resize_mode, class_names, tta)


@torch.no_grad()
def predict_proba(clf: ObjectClassifier, images: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    # Returns (N, num_classes) class probabilities for images in [0, 1], averaged over every net
    # (and over the mirrored image when clf.tta is set), computed on CPU.
    device = next(clf.nets[0].parameters()).device
    x = normalize(images, clf.mean, clf.std)
    out = []
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size].to(device)
        views = [xb, xb.flip(3)] if clf.tta else [xb]
        probs = [F.softmax(net(v), dim=1) for net in clf.nets for v in views]
        out.append(torch.stack(probs).mean(dim=0).cpu())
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
