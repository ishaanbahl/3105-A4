from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision.transforms import v2
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


OBJECT_IMAGE_SIZE = 64
DOMAIN_IMAGE_SIZE = 64
IMAGE_SIZE = OBJECT_IMAGE_SIZE
RANDOM_SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
RESIZE_MODES = ("squish", "pad", "crop")
PAD_COLOR = (128, 128, 128)
AUGMENTATIONS = ("trivial", "flip", "crop", "color", "rotation", "translation")
CROP_SCALE = (0.6, 1.0)
COLOR_JITTER = 0.3
FPR_BUDGETS: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)
GATE_FPR_BUDGETS: tuple[float, ...] = (0.0, 0.01, 0.02, 0.03, 0.05)
TPR_AT_FPR_TARGETS: tuple[float, ...] = (0.01, 0.02, 0.05)
MIN_DOMAIN_AUC = 0.55
MIN_TPR_AT_5FPR = 0.12



def _list_class_folders(data_dir: str | Path) -> list[Path]:
    root = Path(data_dir)
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))


def _collect_image_paths(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _resize(img: Image.Image, size: int, mode: str) -> Image.Image:
    if mode == "squish":
        return img.resize((size, size), Image.Resampling.BILINEAR)
    if mode == "pad":
        return ImageOps.pad(img, (size, size), Image.Resampling.BILINEAR, color=PAD_COLOR)
    if mode == "crop":
        return ImageOps.fit(img, (size, size), Image.Resampling.BILINEAR)
    raise ValueError(f"unknown resize mode {mode!r}, expected one of {RESIZE_MODES}")


def _load_image(path: Path, size: int, mode: str) -> np.ndarray:
    img = _resize(Image.open(path).convert("RGB"), size, mode)
    return np.asarray(img, dtype=np.uint8)


def _to_tensor(images: list[np.ndarray]) -> torch.Tensor:
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().float() / 255.0


def load_labelled_folder(
    data_dir: str | Path, size: int = IMAGE_SIZE, mode: str = "squish"
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    class_dirs = _list_class_folders(data_dir)
    images, labels = [], []
    for label, class_dir in enumerate(class_dirs):
        for path in _collect_image_paths(class_dir):
            images.append(_load_image(path, size, mode))
            labels.append(label)
    return _to_tensor(images), torch.tensor(labels, dtype=torch.long), [d.name for d in class_dirs]


def load_unlabelled_folder(data_dir: str | Path, size: int = IMAGE_SIZE, mode: str = "squish") -> torch.Tensor:
    paths = sorted(p for p in Path(data_dir).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    return _to_tensor([_load_image(p, size, mode) for p in paths])


def channel_stats(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    mean = images.mean(dim=(0, 2, 3), keepdim=True)
    std = images.std(dim=(0, 2, 3), keepdim=True)
    return mean, std


def normalize(images: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (images - mean) / std


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")



def _uniform(n: int, low: float, high: float, device: torch.device, cols: int = 1) -> torch.Tensor:
    return torch.empty(n, cols, device=device).uniform_(low, high)


def _trivial_augment(x: torch.Tensor) -> torch.Tensor:
    transform = v2.TrivialAugmentWide()
    u8 = (x.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    out = torch.stack([transform(img) for img in u8])
    return out.to(x.device).float() / 255.0


def augment_batch(
    images: torch.Tensor, ops: tuple[str, ...], crop_scale: tuple[float, float] = CROP_SCALE,
    *, color_jitter: float = COLOR_JITTER, rotation_degrees: float = 10.,
    translation_fraction: tuple[float, float] = (.1, .1),
) -> torch.Tensor:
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
    if "rotation" in ops or "translation" in ops:
        if not np.isfinite(rotation_degrees) or rotation_degrees < 0:
            raise ValueError("rotation_degrees must be finite and nonnegative")
        if len(translation_fraction) != 2 or any(
            not np.isfinite(v) or not 0 <= v <= 1 for v in translation_fraction
        ):
            raise ValueError("translation_fraction must contain horizontal/vertical fractions in [0, 1]")
        rotate = "rotation" in ops and rotation_degrees > 0
        translate = "translation" in ops and any(translation_fraction)
        if rotate or translate:
            theta = torch.zeros(n, 2, 3, device=dev, dtype=x.dtype)
            theta[:, 0, 0] = theta[:, 1, 1] = 1
            if rotate:
                angles = _uniform(n, -rotation_degrees, rotation_degrees, dev).flatten() * (np.pi / 180)
                h, w = x.shape[-2:]
                theta[:, 0, 0] = theta[:, 1, 1] = angles.cos()
                theta[:, 0, 1] = -angles.sin() * (h / w)
                theta[:, 1, 0] = angles.sin() * (w / h)
            if translate:
                for axis, fraction in enumerate(translation_fraction):
                    theta[:, axis, 2] = _uniform(n, -2 * fraction, 2 * fraction, dev).flatten()
            grid = F.affine_grid(theta, list(x.shape), align_corners=False)
            x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    if "color" in ops:
        if not np.isfinite(color_jitter) or not 0 <= color_jitter <= 1:
            raise ValueError("color_jitter must be in [0, 1]")
        lo, hi = 1 - color_jitter, 1 + color_jitter
        x = x * _uniform(n, lo, hi, dev).view(n, 1, 1, 1)
        img_mean = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (x - img_mean) * _uniform(n, lo, hi, dev).view(n, 1, 1, 1) + img_mean
        gray = x.mean(dim=1, keepdim=True)
        x = (x - gray) * _uniform(n, lo, hi, dev).view(n, 1, 1, 1) + gray
        x = x.clamp(0, 1)
    return x


def _domain_content_canvas(images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reflect actual content over known letterbox fill; return original rectangle mask.

    All operations are per-image and label-independent. Reflection introduces
    no black/gray wedges during geometry changes; original padding is restored
    after augmentation. Genuine uniform fill-colored borders are ambiguous.
    """
    n, channels, h, w = images.shape
    fill = torch.tensor(PAD_COLOR, device=images.device, dtype=images.dtype).view(1, 3, 1, 1) / 255
    nonfill = (images - fill).abs().gt(.5 / 255).any(dim=1)
    row_has, col_has = nonfill.any(dim=2), nonfill.any(dim=1)
    yy = torch.arange(h, device=images.device).expand(n, h)
    xx = torch.arange(w, device=images.device).expand(n, w)
    any_content = nonfill.flatten(1).any(dim=1)
    top = torch.where(row_has, yy, h).amin(dim=1)
    bottom = torch.where(row_has, yy + 1, 0).amax(dim=1)
    left = torch.where(col_has, xx, w).amin(dim=1)
    right = torch.where(col_has, xx + 1, 0).amax(dim=1)
    top, bottom = torch.where(any_content, top, 0), torch.where(any_content, bottom, h)
    left, right = torch.where(any_content, left, 0), torch.where(any_content, right, w)
    mask_y = (yy >= top[:, None]) & (yy < bottom[:, None])
    mask_x = (xx >= left[:, None]) & (xx < right[:, None])
    mask = mask_y[:, None, :, None] & mask_x[:, None, None, :]
    period_y = (2 * (bottom - top - 1)).clamp_min(1)[:, None]
    period_x = (2 * (right - left - 1)).clamp_min(1)[:, None]
    ry, rx = (yy - top[:, None]).remainder(period_y), (xx - left[:, None]).remainder(period_x)
    iy = top[:, None] + torch.minimum(ry, period_y - ry)
    ix = left[:, None] + torch.minimum(rx, period_x - rx)
    canvas = images.gather(2, iy[:, None, :, None].expand(n, channels, h, w))
    canvas = canvas.gather(3, ix[:, None, None, :].expand(n, channels, h, w))
    return canvas, mask


def augment_domain_batch(
    images: torch.Tensor, ops: tuple[str, ...], *,
    content_mask: torch.Tensor | None = None, **settings: Any,
) -> torch.Tensor:
    """Training-only augment_batch wrapper; content_mask permits precomputed canvases."""
    if any(op not in ("flip", "rotation", "translation", "color") for op in ops):
        raise ValueError("Domain augmentation supports flip, rotation, translation and color")
    if not ops:
        return images
    if content_mask is None:
        images, content_mask = _domain_content_canvas(images)
    augmented = augment_batch(images, ops, **settings)
    fill = torch.tensor(PAD_COLOR, device=images.device, dtype=images.dtype).view(1, 3, 1, 1) / 255
    return torch.where(content_mask, augmented, fill)



def _conv_block(c_in: int, c_out: int) -> nn.Sequential:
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
    def __init__(
        self,
        num_classes: int,
        width: int = 32,
        dropout: float = 0.3,
        num_blocks: int = 4,
        pool_size: int = 1,
    ):
        super().__init__()
        if num_blocks < 1:
            raise ValueError("num_blocks must be >= 1")
        if not isinstance(pool_size, int) or pool_size < 1:
            raise ValueError("pool_size must be a positive integer")
        blocks = []
        c_in = 3
        for i in range(num_blocks):
            c_out = width * (2**i)
            blocks.append(_conv_block(c_in, c_out))
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(pool_size),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c_in * pool_size**2, num_classes),
        )

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        return torch.flatten(F.adaptive_avg_pool2d(h, 1), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class _ResidualBlock(nn.Module):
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


def _small_pool2(*args: Any, **kwargs: Any) -> SmallCNN:
    return partial(SmallCNN, pool_size=2)(*args, **kwargs)


ARCHITECTURES = {
    "small": SmallCNN,
    "small_pool2": _small_pool2,
    "resnet": SmallResNet,
}


@dataclass
class ObjectClassifier:
    nets: list[nn.Module]
    mean: torch.Tensor
    std: torch.Tensor
    size: int
    resize_mode: str
    class_names: list[str]
    tta: bool = False
    tta_crop_scale: float | None = None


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
    augmentation_settings: dict[str, Any] | None = None,
    out_images: torch.Tensor | None = None,
    anti_weight: float = 0.0,
) -> nn.Module:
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
                xb = augment_batch(xb, augment, crop_scale, **(augmentation_settings or {}))
            xb = normalize(xb, mean, std)
            if beta is not None:
                lam = float(beta.sample())
                perm = torch.randperm(len(xb), device=device)
                logits = net(lam * xb + (1 - lam) * xb[perm])
                loss = (lam * F.cross_entropy(logits, yb, label_smoothing=label_smoothing)
                        + (1 - lam) * F.cross_entropy(logits, yb[perm], label_smoothing=label_smoothing))
            else:
                loss = F.cross_entropy(net(xb), yb, label_smoothing=label_smoothing)
            if out_images is not None and anti_weight > 0:
                loss = loss + anti_weight * _anti_top_class_loss(
                    net, out_images, len(xb), mean, std, augment, augmentation_settings
                )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

    net.eval()
    return net


def _anti_top_class_loss(
    net: nn.Module, out_images: torch.Tensor, n: int, mean: torch.Tensor, std: torch.Tensor,
    augment: tuple[str, ...], augmentation_settings: dict[str, Any] | None = None,
) -> torch.Tensor:
    idx = torch.randint(0, len(out_images), (n,), device=out_images.device)
    xb = out_images[idx]
    if augment:
        xb = augment_batch(xb, augment, **(augmentation_settings or {}))
    probs = F.softmax(net(normalize(xb, mean, std)), dim=1)
    top = probs.detach().argmax(dim=1, keepdim=True)
    return -torch.log1p(-probs.gather(1, top).clamp(max=1 - 1e-4)).mean()


def train_object_classifier(
    images: torch.Tensor,
    labels: torch.Tensor,
    class_names: list[str],
    size: int = OBJECT_IMAGE_SIZE,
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
    tta_crop_scale: float | None = None,
    arch: str = "small",
    width: int = 32,
    optimizer: str = "adam",
    seed: int = RANDOM_SEED,
    augmentation_settings: dict[str, Any] | None = None,
    out_images: torch.Tensor | None = None,
    anti_weight: float = 0.0,
) -> ObjectClassifier:
    device = get_device()
    mean, std = channel_stats(images)
    x_all, y_all = images.to(device), labels.to(device)
    x_out = out_images.to(device) if out_images is not None else None
    nets = [
        _train_one_net(x_all, y_all, mean.to(device), std.to(device), len(class_names), epochs, batch_size,
                       lr, weight_decay, augment, crop_scale, label_smoothing, mixup_alpha, arch, width,
                       optimizer, seed + i, augmentation_settings, x_out, anti_weight)
        for i in range(n_models)
    ]
    return ObjectClassifier(
        nets, mean, std, size, resize_mode, class_names, tta, tta_crop_scale=tta_crop_scale
    )


def _center_crop_resize(images: torch.Tensor, scale: float) -> torch.Tensor:
    if not (0.0 < scale < 1.0):
        raise ValueError(f"tta crop scale must be in (0, 1), got {scale}")
    _, _, h, w = images.shape
    ch, cw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    top = (h - ch) // 2
    left = (w - cw) // 2
    cropped = images[:, :, top : top + ch, left : left + cw]
    return F.interpolate(cropped, size=(h, w), mode="bilinear", align_corners=False)


def _predict_views(images: torch.Tensor, tta: bool, tta_crop_scale: float | None) -> list[torch.Tensor]:
    views = [images]
    if tta:
        views.append(images.flip(3))
        if tta_crop_scale is not None:
            crop = _center_crop_resize(images, tta_crop_scale)
            views.append(crop)
            views.append(crop.flip(3))
    return views


@torch.no_grad()
def predict_proba(clf: ObjectClassifier, images: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
    device = next(clf.nets[0].parameters()).device
    x = normalize(images, clf.mean, clf.std)
    out = []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(device)
        views = _predict_views(xb, clf.tta, clf.tta_crop_scale)
        probs = [F.softmax(net(v), dim=1) for net in clf.nets for v in views]
        out.append(torch.stack(probs).mean(dim=0).cpu())
    return torch.cat(out)


def object_accuracy(clf: ObjectClassifier, data_dir: str | Path) -> float:
    images, labels, _ = load_labelled_folder(data_dir, clf.size, clf.resize_mode)
    preds = predict_proba(clf, images).argmax(dim=1)
    return (preds == labels).float().mean().item()



DOMAIN_SCORE_MODES = ("proba", "logit_margin", "energy", "mahalanobis")
DOMAIN_BACKENDS = ("cnn", "sklearn")
FEATURE_KINDS = ("color", "hog", "lbp", "cnn", "fft", "sharpness", "wavelet")


@dataclass
class DomainClassifier:
    mean: torch.Tensor
    std: torch.Tensor
    size: int
    resize_mode: str
    threshold: float
    net: SmallCNN | None = None
    selected_max_fpr: float = 0.10
    score_mode: str = "proba"
    ensemble_nets: tuple[SmallCNN, ...] = ()
    maha_mean: torch.Tensor | None = None
    maha_precision: torch.Tensor | None = None
    invert_score: bool = False
    backend: str = "cnn"
    sk_model: Any = None
    feature_set: tuple[str, ...] = ()
    candidate_name: str = ""
    selection_metrics: dict[str, float] = field(default_factory=dict)
    candidate_rows: list[dict[str, Any]] = field(default_factory=list, repr=False)
    fuse_cnn: bool = False
    fuse_sk_mean: float = 0.0
    fuse_sk_std: float = 1.0
    fuse_cnn_mean: float = 0.0
    fuse_cnn_std: float = 1.0
    cnn_invert_score: bool = False
    gating_disabled: bool = False

    def all_nets(self) -> tuple[SmallCNN, ...]:
        if self.net is None:
            return self.ensemble_nets
        return (self.net, *self.ensemble_nets)


def assignment_score(in_acc: float, out_acc: float) -> float:
    return in_acc - 0.4 * abs(out_acc - 0.1)


def _validate_domain_images(in_images: torch.Tensor, out_images: torch.Tensor, size: int) -> None:
    for images in (in_images, out_images):
        if images.ndim != 4 or images.shape[1] != 3 or tuple(images.shape[-2:]) != (size, size):
            raise ValueError(f"Domain images must be loaded at configured resolution {size}x{size}")


def _train_one_domain_net(
    x_all: torch.Tensor,
    y_all: torch.Tensor,
    train_idx: torch.Tensor,
    device: torch.device,
    *,
    width: int,
    num_blocks: int,
    dropout: float,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    augmentation: tuple[str, ...] = (),
    augmentation_settings: dict[str, Any] | None = None,
    mean: torch.Tensor | None = None,
    std: torch.Tensor | None = None,
    pool_size: int = 1,
) -> SmallCNN:
    torch.manual_seed(seed)
    net = SmallCNN(
        num_classes=2, width=width, num_blocks=num_blocks, dropout=dropout, pool_size=pool_size
    ).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, (len(train_idx) + batch_size - 1) // batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch)

    train_y = y_all[train_idx]
    n0 = max(1, int((train_y == 0).sum().item()))
    n1 = max(1, int((train_y == 1).sum().item()))
    weight = torch.tensor([1.0 / n0, 1.0 / n1], device=device, dtype=torch.float)
    weight = weight / weight.sum() * 2.0

    if augmentation:
        if mean is None or std is None:
            raise ValueError("Domain augmentation requires fitting-partition normalization")
        mean, std = mean.to(device), std.to(device)
        raw_train = (x_all[train_idx] * std + mean).clamp(0, 1)
        canvas, content_mask = _domain_content_canvas(raw_train)

    net.train()
    for _ in range(epochs):
        shuffle = torch.randperm(len(train_idx), device=device)
        order = train_idx[shuffle]
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            batch = x_all[idx]
            if augmentation:
                local = shuffle[start : start + batch_size]
                augmented = augment_domain_batch(
                    canvas[local], augmentation, content_mask=content_mask[local],
                    **(augmentation_settings or {}))
                batch = normalize(augmented, mean, std)
            loss = F.cross_entropy(net(batch), y_all[idx], weight=weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
    net.eval()
    return net


def _fit_mahalanobis(
    embeds: torch.Tensor, eps: float = 1e-5
) -> tuple[torch.Tensor, torch.Tensor]:
    mean = embeds.mean(dim=0)
    centered = embeds - mean
    cov = (centered.T @ centered) / max(1, len(embeds) - 1)
    dim = cov.shape[0]
    cov = cov + eps * torch.eye(dim, dtype=cov.dtype)
    precision = torch.linalg.pinv(cov)
    return mean, precision


def train_domain_classifier(
    in_images: torch.Tensor,
    out_images: torch.Tensor,
    size: int = DOMAIN_IMAGE_SIZE,
    resize_mode: str = "squish",
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = RANDOM_SEED,
    val_fraction: float = 0.2,
    max_fpr: float | str = "auto",
    fpr_budgets: Sequence[float] = FPR_BUDGETS,
    width: int = 32,
    num_blocks: int = 3,
    dropout: float = 0.3,
    score_mode: str = "proba",
    ensemble_seeds: Sequence[int] | None = None,
    pool_size: int = 1,
) -> DomainClassifier:
    if score_mode not in DOMAIN_SCORE_MODES:
        raise ValueError(f"score_mode must be one of {DOMAIN_SCORE_MODES}")
    _validate_domain_images(in_images, out_images, size)
    if ensemble_seeds is None:
        ensemble_seeds = (seed, seed + 1, seed + 2)

    device = get_device()
    x = torch.cat([in_images, out_images], dim=0)
    y = torch.cat(
        [
            torch.zeros(len(in_images), dtype=torch.long),
            torch.ones(len(out_images), dtype=torch.long),
        ],
        dim=0,
    )

    g = torch.Generator().manual_seed(seed)
    in_idx = torch.randperm(len(in_images), generator=g)
    out_idx = torch.randperm(len(out_images), generator=g)
    n_in_val = max(1, int(round(len(in_images) * val_fraction)))
    n_out_val = max(1, int(round(len(out_images) * val_fraction)))

    in_val_local = in_idx[:n_in_val]
    in_train_local = in_idx[n_in_val:]
    out_val_local = out_idx[:n_out_val]
    out_train_local = out_idx[n_out_val:]

    train_idx = torch.cat([in_train_local, out_train_local + len(in_images)]).to(device)
    val_in_idx = in_val_local
    val_out_idx = out_val_local + len(in_images)

    mean, std = channel_stats(x[torch.cat([in_train_local, out_train_local + len(in_images)])])
    std = std.clamp_min(1e-6)
    x_all = normalize(x, mean, std).to(device)
    y_all = y.to(device)

    nets = [
        _train_one_domain_net(
            x_all,
            y_all,
            train_idx,
            device,
            width=width,
            num_blocks=num_blocks,
            dropout=dropout,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            seed=int(s),
            pool_size=pool_size,
        )
        for s in ensemble_seeds
    ]

    maha_mean = maha_precision = None
    if score_mode == "mahalanobis":
        with torch.no_grad():
            emb = torch.stack(
                [net.embed(x_all[in_train_local.to(device)]).cpu() for net in nets]
            ).mean(dim=0)
        maha_mean, maha_precision = _fit_mahalanobis(emb)

    clf = DomainClassifier(
        mean=mean.cpu(),
        std=std.cpu(),
        size=size,
        resize_mode=resize_mode,
        threshold=float("inf"),
        net=nets[0],
        selected_max_fpr=0.0,
        score_mode=score_mode,
        ensemble_nets=tuple(nets[1:]),
        maha_mean=maha_mean,
        maha_precision=maha_precision,
        invert_score=False,
        backend="cnn",
        candidate_name="cnn_ensemble",
    )
    s_in = predict_domain_score(clf, x[val_in_idx])
    s_out = predict_domain_score(clf, x[val_out_idx])
    if float(s_out.mean()) < float(s_in.mean()):
        clf.invert_score = True
        s_in = -s_in
        s_out = -s_out
    if isinstance(max_fpr, str):
        if max_fpr != "auto":
            raise ValueError("max_fpr must be a float or 'auto'")
        tau, budget, _ = auto_select_fpr_budget_domain(s_in, s_out, budgets=fpr_budgets)
        clf.threshold = tau
        clf.selected_max_fpr = budget
    else:
        clf.threshold = calibrate_threshold(s_in, max_fpr=float(max_fpr))
        clf.selected_max_fpr = float(max_fpr)
    clf.gating_disabled = clf.selected_max_fpr <= 0.0
    if clf.gating_disabled:
        clf.threshold = float("inf")
    return clf


def train_domain_from_folders(
    path_to_in_domain: str | Path,
    path_to_out_domain: str | Path,
    size: int = DOMAIN_IMAGE_SIZE,
    resize_mode: str = "pad",
    adaptive: bool = True,
    **kwargs,
) -> DomainClassifier:
    in_images, _, _ = load_labelled_folder(path_to_in_domain, size, resize_mode)
    out_images = load_unlabelled_folder(path_to_out_domain, size, resize_mode)
    if adaptive:
        return train_domain_adaptive(
            in_images, out_images, size=size, resize_mode=resize_mode, **kwargs
        )
    return train_domain_classifier(
        in_images, out_images, size=size, resize_mode=resize_mode, **kwargs
    )



def _images_to_nhwc_uint8(images: torch.Tensor) -> np.ndarray:
    x = images.detach().float().clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy()
    return np.rint(x * 255.0).astype(np.uint8)


def extract_color_features(images: torch.Tensor, bins: int = 32) -> np.ndarray:
    from skimage.color import rgb2hsv

    arr = _images_to_nhwc_uint8(images)
    n = len(arr)
    feats = np.zeros((n, 6 * bins), dtype=np.float32)
    edges = np.linspace(0.0, 256.0, bins + 1)
    hsv_edges = np.linspace(0.0, 1.0, bins + 1)
    for i, im in enumerate(arr):
        rgb = im.astype(np.float32)
        hsv = rgb2hsv(rgb / 255.0)
        offset = 0
        for c in range(3):
            h, _ = np.histogram(rgb[:, :, c].ravel(), bins=edges)
            feats[i, offset : offset + bins] = h.astype(np.float32)
            offset += bins
        for c in range(3):
            h, _ = np.histogram(hsv[:, :, c].ravel(), bins=hsv_edges)
            feats[i, offset : offset + bins] = h.astype(np.float32)
            offset += bins
        s = feats[i].sum()
        if s > 0:
            feats[i] /= s
    return feats


def extract_hog_features(images: torch.Tensor) -> np.ndarray:
    from skimage.color import rgb2gray
    from skimage.feature import hog

    arr = _images_to_nhwc_uint8(images)
    rows = [
        hog(
            rgb2gray(im),
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True,
        ).astype(np.float32)
        for im in arr
    ]
    return np.stack(rows, axis=0)


def extract_lbp_features(
    images: torch.Tensor, p: int = 8, r: float = 1.0
) -> np.ndarray:
    from skimage.color import rgb2gray
    from skimage.feature import local_binary_pattern

    arr = _images_to_nhwc_uint8(images)
    n_bins = p * (p - 1) + 3
    feats = np.zeros((len(arr), n_bins), dtype=np.float32)
    for i, im in enumerate(arr):
        g = (rgb2gray(im) * 255.0).astype(np.uint8)
        codes = local_binary_pattern(g, P=p, R=r, method="uniform")
        h, _ = np.histogram(codes.ravel(), bins=n_bins, range=(0, n_bins), density=True)
        feats[i] = h.astype(np.float32)
    return feats


def _frequency_gray_patches(images: torch.Tensor) -> list[np.ndarray]:
    """Content-only grayscale patches; never encode pad width or aspect ratio.

    Strip only complete border rows/columns matching our loader's known fill.
    Remove one additional content-edge pixel and use no zero padding. A genuine
    uniform fill-colored border is indistinguishable from loader padding; this
    conservative, deterministic rule is shared by training and inference.
    """
    patches = []
    fill = np.asarray(PAD_COLOR, dtype=np.uint8)
    for image in _images_to_nhwc_uint8(images):
        content = np.any(image != fill, axis=2)
        if content.any():
            rows, cols = np.where(content)
            image = image[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
        gray = image.astype(np.float64) @ np.array([.2126, .7152, .0722]) / 255.
        if min(gray.shape) >= 8:
            gray = gray[1:-1, 1:-1]
        if min(gray.shape) < 8:
            gray = np.pad(gray, ((0, max(0, 8 - gray.shape[0])),
                                 (0, max(0, 8 - gray.shape[1]))), mode="edge")
        patches.append(gray)
    return patches


def extract_fft_features(images: torch.Tensor) -> np.ndarray:
    """Eight radial AC-energy bands, three coarse ratios and spectral entropy."""
    features = np.zeros((len(images), 12), dtype=np.float32)
    for i, gray in enumerate(_frequency_gray_patches(images)):
        centered = gray - gray.mean()
        window = np.outer(np.hanning(gray.shape[0]), np.hanning(gray.shape[1]))
        power = np.abs(np.fft.fft2(centered * window, norm="ortho")) ** 2
        power[0, 0] = 0.
        total = power.sum()
        if total <= 1e-20:
            continue
        power /= total
        fy, fx = np.meshgrid(np.fft.fftfreq(gray.shape[0]),
                             np.fft.fftfreq(gray.shape[1]), indexing="ij")
        radius = np.hypot(fy, fx) / np.sqrt(.5)
        bands = np.minimum((radius * 8).astype(int), 7)
        features[i, :8] = np.bincount(bands.ravel(), weights=power.ravel(), minlength=8)
        coarse = np.minimum((radius * 3).astype(int), 2)
        features[i, 8:11] = np.bincount(coarse.ravel(), weights=power.ravel(), minlength=3)
        positive = power[power > 0]
        features[i, 11] = -(positive * np.log(positive)).sum() / np.log(power.size)
    return features


def extract_sharpness_features(images: torch.Tensor) -> np.ndarray:
    """Laplacian variance plus contrast-normalized Laplacian/gradient statistics."""
    features = np.zeros((len(images), 4), dtype=np.float32)
    for i, gray in enumerate(_frequency_gray_patches(images)):
        center = gray[1:-1, 1:-1]
        lap = (gray[:-2, 1:-1] + gray[2:, 1:-1]
               + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * center)
        variance = gray.var()
        lap_variance = lap.var()
        gradient_energy = (np.diff(gray, axis=0).var() + np.diff(gray, axis=1).var())
        features[i] = np.log1p([
            1000 * lap_variance,
            lap_variance / (variance + 1e-12),
            np.abs(lap).mean() / (np.sqrt(variance) + 1e-12),
            gradient_energy / (variance + 1e-12),
        ])
    return features


def extract_wavelet_features(images: torch.Tensor) -> np.ndarray:
    """Two-level orthonormal Haar detail statistics, using NumPy only."""
    features = np.zeros((len(images), 18), dtype=np.float32)
    for i, gray in enumerate(_frequency_gray_patches(images)):
        current = gray - gray.mean()
        offset = 0
        for _ in range(2):
            h, w = current.shape
            current = current[:h - h % 2, :w - w % 2]
            aa, ab = current[::2, ::2], current[::2, 1::2]
            ba, bb = current[1::2, ::2], current[1::2, 1::2]
            ll = (aa + ab + ba + bb) / 2
            details = ((aa - ab + ba - bb) / 2,
                       (aa + ab - ba - bb) / 2,
                       (aa - ab - ba + bb) / 2)
            total = np.mean(ll ** 2) + sum(np.mean(d ** 2) for d in details)
            for detail in details:
                energy = np.mean(detail ** 2)
                features[i, offset:offset + 3] = [
                    energy / (total + 1e-20),
                    np.mean(np.abs(detail)) / (np.sqrt(total) + 1e-12),
                    np.log1p(np.mean(detail ** 4) / (energy ** 2 + 1e-20)),
                ]
                offset += 3
            current = ll
    return features


@torch.no_grad()
def extract_cnn_embed_features(
    images: torch.Tensor,
    nets: Sequence[SmallCNN],
    mean: torch.Tensor,
    std: torch.Tensor,
    batch_size: int = 256,
) -> np.ndarray:
    if not nets:
        raise ValueError("CNN embed features require at least one trained net")
    device = next(nets[0].parameters()).device
    x = normalize(images, mean, std)
    for net in nets:
        net.eval()
    chunks: list[np.ndarray] = []
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(device)
        emb = torch.stack([net.embed(xb).cpu() for net in nets], dim=0).mean(dim=0)
        chunks.append(emb.numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def extract_domain_features(
    images: torch.Tensor,
    feature_set: Sequence[str],
    *,
    cnn_nets: Sequence[SmallCNN] = (),
    mean: torch.Tensor | None = None,
    std: torch.Tensor | None = None,
    batch_size: int = 256,
) -> np.ndarray:
    parts: list[np.ndarray] = []
    kinds = tuple(feature_set)
    if not kinds:
        raise ValueError("feature_set must be non-empty")
    for kind in kinds:
        if kind not in FEATURE_KINDS:
            raise ValueError(f"unknown feature kind {kind!r}, expected one of {FEATURE_KINDS}")
        if kind == "color":
            parts.append(extract_color_features(images))
        elif kind == "hog":
            parts.append(extract_hog_features(images))
        elif kind == "lbp":
            parts.append(extract_lbp_features(images))
        elif kind == "fft":
            parts.append(extract_fft_features(images))
        elif kind == "sharpness":
            parts.append(extract_sharpness_features(images))
        elif kind == "wavelet":
            parts.append(extract_wavelet_features(images))
        elif kind == "cnn":
            if mean is None or std is None:
                raise ValueError("cnn features require mean/std")
            parts.append(
                extract_cnn_embed_features(
                    images, cnn_nets, mean, std, batch_size=batch_size
                )
            )
    return np.concatenate(parts, axis=1).astype(np.float32, copy=False)


def domain_separation_metrics(
    scores_in: torch.Tensor | np.ndarray,
    scores_out: torch.Tensor | np.ndarray,
    fpr_targets: Sequence[float] = TPR_AT_FPR_TARGETS,
) -> dict[str, float]:
    s_in = np.asarray(
        scores_in.detach().cpu().numpy() if torch.is_tensor(scores_in) else scores_in,
        dtype=np.float64,
    ).ravel()
    s_out = np.asarray(
        scores_out.detach().cpu().numpy() if torch.is_tensor(scores_out) else scores_out,
        dtype=np.float64,
    ).ravel()
    y = np.concatenate([np.zeros(len(s_in)), np.ones(len(s_out))])
    s = np.concatenate([s_in, s_out])
    if np.unique(s).size < 2:
        auc = 0.5
    else:
        auc = float(roc_auc_score(y, s))
    out: dict[str, float] = {"roc_auc": auc}
    tpr_map: dict[int, float] = {}
    for fpr in fpr_targets:
        tau = calibrate_threshold(torch.from_numpy(s_in.astype(np.float32)), max_fpr=float(fpr))
        tpr = float((s_out >= tau).mean()) if len(s_out) else 0.0
        pct = int(round(float(fpr) * 100))
        out[f"tpr_at_fpr_{pct}"] = tpr
        tpr_map[pct] = tpr
    out["tpr_at_low_fpr_mean"] = float(np.mean(list(tpr_map.values()))) if tpr_map else 0.0
    out["tpr_at_low_fpr_weighted"] = (
        0.15 * tpr_map.get(1, 0.0)
        + 0.25 * tpr_map.get(2, 0.0)
        + 0.60 * tpr_map.get(5, 0.0)
    )
    s_in_t = torch.from_numpy(s_in.astype(np.float32))
    s_out_t = torch.from_numpy(s_out.astype(np.float32))
    tau, budget, _ = auto_select_fpr_budget_domain(s_in_t, s_out_t)
    fpr_at = float((s_in_t >= tau).float().mean().item())
    tpr_at = float((s_out_t >= tau).float().mean().item())
    out["auto_tau"] = float(tau)
    out["auto_budget"] = float(budget)
    out["auto_fpr"] = fpr_at
    out["auto_tpr"] = tpr_at
    out["auto_utility"] = tpr_at - 2.5 * fpr_at
    out["primary"] = (
        out["auto_utility"]
        + 0.25 * out["tpr_at_low_fpr_weighted"]
        + 0.10 * (auc - 0.5)
    )
    return out


def _make_sklearn_domain_model(name: str, n_features: int, seed: int) -> Any:
    if name == "logreg":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=seed,
                        solver="lbfgs",
                    ),
                ),
            ]
        )
    if name == "linearsvc":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LinearSVC(
                        class_weight="balanced",
                        random_state=seed,
                        max_iter=20000,
                        dual="auto",
                    ),
                ),
            ]
        )
    if name == "hgb":
        steps: list[tuple[str, Any]] = [("scaler", StandardScaler())]
        if n_features > 256:
            steps.append(
                (
                    "pca",
                    PCA(n_components=min(128, n_features - 1), random_state=seed),
                )
            )
        steps.append(
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_depth=6,
                    learning_rate=0.08,
                    max_iter=200,
                    random_state=seed,
                    class_weight="balanced",
                ),
            )
        )
        return Pipeline(steps)
    raise ValueError(f"unknown sklearn model {name!r}")


def _sklearn_outness_scores(model: Any, feats: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(feats)[:, 1], dtype=np.float64)
    if hasattr(model, "decision_function"):
        s = np.asarray(model.decision_function(feats), dtype=np.float64)
        return s[:, -1] if s.ndim > 1 else s
    raise TypeError(type(model))


def _split_domain_indices(
    n_in: int, n_out: int, val_fraction: float, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    in_idx = torch.randperm(n_in, generator=g)
    out_idx = torch.randperm(n_out, generator=g)
    n_in_val = max(1, int(round(n_in * val_fraction)))
    n_out_val = max(1, int(round(n_out * val_fraction)))
    in_val = in_idx[:n_in_val]
    in_train = in_idx[n_in_val:]
    out_val = out_idx[:n_out_val]
    out_train = out_idx[n_out_val:]
    if len(in_train) == 0:
        in_train = in_val.clone()
    if len(out_train) == 0:
        out_train = out_val.clone()
    return in_train, in_val, out_train, out_val


def calibration_split(
    labels: torch.Tensor, n_out: int, seed: int = RANDOM_SEED,
    val_fraction: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stratify in-domain by class; singletons remain training-only."""
    g = torch.Generator().manual_seed(seed)
    train, val = [], []
    for label in labels.unique(sorted=True):
        indices = torch.where(labels == label)[0]
        indices = indices[torch.randperm(len(indices), generator=g)]
        count = min(len(indices) - 1, max(1, round(len(indices) * val_fraction)))
        train.append(indices[count:])
        val.append(indices[:count])
    out = torch.randperm(n_out, generator=g)
    count = min(max(0, n_out - 1), max(1, round(n_out * val_fraction)))
    return torch.cat(train), torch.cat(val), out[count:], out[:count]


def _orient_scores(
    s_in: torch.Tensor, s_out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    if float(s_out.mean()) < float(s_in.mean()):
        return -s_in, -s_out, True
    return s_in, s_out, False


def train_domain_adaptive(
    in_images: torch.Tensor,
    out_images: torch.Tensor,
    size: int = DOMAIN_IMAGE_SIZE,
    resize_mode: str = "pad",
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = RANDOM_SEED,
    val_fraction: float = 0.2,
    max_fpr: float | str = "auto",
    fpr_budgets: Sequence[float] = FPR_BUDGETS,
    width: int = 32,
    num_blocks: int = 3,
    dropout: float = 0.3,
    ensemble_seeds: Sequence[int] | None = None,
    include_cnn_baseline: bool = True,
    sklearn_candidates: Sequence[tuple[str, tuple[str, ...]]] | None = None,
    split_indices: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    *,
    reuse_backbone: DomainClassifier | None = None,
    augmentation: tuple[str, ...] = (),
    augmentation_settings: dict[str, Any] | None = None,
    pool_size: int = 1,
) -> DomainClassifier:
    if ensemble_seeds is None:
        ensemble_seeds = (seed, seed + 1, seed + 2)
    if sklearn_candidates is None:
        sklearn_candidates = (
            ("logreg", ("color",)),
            ("logreg", ("hog",)),
            ("logreg", ("color", "hog", "lbp")),
            ("hgb", ("color", "hog", "lbp")),
            ("logreg", ("cnn",)),
            ("logreg", ("cnn", "color", "hog", "lbp")),
            ("hgb", ("cnn", "color", "hog", "lbp")),
        )

    in_train, in_val, out_train, out_val = split_indices or _split_domain_indices(
        len(in_images), len(out_images), val_fraction, seed
    )
    for n, tr, va in ((len(in_images), in_train, in_val), (len(out_images), out_train, out_val)):
        if not len(tr) or not len(va):
            raise ValueError("Domain fitting requires non-empty disjoint train/validation sets")
        joined = torch.cat([tr, va])
        if len(joined) != n or len(joined.unique()) != n or joined.min() < 0 or joined.max() >= n:
            raise ValueError("Domain split must partition each domain without overlap")
    _validate_domain_images(in_images, out_images, size)
    x_all = torch.cat([in_images, out_images], dim=0)
    out_off = len(in_images)
    train_in_x = in_images[in_train]
    train_out_x = out_images[out_train]
    val_in_x = in_images[in_val]
    val_out_x = out_images[out_val]

    mean, std = channel_stats(torch.cat([train_in_x, train_out_x], dim=0))
    std = std.clamp_min(1e-6)

    device = get_device()
    y_all = torch.cat(
        [
            torch.zeros(len(in_images), dtype=torch.long),
            torch.ones(len(out_images), dtype=torch.long),
        ]
    ).to(device)
    x_norm = normalize(x_all, mean, std).to(device)
    train_idx = torch.cat([in_train, out_train + out_off]).to(device)

    if reuse_backbone is not None:
        if split_indices is None:
            raise ValueError("Backbone reuse requires explicit, verified shared splits")
        if (reuse_backbone.size != size or reuse_backbone.resize_mode != resize_mode
                or not torch.allclose(reuse_backbone.mean, mean.cpu(), atol=1e-7, rtol=0)
                or not torch.allclose(reuse_backbone.std, std.cpu(), atol=1e-7, rtol=0)
                or len(reuse_backbone.all_nets()) != len(ensemble_seeds)
                or any(net.head[0].output_size not in (pool_size, (pool_size, pool_size))
                       for net in reuse_backbone.all_nets())):
            raise ValueError("Cached backbone metadata/statistics do not match this fit")
    nets = [net.to(device).eval() for net in reuse_backbone.all_nets()] if reuse_backbone else [
        _train_one_domain_net(
            x_norm,
            y_all,
            train_idx,
            device,
            width=width,
            num_blocks=num_blocks,
            dropout=dropout,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            seed=int(s),
            pool_size=pool_size,
            **({"augmentation": augmentation, "augmentation_settings": augmentation_settings,
                "mean": mean, "std": std} if augmentation else {}),
        )
        for s in ensemble_seeds
    ]
    mean_cpu, std_cpu = mean.cpu(), std.cpu()

    candidate_rows: list[dict[str, Any]] = []
    best: DomainClassifier | None = None
    best_primary = float("-inf")
    best_scores: tuple[torch.Tensor, torch.Tensor] | None = None

    def _consider(
        clf: DomainClassifier,
        s_in: torch.Tensor,
        s_out: torch.Tensor,
        name: str,
        train_s: float,
        *,
        s_in_train: torch.Tensor | None = None,
        s_out_train: torch.Tensor | None = None,
    ) -> None:
        nonlocal best, best_primary, best_scores
        s_in, s_out, inverted = _orient_scores(s_in, s_out)
        clf.invert_score = inverted
        metrics = domain_separation_metrics(s_in, s_out)
        if s_in_train is not None and s_out_train is not None:
            tr_in, tr_out, _ = _orient_scores(s_in_train, s_out_train)
            train_auc = domain_separation_metrics(tr_in, tr_out)["roc_auc"]
            gap = max(0.0, train_auc - metrics["roc_auc"])
            metrics["train_auc"] = train_auc
            metrics["auc_gap"] = gap
            metrics["primary"] = metrics["primary"] - 0.5 * max(0.0, gap - 0.03)
        row = {
            "candidate": name,
            "backend": clf.backend,
            "feature_set": "+".join(clf.feature_set) if clf.feature_set else "cnn_score",
            "train_s": train_s,
            **metrics,
        }
        candidate_rows.append(row)
        if metrics["primary"] > best_primary:
            best_primary = metrics["primary"]
            best = clf
            best.candidate_name = name
            best.selection_metrics = {k: float(v) for k, v in metrics.items()}
            best_scores = (s_in, s_out)

    import time as _time

    if include_cnn_baseline:
        t0 = _time.perf_counter()
        cnn_clf = DomainClassifier(
            mean=mean_cpu,
            std=std_cpu,
            size=size,
            resize_mode=resize_mode,
            threshold=float("inf"),
            net=nets[0],
            selected_max_fpr=0.0,
            score_mode="proba",
            ensemble_nets=tuple(nets[1:]),
            backend="cnn",
            candidate_name="cnn_ensemble_proba",
        )
        s_in = _score_cnn_domain(cnn_clf, val_in_x)
        s_out = _score_cnn_domain(cnn_clf, val_out_x)
        s_in_tr = _score_cnn_domain(cnn_clf, train_in_x)
        s_out_tr = _score_cnn_domain(cnn_clf, train_out_x)
        _consider(
            cnn_clf,
            s_in,
            s_out,
            "cnn_ensemble_proba",
            _time.perf_counter() - t0,
            s_in_train=s_in_tr,
            s_out_train=s_out_tr,
        )

    need_hand = any(
        k in fs for _, fs in sklearn_candidates for k in FEATURE_KINDS if k != "cnn"
    )
    need_cnn_feat = any("cnn" in fs for _, fs in sklearn_candidates)
    feat_cache_train: dict[str, np.ndarray] = {}
    feat_cache_val_in: dict[str, np.ndarray] = {}
    feat_cache_val_out: dict[str, np.ndarray] = {}
    if need_hand:
        for kind, extractor in (
            ("color", extract_color_features),
            ("hog", extract_hog_features),
            ("lbp", extract_lbp_features),
            ("fft", extract_fft_features),
            ("sharpness", extract_sharpness_features),
            ("wavelet", extract_wavelet_features),
        ):
            if any(kind in fs for _, fs in sklearn_candidates):
                feat_cache_train[kind] = extractor(torch.cat([train_in_x, train_out_x]))
                feat_cache_val_in[kind] = extractor(val_in_x)
                feat_cache_val_out[kind] = extractor(val_out_x)
    if need_cnn_feat:
        feat_cache_train["cnn"] = extract_cnn_embed_features(
            torch.cat([train_in_x, train_out_x]), nets, mean_cpu, std_cpu
        )
        feat_cache_val_in["cnn"] = extract_cnn_embed_features(
            val_in_x, nets, mean_cpu, std_cpu
        )
        feat_cache_val_out["cnn"] = extract_cnn_embed_features(
            val_out_x, nets, mean_cpu, std_cpu
        )

    y_train = np.concatenate(
        [np.zeros(len(in_train), dtype=np.int64), np.ones(len(out_train), dtype=np.int64)]
    )

    for model_name, feature_set in sklearn_candidates:
        t0 = _time.perf_counter()
        name = f"{model_name}[{'+'.join(feature_set)}]"
        try:
            x_tr = np.concatenate([feat_cache_train[k] for k in feature_set], axis=1)
            x_vi = np.concatenate([feat_cache_val_in[k] for k in feature_set], axis=1)
            x_vo = np.concatenate([feat_cache_val_out[k] for k in feature_set], axis=1)
            model = _make_sklearn_domain_model(model_name, x_tr.shape[1], seed)
            model.fit(x_tr, y_train)
            s_in = torch.from_numpy(_sklearn_outness_scores(model, x_vi).astype(np.float32))
            s_out = torch.from_numpy(_sklearn_outness_scores(model, x_vo).astype(np.float32))
            n_tr_in = len(in_train)
            s_tr = _sklearn_outness_scores(model, x_tr).astype(np.float32)
            s_in_tr = torch.from_numpy(s_tr[:n_tr_in])
            s_out_tr = torch.from_numpy(s_tr[n_tr_in:])
            sk_clf = DomainClassifier(
                mean=mean_cpu,
                std=std_cpu,
                size=size,
                resize_mode=resize_mode,
                threshold=float("inf"),
                net=nets[0] if "cnn" in feature_set else None,
                ensemble_nets=tuple(nets[1:]) if "cnn" in feature_set else (),
                backend="sklearn",
                sk_model=model,
                feature_set=tuple(feature_set),
                candidate_name=name,
            )
            _consider(
                sk_clf,
                s_in,
                s_out,
                name,
                _time.perf_counter() - t0,
                s_in_train=s_in_tr,
                s_out_train=s_out_tr,
            )
        except Exception as exc:
            candidate_rows.append(
                {
                    "candidate": name,
                    "backend": "sklearn",
                    "feature_set": "+".join(feature_set),
                    "train_s": _time.perf_counter() - t0,
                    "error": str(exc),
                    "primary": float("-inf"),
                    "roc_auc": 0.5,
                    "tpr_at_low_fpr_mean": 0.0,
                }
            )

    if best is None or best_scores is None:
        raise RuntimeError("no domain candidates succeeded")

    s_in, s_out = best_scores
    metrics = best.selection_metrics
    weak = (
        metrics.get("roc_auc", 0.5) < MIN_DOMAIN_AUC
        and metrics.get("tpr_at_fpr_5", 0.0) < MIN_TPR_AT_5FPR
    )
    if weak:
        best.threshold = float("inf")
        best.selected_max_fpr = 0.0
        best.gating_disabled = True
    elif isinstance(max_fpr, str):
        if max_fpr != "auto":
            raise ValueError("max_fpr must be a float or 'auto'")
        tau, budget, _ = auto_select_fpr_budget_domain(s_in, s_out, budgets=fpr_budgets)
        best.threshold = tau
        best.selected_max_fpr = budget
        best.gating_disabled = budget <= 0.0
        if best.gating_disabled:
            best.threshold = float("inf")
    else:
        best.threshold = calibrate_threshold(s_in, max_fpr=float(max_fpr))
        best.selected_max_fpr = float(max_fpr)
        best.gating_disabled = float(max_fpr) <= 0.0
        if best.gating_disabled:
            best.threshold = float("inf")

    best.selection_metrics = {
        **{k: float(v) for k, v in metrics.items()},
        "n_candidates": float(len(candidate_rows)),
        "gating_disabled": 1.0 if best.gating_disabled else 0.0,
    }
    best.candidate_rows = candidate_rows
    return best


@torch.no_grad()
def _score_cnn_domain(
    clf: DomainClassifier, images: torch.Tensor, batch_size: int = 256
) -> torch.Tensor:
    nets = clf.all_nets()
    if not nets:
        raise ValueError("CNN domain backend requires at least one net")
    device = next(nets[0].parameters()).device
    x = normalize(images, clf.mean, clf.std)
    chunks: list[torch.Tensor] = []
    for net in nets:
        net.eval()
    for i in range(0, len(x), batch_size):
        xb = x[i : i + batch_size].to(device)
        per_net = []
        for net in nets:
            if clf.score_mode == "mahalanobis":
                assert clf.maha_mean is not None and clf.maha_precision is not None
                emb = net.embed(xb).cpu()
                delta = emb - clf.maha_mean
                dist = torch.einsum("bi,ij,bj->b", delta, clf.maha_precision, delta)
                per_net.append(dist)
            else:
                logits = net(xb)
                if clf.score_mode == "proba":
                    per_net.append(F.softmax(logits, dim=1)[:, 1].cpu())
                elif clf.score_mode == "logit_margin":
                    per_net.append((logits[:, 1] - logits[:, 0]).cpu())
                elif clf.score_mode == "energy":
                    energy = -torch.logsumexp(logits, dim=1)
                    per_net.append(energy.cpu())
                else:
                    raise ValueError(clf.score_mode)
        chunks.append(torch.stack(per_net, dim=0).mean(dim=0))
    return torch.cat(chunks)


def _score_sklearn_domain(clf: DomainClassifier, images: torch.Tensor) -> torch.Tensor:
    if clf.sk_model is None:
        raise ValueError("sklearn domain backend requires sk_model")
    feats = extract_domain_features(
        images,
        feature_set=clf.feature_set,
        cnn_nets=clf.all_nets(),
        mean=clf.mean,
        std=clf.std,
    )
    model = clf.sk_model
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(feats)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(feats), dtype=np.float64)
        if scores.ndim > 1:
            scores = scores[:, -1]
    else:
        raise TypeError(f"unsupported sklearn model type: {type(model)}")
    return torch.from_numpy(np.asarray(scores, dtype=np.float32))


@torch.no_grad()
def predict_domain_score(
    clf: DomainClassifier, images: torch.Tensor, batch_size: int = 256
) -> torch.Tensor:
    _validate_domain_images(images, images, clf.size)
    if clf.fuse_cnn and clf.sk_model is not None and clf.all_nets():
        sk = _score_sklearn_domain(clf, images)
        cnn = _score_cnn_domain(clf, images, batch_size=batch_size)
        if clf.invert_score:
            sk = -sk
        if clf.cnn_invert_score:
            cnn = -cnn
        sk_z = (sk - clf.fuse_sk_mean) / max(clf.fuse_sk_std, 1e-6)
        cnn_z = (cnn - clf.fuse_cnn_mean) / max(clf.fuse_cnn_std, 1e-6)
        return 0.5 * sk_z + 0.5 * cnn_z
    if clf.backend == "sklearn":
        scores = _score_sklearn_domain(clf, images)
    elif clf.backend == "cnn":
        scores = _score_cnn_domain(clf, images, batch_size=batch_size)
    else:
        raise ValueError(f"unknown domain backend {clf.backend!r}")
    return -scores if clf.invert_score else scores


@torch.no_grad()
def predict_domain_proba(
    clf: DomainClassifier, images: torch.Tensor, batch_size: int = 256
) -> torch.Tensor:
    return predict_domain_score(clf, images, batch_size=batch_size)


def calibrate_threshold(p_out_in: torch.Tensor, max_fpr: float = 0.10) -> float:
    if max_fpr <= 0.0 or len(p_out_in) == 0:
        return float("inf")
    if max_fpr >= 1.0:
        return float("-inf")
    q = min(max(1.0 - max_fpr, 0.0), 1.0)
    return float(torch.quantile(p_out_in.float(), q).item())


def auto_select_fpr_budget_domain(
    p_out_in_val: torch.Tensor,
    p_out_out_val: torch.Tensor,
    budgets: Sequence[float] = FPR_BUDGETS,
    fpr_penalty: float = 2.5,
) -> tuple[float, float, list[dict[str, float]]]:
    rows: list[dict[str, float]] = []
    best_tau, best_budget, best_util = float("inf"), 0.0, float("-inf")
    for budget in budgets:
        tau = calibrate_threshold(p_out_in_val, max_fpr=float(budget))
        fpr = (p_out_in_val >= tau).float().mean().item()
        fnr = (p_out_out_val < tau).float().mean().item()
        tpr = 1.0 - fnr
        util = tpr - fpr_penalty * fpr
        rows.append(
            {"max_fpr": float(budget), "tau": tau, "fpr": fpr, "fnr": fnr, "utility": util}
        )
        if util > best_util:
            best_util = util
            best_tau = tau
            best_budget = float(budget)
    return best_tau, best_budget, rows


@torch.no_grad()
def auto_select_fpr_budget(
    p_out_in_val: torch.Tensor,
    p_out_out_val: torch.Tensor,
    obj_probs_in_val: torch.Tensor,
    in_labels_val: torch.Tensor,
    obj_probs_out_val: torch.Tensor,
    budgets: Sequence[float] = FPR_BUDGETS,
    seed: int = RANDOM_SEED,
) -> tuple[float, float, list[dict[str, float]]]:
    rows: list[dict[str, float]] = []
    best_tau, best_budget, best_score = float("inf"), 0.0, float("-inf")
    n_classes = obj_probs_in_val.shape[1]
    chance = 1.0 / n_classes
    for budget in budgets:
        tau = calibrate_threshold(p_out_in_val, max_fpr=float(budget))
        in_preds = obj_probs_in_val.argmax(dim=1).clone()
        gate_in = p_out_in_val >= tau
        in_preds[gate_in] = obj_probs_in_val[gate_in].argmin(dim=1)
        in_acc = (in_preds == in_labels_val).float().mean().item()

        gate_out = p_out_out_val >= tau
        r = float(gate_out.float().mean().item())
        ungated = ~gate_out
        if bool(ungated.any()):
            conf = obj_probs_out_val[ungated].max(dim=1).values.mean().item()
        else:
            conf = chance
        out_hat = (1.0 - r) * conf
        score = assignment_score(in_acc, out_hat)
        rows.append(
            {
                "max_fpr": float(budget),
                "tau": tau,
                "in_acc_proxy": in_acc,
                "out_acc_proxy": out_hat,
                "score_proxy": score,
                "gated_out_frac": r,
            }
        )
        if score > best_score:
            best_score = score
            best_tau = tau
            best_budget = float(budget)
    return best_tau, best_budget, rows


def apply_auto_fpr_budget(
    domain_clf: DomainClassifier,
    p_out_in_val: torch.Tensor,
    p_out_out_val: torch.Tensor,
    obj_probs_in_val: torch.Tensor | None = None,
    in_labels_val: torch.Tensor | None = None,
    obj_probs_out_val: torch.Tensor | None = None,
    budgets: Sequence[float] = FPR_BUDGETS,
    seed: int = RANDOM_SEED,
) -> tuple[DomainClassifier, list[dict[str, float]]]:
    if domain_clf.gating_disabled or domain_clf.selection_metrics.get("gating_disabled", 0.0) >= 1.0:
        domain_clf.gating_disabled = True
        domain_clf.threshold = float("inf")
        domain_clf.selected_max_fpr = 0.0
        return domain_clf, []
    if obj_probs_in_val is not None and in_labels_val is not None and obj_probs_out_val is not None:
        tau, budget, rows = auto_select_fpr_budget(
            p_out_in_val,
            p_out_out_val,
            obj_probs_in_val,
            in_labels_val,
            obj_probs_out_val,
            budgets=budgets,
            seed=seed,
        )
    else:
        tau, budget, rows = auto_select_fpr_budget_domain(
            p_out_in_val, p_out_out_val, budgets=budgets
        )
    domain_clf.threshold = tau
    domain_clf.selected_max_fpr = budget
    domain_clf.gating_disabled = budget <= 0.0
    return domain_clf, rows


@torch.no_grad()
def domain_accuracy(
    clf: DomainClassifier,
    in_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    in_images: torch.Tensor | None = None,
    out_images: torch.Tensor | None = None,
) -> dict[str, float]:
    if in_images is None:
        if in_dir is None:
            raise ValueError("provide in_dir or in_images")
        in_images, _, _ = load_labelled_folder(in_dir, clf.size, clf.resize_mode)
    if out_images is None:
        if out_dir is None:
            raise ValueError("provide out_dir or out_images")
        out_images = load_unlabelled_folder(out_dir, clf.size, clf.resize_mode)

    p_in = predict_domain_proba(clf, in_images)
    p_out = predict_domain_proba(clf, out_images)
    pred_in = (p_in >= clf.threshold).long()
    pred_out = (p_out >= clf.threshold).long()

    in_acc = (pred_in == 0).float().mean().item()
    out_acc = (pred_out == 1).float().mean().item()
    fpr = (pred_in == 1).float().mean().item()
    fnr = (pred_out == 0).float().mean().item()
    n = len(pred_in) + len(pred_out)
    overall = ((pred_in == 0).sum() + (pred_out == 1).sum()).item() / max(1, n)
    return {
        "threshold": clf.threshold,
        "domain_acc": overall,
        "in_domain_acc": in_acc,
        "out_domain_acc": out_acc,
        "fpr": fpr,
        "fnr": fnr,
        "mean_p_out_in": p_in.mean().item(),
        "mean_p_out_out": p_out.mean().item(),
    }



OBJECT_SETTINGS: dict[str, Any] = {
    "size": OBJECT_IMAGE_SIZE,
    "resize_mode": "squish",
    "arch": "small_pool2",
    "epochs": 40,
    "augment": ("flip", "color"),
    "augmentation_settings": {"color_jitter": 0.15},
    "label_smoothing": 0.1,
    "n_models": 7,
    "tta": True,
    "tta_crop_scale": None,
    "anti_weight": 0.3,
}

DOMAIN_SETTINGS: dict[str, Any] = {"size": DOMAIN_IMAGE_SIZE, "resize_mode": "pad", "pool_size": 2}


@dataclass
class A4Model:
    obj: ObjectClassifier
    dom: DomainClassifier


def refine_domain_gate(
    dom: DomainClassifier,
    obj: ObjectClassifier,
    path_to_in_domain: str | Path,
    path_to_out_domain: str | Path,
    *,
    in_obj_images: torch.Tensor,
    in_obj_labels: torch.Tensor,
    in_train_idx: torch.Tensor,
    in_val_idx: torch.Tensor,
    out_val_idx: torch.Tensor | None = None,
    val_fraction: float = 0.2,
    seed: int = RANDOM_SEED,
) -> DomainClassifier:
    if dom.gating_disabled or dom.selection_metrics.get("gating_disabled", 0.0) >= 1.0:
        dom.gating_disabled = True
        dom.threshold = float("inf")
        dom.selected_max_fpr = 0.0
        return dom
    in_dom, domain_labels, domain_names = load_labelled_folder(path_to_in_domain, dom.size, dom.resize_mode)
    if not torch.equal(domain_labels, in_obj_labels) or domain_names != obj.class_names:
        raise ValueError("Object and domain loading must preserve image/label ordering")
    out_dom = load_unlabelled_folder(path_to_out_domain, dom.size, dom.resize_mode)
    out_obj = load_unlabelled_folder(path_to_out_domain, obj.size, obj.resize_mode)

    expected = calibration_split(in_obj_labels, len(out_dom), seed, val_fraction)
    if not torch.equal(in_train_idx, expected[0]) or not torch.equal(in_val_idx, expected[1]):
        raise ValueError("Refinement must use the shared stratified calibration split")
    out_val = expected[3] if out_val_idx is None else out_val_idx
    if not torch.equal(out_val, expected[3]):
        raise ValueError("Out-domain calibration split must match domain training")

    obj_in = predict_proba(obj, in_obj_images)
    obj_out = predict_proba(obj, out_obj)
    return calibrate_domain_gate(
        dom, in_dom, out_dom, obj_in[in_val_idx], in_obj_labels[in_val_idx], obj_out[out_val],
        in_train_idx=in_train_idx, in_val_idx=in_val_idx, out_val_idx=out_val, seed=seed,
    )


def calibrate_domain_gate(
    dom: DomainClassifier, in_dom: torch.Tensor, out_dom: torch.Tensor,
    obj_in_val: torch.Tensor, labels_val: torch.Tensor, obj_out_val: torch.Tensor,
    *, in_train_idx: torch.Tensor, in_val_idx: torch.Tensor, out_val_idx: torch.Tensor,
    seed: int = RANDOM_SEED,
) -> DomainClassifier:
    """Same production refinement, accepting cached unseen object predictions."""
    if dom.gating_disabled or dom.selection_metrics.get("gating_disabled", 0.0) >= 1.0:
        dom.gating_disabled = True
        dom.threshold, dom.selected_max_fpr = float("inf"), 0.0
        return dom
    _validate_domain_images(in_dom, out_dom, dom.size)
    in_tr, in_val, out_val = in_train_idx, in_val_idx, out_val_idx
    can_fuse = dom.sk_model is not None and bool(dom.all_nets())
    if can_fuse:
        sk_in = _score_sklearn_domain(dom, in_dom)
        sk_out = _score_sklearn_domain(dom, out_dom)
        cnn_in = _score_cnn_domain(dom, in_dom)
        cnn_out = _score_cnn_domain(dom, out_dom)
        sk_inv = float(sk_out[out_val].mean()) < float(sk_in[in_val].mean())
        cnn_inv = float(cnn_out[out_val].mean()) < float(cnn_in[in_val].mean())
        if sk_inv:
            sk_in, sk_out = -sk_in, -sk_out
        if cnn_inv:
            cnn_in, cnn_out = -cnn_in, -cnn_out
        mu_sk = float(sk_in[in_tr].mean())
        sd_sk = float(sk_in[in_tr].std().clamp_min(1e-6))
        mu_cnn = float(cnn_in[in_tr].mean())
        sd_cnn = float(cnn_in[in_tr].std().clamp_min(1e-6))
        dom.fuse_cnn = True
        dom.invert_score = sk_inv
        dom.cnn_invert_score = cnn_inv
        dom.fuse_sk_mean = mu_sk
        dom.fuse_sk_std = sd_sk
        dom.fuse_cnn_mean = mu_cnn
        dom.fuse_cnn_std = sd_cnn
        if not str(dom.candidate_name).startswith("fuse("):
            dom.candidate_name = f"fuse({dom.candidate_name}+cnn)"

    scores_in = predict_domain_score(dom, in_dom)
    scores_out = predict_domain_score(dom, out_dom)
    tau, bud, _ = auto_select_fpr_budget(
        scores_in[in_val],
        scores_out[out_val],
        obj_in_val,
        labels_val,
        obj_out_val,
        budgets=GATE_FPR_BUDGETS,
        seed=seed,
    )
    dom.threshold = tau
    dom.selected_max_fpr = bud
    dom.gating_disabled = bud <= 0.0
    if dom.gating_disabled:
        dom.threshold = float("inf")
    return dom


def learn(path_to_in_domain: str, path_to_out_domain: str) -> A4Model:
    images, labels, class_names = load_labelled_folder(
        path_to_in_domain, OBJECT_SETTINGS["size"], OBJECT_SETTINGS["resize_mode"]
    )
    out_images = load_unlabelled_folder(
        path_to_out_domain, DOMAIN_SETTINGS["size"], DOMAIN_SETTINGS["resize_mode"])
    out_obj_images = load_unlabelled_folder(
        path_to_out_domain, OBJECT_SETTINGS["size"], OBJECT_SETTINGS["resize_mode"]
    )
    split = calibration_split(labels, len(out_images))
    in_train_idx, in_val_idx, _, out_val_idx = split
    if not len(in_val_idx) or not len(out_val_idx):
        obj = train_object_classifier(
            images, labels, class_names, seed=RANDOM_SEED, out_images=out_obj_images, **OBJECT_SETTINGS
        )
        dom = DomainClassifier(
            mean=torch.zeros(1, 3, 1, 1), std=torch.ones(1, 3, 1, 1),
            size=DOMAIN_SETTINGS["size"], resize_mode=DOMAIN_SETTINGS["resize_mode"], threshold=float("inf"),
            gating_disabled=True, selected_max_fpr=0.0,
        )
        return A4Model(obj, dom)

    obj_cal = train_object_classifier(
        images[in_train_idx],
        labels[in_train_idx],
        class_names,
        seed=RANDOM_SEED,
        out_images=out_obj_images,
        **OBJECT_SETTINGS,
    )
    in_domain_images, domain_labels, domain_names = load_labelled_folder(
        path_to_in_domain, DOMAIN_SETTINGS["size"], DOMAIN_SETTINGS["resize_mode"])
    if not torch.equal(domain_labels, labels) or domain_names != class_names:
        raise ValueError("Object and domain loading must preserve image/label ordering")
    dom = train_domain_adaptive(
        in_domain_images, out_images, **DOMAIN_SETTINGS, seed=RANDOM_SEED, split_indices=split,
    )
    dom = refine_domain_gate(
        dom,
        obj_cal,
        path_to_in_domain,
        path_to_out_domain,
        in_obj_images=images,
        in_obj_labels=labels,
        in_train_idx=in_train_idx,
        in_val_idx=in_val_idx,
        out_val_idx=out_val_idx,
        seed=RANDOM_SEED,
    )
    del obj_cal
    obj = train_object_classifier(
        images, labels, class_names, seed=RANDOM_SEED, out_images=out_obj_images, **OBJECT_SETTINGS
    )
    return A4Model(obj, dom)


@torch.no_grad()
def predict_labels(model: A4Model, data_dir: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    obj_images, eval_labels, eval_names = load_labelled_folder(data_dir, model.obj.size, model.obj.resize_mode)
    dom_images, domain_labels, domain_names = load_labelled_folder(
        data_dir, model.dom.size, model.dom.resize_mode)
    if not torch.equal(domain_labels, eval_labels) or domain_names != eval_names:
        raise ValueError("Object and domain inference ordering differs")

    name_to_idx = {name: i for i, name in enumerate(model.obj.class_names)}
    folder_to_train = torch.tensor([name_to_idx.get(name, -1) for name in eval_names], dtype=torch.long)
    true_labels = folder_to_train[eval_labels]

    probs = predict_proba(model.obj, obj_images)
    preds = probs.argmax(dim=1)
    gated = (
        torch.zeros(len(dom_images), dtype=torch.bool) if model.dom.gating_disabled
        else predict_domain_score(model.dom, dom_images) >= model.dom.threshold
    )
    preds[gated] = probs[gated].argmin(dim=1)
    return preds, true_labels


def compute_accuracy(path_to_eval_folder: str, model: A4Model) -> float:
    preds, true_labels = predict_labels(model, path_to_eval_folder)
    return (preds == true_labels).float().mean().item()
