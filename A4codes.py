from __future__ import annotations

from pathlib import Path
from typing import Any


IMAGE_SIZE = 64
RANDOM_SEED = 42


def _list_class_folders(data_dir: str | Path) -> list[Path]:
    root = Path(data_dir)
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))


def _collect_image_paths(folder: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts)


def learn(path_to_in_domain: str, path_to_out_domain: str) -> Any:
    raise NotImplementedError("learn() is not implemented yet")


def compute_accuracy(path_to_eval_folder: str, model: Any) -> float:
    raise NotImplementedError("compute_accuracy() is not implemented yet")
