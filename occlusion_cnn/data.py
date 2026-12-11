"""Dataset loading (GTSRB or synthetic) and the occlusion-aware torch Dataset."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch.utils.data import Dataset
from torchvision.transforms import v2

from .occlusion import OcclusionGenerator
from .synthetic import NUM_SYNTHETIC_CLASSES, make_synthetic_split

GTSRB_NUM_CLASSES = 43


@dataclass
class DataConfig:
    name: str = "gtsrb"  # "gtsrb" | "synthetic"
    root: str = "data"
    img_size: int = 32
    seed: int = 42
    val_fraction: float = 0.1
    synthetic_per_class: int = 400  # training images per class (val/test are derived)
    max_train_samples: int | None = None


def num_classes(cfg: DataConfig) -> int:
    return GTSRB_NUM_CLASSES if cfg.name == "gtsrb" else NUM_SYNTHETIC_CLASSES


# --------------------------------------------------------------------------- loading
def _load_gtsrb_raw(root: str, split: str, img_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (images, labels, groups); results are cached as .npz per resolution.

    ``groups`` identify the physical sign (GTSRB has 30 near-identical frames per
    track), so train/val can be split without leaking a track across both sets.
    """
    cache = Path(root) / f"gtsrb_{split}_{img_size}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["x"], d["y"], d["g"]

    from torchvision.datasets import GTSRB  # imported lazily: triggers download

    ds = GTSRB(root=root, split=split, download=True)
    xs, ys, gs = [], [], []
    samples = getattr(ds, "_samples", [])
    for i in range(len(ds)):
        img, label = ds[i]
        xs.append(np.asarray(img.convert("RGB").resize((img_size, img_size), Image.BILINEAR)))
        ys.append(label)
        path = Path(samples[i][0]) if i < len(samples) else None
        gs.append(f"{label}_{path.stem.split('_')[0]}" if path is not None and split == "train" else str(i))
    x, y, g = np.stack(xs), np.asarray(ys, np.int64), np.asarray(gs)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, x=x, y=y, g=g)
    return x, y, g


def load_split(cfg: DataConfig, split: str) -> tuple[np.ndarray, np.ndarray]:
    """Return clean uint8 images (NHWC) and labels for 'train', 'val' or 'test'."""
    if split not in {"train", "val", "test"}:
        raise ValueError(f"unknown split {split!r}")

    if cfg.name == "synthetic":
        n = cfg.synthetic_per_class
        per_class, offset = {"train": (n, 0), "val": (max(n // 6, 4), 1), "test": (max(n // 4, 4), 2)}[split]
        x, y = make_synthetic_split(per_class, cfg.img_size, cfg.seed + 1000 * offset)
    elif cfg.name == "gtsrb":
        if split == "test":
            x, y, _ = _load_gtsrb_raw(cfg.root, "test", cfg.img_size)
        else:
            x, y, g = _load_gtsrb_raw(cfg.root, "train", cfg.img_size)
            splitter = GroupShuffleSplit(n_splits=1, test_size=cfg.val_fraction, random_state=cfg.seed)
            train_idx, val_idx = next(splitter.split(x, y, groups=g))
            idx = train_idx if split == "train" else val_idx
            x, y = x[idx], y[idx]
    else:
        raise ValueError(f"unknown dataset {cfg.name!r}")

    if split == "train" and cfg.max_train_samples and cfg.max_train_samples < len(x):
        keep, _ = train_test_split(
            np.arange(len(x)), train_size=cfg.max_train_samples, stratify=y, random_state=cfg.seed
        )
        x, y = x[keep], y[keep]
    return x, y


# --------------------------------------------------------------------------- torch dataset
def to_tensor(image: np.ndarray) -> torch.Tensor:
    """HxWx3 uint8 -> normalised 3xHxW float tensor in [-1, 1]."""
    return torch.from_numpy(image).permute(2, 0, 1).float().div(255.0).sub(0.5).div(0.5)


class OcclusionDataset(Dataset):
    """Yields ``(image, class_label, occlusion_label)``.

    * ``train=True``: geometric/photometric augmentation and a *fresh* random
      occlusion on every access, so the model never memorises occluder placement.
    * ``train=False``: occlusions are generated once from ``seed`` so val/test
      sets are fixed and metrics are reproducible.  Per-sample ``coverage`` and
      ``kind`` are kept for error analysis.
    """

    def __init__(
        self,
        images: np.ndarray,
        labels: np.ndarray,
        generator: OcclusionGenerator,
        occlusion_prob: float = 0.5,
        train: bool = False,
        seed: int = 0,
    ):
        self.labels = np.asarray(labels, dtype=np.int64)
        self.generator = generator
        self.occlusion_prob = occlusion_prob
        self.train = train
        n = len(images)
        self.occluded = np.zeros(n, dtype=np.float32)
        self.coverage = np.zeros(n, dtype=np.float32)
        self.kind = np.full(n, -1, dtype=np.int64)

        if train:
            self.images = images
            self._rng: np.random.Generator | None = None
            self._augment = v2.Compose([
                v2.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1)),
                v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
            ])  # no horizontal flips: many signs are not mirror-symmetric
        else:
            rng = np.random.default_rng(seed)
            self.images = images.copy()
            for i in range(n):
                if rng.random() < occlusion_prob:
                    self._apply(i, self.images[i], rng, store=True)

    def _apply(self, idx: int, image: np.ndarray, rng: np.random.Generator, store: bool = False) -> np.ndarray:
        result = self.generator(image, rng)
        if store:
            self.images[idx] = result.image
            self.occluded[idx], self.coverage[idx], self.kind[idx] = 1.0, result.coverage, result.kind
        return result.image

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        if not self.train:
            return to_tensor(self.images[idx]), int(self.labels[idx]), float(self.occluded[idx])

        if self._rng is None:  # seeded per DataLoader worker via torch's worker seeding
            self._rng = np.random.default_rng(torch.initial_seed() % (2**32))
        chw = torch.from_numpy(self.images[idx]).permute(2, 0, 1)
        image = self._augment(chw).permute(1, 2, 0).numpy()
        occluded = self._rng.random() < self.occlusion_prob
        if occluded:
            image = self.generator(image, self._rng).image
        return to_tensor(image), int(self.labels[idx]), float(occluded)
