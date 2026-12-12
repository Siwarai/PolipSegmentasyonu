"""Çok merkezli polip segmentasyonu için YAML tabanlı PyTorch Dataset ve stratifiye bölme modülü."""

from __future__ import annotations

import os

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any

import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import yaml


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class SampleRecord:
    image_path: Path
    mask_path: Path
    dataset_key: str
    dataset_label: str
    mask_type: str


def load_data_config(config_path: str | Path = "configs/data_polyp.yaml") -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _collect_matched_pairs(images_dir: Path, masks_dir: Path) -> list[tuple[Path, Path]]:
    if not images_dir.exists() or not masks_dir.exists():
        return []
    img_map = {
        p.stem: p
        for p in sorted(images_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }
    mask_map = {
        p.stem: p
        for p in sorted(masks_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }
    common_stems = sorted(set(img_map.keys()) & set(mask_map.keys()))
    return [(img_map[s], mask_map[s]) for s in common_stems]


def build_stratified_splits(
    data_config: dict[str, Any],
    seed: int | None = None,
    val_ratio: float | None = None,
) -> tuple[list[SampleRecord], list[SampleRecord], dict[str, dict[str, int]]]:
    """configs/data_polyp.yaml ayarlarına göre stride + train_only uygulayıp stratifiye %80/%20 böler."""
    seed = int(data_config.get("seed", 42) if seed is None else seed)
    val_ratio = float(data_config.get("val_ratio", 0.2) if val_ratio is None else val_ratio)
    rng = random.Random(seed)

    train_samples: list[SampleRecord] = []
    val_samples: list[SampleRecord] = []
    summary: dict[str, dict[str, int]] = {}

    datasets_cfg = data_config.get("datasets", {})
    for ds_key, ds_info in datasets_cfg.items():
        label = str(ds_info.get("label", ds_key))
        images_dir = Path(ds_info["images"])
        masks_dir = Path(ds_info["masks"])
        mask_type = str(
            ds_info.get(
                "mask_type",
                "negative" if ds_info.get("is_negative", ds_key == "non_polyp") else "positive",
            )
        )
        stride = max(1, int(ds_info.get("stride", 1)))
        train_only = bool(ds_info.get("train_only", False))

        all_pairs = _collect_matched_pairs(images_dir, masks_dir)
        strided_pairs = all_pairs[::stride]

        records = [
            SampleRecord(
                image_path=img_p,
                mask_path=msk_p,
                dataset_key=ds_key,
                dataset_label=label,
                mask_type=mask_type,
            )
            for img_p, msk_p in strided_pairs
        ]

        if not records:
            summary[label] = {
                "raw": len(all_pairs),
                "after_stride": 0,
                "train": 0,
                "val": 0,
            }
            continue

        if train_only or val_ratio <= 0.0:
            train_samples.extend(records)
            n_train, n_val = len(records), 0
        else:
            shuffled = list(records)
            rng.shuffle(shuffled)
            n_val = max(1, int(round(len(shuffled) * val_ratio))) if len(shuffled) >= 2 else 0
            val_part = shuffled[:n_val]
            train_part = shuffled[n_val:]
            train_samples.extend(train_part)
            val_samples.extend(val_part)
            n_train, n_val = len(train_part), len(val_part)

        summary[label] = {
            "raw": len(all_pairs),
            "after_stride": len(records),
            "train": n_train,
            "val": n_val,
        }

    rng.shuffle(train_samples)
    return train_samples, val_samples, summary


def build_transforms(
    img_size: int = 512,
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    is_train: bool = True,
) -> A.Compose:
    if is_train:
        return A.Compose(
            [
                A.Resize(img_size, img_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.2),
                A.Affine(
                    scale=(0.88, 1.12),
                    translate_percent=(-0.05, 0.05),
                    rotate=(-20, 20),
                    p=0.5,
                ),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                A.Normalize(mean=mean, std=std),
                ToTensorV2(),
            ]
        )
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )


class PolypSegmentationDataset(Dataset):
    """512x512 RGB görüntü + {0.0, 1.0} ikili maske döndüren PyTorch Dataset sınıfı."""

    def __init__(
        self,
        samples: list[SampleRecord],
        img_size: int = 512,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        is_train: bool = True,
        return_meta: bool = False,
    ) -> None:
        self.samples = samples
        self.img_size = img_size
        self.is_train = is_train
        self.return_meta = return_meta
        self.transform = build_transforms(
            img_size=img_size, mean=mean, std=std, is_train=is_train
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        rec = self.samples[idx]

        with Image.open(rec.image_path) as im:
            image = np.asarray(im.convert("RGB"))
        with Image.open(rec.mask_path) as m:
            mask_raw = np.asarray(m.convert("L"))

        # Kesin ikili maske: {0.0, 1.0}
        mask = (mask_raw > 0).astype(np.float32)

        augmented = self.transform(image=image, mask=mask)
        img_tensor: torch.Tensor = augmented["image"].float()
        mask_tensor: torch.Tensor = augmented["mask"].float()
        if mask_tensor.ndim == 2:
            mask_tensor = mask_tensor.unsqueeze(0)

        if self.return_meta:
            meta = {
                "dataset_key": rec.dataset_key,
                "dataset_label": rec.dataset_label,
                "mask_type": rec.mask_type,
                "image_path": str(rec.image_path),
            }
            return img_tensor, mask_tensor, meta
        return img_tensor, mask_tensor
