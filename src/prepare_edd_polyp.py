"""EDD2020 içindeki polip içeren 127 görüntüyü ve maskelerini EDD2020-Polyp altına ikili .png olarak kopyalar."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
import numpy as np
from PIL import Image
import yaml


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_config(config_path: Path) -> dict:
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="EDD2020 polip görüntülerini ve maskelerini EDD2020-Polyp klasörüne aktarır."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/data_polyp.yaml"))
    parser.add_argument("--edd_dir", type=Path, default=None)
    parser.add_argument("--out_images", type=Path, default=Path("data/raw/EDD2020-Polyp/images"))
    parser.add_argument("--out_masks", type=Path, default=Path("data/raw/EDD2020-Polyp/masks"))
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    edd_dir = args.edd_dir or Path(cfg.get("edd2020_dir", "data/raw/EDD2020"))
    orig_dir = edd_dir / "originalImages"
    polyp_mask_dir = edd_dir / "masksPerClass" / "polyp"

    if not orig_dir.exists() or not polyp_mask_dir.exists():
        raise FileNotFoundError(f"EDD2020 kaynak klasörleri eksik: {orig_dir} / {polyp_mask_dir}")

    orig_by_stem = {
        p.stem: p for p in orig_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }

    args.out_images.mkdir(parents=True, exist_ok=True)
    args.out_masks.mkdir(parents=True, exist_ok=True)
    if args.clean:
        for d in (args.out_images, args.out_masks):
            for f in d.iterdir():
                if f.is_file():
                    f.unlink()

    copied = 0
    missing_orig: list[str] = []
    empty_masks: list[str] = []

    for mask_path in sorted(polyp_mask_dir.iterdir()):
        if not mask_path.is_file():
            continue
        stem = mask_path.stem
        if stem.lower().endswith("_polyp"):
            stem = stem[:-6]

        img_path = orig_by_stem.get(stem)
        if img_path is None:
            missing_orig.append(mask_path.name)
            continue

        shutil.copy2(img_path, args.out_images / img_path.name)

        with Image.open(mask_path) as m:
            arr = np.asarray(m)
        if arr.ndim == 3:
            binary = (arr.max(axis=-1) > 0).astype(np.uint8) * 255
        else:
            binary = (arr > 0).astype(np.uint8) * 255

        if not np.any(binary):
            empty_masks.append(stem)

        Image.fromarray(binary, mode="L").save(args.out_masks / f"{stem}.png")
        copied += 1

    print(f"EDD2020-Polyp kopyalanan çift : {copied}")
    print(f"Eşleşmeyen maske              : {len(missing_orig)}")
    print(f"Boş (tamamen siyah) maske     : {len(empty_masks)}")
    print(f"Hedef klasörler               : {args.out_images} | {args.out_masks}")


if __name__ == "__main__":
    main()
