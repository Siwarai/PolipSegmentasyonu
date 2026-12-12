"""NonPolyp görüntüleri için özgün çözünürlükte tamamen siyah (0, uint8) .png maskeler üretir."""

from __future__ import annotations

import argparse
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
        description="NonPolyp/images içindeki her görüntü için siyah (0) .png maske üretir."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/data_polyp.yaml"))
    parser.add_argument("--images_dir", type=Path, default=None)
    parser.add_argument("--masks_dir", type=Path, default=None)
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Üretim öncesi hedef maske klasöründeki eski dosyaları temizle.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    non_polyp_cfg = cfg.get("datasets", {}).get("non_polyp", {})
    images_dir = args.images_dir or Path(non_polyp_cfg.get("images", "data/raw/NonPolyp/images"))
    masks_dir = args.masks_dir or Path(non_polyp_cfg.get("masks", "data/raw/NonPolyp/masks"))

    if not images_dir.exists():
        raise FileNotFoundError(f"NonPolyp görüntü klasörü bulunamadı: {images_dir}")

    masks_dir.mkdir(parents=True, exist_ok=True)
    if args.clean:
        for old in masks_dir.iterdir():
            if old.is_file():
                old.unlink()

    images = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    created = 0

    for img_path in images:
        with Image.open(img_path) as im:
            width, height = im.size
        zero_mask = np.zeros((height, width), dtype=np.uint8)
        out_path = masks_dir / f"{img_path.stem}.png"
        Image.fromarray(zero_mask, mode="L").save(out_path)
        created += 1

    print(f"Toplam NonPolyp görüntüsü : {len(images)}")
    print(f"Üretilen siyah (.png) maske: {created} -> {masks_dir}")


if __name__ == "__main__":
    main()
