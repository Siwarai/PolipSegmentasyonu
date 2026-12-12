"""EDD2020 veri setinden polip sınıfı içermeyen görüntüleri NonPolyp/images altına kopyalar."""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path
import yaml


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def load_config(config_path: Path) -> dict:
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def parse_bbox_classes(bbox_file: Path) -> set[str]:
    classes: set[str] = set()
    if not bbox_file.exists():
        return classes
    with bbox_file.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                classes.add(parts[4].strip().lower())
    return classes


def collect_polyp_mask_stems(polyp_mask_dir: Path) -> set[str]:
    stems: set[str] = set()
    if not polyp_mask_dir.exists():
        return stems
    for p in polyp_mask_dir.iterdir():
        if p.is_file():
            stem = p.stem
            if stem.lower().endswith("_polyp"):
                stem = stem[:-6]
            stems.add(stem)
    return stems


def main() -> None:
    parser = argparse.ArgumentParser(
        description="EDD2020 içinden polip içermeyen görüntüleri NonPolyp/images klasörüne kopyalar."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/data_polyp.yaml"))
    parser.add_argument("--edd_dir", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Kopyalamadan önce hedef klasördeki eski görüntüleri temizle.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    edd_dir = args.edd_dir or Path(cfg.get("edd2020_dir", "data/raw/EDD2020"))
    output_dir = args.output_dir or Path(
        cfg.get("datasets", {}).get("non_polyp", {}).get("images", "data/raw/NonPolyp/images")
    )

    orig_dir = edd_dir / "originalImages"
    bbox_dir = edd_dir / "bbox"
    polyp_mask_dir = edd_dir / "masksPerClass" / "polyp"
    class_list_file = edd_dir / "class_list.txt"

    if not orig_dir.exists():
        raise FileNotFoundError(f"EDD2020 originalImages klasörü bulunamadı: {orig_dir}")

    if class_list_file.exists():
        valid_classes = [
            c.strip() for c in class_list_file.read_text(encoding="utf-8").splitlines() if c.strip()
        ]
        print(f"EDD2020 sınıfları ({class_list_file}): {valid_classes}")

    polyp_mask_stems = collect_polyp_mask_stems(polyp_mask_dir)
    images = sorted(p for p in orig_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    bbox_polyp_stems: set[str] = set()
    non_polyp_images: list[Path] = []
    excluded_polyp_images: list[Path] = []
    unannotated_images: list[Path] = []
    non_polyp_class_counts: Counter[str] = Counter()

    for img_path in images:
        stem = img_path.stem
        bbox_classes = parse_bbox_classes(bbox_dir / f"{stem}.txt")
        has_polyp_bbox = "polyp" in bbox_classes
        has_polyp_mask = stem in polyp_mask_stems

        if has_polyp_bbox:
            bbox_polyp_stems.add(stem)

        if has_polyp_bbox or has_polyp_mask:
            excluded_polyp_images.append(img_path)
        elif not bbox_classes:
            unannotated_images.append(img_path)
        else:
            non_polyp_images.append(img_path)
            for cls in bbox_classes:
                non_polyp_class_counts[cls] += 1

    only_in_bbox = bbox_polyp_stems - polyp_mask_stems
    only_in_mask = polyp_mask_stems - bbox_polyp_stems

    output_dir.mkdir(parents=True, exist_ok=True)
    if args.clean:
        for old in output_dir.iterdir():
            if old.is_file():
                old.unlink()

    copied = 0
    for img_path in non_polyp_images:
        shutil.copy2(img_path, output_dir / img_path.name)
        copied += 1

    print(f"Toplam EDD2020 görüntüsü      : {len(images)}")
    print(f"Polip (bbox) tespit edilen    : {len(bbox_polyp_stems)}")
    print(f"Polip (mask) tespit edilen    : {len(polyp_mask_stems)}")
    print(f"Çapraz kontrol farkı          : sadece bbox={len(only_in_bbox)}, sadece mask={len(only_in_mask)}")
    print(f"Hariç tutulan polip görüntüsü : {len(excluded_polyp_images)}")
    print(f"Etiketsiz görüntü sayısı      : {len(unannotated_images)}")
    print(f"NonPolyp olarak kopyalanan    : {copied} -> {output_dir}")
    print(f"NonPolyp sınıf dağılımı       : {dict(sorted(non_polyp_class_counts.items()))}")


if __name__ == "__main__":
    main()
