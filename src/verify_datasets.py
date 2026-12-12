"""configs/data_polyp.yaml içindeki tüm veri setlerinin görüntü-maske bütünlüğünü ve disk boyutunu doğrular."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import yaml


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def scan_folder(folder: Path) -> tuple[dict[str, Path], list[str], int]:
    by_stem: dict[str, Path] = {}
    duplicates: list[str] = []
    total_bytes = 0
    if not folder.exists():
        return by_stem, duplicates, total_bytes
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            total_bytes += p.stat().st_size
            if p.stem in by_stem:
                duplicates.append(p.stem)
            else:
                by_stem[p.stem] = p
    return by_stem, duplicates, total_bytes


def folder_size_bytes(folder: Path) -> int:
    if not folder.exists():
        return 0
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def check_pair(args: tuple[str, Path, Path]) -> tuple[str, bool, bool, str | None, bool | None]:
    stem, img_path, mask_path = args
    img_ok = True
    mask_ok = True
    img_size = None
    mask_size = None
    has_fg = None

    try:
        with Image.open(img_path) as im:
            im.load()
            img_size = im.size
    except Exception:
        img_ok = False

    try:
        with Image.open(mask_path) as m:
            m.load()
            mask_size = m.size
            has_fg = bool(np.any(np.asarray(m) > 0))
    except Exception:
        mask_ok = False

    size_err = None
    if img_size is not None and mask_size is not None and img_size != mask_size:
        size_err = f"{stem} (img={img_size}, mask={mask_size})"

    return stem, img_ok, mask_ok, size_err, has_fg


def verify_dataset(
    name: str, images_dir: Path, masks_dir: Path, mask_type: str, workers: int = 8
) -> dict:
    img_map, img_dups, img_bytes = scan_folder(images_dir)
    mask_map, mask_dups, mask_bytes = scan_folder(masks_dir)

    img_stems = set(img_map.keys())
    mask_stems = set(mask_map.keys())
    matched_stems = sorted(img_stems & mask_stems)
    missing_masks = sorted(img_stems - mask_stems)
    missing_images = sorted(mask_stems - img_stems)

    corrupt_images: list[str] = []
    corrupt_masks: list[str] = []
    size_mismatches: list[str] = []
    pos_masks = 0
    zero_masks = 0

    tasks = [(stem, img_map[stem], mask_map[stem]) for stem in matched_stems]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for stem, img_ok, mask_ok, size_err, has_fg in ex.map(check_pair, tasks, chunksize=32):
            if not img_ok:
                corrupt_images.append(img_map[stem].name)
            if not mask_ok:
                corrupt_masks.append(mask_map[stem].name)
            if size_err is not None:
                size_mismatches.append(size_err)
            if has_fg is True:
                pos_masks += 1
            elif has_fg is False:
                zero_masks += 1

    return {
        "name": name,
        "mask_type": mask_type,
        "images": len(img_map),
        "masks": len(mask_map),
        "matched": len(matched_stems),
        "pos_masks": pos_masks,
        "zero_masks": zero_masks,
        "size_mb": (img_bytes + mask_bytes) / (1024 * 1024),
        "missing_masks": missing_masks,
        "missing_images": missing_images,
        "img_dups": img_dups,
        "mask_dups": mask_dups,
        "corrupt_images": corrupt_images,
        "corrupt_masks": corrupt_masks,
        "size_mismatches": size_mismatches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Veri seti görüntü-maske bütünlük doğrulaması.")
    parser.add_argument("--config", type=Path, default=Path("configs/data_polyp.yaml"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ds_cfg = cfg["datasets"]
    results = []
    for key, info in ds_cfg.items():
        label = info.get("label", key)
        mask_type = info.get(
            "mask_type", "negative" if info.get("is_negative", key == "non_polyp") else "positive"
        )
        results.append(
            verify_dataset(
                label, Path(info["images"]), Path(info["masks"]), mask_type, workers=args.workers
            )
        )

    header = (
        f"{'Veri Seti':<19} | {'Görüntü':>7} | {'Maske':>7} | {'Eşleşen':>7} | "
        f"{'Eksik':>5} | {'Bozuk':>5} | {'Boyut Uyumsuz':>13} | {'Boyut (MB)':>10} | {'Poz / Sıfır Maske'}"
    )
    print(header)
    print("-" * len(header))

    total_img = total_mask = total_matched = total_pos = total_zero = 0
    total_mb = 0.0
    has_error = False

    for r in results:
        missing = len(r["missing_masks"]) + len(r["missing_images"])
        corrupt = len(r["corrupt_images"]) + len(r["corrupt_masks"])
        dups = len(r["img_dups"]) + len(r["mask_dups"])
        size_err = len(r["size_mismatches"])

        if r["mask_type"] == "negative" and r["pos_masks"] > 0:
            has_error = True
        if missing or corrupt or dups or size_err:
            has_error = True

        total_img += r["images"]
        total_mask += r["masks"]
        total_matched += r["matched"]
        total_pos += r["pos_masks"]
        total_zero += r["zero_masks"]
        total_mb += r["size_mb"]

        content_msg = f"{r['pos_masks']} poz / {r['zero_masks']} sıfır"
        print(
            f"{r['name']:<19} | {r['images']:>7} | {r['masks']:>7} | {r['matched']:>7} | "
            f"{missing:>5} | {corrupt:>5} | {size_err:>13} | {r['size_mb']:>10.2f} | {content_msg}"
        )

    print("-" * len(header))
    print(
        f"{'EĞİTİM HAVUZU':<19} | {total_img:>7} | {total_mask:>7} | {total_matched:>7} | "
        f"{'':>5} | {'':>5} | {'':>13} | {total_mb:>10.2f} | {total_pos} poz / {total_zero} sıfır"
    )

    raw_total_mb = folder_size_bytes(Path("data/raw")) / (1024 * 1024)
    edd_archive_mb = folder_size_bytes(Path(cfg.get("edd2020_dir", "data/raw/EDD2020"))) / (
        1024 * 1024
    )
    print(f"\nEğitim havuzu boyutu          : {total_mb:.2f} MB ({total_mb / 1024:.2f} GB)")
    print(f"Ham EDD2020 arşivi boyutu     : {edd_archive_mb:.2f} MB ({edd_archive_mb / 1024:.2f} GB)")
    print(f"Toplam data/raw/ disk boyutu  : {raw_total_mb:.2f} MB ({raw_total_mb / 1024:.2f} GB)")

    if has_error:
        print("\nUYARI: Bazı sorunlar tespit edildi!")
        for r in results:
            for key in (
                "missing_masks",
                "missing_images",
                "img_dups",
                "mask_dups",
                "corrupt_images",
                "corrupt_masks",
                "size_mismatches",
            ):
                if r[key]:
                    print(f"  [{r['name']}] {key}: {r[key][:10]}")
            if r["mask_type"] == "negative" and r["pos_masks"] > 0:
                print(f"  [{r['name']}] negatif sette pozitif maske var: {r['pos_masks']}")
        sys.exit(1)
    else:
        print("\nDOĞRULAMA BAŞARILI: Tüm görüntü-maske çiftleri eksiksiz, okunabilir ve boyut uyumlu.")


if __name__ == "__main__":
    main()
