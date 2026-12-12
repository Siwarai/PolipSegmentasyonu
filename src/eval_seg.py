"""Eğitilen Swin-UNet ağırlığını doğrulama kümesi üzerinde genel ve veri seti bazlı Dice/IoU ile değerlendirir."""

from __future__ import annotations

import argparse
from collections import defaultdict
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.polyp_dataset import (
    PolypSegmentationDataset,
    build_stratified_splits,
    load_data_config,
)
from src.models.swin_unet import SwinUNet


def main() -> None:
    parser = argparse.ArgumentParser(description="Swin-UNet doğrulama değerlendirme betiği.")
    parser.add_argument("--weights", type=Path, default=Path("runs/weights/best.pt"))
    parser.add_argument("--data_config", type=Path, default=Path("configs/data_polyp.yaml"))
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(f"Model ağırlığı bulunamadı: {args.weights}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)

    img_size = int(ckpt.get("img_size", 512))
    encoder_name = str(ckpt.get("encoder_name", "swin_tiny_patch4_window7_224"))

    data_cfg = load_data_config(args.data_config)
    norm_cfg = data_cfg.get("normalize", {})
    mean = tuple(norm_cfg.get("mean", [0.485, 0.456, 0.406]))
    std = tuple(norm_cfg.get("std", [0.229, 0.224, 0.225]))

    _, val_samples, _ = build_stratified_splits(data_cfg)
    val_ds = PolypSegmentationDataset(
        val_samples,
        img_size=img_size,
        mean=mean,
        std=std,
        is_train=False,
        return_meta=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = SwinUNet(
        encoder_name=encoder_name,
        pretrained=False,
        in_channels=3,
        num_classes=1,
        img_size=img_size,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    if device.type == "cuda":
        model = model.to(device, memory_format=torch.channels_last)
    else:
        model = model.to(device)
    model.eval()

    eps = 1e-6
    per_ds: dict[str, dict[str, float]] = defaultdict(
        lambda: {"count": 0, "dice_sum": 0.0, "iou_sum": 0.0}
    )
    total_count = 0
    total_dice = 0.0
    total_iou = 0.0
    pos_count = 0
    pos_dice = 0.0
    pos_iou = 0.0
    neg_count = 0
    neg_exact_zero = 0

    t0 = time.perf_counter()
    with torch.inference_mode():
        for images, masks, metas in tqdm(val_loader, desc="Değerlendirme [Val]", leave=False):
            if device.type == "cuda":
                images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
            else:
                images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(images)

            probs = torch.sigmoid(logits.float())
            preds = (probs >= args.threshold).float()
            targets = masks.float()

            dims = (1, 2, 3)
            inter = (preds * targets).sum(dim=dims)
            pred_sum = preds.sum(dim=dims)
            targ_sum = targets.sum(dim=dims)
            union = pred_sum + targ_sum - inter

            dice_vec = ((2.0 * inter + eps) / (pred_sum + targ_sum + eps)).cpu().tolist()
            iou_vec = ((inter + eps) / (union + eps)).cpu().tolist()
            targ_sums = targ_sum.cpu().tolist()
            pred_sums = pred_sum.cpu().tolist()
            labels = metas["dataset_label"]

            for d_val, i_val, ts, ps, ds_label in zip(
                dice_vec, iou_vec, targ_sums, pred_sums, labels
            ):
                total_count += 1
                total_dice += d_val
                total_iou += i_val

                per_ds[ds_label]["count"] += 1
                per_ds[ds_label]["dice_sum"] += d_val
                per_ds[ds_label]["iou_sum"] += i_val

                if ts > 0.0:
                    pos_count += 1
                    pos_dice += d_val
                    pos_iou += i_val
                else:
                    neg_count += 1
                    if ps == 0.0:
                        neg_exact_zero += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - t0
    ms_per_img = (elapsed_sec / max(1, total_count)) * 1000.0

    print(f"\n=== Değerlendirme Raporu (Eşik={args.threshold:.2f}, Ağırlık={args.weights}) ===")
    print(f"{'Veri Seti':<20} | {'Örnek':>6} | {'Dice':>8} | {'IoU':>8}")
    print("-" * 52)
    for ds_label in sorted(per_ds.keys()):
        st = per_ds[ds_label]
        c = int(st["count"])
        print(
            f"{ds_label:<20} | {c:>6} | {st['dice_sum']/c:>8.4f} | {st['iou_sum']/c:>8.4f}"
        )
    print("-" * 52)
    print(
        f"{'GENEL ORTALAMA':<20} | {total_count:>6} | "
        f"{total_dice/max(1,total_count):>8.4f} | {total_iou/max(1,total_count):>8.4f}"
    )
    if pos_count > 0:
        print(
            f"Pozitif kareler ({pos_count})  : "
            f"Dice={pos_dice/pos_count:.4f} | IoU={pos_iou/pos_count:.4f}"
        )
    if neg_count > 0:
        print(
            f"Negatif kareler ({neg_count})  : "
            f"Tam doğru negatif (0 piksel) oranı={100.0*neg_exact_zero/neg_count:.2f}%"
        )
    print(f"Ortalama çıkarım süresi : {ms_per_img:.2f} ms/görüntü (Toplam {elapsed_sec:.2f} sn)")


if __name__ == "__main__":
    main()
