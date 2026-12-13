"""Swin-UNet doğrulama seti üzerinde piksel bazlı Confusion Matrix ve akademik ısı haritası üretir."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from src.datasets.polyp_dataset import (
    PolypSegmentationDataset,
    build_stratified_splits,
    load_data_config,
)
from src.models.swin_unet import SwinUNet


def compute_pixel_metrics(tn: int, fp: int, fn: int, tp: int) -> dict[str, float]:
    eps = 1e-12
    total = tn + fp + fn + tp
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    specificity = tn / (tn + fp + eps)
    f1_score = (2.0 * precision * recall) / (precision + recall + eps)
    accuracy = (tp + tn) / (total + eps)
    dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)
    return {
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1_score": f1_score,
        "accuracy": accuracy,
        "dice": dice,
        "iou": iou,
    }


def format_metrics_report(
    tn: int,
    fp: int,
    fn: int,
    tp: int,
    metrics: dict[str, float],
    num_images: int,
    img_size: int,
    threshold: float,
    weights_path: Path,
    elapsed_sec: float,
) -> str:
    total = tn + fp + fn + tp
    lines = [
        "====================================================================",
        "  PolipSegmentasyonu — Piksel Bazlı Confusion Matrix ve Metrikler   ",
        "====================================================================",
        f"Model Ağırlığı      : {str(weights_path).replace(chr(92), '/')}",
        f"Doğrulama Görüntüsü : {num_images:,} adet ({img_size}x{img_size})",
        f"Toplam Piksel       : {total:,}",
        f"Eşik (Threshold)    : {threshold:.2f}",
        f"Değerlendirme Süresi: {elapsed_sec:.2f} sn",
        "",
        "--- Piksel Bazlı Confusion Matrix ---",
        f"{'Bileşen':<26} | {'Piksel Sayısı':>15} | {'Toplam Oran':>12}",
        "-" * 60,
        f"{'TN (Doğru Negatif / Arka Plan)':<26} | {tn:>15,} | {100.0 * tn / total:>11.4f}%",
        f"{'FP (Yanlış Pozitif)':<26} | {fp:>15,} | {100.0 * fp / total:>11.4f}%",
        f"{'FN (Yanlış Negatif)':<26} | {fn:>15,} | {100.0 * fn / total:>11.4f}%",
        f"{'TP (Doğru Pozitif / Polip)':<26} | {tp:>15,} | {100.0 * tp / total:>11.4f}%",
        "-" * 60,
        f"{'TOPLAM':<26} | {total:>15,} | {100.0:>11.4f}%",
        "",
        "--- Piksel Bazlı Değerlendirme Metrikleri ---",
        f"{'Metrik':<24} | {'Değer (0-1)':>12} | {'Yüzde (%)':>10}",
        "-" * 54,
        f"{'Precision':<24} | {metrics['precision']:>12.6f} | {metrics['precision'] * 100:>9.2f}%",
        f"{'Recall (Sensitivity)':<24} | {metrics['recall']:>12.6f} | {metrics['recall'] * 100:>9.2f}%",
        f"{'Specificity':<24} | {metrics['specificity']:>12.6f} | {metrics['specificity'] * 100:>9.2f}%",
        f"{'F1-Score':<24} | {metrics['f1_score']:>12.6f} | {metrics['f1_score'] * 100:>9.2f}%",
        f"{'Accuracy':<24} | {metrics['accuracy']:>12.6f} | {metrics['accuracy'] * 100:>9.2f}%",
        f"{'Dice (Global Piksel)':<24} | {metrics['dice']:>12.6f} | {metrics['dice'] * 100:>9.2f}%",
        f"{'IoU (Global Piksel)':<24} | {metrics['iou']:>12.6f} | {metrics['iou'] * 100:>9.2f}%",
        "-" * 54,
    ]
    return "\n".join(lines)


def plot_confusion_heatmap(
    tn: int,
    fp: int,
    fn: int,
    tp: int,
    metrics: dict[str, float],
    num_images: int,
    threshold: float,
    out_path: Path,
) -> None:
    cm_counts = np.array([[tn, fp], [fn, tp]], dtype=np.int64)
    row_sums = cm_counts.sum(axis=1, keepdims=True).astype(np.float64)
    cm_row_pct = (cm_counts / np.maximum(row_sums, 1.0)) * 100.0
    total_pixels = float(cm_counts.sum())
    cm_total_pct = (cm_counts / max(total_pixels, 1.0)) * 100.0

    cell_tags = [["TN", "FP"], ["FN", "TP"]]
    class_labels = ["Arka Plan (Polip Yok)", "Polip (Lezyon)"]

    fig, ax = plt.subplots(figsize=(8.6, 7.2), dpi=300)
    im = ax.imshow(cm_row_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Sınıf İçi (Satır) Oranı (%)", fontsize=10.5, fontweight="bold")
    cbar.ax.tick_params(labelsize=9.5)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(class_labels, fontsize=11, fontweight="bold")
    ax.set_yticklabels(class_labels, fontsize=11, fontweight="bold", rotation=90, va="center")
    ax.set_xlabel("Model Tahmini (Predicted Label)", fontsize=12, fontweight="bold", labelpad=12)
    ax.set_ylabel("Gerçek Etiket (Ground Truth)", fontsize=12, fontweight="bold", labelpad=12)

    # Hücre kenarlıkları
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="#2b3a4a", linestyle="-", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i in range(2):
        for j in range(2):
            row_pct = cm_row_pct[i, j]
            tot_pct = cm_total_pct[i, j]
            count = cm_counts[i, j]
            tag = cell_tags[i][j]
            text_color = "white" if row_pct >= 55.0 else "#102030"

            cell_text = (
                f"{tag}\n"
                f"{count:,} px\n"
                f"Satır: %{row_pct:.2f}\n"
                f"Toplam: %{tot_pct:.2f}"
            )
            ax.text(
                j,
                i,
                cell_text,
                ha="center",
                va="center",
                color=text_color,
                fontsize=11,
                fontweight="bold",
                linespacing=1.45,
            )

    ax.set_title(
        f"Swin-UNet Piksel Bazlı Confusion Matrix\n"
        f"(Doğrulama Seti: {num_images:,} Görüntü | Eşik = {threshold:.2f})",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )

    summary_line = (
        f"Precision: {metrics['precision']*100:.2f}%   |   "
        f"Recall: {metrics['recall']*100:.2f}%   |   "
        f"Specificity: {metrics['specificity']*100:.2f}%   |   "
        f"Accuracy: {metrics['accuracy']*100:.2f}%\n"
        f"F1-Score: {metrics['f1_score']*100:.2f}%   |   "
        f"Dice: {metrics['dice']*100:.2f}%   |   "
        f"IoU: {metrics['iou']*100:.2f}%"
    )
    fig.text(
        0.5,
        0.02,
        summary_line,
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="#1a2a3a",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#f0f5fa", edgecolor="#b8cce0", linewidth=1.1),
    )

    fig.tight_layout(rect=[0.0, 0.10, 1.0, 1.0])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Doğrulama seti üzerinde piksel bazlı Confusion Matrix ve metrik raporu üretir."
    )
    parser.add_argument("--train_config", type=Path, default=Path("configs/train_swin_unet.yaml"))
    parser.add_argument("--data_config", type=Path, default=Path("configs/data_polyp.yaml"))
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--out_plot", type=Path, default=Path("runs/plots/confusion_matrix.png"))
    parser.add_argument("--out_txt", type=Path, default=Path("runs/logs/confusion_metrics.txt"))
    args = parser.parse_args()

    with args.train_config.open("r", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    data_cfg_path = args.data_config
    if not data_cfg_path.exists():
        data_cfg_path = Path(train_cfg.get("paths", {}).get("data_config", "configs/data_polyp.yaml"))
    data_cfg = load_data_config(data_cfg_path)

    weights_dir = Path(train_cfg.get("paths", {}).get("weights_dir", "runs/weights"))
    weights_path = args.weights or (weights_dir / "best.pt")
    if not weights_path.exists():
        raise FileNotFoundError(f"Model ağırlığı bulunamadı: {weights_path}")

    tr_section = train_cfg.get("training", {})
    model_section = train_cfg.get("model", {})

    batch_size = args.batch_size if args.batch_size is not None else int(tr_section.get("batch_size", 4))
    num_workers = args.num_workers if args.num_workers is not None else int(tr_section.get("num_workers", 4))
    use_amp = bool(tr_section.get("amp", True))
    channels_last = bool(tr_section.get("channels_last", True))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)

    img_size = int(ckpt.get("img_size", tr_section.get("img_size", data_cfg.get("img_size", 512))))
    encoder_name = str(
        ckpt.get("encoder_name", model_section.get("encoder", "swin_tiny_patch4_window7_224"))
    )
    in_channels = int(model_section.get("in_channels", 3))
    num_classes = int(model_section.get("num_classes", 1))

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
        return_meta=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )

    model = SwinUNet(
        encoder_name=encoder_name,
        pretrained=False,
        in_channels=in_channels,
        num_classes=num_classes,
        img_size=img_size,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    if channels_last and device.type == "cuda":
        model = model.to(device, memory_format=torch.channels_last)
    else:
        model = model.to(device)
    model.eval()

    tn = fp = fn = tp = 0
    t0 = time.perf_counter()

    with torch.inference_mode():
        for images, masks in tqdm(val_loader, desc="Confusion Matrix [Val]", leave=False):
            if channels_last and device.type == "cuda":
                images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
            else:
                images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                logits = model(images)

            probs = torch.sigmoid(logits.float())
            preds_b = probs >= args.threshold
            targs_b = masks > 0.5

            tp += int(torch.logical_and(preds_b, targs_b).sum().item())
            tn += int(torch.logical_and(~preds_b, ~targs_b).sum().item())
            fp += int(torch.logical_and(preds_b, ~targs_b).sum().item())
            fn += int(torch.logical_and(~preds_b, targs_b).sum().item())

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - t0

    metrics = compute_pixel_metrics(tn=tn, fp=fp, fn=fn, tp=tp)
    report = format_metrics_report(
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        metrics=metrics,
        num_images=len(val_ds),
        img_size=img_size,
        threshold=args.threshold,
        weights_path=weights_path,
        elapsed_sec=elapsed_sec,
    )

    print("\n" + report)

    args.out_txt.parent.mkdir(parents=True, exist_ok=True)
    args.out_txt.write_text(report + "\n", encoding="utf-8")

    plot_confusion_heatmap(
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        metrics=metrics,
        num_images=len(val_ds),
        threshold=args.threshold,
        out_path=args.out_plot,
    )

    print(f"\nMetrik raporu kaydedildi : {args.out_txt}")
    print(f"Isı haritası kaydedildi  : {args.out_plot}")


if __name__ == "__main__":
    main()
