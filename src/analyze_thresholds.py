"""Doğrulama seti üzerinde tek ileri geçişte eşik değeri (0.3-0.8) duyarlılık analizi yapar."""

from __future__ import annotations

import argparse
import csv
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


DEFAULT_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def evaluate_thresholds_single_pass(
    model: torch.nn.Module,
    val_loader: DataLoader,
    thresholds: list[float],
    device: torch.device,
    use_amp: bool,
    channels_last: bool,
) -> tuple[list[dict[str, float]], int, float]:
    """Modeli tek sefer ileri besleyip tüm eşikler için piksel ve görüntü bazlı metrikleri hesaplar."""
    stats = {
        t: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "img_dice_sum": 0.0, "img_iou_sum": 0.0}
        for t in thresholds
    }
    total_images = 0
    eps_img = 1e-6
    dims = (1, 2, 3)

    t0 = time.perf_counter()
    with torch.inference_mode():
        for images, masks in tqdm(val_loader, desc="Eşik Analizi [Val]", leave=False):
            if channels_last and device.type == "cuda":
                images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
            else:
                images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                logits = model(images)

            probs = torch.sigmoid(logits.float())
            targs_b = masks > 0.5
            targs_f = targs_b.float()
            targ_sum_vec = targs_f.sum(dim=dims)
            total_images += int(masks.shape[0])

            for t in thresholds:
                preds_b = probs >= t
                preds_f = preds_b.float()

                st = stats[t]
                st["tp"] += int(torch.logical_and(preds_b, targs_b).sum().item())
                st["fp"] += int(torch.logical_and(preds_b, ~targs_b).sum().item())
                st["fn"] += int(torch.logical_and(~preds_b, targs_b).sum().item())
                st["tn"] += int(torch.logical_and(~preds_b, ~targs_b).sum().item())

                inter_vec = (preds_f * targs_f).sum(dim=dims)
                pred_sum_vec = preds_f.sum(dim=dims)
                union_vec = pred_sum_vec + targ_sum_vec - inter_vec
                st["img_dice_sum"] += float(
                    ((2.0 * inter_vec + eps_img) / (pred_sum_vec + targ_sum_vec + eps_img))
                    .sum()
                    .item()
                )
                st["img_iou_sum"] += float(
                    ((inter_vec + eps_img) / (union_vec + eps_img)).sum().item()
                )

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - t0

    eps = 1e-12
    rows: list[dict[str, float]] = []
    for t in thresholds:
        st = stats[t]
        tp, fp, fn, tn = st["tp"], st["fp"], st["fn"], st["tn"]
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        specificity = tn / (tn + fp + eps)
        f1_score = (2.0 * precision * recall) / (precision + recall + eps)
        dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
        iou = tp / (tp + fp + fn + eps)
        mean_img_dice = st["img_dice_sum"] / max(1, total_images)
        mean_img_iou = st["img_iou_sum"] / max(1, total_images)

        rows.append(
            {
                "threshold": round(float(t), 2),
                "dice": round(dice, 6),
                "iou": round(iou, 6),
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1_score": round(f1_score, 6),
                "specificity": round(specificity, 6),
                "mean_image_dice": round(mean_img_dice, 6),
                "mean_image_iou": round(mean_img_iou, 6),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )

    return rows, total_images, elapsed_sec


def save_csv(rows: list[dict[str, float]], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "threshold",
        "dice",
        "iou",
        "precision",
        "recall",
        "f1_score",
        "specificity",
        "mean_image_dice",
        "mean_image_iou",
        "tp",
        "fp",
        "fn",
        "tn",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_threshold_curves(
    rows: list[dict[str, float]], num_images: int, out_plot: Path
) -> dict[str, float]:
    thresholds = [r["threshold"] for r in rows]
    dice_vals = [r["dice"] * 100.0 for r in rows]
    iou_vals = [r["iou"] * 100.0 for r in rows]
    prec_vals = [r["precision"] * 100.0 for r in rows]
    rec_vals = [r["recall"] * 100.0 for r in rows]

    best_row = max(rows, key=lambda r: r["dice"])
    best_t = best_row["threshold"]
    best_dice_pct = best_row["dice"] * 100.0

    fig, ax = plt.subplots(figsize=(10.2, 6.2), dpi=300)

    ax.plot(
        thresholds,
        dice_vals,
        marker="o",
        linewidth=2.6,
        markersize=7.5,
        color="#1B6CA8",
        label="Dice (F1-Score)",
        zorder=4,
    )
    ax.plot(
        thresholds,
        iou_vals,
        marker="s",
        linewidth=2.3,
        markersize=7.0,
        color="#D95F02",
        label="IoU (Jaccard)",
        zorder=3,
    )
    ax.plot(
        thresholds,
        prec_vals,
        marker="^",
        linewidth=2.2,
        markersize=7.0,
        linestyle="--",
        color="#2F855A",
        label="Precision (Kesinlik)",
        zorder=3,
    )
    ax.plot(
        thresholds,
        rec_vals,
        marker="v",
        linewidth=2.2,
        markersize=7.0,
        linestyle="-.",
        color="#B83280",
        label="Recall (Duyarlılık)",
        zorder=3,
    )

    # En iyi Dice noktasını belirgin işaretle
    ax.axvline(
        best_t,
        color="#1B6CA8",
        linestyle=":",
        linewidth=1.6,
        alpha=0.75,
        zorder=2,
    )
    ax.scatter(
        [best_t],
        [best_dice_pct],
        s=220,
        marker="*",
        color="#E53E3E",
        edgecolor="white",
        linewidth=1.0,
        zorder=6,
        label=f"En İyi Dice (Eşik={best_t:.1f}: %{best_dice_pct:.2f})",
    )

    # Veri noktalarına Dice ve IoU değer etiketleri (çakışmasız konumlandırma)
    for t, d_v, i_v in zip(thresholds, dice_vals, iou_vals):
        if t <= 0.4:
            # Sol tarafta Precision eğrisi yakın olduğundan Dice etiketini hafif sağ-alta veya net kutuya al
            d_offset = (16, -15) if t == 0.3 else (0, -16)
        else:
            d_offset = (0, 9)
        ax.annotate(
            f"{d_v:.2f}%",
            (t, d_v),
            textcoords="offset points",
            xytext=d_offset,
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color="#1B6CA8",
            bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=1.0),
            zorder=5,
        )
        # IoU etiketlerini turuncu eğrinin üstündeki geniş boş alana koy (lejantla çakışmaz)
        ax.annotate(
            f"{i_v:.2f}%",
            (t, i_v),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color="#B44B00",
            zorder=5,
        )

    # En iyi eşik bilgi kutusu
    all_vals = dice_vals + iou_vals + prec_vals + rec_vals
    y_min = max(0.0, np.floor(min(all_vals) - 4.8))
    y_max = min(100.5, np.ceil(max(all_vals) + 2.5))

    info_text = (
        f"Optimum Eşik: {best_t:.1f}\n"
        f"Dice / F1 : %{best_row['dice']*100:.2f}\n"
        f"IoU       : %{best_row['iou']*100:.2f}\n"
        f"Precision : %{best_row['precision']*100:.2f}\n"
        f"Recall    : %{best_row['recall']*100:.2f}"
    )
    ax.text(
        0.02,
        0.04,
        info_text,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.9,
        fontfamily="monospace",
        color="#1A202C",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#F7FAFC", edgecolor="#A0AEC0", linewidth=1.1),
        zorder=7,
    )

    ax.set_xticks(thresholds)
    ax.set_xticklabels([f"{t:.1f}" for t in thresholds], fontsize=10.5, fontweight="bold")
    ax.set_xlim(min(thresholds) - 0.04, max(thresholds) + 0.04)
    ax.set_ylim(y_min, y_max)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_xlabel("Segmentasyon Eşik Değeri (Threshold)", fontsize=11.5, fontweight="bold", labelpad=10)
    ax.set_ylabel("Metrik Skoru (%)", fontsize=11.5, fontweight="bold", labelpad=10)
    ax.set_title(
        f"Swin-UNet Eşik Değeri (Threshold) Duyarlılık Analizi\n"
        f"(Doğrulama Seti: {num_images:,} Görüntü | Tek Geçişli Piksel Değerlendirmesi)",
        fontsize=13,
        fontweight="bold",
        pad=14,
        color="#1A202C",
    )
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="lower right",
        fontsize=9.3,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E0",
    )

    fig.tight_layout()
    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_plot, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return best_row


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Doğrulama seti üzerinde tek geçişte eşik değeri (0.3-0.8) duyarlılık analizi."
    )
    parser.add_argument("--train_config", type=Path, default=Path("configs/train_swin_unet.yaml"))
    parser.add_argument("--data_config", type=Path, default=Path("configs/data_polyp.yaml"))
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--out_csv", type=Path, default=Path("runs/logs/threshold_analysis.csv"))
    parser.add_argument("--out_plot", type=Path, default=Path("runs/plots/threshold_analysis.png"))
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

    rows, num_images, elapsed_sec = evaluate_thresholds_single_pass(
        model=model,
        val_loader=val_loader,
        thresholds=DEFAULT_THRESHOLDS,
        device=device,
        use_amp=use_amp,
        channels_last=channels_last,
    )

    save_csv(rows, args.out_csv)
    best_row = plot_threshold_curves(rows, num_images, args.out_plot)
    best_img_row = max(rows, key=lambda r: r["mean_image_dice"])

    print(
        f"\n=== Eşik Değeri (Threshold) Duyarlılık Analizi "
        f"({num_images:,} Doğrulama Görüntüsü | {elapsed_sec:.2f} sn) ==="
    )
    header = (
        f"{'Eşik':>5} | {'Dice':>8} | {'IoU':>8} | {'Precision':>9} | {'Recall':>8} | "
        f"{'F1-Score':>8} | {'Ort.Img Dice':>12} | {'Ort.Img IoU':>11}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        star = " *" if r["threshold"] == best_row["threshold"] else ""
        print(
            f"{r['threshold']:>5.1f} | {r['dice']:>8.4f} | {r['iou']:>8.4f} | "
            f"{r['precision']:>9.4f} | {r['recall']:>8.4f} | {r['f1_score']:>8.4f} | "
            f"{r['mean_image_dice']:>12.4f} | {r['mean_image_iou']:>11.4f}{star}"
        )
    print("-" * len(header))
    print(
        f"En yüksek Global Piksel Dice : Eşik = {best_row['threshold']:.1f} "
        f"(Dice={best_row['dice']:.4f}, IoU={best_row['iou']:.4f}, "
        f"Precision={best_row['precision']:.4f}, Recall={best_row['recall']:.4f})"
    )
    print(
        f"En yüksek Ort. Görüntü Dice  : Eşik = {best_img_row['threshold']:.1f} "
        f"(Mean Image Dice={best_img_row['mean_image_dice']:.4f}, "
        f"Mean Image IoU={best_img_row['mean_image_iou']:.4f})"
    )
    print(f"\nCSV raporu kaydedildi  : {args.out_csv}")
    print(f"Grafik kaydedildi      : {args.out_plot}")


if __name__ == "__main__":
    main()
