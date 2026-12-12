"""Eğitim eğrilerini ve doğrulama seti tahmin karşılaştırma görsellerini üretir."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

from src.datasets.polyp_dataset import (
    SampleRecord,
    build_stratified_splits,
    build_transforms,
    load_data_config,
)
from src.models.swin_unet import SwinUNet


def plot_training_curves(history_csv: Path, out_path: Path) -> None:
    if not history_csv.exists():
        raise FileNotFoundError(f"Eğitim geçmişi bulunamadı: {history_csv}")

    epochs: list[int] = []
    train_loss: list[float] = []
    val_loss: list[float] = []
    val_dice: list[float] = []
    val_iou: list[float] = []

    with history_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            epochs.append(int(row["epoch"]))
            train_loss.append(float(row["train_loss"]))
            val_loss.append(float(row["val_loss"]))
            val_dice.append(float(row["val_dice"]))
            val_iou.append(float(row["val_iou"]))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=180)

    # Panel 1: Loss
    axes[0].plot(epochs, train_loss, marker="o", linewidth=2.2, label="Eğitim Kaybı (Train Loss)", color="#1f77b4")
    axes[0].plot(epochs, val_loss, marker="s", linewidth=2.2, label="Doğrulama Kaybı (Val Loss)", color="#d62728")
    axes[0].set_title("BCE + Dice Kayıp Eğrisi", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_xticks(epochs)
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].legend(frameon=True)
    for x, y1, y2 in zip(epochs, train_loss, val_loss):
        axes[0].annotate(f"{y1:.3f}", (x, y1), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        axes[0].annotate(f"{y2:.3f}", (x, y2), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8)

    # Panel 2: Dice & IoU
    axes[1].plot(epochs, val_dice, marker="o", linewidth=2.2, label="Doğrulama Dice", color="#2ca02c")
    axes[1].plot(epochs, val_iou, marker="s", linewidth=2.2, label="Doğrulama IoU", color="#ff7f0e")
    axes[1].set_title("Doğrulama Dice ve IoU Eğrisi", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Skor")
    axes[1].set_xticks(epochs)
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(True, linestyle="--", alpha=0.45)
    axes[1].legend(frameon=True, loc="lower right")
    for x, y1, y2 in zip(epochs, val_dice, val_iou):
        axes[1].annotate(f"{y1:.3f}", (x, y1), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        axes[1].annotate(f"{y2:.3f}", (x, y2), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8)

    fig.suptitle("Swin-UNet Polip Segmentasyonu — Eğitim Özeti", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Eğitim grafiği kaydedildi: {out_path}")


def select_diverse_samples(val_samples: list[SampleRecord]) -> list[SampleRecord]:
    """Farklı veri setlerinden 5 polip (pozitif) + 1 polipsiz (negatif) doğrulama örneği seçer."""
    preferred_pos_datasets = [
        "Kvasir-SEG",
        "CVC-ClinicDB",
        "BKAI-NeoPolyp",
        "ETIS-Larib",
        "PolypDB",
        "CVC-ColonDB",
        "PolypGen2021",
        "CPD1K",
    ]
    preferred_neg_datasets = ["PolypGen-Negatives", "NonPolyp"]

    by_label: dict[str, list[SampleRecord]] = {}
    for rec in val_samples:
        by_label.setdefault(rec.dataset_label, []).append(rec)

    selected_pos: list[SampleRecord] = []
    for ds_name in preferred_pos_datasets:
        if len(selected_pos) >= 5:
            break
        candidates = by_label.get(ds_name, [])
        for rec in candidates:
            with Image.open(rec.mask_path) as m:
                arr = np.asarray(m.convert("L"))
            # Net görünür bir polip örneği seç
            fg_ratio = float((arr > 0).mean())
            if 0.02 <= fg_ratio <= 0.45:
                selected_pos.append(rec)
                break
        else:
            if candidates:
                selected_pos.append(candidates[0])

    selected_neg: list[SampleRecord] = []
    for ds_name in preferred_neg_datasets:
        if selected_neg:
            break
        candidates = by_label.get(ds_name, [])
        for rec in candidates:
            with Image.open(rec.mask_path) as m:
                arr = np.asarray(m.convert("L"))
            if not np.any(arr > 0):
                selected_neg.append(rec)
                break

    # Eksik kalırsa kalan doğrulama örneklerinden tamamla
    if len(selected_pos) < 5:
        for rec in val_samples:
            if rec not in selected_pos and rec.mask_type != "negative":
                selected_pos.append(rec)
                if len(selected_pos) >= 5:
                    break
    if not selected_neg:
        for rec in val_samples:
            if rec.mask_type == "negative":
                selected_neg.append(rec)
                break

    return selected_pos[:5] + selected_neg[:1]


def make_overlay(rgb_img: np.ndarray, binary_mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Tahmin edilen polip bölgesini yarı saydam yeşil bindirme + parlak kontur ile çizer."""
    overlay = rgb_img.astype(np.float32).copy()
    mask_bool = binary_mask > 0
    if np.any(mask_bool):
        green = np.array([30.0, 235.0, 90.0], dtype=np.float32)
        overlay[mask_bool] = overlay[mask_bool] * (1.0 - alpha) + green * alpha
    return np.clip(overlay, 0, 255).astype(np.uint8)


def plot_sample_predictions(
    weights_path: Path,
    data_config_path: Path,
    out_path: Path,
    threshold: float = 0.5,
) -> None:
    if not weights_path.exists():
        raise FileNotFoundError(f"Model ağırlığı bulunamadı: {weights_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    img_size = int(ckpt.get("img_size", 512))
    encoder_name = str(ckpt.get("encoder_name", "swin_tiny_patch4_window7_224"))

    data_cfg = load_data_config(data_config_path)
    norm_cfg = data_cfg.get("normalize", {})
    mean = tuple(norm_cfg.get("mean", [0.485, 0.456, 0.406]))
    std = tuple(norm_cfg.get("std", [0.229, 0.224, 0.225]))

    _, val_samples, _ = build_stratified_splits(data_cfg)
    chosen = select_diverse_samples(val_samples)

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

    transform = build_transforms(img_size=img_size, mean=mean, std=std, is_train=False)

    n_rows = len(chosen)
    fig, axes = plt.subplots(n_rows, 3, figsize=(12.5, 3.6 * n_rows), dpi=160)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "Orijinal Görüntü",
        "Gerçek Maske (Ground Truth)",
        f"Model Tahmini (Overlay, Eşik={threshold:.2f})",
    ]
    for col_idx, title in enumerate(col_titles):
        axes[0, col_idx].set_title(title, fontsize=11.5, fontweight="bold", pad=10)

    eps = 1e-6
    with torch.inference_mode():
        for row_idx, rec in enumerate(chosen):
            with Image.open(rec.image_path) as im:
                rgb_orig = np.asarray(im.convert("RGB"))
            with Image.open(rec.mask_path) as m:
                gt_raw = np.asarray(m.convert("L"))
            gt_bin = (gt_raw > 0).astype(np.uint8)

            # 512x512'ye ölçekleyip tahmin al
            rgb_512 = np.asarray(Image.fromarray(rgb_orig).resize((img_size, img_size), Image.BILINEAR))
            gt_512 = np.asarray(Image.fromarray(gt_bin * 255).resize((img_size, img_size), Image.NEAREST)) > 0

            tensor = transform(image=rgb_orig)["image"].unsqueeze(0).float()
            if device.type == "cuda":
                tensor = tensor.to(device, memory_format=torch.channels_last)
            else:
                tensor = tensor.to(device)

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(tensor)
            probs = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
            pred_512 = probs >= threshold

            inter = float(np.logical_and(pred_512, gt_512).sum())
            denom = float(pred_512.sum() + gt_512.sum())
            dice = (2.0 * inter + eps) / (denom + eps)
            area_pct = 100.0 * float(pred_512.mean())
            kind_str = "Polipsiz (Negatif)" if not np.any(gt_512) else "Polip (Pozitif)"

            overlay_img = make_overlay(rgb_512, pred_512.astype(np.uint8) * 255)

            axes[row_idx, 0].imshow(rgb_512)
            axes[row_idx, 0].set_ylabel(
                f"{rec.dataset_label}\n({kind_str})",
                fontsize=9.5,
                fontweight="bold",
            )
            axes[row_idx, 1].imshow(gt_512.astype(np.uint8) * 255, cmap="gray", vmin=0, vmax=255)
            axes[row_idx, 2].imshow(overlay_img)
            axes[row_idx, 2].set_xlabel(
                f"Dice: {dice:.4f} | Tahmini Polip Alanı: %{area_pct:.2f}",
                fontsize=9,
            )

            for c in range(3):
                axes[row_idx, c].set_xticks([])
                axes[row_idx, c].set_yticks([])

    fig.suptitle(
        "Swin-UNet Doğrulama Seti Örnek Tahminleri (5 Polip + 1 Polipsiz)",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Örnek tahmin karşılaştırması kaydedildi: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Eğitim eğrileri ve örnek tahmin görsellerini üretir.")
    parser.add_argument("--history_csv", type=Path, default=Path("runs/logs/training_history.csv"))
    parser.add_argument("--weights", type=Path, default=Path("runs/weights/best.pt"))
    parser.add_argument("--data_config", type=Path, default=Path("configs/data_polyp.yaml"))
    parser.add_argument("--out_dir", type=Path, default=Path("runs/plots"))
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    plot_training_curves(args.history_csv, args.out_dir / "training_curves.png")
    plot_sample_predictions(
        weights_path=args.weights,
        data_config_path=args.data_config,
        out_path=args.out_dir / "sample_predictions.png",
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
