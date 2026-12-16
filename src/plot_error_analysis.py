"""Doğrulama setindeki pozitif örnekler üzerinde en iyi 4 ve en zor 4 örneğin TP/FP/FN hata analizini üretir."""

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
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from src.datasets.polyp_dataset import (
    PolypSegmentationDataset,
    SampleRecord,
    build_stratified_splits,
    build_transforms,
    load_data_config,
)
from src.models.swin_unet import SwinUNet


def build_error_map(rgb_512: np.ndarray, gt_bool: np.ndarray, pred_bool: np.ndarray) -> np.ndarray:
    """TP: Yeşil, FP: Kırmızı, FN: Mavi renk kodlu hata haritası üretir."""
    tp = np.logical_and(gt_bool, pred_bool)
    fp = np.logical_and(~gt_bool, pred_bool)
    fn = np.logical_and(gt_bool, ~pred_bool)

    # Arka planda anatomik bağlamı korumak için görüntüyü hafifçe karart
    canvas = (rgb_512.astype(np.float32) * 0.32).copy()
    canvas[tp] = np.array([46.0, 213.0, 115.0], dtype=np.float32)   # TP: Yeşil
    canvas[fp] = np.array([235.0, 59.0, 90.0], dtype=np.float32)    # FP: Kırmızı
    canvas[fn] = np.array([56.0, 149.0, 245.0], dtype=np.float32)   # FN: Mavi
    return np.clip(canvas, 0, 255).astype(np.uint8)


def evaluate_positive_samples(
    model: torch.nn.Module,
    val_samples: list[SampleRecord],
    img_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    batch_size: int,
    num_workers: int,
    threshold: float,
    device: torch.device,
    use_amp: bool,
    channels_last: bool,
) -> tuple[list[dict], float]:
    """Tüm doğrulama setindeki pozitif örnekler için bireysel Dice/IoU ve TP/FP/FN hesaplar."""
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

    eps = 1e-6
    dims = (1, 2, 3)
    records_out: list[dict] = []
    offset = 0
    total_px = float(img_size * img_size)

    t0 = time.perf_counter()
    with torch.inference_mode():
        for images, masks in tqdm(val_loader, desc="Hata Analizi [Val]", leave=False):
            bs = int(images.shape[0])
            if channels_last and device.type == "cuda":
                images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
            else:
                images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                logits = model(images)

            probs = torch.sigmoid(logits.float())
            preds_b = probs >= threshold
            targs_b = masks > 0.5

            tp_v = torch.logical_and(preds_b, targs_b).sum(dim=dims).cpu().tolist()
            fp_v = torch.logical_and(preds_b, ~targs_b).sum(dim=dims).cpu().tolist()
            fn_v = torch.logical_and(~preds_b, targs_b).sum(dim=dims).cpu().tolist()
            gt_v = targs_b.sum(dim=dims).cpu().tolist()
            pr_v = preds_b.sum(dim=dims).cpu().tolist()

            for i in range(bs):
                rec = val_samples[offset + i]
                gt_px = int(gt_v[i])
                if gt_px == 0:
                    continue  # Yalnızca pozitif (polip içeren) doğrulama örnekleri
                tp = int(tp_v[i])
                fp = int(fp_v[i])
                fn = int(fn_v[i])
                pr_px = int(pr_v[i])
                dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
                iou = (tp + eps) / (tp + fp + fn + eps)
                records_out.append(
                    {
                        "record": rec,
                        "dataset": rec.dataset_label,
                        "filename": rec.image_path.name,
                        "dice": float(dice),
                        "iou": float(iou),
                        "tp": tp,
                        "fp": fp,
                        "fn": fn,
                        "gt_pct": 100.0 * gt_px / total_px,
                        "pred_pct": 100.0 * pr_px / total_px,
                    }
                )
            offset += bs

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_sec = time.perf_counter() - t0
    return records_out, elapsed_sec


def render_error_grid(
    model: torch.nn.Module,
    best_items: list[dict],
    hard_items: list[dict],
    img_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    threshold: float,
    device: torch.device,
    use_amp: bool,
    channels_last: bool,
    out_plot: Path,
) -> None:
    transform = build_transforms(img_size=img_size, mean=mean, std=std, is_train=False)
    all_items = [("EN İYİ", item) for item in best_items] + [("EN ZOR", item) for item in hard_items]
    n_rows = len(all_items)

    fig, axes = plt.subplots(n_rows, 4, figsize=(15.0, 3.15 * n_rows), dpi=300)
    col_titles = [
        "Orijinal Görüntü",
        "Ground Truth (Gerçek Maske)",
        f"Tahmin Maskesi (Eşik={threshold:.2f})",
        "Hata Haritası (TP / FP / FN)",
    ]
    for c_idx, title in enumerate(col_titles):
        axes[0, c_idx].set_title(title, fontsize=11.5, fontweight="bold", pad=10, color="#1A202C")

    with torch.inference_mode():
        for r_idx, (group_tag, item) in enumerate(all_items):
            rec: SampleRecord = item["record"]
            with Image.open(rec.image_path) as im:
                rgb_orig = np.asarray(im.convert("RGB"))
            with Image.open(rec.mask_path) as m:
                gt_raw = np.asarray(m.convert("L"))

            rgb_512 = np.asarray(
                Image.fromarray(rgb_orig).resize((img_size, img_size), Image.BILINEAR)
            )
            gt_512 = (
                np.asarray(
                    Image.fromarray(((gt_raw > 0).astype(np.uint8)) * 255).resize(
                        (img_size, img_size), Image.NEAREST
                    )
                )
                > 0
            )

            tensor = transform(image=rgb_orig)["image"].unsqueeze(0).float()
            if channels_last and device.type == "cuda":
                tensor = tensor.to(device, memory_format=torch.channels_last)
            else:
                tensor = tensor.to(device)

            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                logits = model(tensor)
            probs = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
            pred_512 = probs >= threshold

            err_map = build_error_map(rgb_512, gt_512, pred_512)

            label_color = "#1E7E34" if group_tag == "EN İYİ" else "#C53030"
            rank_num = (r_idx + 1) if group_tag == "EN İYİ" else (r_idx - len(best_items) + 1)

            axes[r_idx, 0].imshow(rgb_512)
            axes[r_idx, 0].set_ylabel(
                f"[{group_tag} #{rank_num}]\n{item['dataset']}\nDice: {item['dice']:.4f}",
                fontsize=9.2,
                fontweight="bold",
                color=label_color,
            )
            axes[r_idx, 1].imshow(gt_512.astype(np.uint8) * 255, cmap="gray", vmin=0, vmax=255)
            axes[r_idx, 2].imshow(pred_512.astype(np.uint8) * 255, cmap="gray", vmin=0, vmax=255)
            axes[r_idx, 3].imshow(err_map)
            axes[r_idx, 3].set_xlabel(
                f"IoU: {item['iou']:.4f} | GT: %{item['gt_pct']:.2f} | Tahmin: %{item['pred_pct']:.2f}",
                fontsize=8.3,
                fontweight="bold",
                color="#2D3748",
            )

            for c in range(4):
                axes[r_idx, c].set_xticks([])
                axes[r_idx, c].set_yticks([])
                for sp in axes[r_idx, c].spines.values():
                    sp.set_edgecolor(label_color if c == 3 else "#CBD5E0")
                    sp.set_linewidth(1.6 if c == 3 else 0.8)

    legend_handles = [
        Patch(facecolor="#2ED573", edgecolor="#1A202C", label="TP — Doğru Pozitif (Yeşil)"),
        Patch(facecolor="#EB3B5A", edgecolor="#1A202C", label="FP — Yanlış Pozitif (Kırmızı)"),
        Patch(facecolor="#3895F5", edgecolor="#1A202C", label="FN — Yanlış Negatif (Mavi)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.968),
        ncol=3,
        fontsize=10.2,
        frameon=True,
        facecolor="#F7FAFC",
        edgecolor="#A0AEC0",
    )
    fig.suptitle(
        "Swin-UNet Doğrulama Seti Hata Analizi — En İyi 4 ve En Zor 4 Pozitif Örnek",
        fontsize=14.5,
        fontweight="bold",
        color="#1A202C",
        y=0.988,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.942])
    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_plot, dpi=300, bbox_inches="tight")
    plt.close(fig)


def format_report(
    all_pos: list[dict],
    best_items: list[dict],
    hard_items: list[dict],
    threshold: float,
    weights_path: Path,
    elapsed_sec: float,
) -> str:
    dices = np.array([x["dice"] for x in all_pos], dtype=np.float64)
    ious = np.array([x["iou"] for x in all_pos], dtype=np.float64)
    n_pos = len(all_pos)
    n_ge_90 = int((dices >= 0.90).sum())
    n_ge_80 = int((dices >= 0.80).sum())
    n_lt_50 = int((dices < 0.50).sum())

    lines = [
        "==================================================================================================",
        "  PolipSegmentasyonu — Doğrulama Seti Hata Analizi (En İyi 4 & En Zor 4 Pozitif Örnek)           ",
        "==================================================================================================",
        f"Model Ağırlığı          : {str(weights_path).replace(chr(92), '/')}",
        f"Eşik (Threshold)        : {threshold:.2f}",
        f"Pozitif Doğrulama Sayısı: {n_pos:,} görüntü",
        f"Değerlendirme Süresi    : {elapsed_sec:.2f} sn",
        f"Pozitif Ort. Dice / Std : {dices.mean():.4f} ± {dices.std():.4f} (Medyan: {np.median(dices):.4f})",
        f"Pozitif Ort. IoU / Std  : {ious.mean():.4f} ± {ious.std():.4f} (Medyan: {np.median(ious):.4f})",
        f"Skor Dağılımı           : Dice >= 0.90: {n_ge_90:,} (%{100.0*n_ge_90/n_pos:.1f}) | "
        f"Dice >= 0.80: {n_ge_80:,} (%{100.0*n_ge_80/n_pos:.1f}) | "
        f"Dice < 0.50: {n_lt_50:,} (%{100.0*n_lt_50/n_pos:.1f})",
        "",
        "--- En Yüksek Skorlu 4 Pozitif Örnek ---",
        f"{'Sıra':<5} | {'Veri Seti':<16} | {'Dosya Adı':<34} | {'Dice':>7} | {'IoU':>7} | {'GT %':>6} | {'Tahm %':>6}",
        "-" * 96,
    ]
    for idx, it in enumerate(best_items, start=1):
        fname = it["filename"] if len(it["filename"]) <= 34 else (it["filename"][:31] + "...")
        lines.append(
            f"#{idx:<4} | {it['dataset']:<16} | {fname:<34} | {it['dice']:>7.4f} | {it['iou']:>7.4f} | "
            f"{it['gt_pct']:>6.2f} | {it['pred_pct']:>6.2f}"
        )

    lines.extend(
        [
            "",
            "--- En Düşük Skorlu (Zor / Hatalı) 4 Pozitif Örnek ---",
            f"{'Sıra':<5} | {'Veri Seti':<16} | {'Dosya Adı':<34} | {'Dice':>7} | {'IoU':>7} | {'GT %':>6} | {'Tahm %':>6}",
            "-" * 96,
        ]
    )
    for idx, it in enumerate(hard_items, start=1):
        fname = it["filename"] if len(it["filename"]) <= 34 else (it["filename"][:31] + "...")
        lines.append(
            f"#{idx:<4} | {it['dataset']:<16} | {fname:<34} | {it['dice']:>7.4f} | {it['iou']:>7.4f} | "
            f"{it['gt_pct']:>6.2f} | {it['pred_pct']:>6.2f}"
        )
    lines.append("-" * 96)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Doğrulama seti pozitif örneklerinde en iyi 4 ve en zor 4 örnek hata analizi."
    )
    parser.add_argument("--train_config", type=Path, default=Path("configs/train_swin_unet.yaml"))
    parser.add_argument("--data_config", type=Path, default=Path("configs/data_polyp.yaml"))
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--out_plot", type=Path, default=Path("runs/plots/error_analysis.png"))
    parser.add_argument("--out_txt", type=Path, default=Path("runs/logs/error_analysis.txt"))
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

    norm_cfg = data_cfg.get("normalize", {})
    mean = tuple(norm_cfg.get("mean", [0.485, 0.456, 0.406]))
    std = tuple(norm_cfg.get("std", [0.229, 0.224, 0.225]))

    _, val_samples, _ = build_stratified_splits(data_cfg)

    model = SwinUNet(
        encoder_name=encoder_name,
        pretrained=False,
        in_channels=int(model_section.get("in_channels", 3)),
        num_classes=int(model_section.get("num_classes", 1)),
        img_size=img_size,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    if channels_last and device.type == "cuda":
        model = model.to(device, memory_format=torch.channels_last)
    else:
        model = model.to(device)
    model.eval()

    all_pos, elapsed_sec = evaluate_positive_samples(
        model=model,
        val_samples=val_samples,
        img_size=img_size,
        mean=mean,
        std=std,
        batch_size=batch_size,
        num_workers=num_workers,
        threshold=args.threshold,
        device=device,
        use_amp=use_amp,
        channels_last=channels_last,
    )

    sorted_pos = sorted(all_pos, key=lambda x: (x["dice"], x["iou"]))
    hard_items = sorted_pos[:4]
    best_items = list(reversed(sorted_pos[-4:]))

    render_error_grid(
        model=model,
        best_items=best_items,
        hard_items=hard_items,
        img_size=img_size,
        mean=mean,
        std=std,
        threshold=args.threshold,
        device=device,
        use_amp=use_amp,
        channels_last=channels_last,
        out_plot=args.out_plot,
    )

    report = format_report(
        all_pos=all_pos,
        best_items=best_items,
        hard_items=hard_items,
        threshold=args.threshold,
        weights_path=weights_path,
        elapsed_sec=elapsed_sec,
    )
    print("\n" + report)

    args.out_txt.parent.mkdir(parents=True, exist_ok=True)
    args.out_txt.write_text(report + "\n", encoding="utf-8")

    print(f"\nHata analizi raporu kaydedildi : {args.out_txt}")
    print(f"Hata analizi görseli kaydedildi: {args.out_plot}")


if __name__ == "__main__":
    main()
