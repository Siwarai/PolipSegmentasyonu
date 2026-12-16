"""Gradio arayüzüne gerek kalmadan terminalden tek görüntü veya klasör üzerinde polip segmentasyonu yapan CLI aracı."""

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

import cv2
import numpy as np
from PIL import Image
import torch

from src.datasets.polyp_dataset import build_transforms, load_data_config
from src.models.swin_unet import SwinUNet


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def render_overlay(rgb_img: np.ndarray, binary_mask: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    """Orijinal görüntü üzerine yarı saydam yeşil polip maskesi ve belirgin kontur bindirir."""
    overlay = rgb_img.astype(np.float32).copy()
    mask_u8 = (binary_mask > 0).astype(np.uint8) * 255
    mask_bool = mask_u8 > 0

    if np.any(mask_bool):
        green = np.array([35.0, 235.0, 95.0], dtype=np.float32)
        overlay[mask_bool] = overlay[mask_bool] * (1.0 - alpha) + green * alpha

    out = np.clip(overlay, 0, 255).astype(np.uint8)
    if np.any(mask_bool):
        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, (255, 255, 80), thickness=2)
    return out


def collect_inputs(input_path: Path) -> list[Path]:
    if not input_path.exists():
        raise FileNotFoundError(f"Girdi yolu bulunamadı: {input_path}")
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTS:
            raise ValueError(f"Desteklenmeyen görüntü uzantısı: {input_path.suffix}")
        return [input_path]
    images = sorted(
        p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not images:
        raise ValueError(f"Klasörde desteklenen görüntü bulunamadı: {input_path}")
    return images


def load_model_and_transform(
    weights_path: Path, data_config_path: Path, device_choice: str
) -> tuple[torch.nn.Module, object, torch.device, bool, int]:
    if not weights_path.exists():
        raise FileNotFoundError(f"Model ağırlığı bulunamadı: {weights_path}")

    if device_choice == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_choice)
    use_amp = device.type == "cuda"

    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    img_size = int(ckpt.get("img_size", 512))
    encoder_name = str(ckpt.get("encoder_name", "swin_tiny_patch4_window7_224"))

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    if data_config_path.exists():
        data_cfg = load_data_config(data_config_path)
        norm = data_cfg.get("normalize", {})
        mean = tuple(norm.get("mean", mean))
        std = tuple(norm.get("std", std))

    transform = build_transforms(img_size=img_size, mean=mean, std=std, is_train=False)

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

    # GPU ilk çıkarım ısınma adımı
    if device.type == "cuda":
        dummy = torch.zeros((1, 3, img_size, img_size), device=device).to(
            memory_format=torch.channels_last
        )
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
            _ = model(dummy)
        torch.cuda.synchronize()

    return model, transform, device, use_amp, img_size


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PolipSegmentasyonu — Tek görüntü veya klasör için terminal tabanlı (CLI) çıkarım aracı."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Analiz edilecek tek bir görüntü dosyası veya görüntü klasörü yolu.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runs/cli_predictions"),
        help="Overlay ve ikili maske çıktılarının kaydedileceği klasör (varsayılan: runs/cli_predictions).",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("runs/weights/best.pt"),
        help="Swin-UNet model ağırlık dosyası (varsayılan: runs/weights/best.pt).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Segmentasyon eşik değeri (varsayılan: 0.5).",
    )
    parser.add_argument(
        "--data_config",
        type=Path,
        default=Path("configs/data_polyp.yaml"),
        help="Normalizasyon istatistikleri için YAML yapılandırma dosyası.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Çıkarım cihazı: auto, cuda veya cpu (varsayılan: auto).",
    )
    args = parser.parse_args()

    inputs = collect_inputs(args.input)
    args.output.mkdir(parents=True, exist_ok=True)

    model, transform, device, use_amp, img_size = load_model_and_transform(
        weights_path=args.weights,
        data_config_path=args.data_config,
        device_choice=args.device,
    )

    print(
        f"Swin-UNet CLI Çıkarım | Cihaz: {device} (AMP={use_amp}) | "
        f"Boyut: {img_size}x{img_size} | Eşik: {args.threshold:.2f} | Görüntü: {len(inputs)}"
    )
    header = (
        f"{'Dosya Adı':<34} | {'Durum':<21} | {'Alan (%)':>8} | "
        f"{'Ort.Güven':>9} | {'Maks.Olas':>9} | {'Süre (ms)':>9}"
    )
    print(header)
    print("-" * len(header))

    total_ms = 0.0
    detected_count = 0

    with torch.inference_mode():
        for img_path in inputs:
            with Image.open(img_path) as im:
                rgb_orig = np.asarray(im.convert("RGB"))
            orig_h, orig_w = rgb_orig.shape[:2]

            tensor = transform(image=rgb_orig)["image"].unsqueeze(0).float()
            if device.type == "cuda":
                tensor = tensor.to(device, memory_format=torch.channels_last)
                torch.cuda.synchronize()
            else:
                tensor = tensor.to(device)

            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(tensor)
                probs_512 = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
            if device.type == "cuda":
                torch.cuda.synchronize()
            infer_ms = (time.perf_counter() - t0) * 1000.0
            total_ms += infer_ms

            probs_orig = cv2.resize(probs_512, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            binary_mask = (probs_orig >= args.threshold).astype(np.uint8) * 255
            mask_bool = binary_mask > 0

            area_pct = float(mask_bool.mean() * 100.0)
            max_prob = float(probs_orig.max())
            mean_prob = (
                float(probs_orig[mask_bool].mean()) if np.any(mask_bool) else float(probs_orig.mean())
            )
            detected = area_pct >= 0.05
            if detected:
                detected_count += 1
            status = "Polip Tespit Edildi" if detected else "Polip Tespit Edilmedi"

            overlay_rgb = render_overlay(rgb_orig, binary_mask)

            mask_out = args.output / f"{img_path.stem}_mask.png"
            overlay_out = args.output / f"{img_path.stem}_overlay.png"
            Image.fromarray(binary_mask, mode="L").save(mask_out)
            Image.fromarray(overlay_rgb).save(overlay_out)

            short_name = (
                img_path.name if len(img_path.name) <= 34 else (img_path.name[:31] + "...")
            )
            print(
                f"{short_name:<34} | {status:<21} | {area_pct:>7.2f}% | "
                f"{mean_prob:>9.4f} | {max_prob:>9.4f} | {infer_ms:>9.2f}"
            )

    print("-" * len(header))
    print(
        f"Tamamlandı: {len(inputs)} görüntü işlendi ({detected_count} polip tespit) | "
        f"Ort. süre: {total_ms / max(1, len(inputs)):.2f} ms/görüntü | Çıktı: {args.output}"
    )


if __name__ == "__main__":
    main()
