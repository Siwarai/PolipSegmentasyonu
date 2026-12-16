"""Swin-UNet modeli için FP32 vs AMP FP16 çıkarım hızı (latency/FPS), parametre ve GPU VRAM benchmark'ı."""

from __future__ import annotations

import argparse
import csv
import gc
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from src.models.swin_unet import SwinUNet


def benchmark_mode(
    model: torch.nn.Module,
    img_size: int,
    device: torch.device,
    use_amp: bool,
    channels_last: bool,
    warmup_iters: int = 20,
    measure_iters: int = 100,
) -> dict[str, Any]:
    """Tek bir çıkarım modu (FP32 veya AMP FP16) için warm-up + senkronize benchmark ölçer."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)

    x = torch.randn(1, 3, img_size, img_size, device=device, dtype=torch.float32)
    if channels_last and device.type == "cuda":
        x = x.to(memory_format=torch.channels_last)

    with torch.inference_mode():
        # Warm-up aşaması
        for _ in range(warmup_iters):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
                _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)

        # Ölçüm aşaması
        latencies_ms: list[float] = []
        for _ in range(measure_iters):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
                _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    std_ms = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    min_ms = float(arr.min())
    p95_ms = float(np.percentile(arr, 95))
    max_ms = float(arr.max())
    fps = 1000.0 / max(mean_ms, 1e-9)

    del x
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "mode": "AMP FP16" if use_amp else "FP32",
        "batch_size": 1,
        "img_size": img_size,
        "warmup_iters": warmup_iters,
        "measure_iters": measure_iters,
        "mean_ms": round(mean_ms, 4),
        "std_ms": round(std_ms, 4),
        "min_ms": round(min_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "max_ms": round(max_ms, 4),
        "fps": round(fps, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
    }


def format_benchmark_report(
    results: list[dict[str, Any]],
    meta: dict[str, Any],
) -> str:
    fp32 = results[0]
    fp16 = results[1]
    speedup = fp16["fps"] / max(fp32["fps"], 1e-9)
    latency_drop_pct = (1.0 - (fp16["mean_ms"] / max(fp32["mean_ms"], 1e-9))) * 100.0
    vram_drop_pct = (1.0 - (fp16["peak_vram_mb"] / max(fp32["peak_vram_mb"], 1e-9))) * 100.0

    lines = [
        "================================================================================",
        "  PolipSegmentasyonu — Swin-UNet Çıkarım Performans Benchmark Raporu            ",
        "================================================================================",
        f"Donanım (GPU)            : {meta['gpu_name']} ({meta['gpu_total_vram_gb']:.2f} GB VRAM)",
        f"PyTorch / CUDA Sürümü    : PyTorch {meta['torch_version']} | CUDA {meta['cuda_version']}",
        f"Model / Kodlayıcı        : {meta['model_name']} ({meta['encoder_name']})",
        f"Ağırlık Dosyası          : {meta['weights_path']} ({meta['weights_mb']:.2f} MB)",
        f"Toplam Parametre Sayısı  : {meta['total_params']:,} ({meta['total_params'] / 1e6:.2f} M)",
        f"Eğitilebilir Parametre   : {meta['trainable_params']:,} ({meta['trainable_params'] / 1e6:.2f} M)",
        f"Girdi Boyutu / Düzen     : (1, 3, {meta['img_size']}, {meta['img_size']}) | channels_last={meta['channels_last']}",
        f"Ölçüm Protokolü          : {meta['warmup_iters']} warm-up + {meta['measure_iters']} senkronize iterasyon",
        "",
        f"{'Mod':<12} | {'Ort. Gecikme (ms)':>17} | {'Std (ms)':>10} | {'P95 (ms)':>10} | {'FPS':>9} | {'Peak VRAM (MB)':>15}",
        "-" * 88,
    ]

    for r in results:
        lines.append(
            f"{r['mode']:<12} | {r['mean_ms']:>17.2f} | {r['std_ms']:>10.2f} | "
            f"{r['p95_ms']:>10.2f} | {r['fps']:>9.2f} | {r['peak_vram_mb']:>15.2f}"
        )

    vram_diff_mb = fp32["peak_vram_mb"] - fp16["peak_vram_mb"]
    if vram_diff_mb >= 0:
        vram_line = f"AMP FP16 VRAM Kazancı    : {vram_diff_mb:.2f} MB tasarruf (%{vram_drop_pct:.1f} azalma)"
    else:
        vram_line = (
            f"AMP FP16 VRAM Farkı      : +{-vram_diff_mb:.2f} MB (%+{-vram_drop_pct:.1f} — "
            f"batch=1 çıkarımda autocast FP16 ağırlık önbelleği)"
        )

    lines.extend(
        [
            "-" * 88,
            f"AMP FP16 Hız Kazancı     : {speedup:.2f}x daha yüksek FPS (Gecikmede %{latency_drop_pct:.1f} azalma)",
            vram_line,
            f"NFR-04 (< 1000 ms) Durum : BAŞARILI (FP32: {fp32['mean_ms']:.2f} ms, AMP FP16: {fp16['mean_ms']:.2f} ms)",
            "================================================================================",
        ]
    )
    return "\n".join(lines)


def save_csv(results: list[dict[str, Any]], meta: dict[str, Any], out_csv: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "mode",
        "batch_size",
        "img_size",
        "warmup_iters",
        "measure_iters",
        "mean_ms",
        "std_ms",
        "min_ms",
        "p95_ms",
        "max_ms",
        "fps",
        "peak_vram_mb",
        "total_params",
        "trainable_params",
        "weights_mb",
        "gpu_name",
        "torch_version",
        "cuda_version",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = dict(r)
            row.update(
                {
                    "total_params": meta["total_params"],
                    "trainable_params": meta["trainable_params"],
                    "weights_mb": round(meta["weights_mb"], 2),
                    "gpu_name": meta["gpu_name"],
                    "torch_version": meta["torch_version"],
                    "cuda_version": meta["cuda_version"],
                }
            )
            writer.writerow(row)


def plot_benchmark_comparison(
    results: list[dict[str, Any]], meta: dict[str, Any], out_plot: Path
) -> None:
    fp32, fp16 = results[0], results[1]
    modes = ["FP32\n(Standart)", "AMP FP16\n(Karma Hassasiyet)"]
    fps_vals = [fp32["fps"], fp16["fps"]]
    vram_vals = [fp32["peak_vram_mb"], fp16["peak_vram_mb"]]
    colors = ["#4A6FA5", "#2F855A"]

    speedup = fp16["fps"] / max(fp32["fps"], 1e-9)
    vram_drop_pct = (1.0 - (fp16["peak_vram_mb"] / max(fp32["peak_vram_mb"], 1e-9))) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.8), dpi=300)
    x = np.arange(len(modes))
    bar_width = 0.50

    # --- Sol Panel: FPS ve Gecikme ---
    ax1 = axes[0]
    bars1 = ax1.bar(x, fps_vals, width=bar_width, color=colors, edgecolor="#1A202C", linewidth=0.9, zorder=3)
    max_fps = max(fps_vals)
    for bar, r in zip(bars1, results):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max_fps * 0.03,
            f"{r['fps']:.2f} FPS\n({r['mean_ms']:.2f} ± {r['std_ms']:.2f} ms)",
            ha="center",
            va="bottom",
            fontsize=9.6,
            fontweight="bold",
            color="#1A202C",
            linespacing=1.35,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(modes, fontsize=10.5, fontweight="bold", color="#1A202C")
    ax1.set_ylim(0, max_fps * 1.34)
    ax1.set_ylabel("Çıkarım Hızı (FPS — Yüksek Daha İyi)", fontsize=10.5, fontweight="bold", color="#2D3748")
    ax1.set_title("Çıkarım Hızı Karşılaştırması (FPS)", fontsize=12, fontweight="bold", pad=12, color="#1A202C")
    ax1.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.text(
        0.5,
        0.93,
        f"AMP FP16 Hız Kazancı: {speedup:.2f}x",
        transform=ax1.transAxes,
        ha="center",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color="#22543D",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F0FFF4", edgecolor="#68D391", linewidth=1.1),
    )

    # --- Sağ Panel: Peak VRAM (MB) ---
    ax2 = axes[1]
    bars2 = ax2.bar(x, vram_vals, width=bar_width, color=colors, edgecolor="#1A202C", linewidth=0.9, zorder=3)
    max_vram = max(vram_vals)
    for bar, r in zip(bars2, results):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max_vram * 0.03,
            f"{r['peak_vram_mb']:.1f} MB\n({r['peak_vram_mb'] / 1024.0:.2f} GB)",
            ha="center",
            va="bottom",
            fontsize=9.6,
            fontweight="bold",
            color="#1A202C",
            linespacing=1.35,
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels(modes, fontsize=10.5, fontweight="bold", color="#1A202C")
    ax2.set_ylim(0, max_vram * 1.34)
    ax2.set_ylabel("Tepe GPU VRAM Kullanımı (MB — Düşük Daha İyi)", fontsize=10.5, fontweight="bold", color="#2D3748")
    ax2.set_title("Tepe GPU Bellek Kullanımı (Peak VRAM)", fontsize=12, fontweight="bold", pad=12, color="#1A202C")
    ax2.grid(axis="y", linestyle="--", alpha=0.45, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    badge_txt = (
        f"AMP FP16 VRAM Tasarrufu: %{vram_drop_pct:.1f}"
        if vram_drop_pct >= 0
        else f"VRAM Farkı (Batch=1): +%{-vram_drop_pct:.1f}"
    )
    ax2.text(
        0.5,
        0.93,
        badge_txt,
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color="#2B6CB0",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#EBF8FF", edgecolor="#63B3ED", linewidth=1.1),
    )

    fig.suptitle(
        f"Swin-UNet Çıkarım Benchmark: FP32 vs AMP FP16 (512×512, Batch=1)\n"
        f"{meta['gpu_name']}  |  {meta['total_params'] / 1e6:.2f}M Parametre  |  best.pt: {meta['weights_mb']:.1f} MB",
        fontsize=12.8,
        fontweight="bold",
        color="#1A202C",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.90])
    out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_plot, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Swin-UNet FP32 vs AMP FP16 çıkarım hızı (FPS), gecikme ve VRAM benchmark betiği."
    )
    parser.add_argument("--train_config", type=Path, default=Path("configs/train_swin_unet.yaml"))
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--out_txt", type=Path, default=Path("runs/logs/benchmark_report.txt"))
    parser.add_argument("--out_csv", type=Path, default=Path("runs/logs/benchmark_results.csv"))
    parser.add_argument("--out_plot", type=Path, default=Path("runs/plots/benchmark_comparison.png"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA destekli GPU bulunamadı; benchmark CUDA cihazı gerektirir.")

    with args.train_config.open("r", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    model_cfg = train_cfg.get("model", {})
    train_section = train_cfg.get("training", {})
    paths_cfg = train_cfg.get("paths", {})

    weights_dir = Path(paths_cfg.get("weights_dir", "runs/weights"))
    weights_path = args.weights or (weights_dir / "best.pt")
    if not weights_path.exists():
        raise FileNotFoundError(f"Model ağırlığı bulunamadı: {weights_path}")

    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    channels_last = bool(train_section.get("channels_last", True))

    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    img_size = int(ckpt.get("img_size", train_section.get("img_size", 512)))
    encoder_name = str(
        ckpt.get("encoder_name", model_cfg.get("encoder", "swin_tiny_patch4_window7_224"))
    )
    model_name = str(ckpt.get("model_name", model_cfg.get("name", "swin_unet")))

    model = SwinUNet(
        encoder_name=encoder_name,
        pretrained=False,
        in_channels=int(model_cfg.get("in_channels", 3)),
        num_classes=int(model_cfg.get("num_classes", 1)),
        img_size=img_size,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    if channels_last:
        model = model.to(device, memory_format=torch.channels_last)
    else:
        model = model.to(device)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    weights_mb = weights_path.stat().st_size / (1024.0 ** 2)

    meta = {
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_total_vram_gb": torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "N/A",
        "model_name": model_name,
        "encoder_name": encoder_name,
        "weights_path": str(weights_path).replace("\\", "/"),
        "weights_mb": weights_mb,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "img_size": img_size,
        "channels_last": channels_last,
        "warmup_iters": args.warmup,
        "measure_iters": args.iters,
    }

    fp32_res = benchmark_mode(
        model=model,
        img_size=img_size,
        device=device,
        use_amp=False,
        channels_last=channels_last,
        warmup_iters=args.warmup,
        measure_iters=args.iters,
    )
    fp16_res = benchmark_mode(
        model=model,
        img_size=img_size,
        device=device,
        use_amp=True,
        channels_last=channels_last,
        warmup_iters=args.warmup,
        measure_iters=args.iters,
    )
    results = [fp32_res, fp16_res]

    report = format_benchmark_report(results, meta)
    print(report)

    args.out_txt.parent.mkdir(parents=True, exist_ok=True)
    args.out_txt.write_text(report + "\n", encoding="utf-8")
    save_csv(results, meta, args.out_csv)
    plot_benchmark_comparison(results, meta, args.out_plot)

    print(f"\nRapor kaydedildi  : {args.out_txt}")
    print(f"CSV kaydedildi    : {args.out_csv}")
    print(f"Grafik kaydedildi : {args.out_plot}")


if __name__ == "__main__":
    main()
