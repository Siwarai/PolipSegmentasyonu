"""Swin-UNet polip segmentasyonu eğitim betiği (AMP FP16, channels_last, OOM koruması, SQLite kaydı)."""

from __future__ import annotations

import argparse
import csv
import gc
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from src.datasets.polyp_dataset import (
    PolypSegmentationDataset,
    build_stratified_splits,
    load_data_config,
)
from src.db_manager import init_db, log_training_run
from src.models.swin_unet import SwinUNet


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


class BCEDiceLoss(nn.Module):
    """FP16 altında sayısal kararlılık için float32 hesaplanan BCE + per-image Soft Dice Loss."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5, smooth: float = 1.0) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        targets_f = targets.float()
        bce_loss = self.bce(logits_f, targets_f)

        probs = torch.sigmoid(logits_f)
        dims = (1, 2, 3)
        intersection = (probs * targets_f).sum(dim=dims)
        denom = probs.sum(dim=dims) + targets_f.sum(dim=dims)
        dice_score = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        dice_loss = 1.0 - dice_score.mean()

        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


@torch.no_grad()
def compute_batch_metrics(
    logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, eps: float = 1e-6
) -> tuple[float, float, int]:
    """Görüntü başına (per-image) ikili Dice ve IoU toplamlarını döndürür."""
    probs = torch.sigmoid(logits.float())
    preds = (probs >= threshold).float()
    targets_f = targets.float()

    dims = (1, 2, 3)
    inter = (preds * targets_f).sum(dim=dims)
    pred_sum = preds.sum(dim=dims)
    targ_sum = targets_f.sum(dim=dims)
    union = pred_sum + targ_sum - inter

    dice = (2.0 * inter + eps) / (pred_sum + targ_sum + eps)
    iou = (inter + eps) / (union + eps)
    return float(dice.sum().item()), float(iou.sum().item()), int(targets.shape[0])


def build_dataloaders(
    train_samples,
    val_samples,
    img_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader]:
    train_ds = PolypSegmentationDataset(
        train_samples, img_size=img_size, mean=mean, std=std, is_train=True
    )
    val_ds = PolypSegmentationDataset(
        val_samples, img_size=img_size, mean=mean, std=std, is_train=False
    )
    pin = torch.cuda.is_available()
    persistent = num_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        drop_last=True,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        drop_last=False,
        persistent_workers=persistent,
    )
    return train_loader, val_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    channels_last: bool,
    grad_accum: int,
    epoch: int,
    total_epochs: int,
) -> float:
    model.train()
    running_loss = 0.0
    total_samples = 0
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(
        enumerate(loader, start=1),
        total=len(loader),
        desc=f"Epoch {epoch}/{total_epochs} [Train]",
        leave=False,
        mininterval=1.0,
    )
    num_batches = len(loader)
    for step, (images, masks) in pbar:
        if channels_last and device.type == "cuda":
            images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
        else:
            images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, masks)
            loss_scaled = loss / grad_accum

        scaler.scale(loss_scaled).backward()

        if step % grad_accum == 0 or step == num_batches:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        bs = images.shape[0]
        running_loss += float(loss.item()) * bs
        total_samples += bs
        pbar.set_postfix(loss=f"{running_loss / max(1, total_samples):.4f}")

    return running_loss / max(1, total_samples)


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    channels_last: bool,
    epoch: int,
    total_epochs: int,
) -> tuple[float, float, float]:
    model.eval()
    running_loss = 0.0
    dice_sum = 0.0
    iou_sum = 0.0
    total_samples = 0

    pbar = tqdm(
        loader,
        total=len(loader),
        desc=f"Epoch {epoch}/{total_epochs} [Val]",
        leave=False,
        mininterval=1.0,
    )
    for images, masks in pbar:
        if channels_last and device.type == "cuda":
            images = images.to(device, memory_format=torch.channels_last, non_blocking=True)
        else:
            images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, masks)

        bs = images.shape[0]
        running_loss += float(loss.item()) * bs
        b_dice, b_iou, b_n = compute_batch_metrics(logits, masks)
        dice_sum += b_dice
        iou_sum += b_iou
        total_samples += b_n

    n = max(1, total_samples)
    return running_loss / n, dice_sum / n, iou_sum / n


def run_training_session(
    cfg: dict[str, Any],
    data_cfg: dict[str, Any],
    train_samples,
    val_samples,
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    weight_decay: float,
    early_stop_patience: int,
    num_workers: int,
    pretrained: bool,
    device: torch.device,
) -> dict[str, Any]:
    seed = int(cfg.get("seed", data_cfg.get("seed", 42)))
    seed_everything(seed)

    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})
    paths_cfg = cfg.get("paths", {})

    img_size = int(train_cfg.get("img_size", data_cfg.get("img_size", 512)))
    use_amp = bool(train_cfg.get("amp", True))
    channels_last = bool(train_cfg.get("channels_last", True))
    norm_cfg = data_cfg.get("normalize", {})
    mean = tuple(norm_cfg.get("mean", [0.485, 0.456, 0.406]))
    std = tuple(norm_cfg.get("std", [0.229, 0.224, 0.225]))

    weights_dir = Path(paths_cfg.get("weights_dir", "runs/weights"))
    logs_dir = Path(paths_cfg.get("logs_dir", "runs/logs"))
    db_path = Path(paths_cfg.get("database_path", "database/polip_kayitlari.db"))
    weights_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = build_dataloaders(
        train_samples=train_samples,
        val_samples=val_samples,
        img_size=img_size,
        mean=mean,
        std=std,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    model = SwinUNet(
        encoder_name=str(model_cfg.get("encoder", "swin_tiny_patch4_window7_224")),
        pretrained=pretrained,
        in_channels=int(model_cfg.get("in_channels", 3)),
        num_classes=int(model_cfg.get("num_classes", 1)),
        img_size=img_size,
    )
    if channels_last and device.type == "cuda":
        model = model.to(device, memory_format=torch.channels_last)
    else:
        model = model.to(device)

    criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5, smooth=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")

    best_val_dice = -1.0
    best_val_iou = 0.0
    no_improve_epochs = 0
    best_path = weights_dir / "best.pt"
    last_path = weights_dir / "last.pt"
    history: list[dict[str, Any]] = []

    print(
        f"\nEğitim Başlıyor | Model: {model_cfg.get('name', 'swin_unet')} "
        f"({model_cfg.get('encoder', 'swin_tiny_patch4_window7_224')}) | "
        f"Cihaz: {device} | img_size={img_size} | epochs={epochs} | "
        f"batch_size={batch_size} | grad_accum={grad_accum} (efektif={batch_size * grad_accum}) | "
        f"AMP={use_amp} | channels_last={channels_last}"
    )

    completed_epochs = 0
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            channels_last=channels_last,
            grad_accum=grad_accum,
            epoch=epoch,
            total_epochs=epochs,
        )
        val_loss, val_dice, val_iou = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            channels_last=channels_last,
            epoch=epoch,
            total_epochs=epochs,
        )
        scheduler.step()
        completed_epochs = epoch

        elapsed_min = (time.perf_counter() - t0) / 60.0
        peak_gb = (
            torch.cuda.max_memory_allocated(device) / (1024**3)
            if device.type == "cuda"
            else 0.0
        )
        current_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_dice": round(val_dice, 6),
            "val_iou": round(val_iou, 6),
            "lr": current_lr,
            "epoch_min": round(elapsed_min, 3),
            "peak_mem_gb": round(peak_gb, 3),
        }
        history.append(row)

        improved = val_dice > best_val_dice
        if improved:
            best_val_dice = val_dice
            best_val_iou = val_iou
            no_improve_epochs = 0
            ckpt = {
                "epoch": epoch,
                "model_name": str(model_cfg.get("name", "swin_unet")),
                "encoder_name": str(model_cfg.get("encoder", "swin_tiny_patch4_window7_224")),
                "img_size": img_size,
                "best_val_dice": best_val_dice,
                "best_val_iou": best_val_iou,
                "model_state_dict": model.state_dict(),
                "train_config": cfg,
            }
            torch.save(ckpt, best_path)
            marker = " *BEST*"
        else:
            no_improve_epochs += 1
            marker = ""

        torch.save(
            {
                "epoch": epoch,
                "model_name": str(model_cfg.get("name", "swin_unet")),
                "encoder_name": str(model_cfg.get("encoder", "swin_tiny_patch4_window7_224")),
                "img_size": img_size,
                "val_dice": val_dice,
                "val_iou": val_iou,
                "model_state_dict": model.state_dict(),
                "train_config": cfg,
            },
            last_path,
        )

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_dice={val_dice:.4f} | val_iou={val_iou:.4f} | "
            f"süre={elapsed_min:.2f} dk | [GPU] peak_mem={peak_gb:.2f} GB{marker}",
            flush=True,
        )

        if early_stop_patience > 0 and no_improve_epochs >= early_stop_patience:
            print(f"Erken durdurma tetiklendi ({early_stop_patience} epoch iyileşme yok).")
            break

    history_csv = logs_dir / "training_history.csv"
    with history_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    init_db(db_path)
    run_id = log_training_run(
        model_name=str(model_cfg.get("name", "swin_unet")),
        img_size=img_size,
        epochs=completed_epochs,
        best_val_dice=best_val_dice,
        best_val_iou=best_val_iou,
        weights_path=str(best_path).replace("\\", "/"),
        db_path=db_path,
    )
    print(
        f"\nEğitim Tamamlandı | run_id={run_id} | best_val_dice={best_val_dice:.4f} | "
        f"best_val_iou={best_val_iou:.4f} | Ağırlık: {best_path} | DB: {db_path}"
    )

    return {
        "run_id": run_id,
        "best_val_dice": best_val_dice,
        "best_val_iou": best_val_iou,
        "weights_path": str(best_path),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Swin-UNet polip segmentasyonu eğitimi.")
    parser.add_argument("--config", type=Path, default=Path("configs/train_swin_unet.yaml"))
    parser.add_argument("--data_config", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--early_stop_patience", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--no_pretrained", action="store_true")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    train_cfg = cfg.get("training", {})
    paths_cfg = cfg.get("paths", {})
    model_cfg = cfg.get("model", {})

    data_cfg_path = args.data_config or Path(paths_cfg.get("data_config", "configs/data_polyp.yaml"))
    data_cfg = load_data_config(data_cfg_path)

    epochs = args.epochs if args.epochs is not None else int(train_cfg.get("epochs", 50))
    batch_size = args.batch_size if args.batch_size is not None else int(train_cfg.get("batch_size", 4))
    grad_accum = max(1, int(args.grad_accum))
    lr = args.lr if args.lr is not None else float(train_cfg.get("lr", 1e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    patience = (
        args.early_stop_patience
        if args.early_stop_patience is not None
        else int(train_cfg.get("early_stop_patience", 10))
    )
    num_workers = (
        args.num_workers if args.num_workers is not None else int(train_cfg.get("num_workers", 4))
    )
    pretrained = (not args.no_pretrained) and bool(model_cfg.get("pretrained", True))

    train_samples, val_samples, split_summary = build_stratified_splits(data_cfg)
    print("=== Veri Bölme Özeti (stride & train_only uygulanmış) ===")
    for label, stats in split_summary.items():
        print(
            f"  {label:<19}: ham={stats['raw']:>5} | stride_sonrası={stats['after_stride']:>5} | "
            f"train={stats['train']:>5} | val={stats['val']:>4}"
        )
    print(f"  {'TOPLAM':<19}: train={len(train_samples)} | val={len(val_samples)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Otomatik VRAM OOM koruması: batch_size=4 taşarsa otomatik 2'ye düşürüp grad_accum'ı 2x yapar
    while True:
        try:
            run_training_session(
                cfg=cfg,
                data_cfg=data_cfg,
                train_samples=train_samples,
                val_samples=val_samples,
                epochs=epochs,
                batch_size=batch_size,
                grad_accum=grad_accum,
                lr=lr,
                weight_decay=weight_decay,
                early_stop_patience=patience,
                num_workers=num_workers,
                pretrained=pretrained,
                device=device,
            )
            break
        except torch.cuda.OutOfMemoryError:
            if batch_size <= 1:
                raise
            new_bs = max(1, batch_size // 2)
            new_ga = grad_accum * (batch_size // new_bs)
            print(
                f"\n[UYARI] CUDA VRAM OOM algılandı (batch_size={batch_size}). "
                f"Otomatik olarak batch_size={new_bs}, grad_accum={new_ga} ile yeniden başlatılıyor...",
                flush=True,
            )
            batch_size = new_bs
            grad_accum = new_ga
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
