"""configs/data_polyp.yaml ve polyp_dataset.py bölme mantığıyla veri seti dağılım grafik ve istatistiklerini üretir."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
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

from src.datasets.polyp_dataset import (
    SampleRecord,
    build_stratified_splits,
    load_data_config,
)


def is_positive_mask(rec: SampleRecord) -> bool:
    if rec.mask_type == "positive":
        return True
    if rec.mask_type == "negative":
        return False
    with Image.open(rec.mask_path) as m:
        return bool(np.any(np.asarray(m.convert("L")) > 0))


def count_pos_neg(
    samples: list[SampleRecord], workers: int = 8
) -> tuple[dict[str, tuple[int, int]], int, int]:
    """Her veri seti için (pozitif, negatif) sayılarını ve toplamları döndürür."""
    per_ds: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    total_pos = 0
    total_neg = 0

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(is_positive_mask, samples, chunksize=32))

    for rec, is_pos in zip(samples, results):
        if is_pos:
            per_ds[rec.dataset_label][0] += 1
            total_pos += 1
        else:
            per_ds[rec.dataset_label][1] += 1
            total_neg += 1

    return {k: (v[0], v[1]) for k, v in per_ds.items()}, total_pos, total_neg


def format_stats_report(
    data_cfg: dict,
    split_summary: dict[str, dict[str, int]],
    train_pn: dict[str, tuple[int, int]],
    val_pn: dict[str, tuple[int, int]],
    train_total: int,
    val_total: int,
    train_pos: int,
    train_neg: int,
    val_pos: int,
    val_neg: int,
) -> str:
    ds_meta_by_label = {}
    for key, info in data_cfg.get("datasets", {}).items():
        label = str(info.get("label", key))
        ds_meta_by_label[label] = {
            "stride": int(info.get("stride", 1)),
            "train_only": bool(info.get("train_only", False)),
            "mask_type": str(info.get("mask_type", "positive")),
        }

    active_total = train_total + val_total
    raw_total = sum(v["raw"] for v in split_summary.values())
    all_pos = train_pos + val_pos
    all_neg = train_neg + val_neg

    lines = [
        "====================================================================================================",
        "  PolipSegmentasyonu — Veri Seti Dağılımı ve Eğitim/Doğrulama Bölme Özeti (14 Klinik Veri Seti)    ",
        "====================================================================================================",
        f"Yapılandırma         : configs/data_polyp.yaml (seed={data_cfg.get('seed', 42)}, val_ratio={data_cfg.get('val_ratio', 0.20)}, img_size={data_cfg.get('img_size', 512)})",
        f"Toplam Ham Çift      : {raw_total:,}",
        f"Aktif Eğitim Havuzu  : {active_total:,} (stride uygulandıktan sonra)",
        f"  - Eğitim (Train)   : {train_total:,} (%{100.0 * train_total / active_total:.2f})  |  Pozitif: {train_pos:,} (%{100.0 * train_pos / train_total:.2f}) / Negatif: {train_neg:,} (%{100.0 * train_neg / train_total:.2f})",
        f"  - Doğrulama (Val)  : {val_total:,} (%{100.0 * val_total / active_total:.2f})  |  Pozitif: {val_pos:,} (%{100.0 * val_pos / val_total:.2f}) / Negatif: {val_neg:,} (%{100.0 * val_neg / val_total:.2f})",
        f"  - Genel Poz / Neg  : Pozitif: {all_pos:,} (%{100.0 * all_pos / active_total:.2f})  |  Negatif: {all_neg:,} (%{100.0 * all_neg / active_total:.2f})",
        "",
        f"{'Veri Seti':<19} | {'Ham':>6} | {'Stride':>6} | {'Aktif':>6} | {'Train':>6} | {'Val':>5} | {'Pozitif':>7} | {'Negatif':>7} | {'Not'}",
        "-" * 96,
    ]

    for label, stats in split_summary.items():
        meta = ds_meta_by_label.get(label, {"stride": 1, "train_only": False, "mask_type": "positive"})
        t_p, t_n = train_pn.get(label, (0, 0))
        v_p, v_n = val_pn.get(label, (0, 0))
        tot_p = t_p + v_p
        tot_n = t_n + v_n
        note = "train_only" if meta["train_only"] else ("negatif" if meta["mask_type"] == "negative" else ("karma" if meta["mask_type"] == "mixed" else "pozitif"))
        lines.append(
            f"{label:<19} | {stats['raw']:>6,} | {meta['stride']:>6} | {stats['after_stride']:>6,} | "
            f"{stats['train']:>6,} | {stats['val']:>5,} | {tot_p:>7,} | {tot_n:>7,} | {note}"
        )

    lines.append("-" * 96)
    lines.append(
        f"{'TOPLAM (14 SET)':<19} | {raw_total:>6,} | {'-':>6} | {active_total:>6,} | "
        f"{train_total:>6,} | {val_total:>5,} | {all_pos:>7,} | {all_neg:>7,} | "
        f"Train %{100.0 * train_total / active_total:.1f} / Val %{100.0 * val_total / active_total:.1f}"
    )
    return "\n".join(lines)


def plot_dataset_distribution(
    data_cfg: dict,
    split_summary: dict[str, dict[str, int]],
    train_total: int,
    val_total: int,
    train_pos: int,
    train_neg: int,
    val_pos: int,
    val_neg: int,
    out_path: Path,
) -> None:
    train_color = "#2B6CB0"  # Akademik koyu mavi
    val_color = "#DD6B20"    # Sıcak turuncu
    pos_color = "#2F855A"    # Zümrüt yeşili
    neg_color = "#718096"    # Nötr arduvaz gri

    active_total = train_total + val_total
    all_pos = train_pos + val_pos
    all_neg = train_neg + val_neg

    fig = plt.figure(figsize=(16.2, 8.2), dpi=300)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.48], height_ratios=[1.18, 0.82], wspace=0.42, hspace=0.48)

    # --- Sol Üst Panel: Train / Val Donut Grafiği ---
    ax_pie = fig.add_subplot(gs[0, 0])
    sizes = [train_total, val_total]
    wedges, _, autotexts = ax_pie.pie(
        sizes,
        colors=[train_color, val_color],
        startangle=135,
        counterclock=False,
        autopct=lambda p: f"%{p:.1f}",
        pctdistance=0.79,
        wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2.4),
        textprops=dict(fontsize=10.0, fontweight="bold", color="white"),
    )
    ax_pie.text(
        0,
        0.09,
        f"{active_total:,}",
        ha="center",
        va="center",
        fontsize=15.5,
        fontweight="bold",
        color="#1A202C",
    )
    ax_pie.text(
        0,
        -0.15,
        "Aktif Çift\n(14 Veri Seti)",
        ha="center",
        va="center",
        fontsize=8.8,
        color="#4A5568",
        fontweight="bold",
    )
    ax_pie.legend(
        wedges,
        [
            f"Eğitim (Train): {train_total:,} (%{100.0 * train_total / active_total:.1f})",
            f"Doğrulama (Val): {val_total:,} (%{100.0 * val_total / active_total:.1f})",
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=1,
        fontsize=9.4,
        frameon=True,
        facecolor="#F7FAFC",
        edgecolor="#CBD5E0",
    )
    ax_pie.set_title("Genel Eğitim / Doğrulama Dağılımı", fontsize=12.5, fontweight="bold", pad=10, color="#1A202C")

    # --- Sol Alt Panel: Pozitif / Negatif Sınıf Dengesi (Train vs Val) ---
    ax_pn = fig.add_subplot(gs[1, 0])
    groups = ["Eğitim (Train)", "Doğrulama (Val)", "Genel Toplam"]
    pos_vals = [train_pos, val_pos, all_pos]
    neg_vals = [train_neg, val_neg, all_neg]
    y_pos = np.arange(len(groups))

    ax_pn.barh(y_pos, pos_vals, height=0.52, color=pos_color, label=f"Polip / Pozitif ({all_pos:,} | %{100.0*all_pos/active_total:.1f})")
    ax_pn.barh(y_pos, neg_vals, left=pos_vals, height=0.52, color=neg_color, label=f"Polipsiz / Negatif ({all_neg:,} | %{100.0*all_neg/active_total:.1f})")

    max_pn = max(p + n for p, n in zip(pos_vals, neg_vals))
    for i, (p, n) in enumerate(zip(pos_vals, neg_vals)):
        tot = p + n
        ax_pn.text(
            tot + max_pn * 0.02,
            i,
            f"{p:,} poz / {n:,} neg",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color="#2D3748",
        )

    ax_pn.set_yticks(y_pos)
    ax_pn.set_yticklabels(groups, fontsize=9.6, fontweight="bold", color="#1A202C")
    ax_pn.invert_yaxis()
    ax_pn.set_xlim(0, max_pn * 1.58)
    ax_pn.set_xlabel("Görüntü-Maske Çifti Sayısı", fontsize=9.5, fontweight="bold", color="#2D3748")
    ax_pn.set_title("Pozitif (Polip) / Negatif (Polipsiz) Dağılımı", fontsize=11.5, fontweight="bold", pad=10, color="#1A202C")
    ax_pn.grid(axis="x", linestyle="--", alpha=0.4)
    ax_pn.set_axisbelow(True)
    ax_pn.spines["top"].set_visible(False)
    ax_pn.spines["right"].set_visible(False)
    ax_pn.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.34),
        ncol=1,
        fontsize=8.6,
        frameon=True,
        facecolor="#F7FAFC",
        edgecolor="#CBD5E0",
    )

    # --- Sağ Panel: 14 Veri Seti Yatay Yığılmış Çubuk Grafiği ---
    ax_bar = fig.add_subplot(gs[:, 1])

    train_only_labels = {
        str(info.get("label", key))
        for key, info in data_cfg.get("datasets", {}).items()
        if bool(info.get("train_only", False))
    }

    # Aktif örnek sayısına göre büyükten küçüğe sırala
    items = sorted(split_summary.items(), key=lambda kv: kv[1]["after_stride"], reverse=True)
    ds_names = [
        f"{label} *" if label in train_only_labels else label
        for label, _ in items
    ]
    train_counts = np.array([st["train"] for _, st in items], dtype=np.int64)
    val_counts = np.array([st["val"] for _, st in items], dtype=np.int64)
    totals = train_counts + val_counts
    y_idx = np.arange(len(ds_names))

    ax_bar.barh(y_idx, train_counts, height=0.66, color=train_color, label="Eğitim (Train)", edgecolor="white", linewidth=0.6)
    ax_bar.barh(y_idx, val_counts, left=train_counts, height=0.66, color=val_color, label="Doğrulama (Val)", edgecolor="white", linewidth=0.6)

    max_total = int(totals.max()) if len(totals) else 1
    for i, (tr, va, tot) in enumerate(zip(train_counts, val_counts, totals)):
        if va > 0:
            label_txt = f"{tot:,}  ({tr:,} / {va:,})"
        else:
            label_txt = f"{tot:,}  (yalnızca eğitim)"
        ax_bar.text(
            tot + max_total * 0.015,
            i,
            label_txt,
            va="center",
            ha="left",
            fontsize=8.9,
            fontweight="bold",
            color="#1A202C",
        )

    ax_bar.set_yticks(y_idx)
    ax_bar.set_yticklabels(ds_names, fontsize=9.8, fontweight="bold", color="#1A202C")
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, max_total * 1.36)
    ax_bar.set_xlabel("Aktif Örnek Sayısı (Stride Sonrası)", fontsize=10.5, fontweight="bold", color="#2D3748")
    ax_bar.set_title("14 Klinik Veri Seti Bazında Örnek Sayıları (Train / Val)", fontsize=12.5, fontweight="bold", pad=12, color="#1A202C")
    ax_bar.grid(axis="x", linestyle="--", alpha=0.4)
    ax_bar.set_axisbelow(True)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.legend(loc="lower right", fontsize=9.8, frameon=True, facecolor="#F7FAFC", edgecolor="#CBD5E0")

    fig.suptitle(
        "PolipSegmentasyonu — Çok Merkezli Veri Havuzu ve Eğitim/Doğrulama Dağılımı",
        fontsize=14.5,
        fontweight="bold",
        color="#1A202C",
        y=0.975,
    )
    fig.text(
        0.99,
        0.012,
        "* train_only: Doğrulama sızıntısını önlemek amacıyla yalnızca eğitim kümesinde kullanılır (seed=42, stratifiye %80/%20).",
        ha="right",
        va="bottom",
        fontsize=8.4,
        style="italic",
        color="#4A5568",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Veri seti dağılım grafik ve özet istatistik betiği.")
    parser.add_argument("--data_config", type=Path, default=Path("configs/data_polyp.yaml"))
    parser.add_argument("--out_plot", type=Path, default=Path("runs/plots/dataset_split.png"))
    parser.add_argument("--out_txt", type=Path, default=Path("runs/logs/dataset_stats.txt"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    data_cfg = load_data_config(args.data_config)
    train_samples, val_samples, split_summary = build_stratified_splits(data_cfg)

    train_pn, train_pos, train_neg = count_pos_neg(train_samples, workers=args.workers)
    val_pn, val_pos, val_neg = count_pos_neg(val_samples, workers=args.workers)

    report = format_stats_report(
        data_cfg=data_cfg,
        split_summary=split_summary,
        train_pn=train_pn,
        val_pn=val_pn,
        train_total=len(train_samples),
        val_total=len(val_samples),
        train_pos=train_pos,
        train_neg=train_neg,
        val_pos=val_pos,
        val_neg=val_neg,
    )
    print(report)

    args.out_txt.parent.mkdir(parents=True, exist_ok=True)
    args.out_txt.write_text(report + "\n", encoding="utf-8")

    plot_dataset_distribution(
        data_cfg=data_cfg,
        split_summary=split_summary,
        train_total=len(train_samples),
        val_total=len(val_samples),
        train_pos=train_pos,
        train_neg=train_neg,
        val_pos=val_pos,
        val_neg=val_neg,
        out_path=args.out_plot,
    )

    print(f"\nİstatistik özeti kaydedildi : {args.out_txt}")
    print(f"Dağılım grafiği kaydedildi  : {args.out_plot}")


if __name__ == "__main__":
    main()
