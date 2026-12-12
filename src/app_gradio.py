"""PolipSegmentasyonu — Swin-UNet Gradio Web Arayüzü ve SQLite Analiz Kayıt Sistemi."""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import sys
import time
import uuid

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import gradio as gr
import numpy as np
from PIL import Image
import torch

from src.datasets.polyp_dataset import build_transforms, load_data_config
from src.db_manager import (
    DEFAULT_DB_PATH,
    get_latest_training_run,
    init_db,
    list_inference_logs,
    log_inference,
)
from src.models.swin_unet import SwinUNet


DEFAULT_WEIGHTS = Path("runs/weights/best.pt")
DEFAULT_DATA_CONFIG = Path("configs/data_polyp.yaml")
DEFAULT_OUTPUT_DIR = Path("runs/inference_outputs")

HISTORY_HEADERS = [
    "ID",
    "Tarih",
    "Run ID",
    "Eşik",
    "Polip Alan (%)",
    "Ort. Güven",
    "Maks. Olasılık",
    "Karar Özeti",
    "Görüntü Yolu",
    "Overlay Yolu",
]


def render_overlay(rgb_img: np.ndarray, binary_mask: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    """Orijinal görüntü üzerine yarı saydam yeşil maske + belirgin sınır konturu bindirir."""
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


class PolypPredictor:
    """Swin-UNet ağırlığını CUDA (FP16) veya CPU üzerinde tek seferde yükleyip çıkarım yapar."""

    def __init__(
        self,
        weights_path: Path = DEFAULT_WEIGHTS,
        data_config_path: Path = DEFAULT_DATA_CONFIG,
        db_path: Path = DEFAULT_DB_PATH,
        output_dir: Path = DEFAULT_OUTPUT_DIR,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.data_config_path = Path(data_config_path)
        self.db_path = Path(db_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        init_db(self.db_path)

        if not self.weights_path.exists():
            raise FileNotFoundError(f"Model ağırlığı bulunamadı: {self.weights_path}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = self.device.type == "cuda"

        ckpt = torch.load(self.weights_path, map_location="cpu", weights_only=False)
        self.img_size = int(ckpt.get("img_size", 512))
        self.encoder_name = str(ckpt.get("encoder_name", "swin_tiny_patch4_window7_224"))

        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        if self.data_config_path.exists():
            data_cfg = load_data_config(self.data_config_path)
            norm = data_cfg.get("normalize", {})
            mean = tuple(norm.get("mean", mean))
            std = tuple(norm.get("std", std))

        self.transform = build_transforms(
            img_size=self.img_size, mean=mean, std=std, is_train=False
        )

        self.model = SwinUNet(
            encoder_name=self.encoder_name,
            pretrained=False,
            in_channels=3,
            num_classes=1,
            img_size=self.img_size,
        )
        self.model.load_state_dict(ckpt["model_state_dict"])
        if self.device.type == "cuda":
            self.model = self.model.to(self.device, memory_format=torch.channels_last)
        else:
            self.model = self.model.to(self.device)
        self.model.eval()

        # İlk çıkarım gecikmesini azaltmak için GPU ısınma adımı
        if self.device.type == "cuda":
            dummy = torch.zeros(
                (1, 3, self.img_size, self.img_size),
                device=self.device,
            ).to(memory_format=torch.channels_last)
            with torch.inference_mode(), torch.amp.autocast("cuda", enabled=True):
                _ = self.model(dummy)
            torch.cuda.synchronize()

    def predict(
        self,
        pil_image: Image.Image,
        threshold: float = 0.50,
        save_to_db: bool = True,
    ) -> dict:
        rgb_orig = np.asarray(pil_image.convert("RGB"))
        orig_h, orig_w = rgb_orig.shape[:2]

        tensor = self.transform(image=rgb_orig)["image"].unsqueeze(0).float()
        if self.device.type == "cuda":
            tensor = tensor.to(self.device, memory_format=torch.channels_last)
            torch.cuda.synchronize()
        else:
            tensor = tensor.to(self.device)

        t0 = time.perf_counter()
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=self.use_amp):
            logits = self.model(tensor)
            probs_512 = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        # Olasılık haritasını orijinal görüntü çözünürlüğüne geri ölçekle
        probs_orig = cv2.resize(probs_512, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        binary_mask = (probs_orig >= float(threshold)).astype(np.uint8) * 255
        mask_bool = binary_mask > 0

        polyp_area_pct = float(mask_bool.mean() * 100.0)
        max_prob = float(probs_orig.max())
        mean_prob = float(probs_orig[mask_bool].mean()) if np.any(mask_bool) else float(probs_orig.mean())

        # Polip durumu ve rehber karar metni
        if polyp_area_pct >= 0.05:
            status_label = "Polip Tespit Edildi"
            if polyp_area_pct >= 1.5 and mean_prob >= 0.70:
                decision_text = "Polip Tespit Edildi — Yüksek Şüphe (Belirgin Lezyon Odak Alanı)"
            else:
                decision_text = "Polip Tespit Edildi — Küçük / Sınır Odak (Yakın İnceleme Önerilir)"
        else:
            status_label = "Polip Tespit Edilmedi"
            decision_text = "Polip Tespit Edilmedi (Belirgin Segmentasyon Alanı Saptanmadı)"

        overlay_rgb = render_overlay(rgb_orig, binary_mask)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        uid = uuid.uuid4().hex[:6]
        in_path = self.output_dir / f"{stamp}_{uid}_input.png"
        ov_path = self.output_dir / f"{stamp}_{uid}_overlay.png"
        Image.fromarray(rgb_orig).save(in_path)
        Image.fromarray(overlay_rgb).save(ov_path)

        log_id = None
        if save_to_db:
            latest_run = get_latest_training_run(self.db_path)
            run_id = latest_run["run_id"] if latest_run is not None else None
            log_id = log_inference(
                input_image_path=str(in_path).replace("\\", "/"),
                overlay_image_path=str(ov_path).replace("\\", "/"),
                threshold=float(threshold),
                polyp_area_pct=round(polyp_area_pct, 4),
                mean_prob=round(mean_prob, 4),
                max_prob=round(max_prob, 4),
                decision_text=decision_text,
                run_id=run_id,
                db_path=self.db_path,
            )

        return {
            "overlay_image": Image.fromarray(overlay_rgb),
            "binary_mask": Image.fromarray(binary_mask, mode="L"),
            "status_label": status_label,
            "decision_text": decision_text,
            "polyp_area_pct": polyp_area_pct,
            "mean_prob": mean_prob,
            "max_prob": max_prob,
            "infer_ms": infer_ms,
            "device_str": f"CUDA FP16 ({torch.cuda.get_device_name(0)})" if self.use_amp else "CPU",
            "log_id": log_id,
            "input_path": str(in_path).replace("\\", "/"),
            "overlay_path": str(ov_path).replace("\\", "/"),
        }


def fetch_history_rows(limit: int = 20, db_path: Path = DEFAULT_DB_PATH) -> list[list]:
    rows = list_inference_logs(limit=limit, db_path=db_path)
    table = []
    for r in rows:
        table.append(
            [
                r["id"],
                r["created_at"],
                r["run_id"] if r["run_id"] is not None else "-",
                round(float(r["threshold"]), 2),
                round(float(r["polyp_area_pct"]), 2),
                round(float(r["mean_prob"]), 4),
                round(float(r["max_prob"]), 4),
                r["decision_text"],
                r["input_image_path"],
                r["overlay_image_path"],
            ]
        )
    return table


def format_result_markdown(res: dict) -> str:
    badge = "🟢" if res["status_label"] == "Polip Tespit Edilmedi" else "🔴"
    return (
        f"### {badge} {res['status_label']}\n\n"
        f"- **Karar Özeti:** {res['decision_text']}\n"
        f"- **Tahmini Polip Alan Oranı:** `%{res['polyp_area_pct']:.2f}`\n"
        f"- **Güven Skoru (Ortalama Maske Olasılığı):** `{res['mean_prob'] * 100:.2f}%` "
        f"(Maks. piksel olasılığı: `{res['max_prob'] * 100:.2f}%`)\n"
        f"- **Çıkarım Süresi:** `{res['infer_ms']:.2f} ms` ({res['device_str']})\n"
        f"- **SQLite Kayıt ID:** `#{res['log_id']}`\n\n"
        f"> **Klinik Uyarı:** Bu çıktı yalnızca karar destek ve akademik araştırma rehberi "
        f"amaçlıdır; kesin tıbbi tanı iddiası taşımaz."
    )


def create_app(
    weights_path: Path = DEFAULT_WEIGHTS,
    data_config_path: Path = DEFAULT_DATA_CONFIG,
    db_path: Path = DEFAULT_DB_PATH,
) -> tuple[gr.Blocks, PolypPredictor]:
    predictor = PolypPredictor(
        weights_path=weights_path,
        data_config_path=data_config_path,
        db_path=db_path,
    )

    def on_analyze(image: Image.Image | None, threshold: float):
        if image is None:
            return (
                None,
                None,
                "⚠️ Lütfen analiz için bir endoskopi görüntüsü yükleyin.",
                fetch_history_rows(limit=20, db_path=db_path),
            )
        res = predictor.predict(image, threshold=threshold, save_to_db=True)
        md = format_result_markdown(res)
        history = fetch_history_rows(limit=20, db_path=db_path)
        return res["overlay_image"], res["binary_mask"], md, history

    def on_refresh():
        return fetch_history_rows(limit=20, db_path=db_path)

    with gr.Blocks(
        title="PolipSegmentasyonu — Swin-UNet Analiz Arayüzü",
        analytics_enabled=False,
    ) as demo:
        gr.Markdown(
            "# 🔬 PolipSegmentasyonu — Swin-UNet Endoskopi Analiz Arayüzü\n"
            "Gastrointestinal endoskopi görüntülerinde piksel düzeyinde polip segmentasyonu, "
            "alan/olasılık özeti ve otomatik SQLite analiz kaydı."
        )

        with gr.Tabs():
            with gr.Tab("Endoskopi Görüntü Analizi"):
                with gr.Row():
                    with gr.Column(scale=1):
                        input_img = gr.Image(
                            type="pil",
                            label="Endoskopi Görüntüsü Yükle",
                            height=360,
                        )
                        threshold_slider = gr.Slider(
                            minimum=0.30,
                            maximum=0.90,
                            value=0.50,
                            step=0.05,
                            label="Segmentasyon Eşik Değeri (Threshold)",
                        )
                        analyze_btn = gr.Button("Analiz Et", variant="primary")
                        summary_md = gr.Markdown(
                            "Analiz sonucunu görmek için görüntü yükleyip **Analiz Et** butonuna tıklayın."
                        )

                    with gr.Column(scale=1):
                        overlay_out = gr.Image(
                            type="pil",
                            label="Orijinal + Maske Bindirme (Overlay)",
                            height=360,
                        )
                        mask_out = gr.Image(
                            type="pil",
                            label="İkili Tahmin Maskesi (Siyah-Beyaz)",
                            height=360,
                        )

            with gr.Tab("Geçmiş Analiz Kayıtları (SQLite)"):
                gr.Markdown(
                    "### Veritabanı: `database/polip_kayitlari.db` → `inference_logs` (Son 20 Kayıt)"
                )
                refresh_btn = gr.Button("Yenile", variant="secondary")
                history_df = gr.Dataframe(
                    headers=HISTORY_HEADERS,
                    value=fetch_history_rows(limit=20, db_path=db_path),
                    interactive=False,
                    wrap=True,
                    label="Son 20 Analiz Kaydı",
                )

        analyze_btn.click(
            fn=on_analyze,
            inputs=[input_img, threshold_slider],
            outputs=[overlay_out, mask_out, summary_md, history_df],
        )
        refresh_btn.click(fn=on_refresh, inputs=[], outputs=[history_df])
        demo.load(fn=on_refresh, inputs=[], outputs=[history_df])

    return demo, predictor


def main() -> None:
    parser = argparse.ArgumentParser(description="PolipSegmentasyonu Gradio Web Arayüzü")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--data_config", type=Path, default=DEFAULT_DATA_CONFIG)
    parser.add_argument("--db_path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    demo, _ = create_app(
        weights_path=args.weights,
        data_config_path=args.data_config,
        db_path=args.db_path,
    )
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        theme=gr.themes.Soft(),
    )


if __name__ == "__main__":
    main()
