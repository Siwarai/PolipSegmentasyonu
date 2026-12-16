# 🔬 PolipSegmentasyonu — Çok Merkezli Endoskopi Görüntülerinde Swin-UNet Tabanlı Polip Segmentasyonu

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0%2Bcu124-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.4-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Gradio](https://img.shields.io/badge/Gradio-6.33-FF7C00)](https://www.gradio.app/)
[![Release](https://img.shields.io/badge/Model%20Weights-v1.0-2F855A)](https://github.com/Siwarai/PolipSegmentasyonu/releases/tag/v1.0)

**PolipSegmentasyonu**, gastrointestinal endoskopi görüntülerinde polip ve şüpheli lezyon bölgelerini piksel düzeyinde otomatik olarak segmente eden uçtan uca bir **Sayısal Görüntü İşleme ve Derin Öğrenme** sistemidir. Proje; **14 çok merkezli klinik veri setinden (38.935 ham / 16.753 aktif görüntü-maske çifti, 5.46 GB)** oluşan dengeli veri hattını, **Swin-UNet** (`swin_tiny_patch4_window7_224` + U-Net çözücü) eğitim mimarisini, kapsamlı nicel analiz araçlarını, **Gradio** web arayüzünü, **CLI** çıkarım aracını ve **SQLite** deney/analiz kayıt veritabanını bir arada sunar.

---

## 📌 Öne Çıkan Sonuçlar (15 Epoch — RTX 4050 6 GB VRAM)

| Metrik | Değer | Açıklama |
| :--- | :---: | :--- |
| **En İyi Doğrulama Dice (Ort. Görüntü)** | **0.9127 (%91.27)** | Epoch 14 (`2.457` sızıntısız doğrulama görüntüsü) |
| **En İyi Doğrulama IoU (Ort. Görüntü)** | **0.8674 (%86.74)** | Epoch 14 (Epoch 15: `0.8676`) |
| **Global Piksel Dice / F1-Score** | **0.9288 (%92.88)** | `644.087.808` piksel (`threshold = 0.50`) |
| **Global Piksel IoU (Jaccard)** | **0.8671 (%86.71)** | `threshold = 0.50` (`threshold = 0.30`'da `0.8680`) |
| **Piksel Precision / Recall / Specificity** | **%94.19 / %91.60 / %99.56** | Piksel Doğruluğu (Accuracy): **%98.98** |
| **Pozitif Görüntülerde Medyan Dice** | **0.9550 (%95.50)** | `2.116` pozitif görüntünün **%90.9**'u `Dice >= 0.80` |
| **Gerçek Zamanlı Çıkarım Hızı (AMP FP16)** | **30.93 FPS (`32.33 ms`)** | FP32'ye (`22.70 FPS`) göre **1.36× hızlanma** |
| **Tepe GPU Bellek Kullanımı** | **2.96 GB (Eğitim) / 0.33 GB (Çıkarım)** | 6 GB VRAM (RTX 4050) sınırında OOM olmadan |

---

## 🗂️ Veri Seti Havuzu ve Bölme Stratejisi (14 Klinik Veri Seti)

Farklı endoskopi cihazları, hastaneler ve görüntüleme modaliteleri (WLI, NBI, BLI, FICE, LCI) arasında yüksek genelleme yeteneği sağlamak amacıyla 14 klinik veri seti birleştirilmiştir (`configs/data_polyp.yaml`, `seed = 42`, stratifiye `%80/%20`). Veri sızıntısını (data leakage) önlemek için `SUN-SEG-Merged` seti `train_only: true` olarak yalnızca eğitimde kullanılmış, video sekanslarındaki aşırı benzer kareleri dengelemek için kontrollü `stride` uygulanmıştır.

| Veri Seti | Ham Çift | Stride | Aktif Çift | Train | Val | Pozitif | Negatif | Rol / Not |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **SUN-SEG-Merged** | 22.330 | 5 | 4.466 | 4.466 | 0 | 4.466 | 0 | `train_only` |
| **PolypDB** | 3.934 | 1 | 3.934 | 3.147 | 787 | 3.934 | 0 | 3 merkez, 5 modalite |
| **PolypGen2021** | 1.537 | 1 | 1.537 | 1.230 | 307 | 1.412 | 125 | Karma (6 hastane) |
| **PolypGen-Video** | 2.225 | 2 | 1.113 | 890 | 223 | 846 | 267 | Karma video sekansları |
| **PolypGen-Negatives** | 4.275 | 4 | 1.069 | 855 | 214 | 0 | 1.069 | Negatif (HD, 0 maske) |
| **Kvasir-SEG** | 1.000 | 1 | 1.000 | 800 | 200 | 1.000 | 0 | Ana polip seti |
| **BKAI-NeoPolyp** | 1.000 | 1 | 1.000 | 800 | 200 | 1.000 | 0 | Yüksek çözünürlüklü |
| **CPD1K** | 1.000 | 1 | 1.000 | 800 | 200 | 1.000 | 0 | Zorlu kolonoskopi |
| **CVC-ClinicDB** | 612 | 1 | 612 | 490 | 122 | 612 | 0 | Destekleyici polip seti |
| **CVC-ColonDB** | 380 | 1 | 380 | 304 | 76 | 380 | 0 | Farklı video açıları |
| **NonPolyp (EDD2020)** | 259 | 1 | 259 | 207 | 52 | 0 | 259 | Polip dışı lezyonlar (BE/cancer) |
| **ETIS-Larib** | 196 | 1 | 196 | 157 | 39 | 196 | 0 | Çok küçük polipler |
| **EDD2020-Polyp** | 127 | 1 | 127 | 102 | 25 | 127 | 0 | EDD2020 polip alt kümesi |
| **CVC-300** | 60 | 1 | 60 | 48 | 12 | 60 | 0 | EndoScene alt kümesi |
| **TOPLAM (14 SET)** | **38.935** | — | **16.753** | **14.296 (%85.3)** | **2.457 (%14.7)** | **15.033 (%89.7)** | **1.720 (%10.3)** | **0 eksik / 0 bozuk dosya** |

![Veri Seti Dağılımı](runs/plots/dataset_split.png)

---

## 📈 Eğitim Süreci ve Deneysel Bulgular

Detaylı mimari diyagramı ve parametre dağılımı için [docs/MODEL_ARCHITECTURE.md](docs/MODEL_ARCHITECTURE.md) dokümanına bakabilirsiniz (`34.57M` parametre, `BCE + Per-Image Soft Dice Loss`, `AdamW`, `CosineAnnealingLR`, `AMP FP16`, `channels_last`, toplam 15 epoch = `6.01 saat`).

### 1. Eğitim ve Doğrulama Eğrileri (`training_history.csv`)

| Dönüm Noktası | `train_loss` | `val_loss` | `val_dice` | `val_iou` | Süre (dk) | Peak VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Epoch 1** | 0.3951 | 0.2224 | 0.7854 | 0.7221 | 24.70 | 3.67 |
| **Epoch 5** | 0.1268 | 0.1189 | 0.8487 | 0.7919 | 23.88 | 2.96 |
| **Epoch 10** | 0.0764 | 0.0821 | 0.9002 | 0.8523 | 23.90 | 2.96 |
| **Epoch 14 (En İyi `best.pt`)** | **0.0562** | **0.0683** | **0.9127** | **0.8674** | 24.06 | 2.96 |
| **Epoch 15 (Son)** | 0.0553 | 0.0689 | 0.9124 | 0.8676 | 23.99 | 2.96 |

![Eğitim Eğrileri](runs/plots/training_curves.png)

### 2. Piksel Bazlı Confusion Matrix (`644.087.808` Piksel, Eşik = `0.50`)

| Bileşen | Piksel Sayısı | Sınıf İçi (Satır) Oranı | Toplam Oran |
| :--- | :---: | :---: | :---: |
| **TN** (Doğru Negatif / Arka Plan) | 594.568.337 | %99.56 | %92.31 |
| **FP** (Yanlış Pozitif) | 2.646.173 | %0.44 | %0.41 |
| **FN** (Yanlış Negatif) | 3.937.007 | %8.40 | %0.61 |
| **TP** (Doğru Pozitif / Polip) | 42.936.291 | %91.60 | %6.67 |

![Confusion Matrix](runs/plots/confusion_matrix.png)

### 3. Eşik Değeri (Threshold `0.3 – 0.8`) Duyarlılık Analizi

| Eşik | Dice (Piksel) | IoU (Piksel) | Precision | Recall | F1-Score | Ort. Görüntü Dice |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.3 ★** | **0.9294** | **0.8680** | 0.9331 | **0.9256** | **0.9294** | **0.9131** |
| **0.4** | 0.9292 | 0.8678 | 0.9379 | 0.9207 | 0.9292 | 0.9130 |
| **0.5** | 0.9288 | 0.8671 | 0.9419 | 0.9160 | 0.9288 | 0.9127 |
| **0.6** | 0.9280 | 0.8658 | 0.9457 | 0.9110 | 0.9280 | 0.9130 |
| **0.7** | 0.9268 | 0.8635 | 0.9498 | 0.9048 | 0.9268 | 0.9123 |
| **0.8** | 0.9243 | 0.8592 | **0.9549** | 0.8955 | 0.9243 | 0.9108 |

![Eşik Duyarlılık Analizi](runs/plots/threshold_analysis.png)

### 4. Donanım & Çıkarım Hızı Benchmark'ı (RTX 4050, `512×512`, `batch_size=1`)

| Mod | Ort. Gecikme (ms) | Std (ms) | P95 (ms) | FPS | Tepe GPU VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP32 (Standart)** | 44.05 | 3.69 | 48.24 | 22.70 | 315.26 |
| **AMP FP16 (Karma Hassasiyet)** | **32.33** | 8.18 | **44.54** | **30.93** | 333.90 |

![Benchmark Karşılaştırması](runs/plots/benchmark_comparison.png)

### 5. Görsel Tahminler ve Hata Analizi (TP / FP / FN)

Doğrulama setindeki **2.116** pozitif görüntünün **1.666**'sında (**%78.7**) `Dice >= 0.90` ve **1.924**'ünde (**%90.9**) `Dice >= 0.80` elde edilirken, yalnızca **68** (**%3.2**) örnek `Dice < 0.50` altında kalmıştır. Zor vakalar ağırlıklı olarak hareket bulanıklığı, güçlü ışık parlaması (specular glare) ve kıvrım kenarındaki düz lezyonlarda gözlenmiştir.

![Örnek Tahminler](runs/plots/sample_predictions.png)

![Hata Analizi](runs/plots/error_analysis.png)

---

## ⚙️ Kurulum ve Çalıştırma

### 1. Depoyu Klonlayın ve Sanal Ortamı Kurun (Windows PowerShell)
```powershell
git clone https://github.com/Siwarai/PolipSegmentasyonu.git
cd PolipSegmentasyonu

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Önce CUDA 12.4 destekli PyTorch kurulumu
pip install --default-timeout=1000 --retries 10 torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Ardından proje bağımlılıkları
pip install --default-timeout=1000 --retries 10 -r requirements.txt
```

### 2. Eğitilmiş Model Ağırlığını (`best.pt`) İndirin
Eğitilmiş 15-epoch Swin-UNet ağırlığı (`131.94 MB`) GitHub Releases üzerinde paylaşılmıştır:
- 👉 **[v1.0 Release — `best.pt` İndir](https://github.com/Siwarai/PolipSegmentasyonu/releases/tag/v1.0)**
- İndirdiğiniz `best.pt` dosyasını aşağıdaki konuma yerleştirin:
  ```text
  runs/weights/best.pt
  ```

### 3. Gradio Web Arayüzünü Başlatın
Gerçek endoskopi görüntüsü yükleme, `0.30–0.90` ayarlanabilir eşik, yarı saydam yeşil overlay + ikili maske çıktısı ve otomatik **SQLite** (`database/polip_kayitlari.db`) geçmiş kaydı:
```powershell
.\.venv\Scripts\python.exe src/app_gradio.py
```
Tarayıcıda **`http://127.0.0.1:7860`** adresinden erişebilirsiniz.

### 4. Terminal Tabanlı (CLI) Hızlı Çıkarım (`src/predict_cli.py`)
```powershell
# Tek görüntü üzerinde çıkarım
.\.venv\Scripts\python.exe src/predict_cli.py --input ornek.jpg --output runs/cli_predictions --weights runs/weights/best.pt --threshold 0.5

# Klasördeki tüm görüntüler üzerinde toplu çıkarım
.\.venv\Scripts\python.exe src/predict_cli.py --input test_klasoru/ --output runs/cli_predictions --threshold 0.4
```

### 5. Eğitim, Değerlendirme ve Analiz Scriptleri
```powershell
# Veri seti bütünlük doğrulaması
.\.venv\Scripts\python.exe src/verify_datasets.py

# Swin-UNet eğitimi (RTX 4050 6 GB uyumlu AMP FP16 + OOM korumalı)
.\.venv\Scripts\python.exe src/train.py --epochs 15 --batch_size 4 --early_stop_patience 10

# Değerlendirme, analiz ve grafik üretimi
.\.venv\Scripts\python.exe src/eval_seg.py
.\.venv\Scripts\python.exe src/plot_results.py
.\.venv\Scripts\python.exe src/plot_dataset_stats.py
.\.venv\Scripts\python.exe src/plot_confusion_matrix.py
.\.venv\Scripts\python.exe src/analyze_thresholds.py
.\.venv\Scripts\python.exe src/benchmark_inference.py
.\.venv\Scripts\python.exe src/plot_error_analysis.py
```

---

## 📁 Proje Klasör Yapısı

```text
PolipSegmentasyonu/
├── configs/
│   ├── data_polyp.yaml              # 14 veri seti yolları, stride ve train_only ayarları
│   └── train_swin_unet.yaml         # Swin-UNet hiperparametreleri (512x512, AMP FP16)
├── data/
│   └── raw/                         # 14 klinik veri seti (5.46 GB, .gitignore kapsamında)
├── database/
│   └── polip_kayitlari.db           # SQLite (training_runs & inference_logs tabloları)
├── docs/
│   ├── MODEL_ARCHITECTURE.md        # Mimari diyagram, parametre ve donanım özeti
│   ├── FINAL_RAPOR.md               # Akademik proje raporu
│   └── SUNUM_TASLAGI.md             # 13 slaytlık akademik sunum planı
├── runs/
│   ├── weights/best.pt              # En iyi model ağırlığı (v1.0 Release'ten indirilir)
│   ├── logs/                        # CSV ve TXT değerlendirme/benchmark kayıtları
│   ├── plots/                       # 300 DPI akademik görseller (7 grafik)
│   └── inference_outputs/           # Web arayüzü analiz çıktıları
├── src/
│   ├── datasets/polyp_dataset.py    # Stratifiye %80/%20 yükleyici ve Albumentations
│   ├── models/swin_unet.py          # Swin-Tiny + U-Net çözücü mimarisi
│   ├── db_manager.py                # SQLite şema ve kayıt yönetimi
│   ├── train.py                     # AMP FP16 + OOM korumalı eğitim döngüsü
│   ├── eval_seg.py                  # Veri seti bazlı Dice / IoU değerlendirme
│   ├── app_gradio.py                # Gradio 6 web arayüzü ve SQLite geçmiş sekmesi
│   ├── predict_cli.py               # Terminal tabanlı tek görüntü / klasör çıkarım aracı
│   ├── plot_results.py              # Eğitim eğrileri ve örnek tahmin grafikleri
│   ├── plot_dataset_stats.py        # 14 veri seti dağılım analizi ve grafiği
│   ├── plot_confusion_matrix.py     # Piksel bazlı Confusion Matrix ısı haritası
│   ├── analyze_thresholds.py        # Tek geçişli eşik (0.3-0.8) duyarlılık analizi
│   ├── benchmark_inference.py       # FP32 vs AMP FP16 FPS / gecikme / VRAM benchmark
│   ├── plot_error_analysis.py       # En iyi 4 & en zor 4 örnek TP/FP/FN hata haritası
│   └── verify_datasets.py           # Veri seti bütünlük ve boyut doğrulama aracı
├── requirements.txt
└── README.md
```

---

## ⚠️ Klinik Uyarı

> Bu yazılım ve üretilen segmentasyon çıktıları **yalnızca akademik araştırma, sayısal görüntü işleme deneyleri ve karar destek prototipi** amaçlıdır; kesin tıbbi tanı yerine geçmez.

---

## 👨‍💻 Geliştirici

- **Alişan Yatmaz** — Fırat Üniversitesi, Teknoloji Fakültesi, Yazılım Mühendisliği Bölümü
- **GitHub:** [Siwarai/PolipSegmentasyonu](https://github.com/Siwarai/PolipSegmentasyonu)
