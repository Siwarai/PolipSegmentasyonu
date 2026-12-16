# Swin-UNet Model Mimarisi ve Teknik Özet

Bu doküman, **PolipSegmentasyonu** projesinde kullanılan hibrit **Swin-UNet** mimarisinin kodlayıcı–çözücü akışını, katman bazlı parametre dağılımını, kayıp (loss) fonksiyonunu, eğitim hiperparametrelerini ve **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)** üzerindeki çıkarım/bellek bulgularını özetler.

---

## 1. Mimari Genel Bakış (`src/models/swin_unet.py`)

Model, **hiyerarşik görsel Transformer kodlayıcı** (`timm` üzerinden `swin_tiny_patch4_window7_224`, `img_size=512`, ImageNet-1K ön eğitimli) ile **4 ölçekli atlama bağlantılı (skip-connection) konvolüsyonel U-Net çözücüsünü** birleştirir:

- **Kodlayıcı (Swin-Tiny):** Kaydırılmış pencere öz-dikkat (Shifted Window Self-Attention) mekanizmasıyla $512 \times 512$ endoskopi görüntüsünden 4 hiyerarşik ölçekte (`1/4`, `1/8`, `1/16`, `1/32`) zengin uzamsal ve bağlamsal öznitelikler çıkarır. `timm` Swin çıkışları NHWC $(B, H, W, C)$ düzeninden otomatik olarak NCHW $(B, C, H, W)$ düzenine çevrilir.
- **Çözücü (U-Net Decoder):** Her aşamada çift doğrusal yukarı örnekleme (`bilinear` interpolation), karşılık gelen kodlayıcı ölçeği ile kanal birleştirme (`concat`) ve çift `Conv2d(3×3) + BatchNorm2d + GELU` (`ConvBlock`) katmanları uygulanır.
- **Kademeli Çözünürlük İyileştirme ve Çıkış Başlığı:** `128×128` çözünürlükten `256×256` (`up_half`) ve `512×512` (`up_full`) çözünürlüğüne iki aşamalı iyileştirme yapılarak `1×1 Conv2d(24 → 1)` başlığıyla piksel düzeyinde ham logit haritası üretilir.

### Encoder–Decoder Veri Akış Diyagramı

```mermaid
flowchart TD
    IN["Girdi Görüntü<br/>(B, 3, 512, 512)"] --> S0["Swin Stage 0 (1/4)<br/>f0: (B, 96, 128, 128)"]
    S0 --> S1["Swin Stage 1 (1/8)<br/>f1: (B, 192, 64, 64)"]
    S1 --> S2["Swin Stage 2 (1/16)<br/>f2: (B, 384, 32, 32)"]
    S2 --> S3["Swin Stage 3 (1/32 Bottleneck)<br/>f3: (B, 768, 16, 16)"]

    S3 --> D3["dec3: UpSkipBlock<br/>Up(16->32) + Concat(f2) -> (B, 384, 32, 32)"]
    S2 -.->|"Skip Connection (384 ch)"| D3

    D3 --> D2["dec2: UpSkipBlock<br/>Up(32->64) + Concat(f1) -> (B, 192, 64, 64)"]
    S1 -.->|"Skip Connection (192 ch)"| D2

    D2 --> D1["dec1: UpSkipBlock<br/>Up(64->128) + Concat(f0) -> (B, 96, 128, 128)"]
    S0 -.->|"Skip Connection (96 ch)"| D1

    D1 --> UH["up_half: UpRefineBlock<br/>Up(128->256) + ConvBlock -> (B, 48, 256, 256)"]
    UH --> UF["up_full: UpRefineBlock<br/>Up(256->512) + ConvBlock -> (B, 24, 512, 512)"]
    UF --> HEAD["head: Conv2d(24 -> 1, 1x1)<br/>Logits: (B, 1, 512, 512)"]
    HEAD --> SIG["Sigmoid + Threshold<br/>İkili Polip Maskesi"]
```

---

## 2. Modül Bazlı Parametre ve Ağırlık Dağılımı

| Bileşen | Katman / Yapı | Çıkış Boyutu (`B=1`) | Parametre Sayısı | Oran (%) |
| :--- | :--- | :---: | :---: | :---: |
| **`encoder`** | `swin_tiny_patch4_window7_224` (4 aşama) | `[96, 192, 384, 768]` | 27.517.818 | %79.61 |
| **`dec3`** | `UpSkipBlock(768 + 384 → 384)` | `(1, 384, 32, 32)` | 5.309.952 | %15.36 |
| **`dec2`** | `UpSkipBlock(384 + 192 → 192)` | `(1, 192, 64, 64)` | 1.327.872 | %3.84 |
| **`dec1`** | `UpSkipBlock(192 + 96 → 96)` | `(1, 96, 128, 128)` | 332.160 | %0.96 |
| **`up_half`** | `UpRefineBlock(96 → 48)` | `(1, 48, 256, 256)` | 62.400 | %0.18 |
| **`up_full`** | `UpRefineBlock(48 → 24)` | `(1, 24, 512, 512)` | 15.648 | %0.05 |
| **`head`** | `Conv2d(24 → 1, kernel_size=1)` | `(1, 1, 512, 512)` | 25 | <%0.01 |
| **TOPLAM** | **Tümü Eğitilebilir (End-to-End)** | **`(1, 1, 512, 512)`** | **34.565.875 (34.57 M)** | **%100.00** |

- **Kaydedilen Checkpoint Boyutu (`runs/weights/best.pt`):** **131.94 MB** (FP32 ağırlıklar + yapılandırma meta verileri).

---

## 3. Kayıp Fonksiyonu (BCE + Per-Image Soft Dice Loss)

Polip segmentasyonunda polip pikselleri tüm görüntünün ortalama yalnızca **%7–8**'ini oluşturduğundan sınıf dengesizliği (class imbalance) kritik bir problemdir. Bu nedenle `src/train.py` içinde FP16 altında sayısal kararlılık için `float32` hassasiyetinde hesaplanan bileşik **BCE + Soft Dice Loss** kullanılmıştır:

$$\mathcal{L}_{\text{total}} = 0.5 \cdot \mathcal{L}_{\text{BCEWithLogits}}(\hat{z}, y) + 0.5 \cdot \mathcal{L}_{\text{SoftDice}}(\sigma(\hat{z}), y)$$

$$\mathcal{L}_{\text{SoftDice}}(p, y) = 1 - \frac{1}{N} \sum_{i=1}^{N} \frac{2 \sum_{h,w} p_{i,h,w} y_{i,h,w} + s}{\sum_{h,w} p_{i,h,w} + \sum_{h,w} y_{i,h,w} + s}, \quad s = 1.0$$

- **Görüntü Başına (Per-Image) Dice ve $s = 1.0$ Avantajı:** Polip içermeyen (`NonPolyp`, `PolypGen-Negatives` vb.) negatif karelerde $y = 0$ iken model sıfıra yakın olasılık ürettiğinde skor $1.0$'a yaklaşır; yanlış pozitif ürettiğinde ise doğrudan cezalandırılır.

---

## 4. Eğitim Hiperparametreleri ve Optimizasyon Ayarları

| Parametre | Yapılandırma (`configs/train_swin_unet.yaml`) | Gerçekleşen 15-Epoch Final Koşusu |
| :--- | :--- | :--- |
| **Giriş Çözünürlüğü** | `512 × 512` (RGB, ImageNet norm.) | `512 × 512` |
| **Batch Size** | `4` (OOM korumalı otomatik düşürme + `grad_accum`) | `4` (OOM yaşanmadı, `grad_accum=1`) |
| **Epoch Sayısı** | `50` (erken durdurma `patience=10`) | `15` epoch (En iyi ağırlık: **Epoch 14**) |
| **Optimizasyon** | `AdamW` (`lr=1.0e-4`, `weight_decay=1.0e-4`) | `AdamW`, gradyan kırpma `max_norm=1.0` |
| **Öğrenme Oranı Planı** | `CosineAnnealingLR` (`eta_min=1.0e-6`) | `9.89e-5` (Ep.1) → `1.00e-6` (Ep.15) |
| **Karma Hassasiyet & Bellek** | `AMP (FP16)` + `channels_last=True` | Aktif — sabit pik eğitim VRAM: **2.96 GB** |
| **Veri Artırma (Yalnızca Train)** | HorizontalFlip (`0.5`), VerticalFlip (`0.2`), Affine (`±20°`, ölçek `0.88–1.12`), BrightnessContrast (`0.2`) | Aktif (`Albumentations 2.0.8`) |
| **Tekrarlanabilirlik** | `seed = 42` | Aktif (Python, NumPy, PyTorch) |
| **Toplam Eğitim Süresi** | RTX 4050 6 GB hedefi (~6 saat) | **360.7 dk (~6.01 saat)**, ort. **24.05 dk/epoch** |

---

## 5. Donanım, VRAM ve Çıkarım Hızı (FPS) Bulguları

Ölçümler `src/benchmark_inference.py` ile **NVIDIA GeForce RTX 4050 Laptop GPU (6.00 GB VRAM)**, **PyTorch 2.6.0+cu124**, **CUDA 12.4** üzerinde `512×512`, `batch_size=1`, `20 warm-up + 100 senkronize iterasyon` protokolüyle alınmıştır:

| Çıkarım Modu | Ort. Gecikme (ms) | Std (ms) | P95 (ms) | Çıkarım Hızı (FPS) | Tepe GPU VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP32 (Standart)** | 44.05 | 3.69 | 48.24 | 22.70 | 315.26 (0.31 GB) |
| **AMP FP16 (Karma Hassasiyet)** | **32.33** | 8.18 | **44.54** | **30.93** | 333.90 (0.33 GB) |

- **Gerçek Zamanlı Performans:** AMP FP16 ile **30.93 FPS** (**32.33 ms/kare**) hızına ulaşılarak standart 30 FPS endoskopi video akışına uygun gerçek zamanlı segmentasyon kapasitesi ve NFR-04 (`< 1000 ms`) gereksinimi fazlasıyla karşılanmıştır (**1.36×** hızlanma, **%26.6** gecikme azalması).
- **Eğitim vs. Çıkarım VRAM Verimliliği:** Eğitimde `batch_size=4` ile pik VRAM yalnızca **2.96–3.67 GB** (6 GB sınırının %49–%61'i) seviyesinde kalmış; çıkarımda ise yalnızca **~0.33 GB** bellek kullanılmıştır.
