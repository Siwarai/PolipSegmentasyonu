# Çok Merkezli Gastrointestinal Endoskopi Görüntülerinde Swin-UNet Tabanlı Otomatik Polip Segmentasyonu, Performans Analizi ve Karar Destek Arayüzü

**Yazar:** Alişan Yatmaz  
**Öğrenci Numarası:** 230542003  
**Kurum:** Fırat Üniversitesi, Teknoloji Fakültesi, Yazılım Mühendisliği Bölümü  
**Ders / Alan:** Sayısal Görüntü İşleme ve Derin Öğrenme Proje Raporu  
**Tarih:** Aralık 2026  

---

## Öz

Kolorektal kanser, dünya genelinde kansere bağlı ölümlerin önde gelen nedenleri arasında yer almakta olup erken evrede kolonoskopi sırasında tespit edilip çıkarılan polipler hastalık riskini belirgin biçimde azaltmaktadır. Ancak poliplerin boyut, şekil ve doku açısından yüksek değişkenlik göstermesi, ışık parlamaları, hareket bulanıklığı ve endoskopi cihazları arası görüntüleme farklılıkları nedeniyle manuel tespit sırasında özellikle küçük ve düz lezyonlar gözden kaçabilmektedir. Bu çalışmada, farklı hastanelerden ve beş ayrı endoskopi görüntüleme modalitesinden (WLI, NBI, BLI, FICE, LCI) derlenen **14 klinik veri seti** (toplam **38.935 ham**, alt örnekleme sonrası **16.753 aktif görüntü-maske çifti**, **5.46 GB**) birleştirilerek genelleme gücü yüksek, veri sızıntısından arındırılmış bir segmentasyon veri havuzu oluşturulmuştur. Birincil model olarak ImageNet-1K ön eğitimli hiyerarşik **Swin-Tiny** (`swin_tiny_patch4_window7_224`) kodlayıcısı ile 4 ölçekli atlama bağlantılı (skip-connection) U-Net çözücüsünü birleştiren **Swin-UNet** mimarisi (`34.57 M` parametre) geliştirilmiştir. Model, tüketici sınıfı **NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)** üzerinde otomatik karma hassasiyet (**AMP FP16**), `channels_last` bellek düzeni ve bileşik **BCE + Görüntü Başına Soft Dice** kayıp fonksiyonu ile 15 epoch (~6.01 saat) boyunca OOM hatası yaşanmadan (sabit **2.96 GB** pik VRAM) eğitilmiştir. Doğrulama kümesindeki **2.457** görüntü (**644.087.808 piksel**) üzerinde elde edilen sonuçlar; ortalama görüntü düzeyinde **%91.27 Dice** ve **%86.74 IoU**, global piksel düzeyinde ise **%92.88 Dice/F1-Score**, **%86.71 IoU**, **%94.19 Precision**, **%91.60 Recall**, **%99.56 Specificity** ve **%98.98 Accuracy** başarısına ulaşıldığını göstermiştir. Pozitif doğrulama görüntülerinde medyan Dice skoru **0.9550** olmuş ve örneklerin **%90.9**'unda `Dice >= 0.80` elde edilmiştir. Ayrıca AMP FP16 çıkarım modunda `512×512` çözünürlükte **30.93 FPS** (**32.33 ms/kare**) hızına ulaşılarak gerçek zamanlı kullanım kriteri karşılanmış; model, **Gradio** web arayüzü, terminal tabanlı **CLI** aracı ve **SQLite** deney/analiz veritabanı ile uçtan uca çalışan bir karar destek prototipine dönüştürülmüştür.

**Anahtar Kelimeler:** Polip Segmentasyonu, Endoskopi Görüntü İşleme, Swin-UNet, Vision Transformer, Karma Hassasiyet (AMP FP16), Çok Merkezli Klinik Veri Seti, Tıbbi Görüntü Analizi.

---

## 1. Giriş

Gastrointestinal sistemde gelişen adenomatöz polipler kolorektal kanserin başlıca öncül lezyonlarıdır. Kolonoskopi, bu lezyonların erken tanısı ve polipektomi ile çıkarılması için altın standart tanı yöntemidir. Bununla birlikte klinik literatürde kolonoskopi sırasında küçük, yassı (sessile) veya mukoza kıvrımları arasında gizlenen poliplerin kayda değer bir oranının gözden kaçabildiği raporlanmaktadır. Sayısal görüntü işleme ve derin öğrenme tabanlı otomatik piksel düzeyi segmentasyon sistemleri, endoskopiste gerçek zamanlı görsel destek sağlayarak tespit hassasiyetini artırma potansiyeline sahiptir.

Tıbbi endoskopi görüntülerinde yüksek doğruluklu segmentasyon elde etmenin önündeki temel zorluklar şunlardır:
1. **Alan Kayması (Domain Shift):** Farklı hastanelerdeki endoskopi cihazları, ışık kaynakları ve görüntüleme modaliteleri (WLI, NBI, BLI, FICE, LCI) arasında belirgin renk ve kontrast farkları bulunur.
2. **Sınıf Dengesizliği ve Yanlış Pozitifler:** Polip pikselleri görüntü alanının ortalama yalnızca %7'sini kaplar; polip içermeyen normal mukoza, Barrett özofagusu (BE) veya tümör gibi polip dışı patolojilerde modelin yanlış alarm üretmemesi gerekir.
3. **Donanım Kısıtları:** Klinik karar destek prototiplerinin yüksek maliyetli veri merkezi GPU'ları yerine yerel dizüstü GPU'larda (ör. 6 GB VRAM) hem eğitilebilir hem de gerçek zamanlı (>25–30 FPS) çalışabilir olması önemlidir.

Bu projenin temel katkıları üç eksende özetlenebilir:
- **Çok Merkezli ve Sızıntısız Veri Havuzu:** 14 ayrı klinik veri seti tek bir standart ikili maske şemasında (`0/255`) birleştirilmiş, polip dışı negatif kareler (`NonPolyp`, `PolypGen-Negatives`) otomatik sıfır maske üretimiyle havuza dahil edilmiş ve `SUN-SEG-Merged` seti `train_only` kuralıyla izole edilerek doğrulama sızıntısı önlenmiştir.
- **Yüksek Doğruluklu ve Bellek Verimli Swin-UNet Hattı:** Küresel bağlamı yakalayan Swin-Tiny kodlayıcısı ile ince sınır detaylarını koruyan U-Net çözücüsü, RTX 4050 6 GB VRAM sınırına tam uyumlu AMP FP16 + `channels_last` hattıyla eğitilmiştir.
- **Uçtan Uca Analiz ve Uygulama Ekosistemi:** Nicel değerlendirme (Confusion Matrix, eşik duyarlılığı, FPS/VRAM benchmark, TP/FP/FN hata haritaları), Gradio web arayüzü, CLI çıkarım aracı ve SQLite kayıt veritabanı eksiksiz biçimde geliştirilmiştir.

---

## 2. Materyal ve Metot

### 2.1. Çok Merkezli Veri Seti Havuzu ve Ön İşleme

Çalışmada toplam **5.46 GB** ham veri hacmine sahip 14 klinik endoskopi veri seti kullanılmıştır (`configs/data_polyp.yaml`). Tüm renkli/JPEG sıkıştırmalı maskeler (`BKAI-NeoPolyp`, `PolypGen2021`, `PolypDB`, `PolypGen-Video`, `CPD1K`) kenar sıkıştırma gürültüsü histogram analizleriyle incelenerek temiz tek kanallı (`0/255`) `.png` formatına dönüştürülmüştür. `EDD2020` veri setindeki 386 görüntü hem `bbox/` hem `masksPerClass/polyp/` üzerinden çapraz kontrol edilerek 127 pozitif görüntü `EDD2020-Polyp` altına, polip içermeyen 259 görüntü (`BE`, `suspicious`, `HGD`, `cancer`) ise `src/make_zero_masks.py` ile üretilen özgün çözünürlüklü siyah (`0`) maskelerle `NonPolyp` altına ayrılmıştır.

Ardışık video karelerindeki aşırı benzerliği azaltmak ve RTX 4050 üzerinde ~6 saatlik eğitim bütçesini korumak için video setlerine kontrollü atlama (`stride`) uygulanmıştır (`PolypGen-Video`: `stride=2`, `PolypGen-Negatives`: `stride=4`, `SUN-SEG-Merged`: `stride=5`). `SUN-SEG-Merged` alt kümesi diğer setlerden 256×256 kopyalar barındırabildiğinden `train_only: true` işaretlenerek yalnızca eğitimde kullanılmıştır. Kalan 13 set `seed = 42` ile her veri setinden orantılı (stratifiye) `%80 Eğitim / %20 Doğrulama` olarak bölünmüştür.

| Veri Seti | Ham Çift | Stride | Aktif Çift | Train | Val | Pozitif | Negatif | Not |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **SUN-SEG-Merged** | 22.330 | 5 | 4.466 | 4.466 | 0 | 4.466 | 0 | `train_only` |
| **PolypDB** | 3.934 | 1 | 3.934 | 3.147 | 787 | 3.934 | 0 | 3 merkez, 5 modalite |
| **PolypGen2021** | 1.537 | 1 | 1.537 | 1.230 | 307 | 1.412 | 125 | Karma (6 hastane) |
| **PolypGen-Video** | 2.225 | 2 | 1.113 | 890 | 223 | 846 | 267 | Karma video sekansları |
| **PolypGen-Negatives** | 4.275 | 4 | 1.069 | 855 | 214 | 0 | 1.069 | Negatif (HD, 0 maske) |
| **Kvasir-SEG** | 1.000 | 1 | 1.000 | 800 | 200 | 1.000 | 0 | Ana polip seti |
| **BKAI-NeoPolyp** | 1.000 | 1 | 1.000 | 800 | 200 | 1.000 | 0 | Yüksek çözünürlüklü |
| **CPD1K** | 1.000 | 1 | 1.000 | 800 | 200 | 1.000 | 0 | Zorlu kolonoskopi |
| **CVC-ClinicDB** | 612 | 1 | 612 | 490 | 122 | 612 | 0 | Destekleyici set |
| **CVC-ColonDB** | 380 | 1 | 380 | 304 | 76 | 380 | 0 | Farklı açılar |
| **NonPolyp (EDD2020)** | 259 | 1 | 259 | 207 | 52 | 0 | 259 | Polip dışı lezyonlar |
| **ETIS-Larib** | 196 | 1 | 196 | 157 | 39 | 196 | 0 | Çok küçük polipler |
| **EDD2020-Polyp** | 127 | 1 | 127 | 102 | 25 | 127 | 0 | EDD2020 polip |
| **CVC-300** | 60 | 1 | 60 | 48 | 12 | 60 | 0 | EndoScene alt kümesi |
| **TOPLAM (14 SET)** | **38.935** | — | **16.753** | **14.296 (%85.3)** | **2.457 (%14.7)** | **15.033 (%89.7)** | **1.720 (%10.3)** | **0 bozuk / 0 eksik** |

![Veri Seti Dağılımı](../runs/plots/dataset_split.png)

Tüm görüntüler `512×512` çözünürlüğe ölçeklenmiş, ImageNet ortalama (`[0.485, 0.456, 0.406]`) ve standart sapması (`[0.229, 0.224, 0.225]`) ile normalize edilmiştir. Maskeler `(m > 0).astype("float32")` kuralıyla kesin ikili `{0.0, 1.0}` formatına dönüştürülmüştür. Aşırı öğrenmeyi (overfitting) önlemek için **yalnızca eğitim kümesine** Albumentations ile yatay çevirme (`p=0.5`), dikey çevirme (`p=0.2`), afin ölçekleme/öteleme/döndürme (`±20°`, `0.88–1.12`, `p=0.5`) ve parlaklık-kontrast değişimi (`±0.2`, `p=0.5`) uygulanmıştır.

### 2.2. Swin-UNet Mimarisi

Birincil segmentasyon mimarisi (`src/models/swin_unet.py`), **34.565.875** (`34.57 M`) eğitilebilir parametreden oluşmaktadır:
- **Kodlayıcı (Encoder — `27.52 M` parametre, %79.6):** `timm` kütüphanesinden ImageNet-1K ön eğitimli `swin_tiny_patch4_window7_224` (`img_size=512`, `features_only=True`) omurgası 4 aşamada sırasıyla `96@128×128`, `192@64×64`, `384@32×32` ve `768@16×16` öznitelik haritaları üretir. Kaydırılmış pencere öz-dikkat mekanizması, klasik CNN'lerin sınırlı alıcı alanına kıyasla endoskopi görüntüsündeki uzun menzilli anatomik bağlamı yakalar.
- **Çözücü (Decoder — `7.05 M` parametre, %20.4):** En derin `768@16×16` öznitelikten başlayarak 3 atlama bağlantılı (`UpSkipBlock`: `dec3`, `dec2`, `dec1`) ve 2 kademeli yukarı örnekleme (`UpRefineBlock`: `up_half`, `up_full`) bloğu üzerinden çift `Conv2d(3×3) + BatchNorm2d + GELU` katmanlarıyla `512×512` uzamsal çözünürlüğü geri kazanır. Son `1×1 Conv2d(24 → 1)` başlığı ham logit haritası üretir.

### 2.3. İleri/Geri Yayılım (Forward / Backward Pass) ve Donanım Optimizasyonu

Eğitim döngüsünde (`src/train.py`) her mini-yığın (`batch_size=4`):
1. **İleri Yayılım (Forward Pass):** Girdi tensörü `channels_last` düzeniyle GPU'ya aktarılır; `torch.amp.autocast("cuda", dtype=torch.float16)` altında konvolüsyon ve matris çarpımları Tensor Core birimleri üzerinde FP16 hassasiyetinde çalıştırılır.
2. **Kayıp ve Geri Yayılım (Backward Pass):** Sayısal kararlılık için kayıp fonksiyonu `float32` uzayında hesaplanır; `GradScaler` ile ölçeklenen kayıptan geri yayılım alınır. Transformer katmanlarında gradyan patlamasını engellemek amacıyla `clip_grad_norm_(max_norm=1.0)` uygulanarak `AdamW` ağırlık güncellemesi yapılır.
3. **Otomatik OOM Koruması:** 6 GB VRAM sınırının aşılması durumunda `batch_size` otomatik olarak yarıya indirilip `grad_accum` iki katına çıkarılacak şekilde savunmalı mekanizma eklenmiştir (mevcut 15 epoch eğitimde pik VRAM **2.96 GB**'ta kaldığından OOM yaşanmamıştır).

### 2.4. Kayıp Fonksiyonu (BCE + Soft Dice Loss)

Piksel düzeyi olasılık kalibrasyonu ile bölge örtüşmesini birlikte optimize etmek için bileşik **BCE + Per-Image Soft Dice Loss** kullanılmıştır:

$$\mathcal{L} = 0.5 \cdot \mathcal{L}_{\text{BCEWithLogits}}(\hat{z}, y) + 0.5 \cdot \left(1 - \frac{1}{N}\sum_{i=1}^{N} \frac{2 \sum p_i y_i + 1.0}{\sum p_i + \sum y_i + 1.0}\right)$$

Burada $p_i = \sigma(\hat{z}_i)$ tahmin olasılık haritasını, $y_i \in \{0, 1\}$ gerçek ikili maskeyi gösterir. Görüntü başına hesaplanan $s = 1.0$ düzleştirme terimi, polip içermeyen negatif karelerde yanlış pozitifleri etkin biçimde bastırır.

### 2.5. Değerlendirme Metrikleri

Model başarısı piksel bazlı $TP, TN, FP, FN$ sayıları üzerinden standart tıbbi segmentasyon metrikleriyle ölçülmüştür:

$$\text{Dice} = \frac{2TP}{2TP + FP + FN}, \quad \text{IoU} = \frac{TP}{TP + FP + FN}, \quad \text{Precision} = \frac{TP}{TP + FP}$$

$$\text{Recall} = \frac{TP}{TP + FN}, \quad \text{Specificity} = \frac{TN}{TN + FP}, \quad \text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

---

## 3. Deneysel Bulgular

### 3.1. Donanım ve Hiperparametre Yapılandırması

| Parametre | Değer |
| :--- | :--- |
| **Cihaz & GPU** | MSI Cyborg 15 A13VE — NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM) |
| **İşlemci & RAM** | 13th Gen Intel Core i5-13420H, 16 GB DDR5 |
| **Yazılım Ortamı** | Windows 11, Python 3.12.7, PyTorch 2.6.0+cu124, CUDA 12.4, `timm 1.0.32`, `albumentations 2.0.8` |
| **Giriş Boyutu / Batch / Epoch** | `512 × 512`, `batch_size = 4`, `15 epoch` (ort. `24.05 dk/epoch`, toplam `6.01 saat`) |
| **Optimizasyon & Planlayıcı** | `AdamW` (`lr = 1e-4`, `weight_decay = 1e-4`) + `CosineAnnealingLR` (`eta_min = 1e-6`) |
| **Hassasiyet & Bellek Düzeni** | `AMP (FP16)` + `channels_last=True` + `seed = 42` |

### 3.2. Eğitim ve Doğrulama Eğrileri

15 epoch boyunca eğitim kaybı (`train_loss`) `0.3951`'den **`0.0553`**'e, doğrulama kaybı (`val_loss`) ise `0.2224`'ten **`0.0683`**'e (Epoch 14) düzenli biçimde düşmüştür. Aşırı öğrenme belirtisi gözlenmeden doğrulama ortalama görüntü Dice skoru `0.7854`'ten **`0.9127`**'ye, IoU skoru `0.7221`'den **`0.8674`**'e (Epoch 15'te `0.8676`) yükselmiştir.

| Epoch | `train_loss` | `val_loss` | `val_dice` | `val_iou` | `lr` | Süre (dk) | Peak VRAM (GB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 0.3951 | 0.2224 | 0.7854 | 0.7221 | 9.89e-5 | 24.70 | 3.67 |
| **3** | 0.1708 | 0.1753 | 0.8246 | 0.7637 | 9.05e-5 | 24.83 | 2.96 |
| **6** | 0.1172 | 0.1045 | 0.8712 | 0.8164 | 6.58e-5 | 23.84 | 2.96 |
| **9** | 0.0850 | 0.0863 | 0.8919 | 0.8430 | 3.52e-5 | 23.85 | 2.96 |
| **12** | 0.0625 | 0.0734 | 0.9064 | 0.8606 | 1.05e-5 | 23.98 | 2.96 |
| **14 (En İyi)** | **0.0562** | **0.0683** | **0.9127** | **0.8674** | 2.08e-6 | 24.06 | 2.96 |
| **15 (Son)** | 0.0553 | 0.0689 | 0.9124 | 0.8676 | 1.00e-6 | 23.99 | 2.96 |

![Eğitim Eğrileri](../runs/plots/training_curves.png)

### 3.3. Piksel Bazlı Confusion Matrix Analizi

En iyi model ağırlığı (`runs/weights/best.pt`, `131.94 MB`) tüm doğrulama kümesindeki **2.457 görüntü** (`644.087.808` piksel) üzerinde `threshold = 0.50` ile değerlendirilmiştir (`src/plot_confusion_matrix.py`):

| Bileşen | Piksel Sayısı | Sınıf İçi (Satır) Oranı | Toplam Oran |
| :--- | :---: | :---: | :---: |
| **TN** (Doğru Negatif / Arka Plan) | 594.568.337 | %99.56 | %92.31 |
| **FP** (Yanlış Pozitif) | 2.646.173 | %0.44 | %0.41 |
| **FN** (Yanlış Negatif) | 3.937.007 | %8.40 | %0.61 |
| **TP** (Doğru Pozitif / Polip) | 42.936.291 | %91.60 | %6.67 |

- **Precision:** `%94.19` | **Recall (Sensitivity):** `%91.60` | **Specificity:** `%99.56` | **F1-Score / Global Dice:** `%92.88` | **Global IoU:** `%86.71` | **Accuracy:** `%98.98`.

![Confusion Matrix](../runs/plots/confusion_matrix.png)

### 3.4. Eşik Değeri (`0.3 – 0.8`) Duyarlılık Analizi

Modelin olasılık kalibrasyonunu ve eşik hassasiyetini ölçmek amacıyla tek ileri geçişte 6 eşik değeri incelenmiştir (`src/analyze_thresholds.py`):

| Eşik | Dice (Piksel) | IoU (Piksel) | Precision | Recall | F1-Score | Ort. Görüntü Dice |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.3 ★** | **0.9294** | **0.8680** | 0.9331 | **0.9256** | **0.9294** | **0.9131** |
| **0.4** | 0.9292 | 0.8678 | 0.9379 | 0.9207 | 0.9292 | 0.9130 |
| **0.5** | 0.9288 | 0.8671 | 0.9419 | 0.9160 | 0.9288 | 0.9127 |
| **0.6** | 0.9280 | 0.8658 | 0.9457 | 0.9110 | 0.9280 | 0.9130 |
| **0.7** | 0.9268 | 0.8635 | 0.9498 | 0.9048 | 0.9268 | 0.9123 |
| **0.8** | 0.9243 | 0.8592 | **0.9549** | 0.8955 | 0.9243 | 0.9108 |

Dice skorunun `0.3–0.8` gibi geniş bir aralıkta yalnızca `%0.51` sapma (`0.9243–0.9294`) göstermesi, modelin arka plan ve polip sınırlarında oldukça keskin ve iyi kalibre edilmiş olasılıklar ürettiğini kanıtlamaktadır. Klinik tarama senaryolarında (lezyon kaçırmanın maliyeti yüksek olduğundan) yüksek Recall sağlayan `0.3–0.4` eşiği, düşük yanlış alarm istenen senaryolarda ise `0.5–0.6` eşiği önerilir.

![Eşik Duyarlılık Analizi](../runs/plots/threshold_analysis.png)

### 3.5. Çıkarım Hızı (FPS) ve GPU VRAM Benchmark Sonuçları

RTX 4050 üzerinde `512×512`, `batch_size = 1` için 20 warm-up + 100 senkronize iterasyonla yapılan ölçüm sonuçları (`src/benchmark_inference.py`):

| Çıkarım Modu | Ort. Gecikme (ms) | Std (ms) | P95 (ms) | FPS | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP32 (Standart)** | 44.05 | 3.69 | 48.24 | 22.70 | 315.26 |
| **AMP FP16 (Karma Hassasiyet)** | **32.33** | 8.18 | **44.54** | **30.93** | 333.90 |

AMP FP16 modu, gecikmeyi **%26.6** azaltarak **1.36×** hızlanma ve **30.93 FPS** ile gerçek zamanlı video akışı hızına ulaşmıştır. Her iki mod da 6 GB VRAM'in yalnızca **~%5.5**'ini (`~0.33 GB`) kullanmaktadır.

![Benchmark Karşılaştırması](../runs/plots/benchmark_comparison.png)

### 3.6. Nitel Görsel Analiz ve Hata Haritası (TP / FP / FN)

Doğrulama setindeki **2.116** pozitif görüntünün detaylı skor dağılımı (`src/plot_error_analysis.py`):
- **Pozitif Ortalama Dice:** `0.9057 ± 0.1598` (**Medyan: `0.9550`**)
- **Pozitif Ortalama IoU:** `0.8531 ± 0.1777` (**Medyan: `0.9138`**)
- **Yüksek Başarı Oranı:** Örneklerin **%78.7**'sinde (`1.666`) `Dice >= 0.90`, **%90.9**'unda (`1.924`) `Dice >= 0.80` elde edilirken yalnızca **%3.2**'sinde (`68`) `Dice < 0.50` gözlenmiştir.
- **Zor Vaka İncelemesi:** En düşük skorlu 4 örneğin tamamı `PolypGen2021` ve `PolypGen-Video` setlerindeki aşırı hareket bulanıklığı, güçlü speküler ışık yansıması ve mukoza kıvrımına gömülü düşük kontrastlı düz lezyonlardan oluşmaktadır.

![Örnek Tahminler](../runs/plots/sample_predictions.png)

![Hata Analizi](../runs/plots/error_analysis.png)

### 3.7. Gradio Web Arayüzü, CLI Aracı ve SQLite Veritabanı Katmanı

Eğitilen modelin son kullanıcı ve araştırmacılar tarafından pratik biçimde kullanılabilmesi için iki ayrı arayüz geliştirilmiştir:
- **Gradio Web Arayüzü (`src/app_gradio.py`):** Kullanıcının gerçek endoskopi görüntüsü yükleyip `0.30–0.90` aralığında eşik seçmesine, yarı saydam yeşil overlay + kontur ve ikili maskeyi anlık görmesine, polip alanı (%), güven skoru ve çıkarım süresini (ms) incelemesine olanak tanır. Her analiz otomatik olarak `database/polip_kayitlari.db` içindeki `inference_logs` tablosuna (ilgili `training_runs.run_id` ile ilişkili biçimde) kaydedilir ve 2. sekmede son 20 kayıt görüntülenir. Arayüzde NFR-05 kapsamında kesin tıbbi tanı yerine karar destek uyarısı yer alır.
- **Terminal Çıkarım Aracı (`src/predict_cli.py`):** Tek görüntü veya klasörler üzerinde toplu maske ve overlay çıktısı üreten hafif CLI aracıdır.

---

## 4. Tartışma ve Sonuç

Bu çalışmada, 14 çok merkezli klinik endoskopi veri seti üzerinde eğitilen **Swin-UNet** mimarisinin, yalnızca 6 GB VRAM'e sahip yerel bir dizüstü GPU (RTX 4050) ile yüksek segmentasyon doğruluğu (**%91.27** ortalama görüntü Dice, **%92.88** global piksel Dice, **%99.56** özgüllük) ve gerçek zamanlı çıkarım hızı (**30.93 FPS**) sunabildiği deneysel olarak gösterilmiştir. `NonPolyp` ve `PolypGen-Negatives` negatif karelerinin eğitime dahil edilmesi, polipsiz bölgelerde yanlış pozitif oranını `%0.44` seviyesinde tutmada kritik rol oynamıştır.

**Kısıtlar ve Gelecek Çalışmalar:**
1. Model yalnızca eğitildiği gastrointestinal endoskopi alanına özgüdür; MR/BT gibi radyoloji görüntüleri kapsam dışıdır.
2. Hareket bulanıklığı ve yoğun ışık parlaması içeren video karelerindeki (`%3.2` zor vaka) başarımı artırmak için ardışık video karelerinden zamansal bağlam (temporal attention / tracking) kullanımı ve çıkarım zamanı artırma (TTA) gelecek çalışmalarda incelenebilir.
3. Modelin klinik donanımlara entegrasyonu için `ONNX` / `TensorRT (FP16/INT8)` dışa aktarımı ve alternatif örnek segmentasyonu yaklaşımı olarak `YOLOv8-seg` / `YOLOv11-seg` ile nicel karşılaştırma yapılması hedeflenmektedir.

---

## Kaynaklar

1. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI 2015*, 234–241.
2. Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., & Guo, B. (2021). Swin Transformer: Hierarchical Vision Transformer using Shifted Windows. *IEEE/CVF ICCV 2021*, 10012–10022.
3. Jha, D., Smedsrud, P. H., Riegler, M. A., Halvorsen, P., de Lange, T., Johansen, D., & Johansen, H. D. (2020). Kvasir-SEG: A Segmented Polyp Dataset. *MultiMedia Modeling (MMM 2020)*, 451–462.
4. Bernal, J., Sánchez, F. J., Fernández-Esparrach, G., Gil, D., Rodríguez, C., & Vilariño, F. (2015). WM-DOVA maps for accurate polyp highlighting in colonoscopy: Validation vs. saliency maps from physicians. *Computerized Medical Imaging and Graphics*, 43, 99–111 (CVC-ClinicDB).
5. Silva, J., Histace, A., Romain, O., Dray, X., & Granado, B. (2014). Toward embedded detection of polyps in WCE images for early diagnosis of colorectal cancer. *IJCARS*, 9(2), 283–293 (ETIS-LaribPolypDB).
6. Ali, S., Dmitrieva, M., Ghatwary, N., et al. (2021). Deep learning for detection and segmentation of artefact and disease instances in gastrointestinal endoscopy. *Medical Image Analysis*, 70, 102002 (EDD2020).
7. Ali, S., Jha, D., Ghatwary, N., et al. (2023). A multi-centre polyp detection and segmentation dataset for generalisability assessment. *Scientific Data*, 10, 75 (PolypGen2021).
8. Jha, D., et al. (2025). PolypDB: A Curated Multi-Center Dataset for Development of AI Algorithms in Colonoscopy. *Scientific Data* / Simula Research Laboratory.
9. Ji, G.-P., Xiao, G., Chou, Y.-C., Fan, D.-P., Zhao, K., Chen, G., & Van Gool, L. (2022). Video Polyp Segmentation: A Deep Learning Perspective. *Machine Intelligence Research*, 19, 531–549 (SUN-SEG).
10. Lan, P. N., An, N. S., Hang, D. V., et al. (2021). NeoUNet: Towards Accurate Colon Polyp Segmentation and Neoplasm Detection. *ISVC 2021* (BKAI-IGH NeoPolyp).
