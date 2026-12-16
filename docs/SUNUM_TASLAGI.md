# PolipSegmentasyonu — Akademik Proje Sunum Taslağı (13 Slayt)

**Hazırlayan:** Alişan Yatmaz (230542003) — Fırat Üniversitesi, Teknoloji Fakültesi, Yazılım Mühendisliği Bölümü  
**Tahmini Sunum Süresi:** 10–12 dakika (~45–55 sn/slayt)

---

## Slayt 1 — Kapak
- **Başlık:** PolipSegmentasyonu: Çok Merkezli Endoskopi Görüntülerinde Swin-UNet Tabanlı Otomatik Polip Segmentasyonu
- **İçerik Maddeleri:**
  - Sayısal Görüntü İşleme ve Derin Öğrenme Projesi
  - Alişan Yatmaz (`230542003`) — Fırat Üniversitesi, Yazılım Mühendisliği
  - GitHub & Model Ağırlıkları (`v1.0`): `github.com/Siwarai/PolipSegmentasyonu`
- **Görsel:** *(Kapak arka planı için `runs/plots/sample_predictions.png` içinden tek bir polip overlay kesiti)*

---

## Slayt 2 — Problem Tanımı ve Klinik Motivasyon
- **Başlık:** Kolonoskopide Neden Otomatik Polip Segmentasyonu?
- **İçerik Maddeleri:**
  - Kolorektal kanserin erken önlenmesinde poliplerin kolonoskopi sırasında tespiti kritik öneme sahiptir.
  - Küçük, düz (sessile) polipler, mukoza kıvrımları, ışık parlamaları ve hareket bulanıklığı insan kaynaklı kaçırma riskini artırır.
  - Farklı hastane cihazları ve görüntüleme modaliteleri (WLI, NBI, BLI, FICE, LCI) arasında güçlü genelleme gereklidir.
- **Görsel:** *(Şematik problem özeti — görsel gerekmez veya `runs/plots/sample_predictions.png` sol sütun)*

---

## Slayt 3 — Proje Hedefleri ve Sistem Kapsamı
- **Başlık:** Uçtan Uca Sistem Mimarisi ve Hedefler
- **İçerik Maddeleri:**
  - **Yüksek Doğruluk:** Çok merkezli 14 klinik set ile piksel düzeyinde yüksek Dice / IoU ve düşük yanlış pozitif oranı.
  - **Yerel GPU Verimliliği:** 6 GB VRAM'li RTX 4050 Laptop GPU üzerinde AMP FP16 ile kararlı eğitim ve `< 1 sn` (gerçek zamanlı) çıkarım.
  - **Kullanılabilir Ürün:** Gradio web arayüzü, terminal CLI aracı ve SQLite (`polip_kayitlari.db`) analiz geçmişi veritabanı.
- **Görsel:** *(Basit 4 kutulu sistem akışı: 14 Veri Seti → Swin-UNet Eğitimi → Değerlendirme & Benchmark → Gradio/CLI + SQLite)*

---

## Slayt 4 — Çok Merkezli Veri Havuzu (14 Klinik Veri Seti)
- **Başlık:** 5.46 GB'lık Çok Merkezli Veri Havuzu ve Sızıntı Önleme Stratejisi
- **İçerik Maddeleri:**
  - **38.935 ham çift** (14 klinik veri seti) → dengeli `stride` sonrası **16.753 aktif çift** (**14.296 Train / 2.457 Val**, sıfır bozuk/eksik dosya).
  - Yanlış pozitifleri azaltmak için `EDD2020` (`NonPolyp`: 259) ve `PolypGen-Negatives` (1.069) negatif kareleri sıfır maskelerle dahil edildi (**%89.7 pozitif / %10.3 negatif**).
  - Veri sızıntısını (data leakage) önlemek için `SUN-SEG-Merged` `train_only: true` olarak yalnızca eğitimde kullanıldı.
- **Görsel:** `runs/plots/dataset_split.png`

---

## Slayt 5 — Veri Ön İşleme ve Artırma Hattı
- **Başlık:** Standartlaştırma, Maske Temizliği ve Veri Artırma
- **İçerik Maddeleri:**
  - Renkli/JPEG maskelerdeki sıkıştırma gürültüsü histogram analiziyle temizlenerek tek kanallı kesin ikili (`0/255` → `{0.0, 1.0}`) `.png` maskelere dönüştürüldü.
  - Tüm görüntüler `512×512` boyutlandırıldı ve ImageNet istatistikleriyle normalize edildi (`seed = 42` stratifiye `%80/%20` ayrım).
  - Yalnızca eğitim kümesine Albumentations ile yatay/dikey çevirme, afin döndürme/ölçekleme (`±20°`) ve parlaklık-kontrast artırma uygulandı.
- **Görsel:** *(Opsiyonel küçük akış diyagramı: Ham Görüntü + Maske → 512×512 Resize → Albumentations → Tensor)*

---

## Slayt 6 — Model Mimarisi: Swin-UNet ve Kayıp Fonksiyonu
- **Başlık:** Hibrit Swin-UNet Mimarisi (`34.57 M` Parametre)
- **İçerik Maddeleri:**
  - **Kodlayıcı (`27.52 M`):** `swin_tiny_patch4_window7_224` (`img_size=512`), 4 ölçekli kaydırılmış pencere öz-dikkat (`96, 192, 384, 768`).
  - **Çözücü (`7.05 M`):** 3 skip-connection (`dec3 → dec1`) + 2 kademeli yukarı örnekleme (`up_half`, `up_full`) + `1×1` segmentasyon başlığı.
  - **Bileşik Kayıp:** `0.5 × BCEWithLogits + 0.5 × Per-Image Soft Dice` (`s = 1.0`) ile sınıf dengesizliği ve negatif kare kontrolü.
- **Görsel:** *`docs/MODEL_ARCHITECTURE.md` içindeki Mermaid Encoder–Decoder diyagramı*

---

## Slayt 7 — Eğitim Süreci ve Donanım Optimizasyonu
- **Başlık:** RTX 4050 (6 GB VRAM) Üzerinde 15 Epoch Eğitim Sonuçları
- **İçerik Maddeleri:**
  - `AdamW (lr=1e-4)`, `CosineAnnealingLR`, `AMP FP16` ve `channels_last` ile toplam **6.01 saat** (`24.05 dk/epoch`), sabit **2.96 GB** pik VRAM (OOM yok).
  - `train_loss`: `0.3951 → 0.0553` | `val_loss`: `0.2224 → 0.0683` (düzenli yakınsama, aşırı öğrenme yok).
  - **En İyi Model (Epoch 14 — `best.pt`):** Ortalama Görüntü **Dice = `0.9127`**, **IoU = `0.8674`**.
- **Görsel:** `runs/plots/training_curves.png`

---

## Slayt 8 — Piksel Bazlı Confusion Matrix Sonuçları
- **Başlık:** 644 Milyon Piksel Üzerinde Nicel Performans (`Eşik = 0.50`)
- **İçerik Maddeleri:**
  - Doğrulama setindeki **2.457 görüntü / 644.087.808 piksel** üzerinde: **Precision = `%94.19`**, **Recall = `%91.60`**, **Specificity = `%99.56`**.
  - **Global Piksel Dice / F1-Score = `%92.88`**, **Global IoU = `%86.71`**, **Accuracy = `%98.98`**.
  - Arka plan piksellerinde yanlış pozitif oranı yalnızca **`%0.44`** düzeyinde tutulmuştur.
- **Görsel:** `runs/plots/confusion_matrix.png`

---

## Slayt 9 — Eşik Değeri (Threshold `0.3 – 0.8`) Duyarlılık Analizi
- **Başlık:** Olasılık Kalibrasyonu ve Eşik Kararlılığı
- **İçerik Maddeleri:**
  - Tek ileri geçişte 6 eşik değeri (`0.3–0.8`) test edildi; Dice skoru tüm aralıkta **`0.9243–0.9294`** bandında (`%0.51` sapma) son derece kararlı kaldı.
  - En yüksek Dice **`threshold = 0.3`** noktasında elde edildi (`Dice = 0.9294`, `IoU = 0.8680`, `Recall = 0.9256`).
  - Klinik kullanım tercihine göre hassasiyet (tarama: `0.3–0.4`) veya kesinlik (`0.5–0.6`) ayarı arayüzden anlık değiştirilebilir.
- **Görsel:** `runs/plots/threshold_analysis.png`

---

## Slayt 10 — Çıkarım Hızı (FPS) ve GPU VRAM Benchmark'ı
- **Başlık:** Gerçek Zamanlı Performans: FP32 vs. AMP FP16
- **İçerik Maddeleri:**
  - `512×512`, `batch_size = 1` (20 warm-up + 100 senkronize iterasyon): **FP32 = `44.05 ms (22.70 FPS)`** → **AMP FP16 = `32.33 ms (30.93 FPS)`**.
  - AMP FP16 ile **1.36× hızlanma** (`%26.6` gecikme azalması) sağlanarak **>30 FPS** gerçek zamanlı kolonoskopi video hızına ulaşıldı.
  - Çıkarımda pik VRAM yalnızca **`315–334 MB` (`~0.33 GB`)** — `best.pt` dosya boyutu `131.94 MB`.
- **Görsel:** `runs/plots/benchmark_comparison.png`

---

## Slayt 11 — Örnek Segmentasyonlar ve Hata Analizi (TP / FP / FN)
- **Başlık:** Başarılı Vakalar ve Klinik Zorluklar
- **İçerik Maddeleri:**
  - **2.116** pozitif doğrulama görüntüsünde **Medyan Dice = `0.9550`**; örneklerin **%90.9**'u `Dice >= 0.80`, **%78.7**'si `Dice >= 0.90`.
  - Çoklu polipler, küçük ETIS-Larib lezyonları ve ScopeGuide içeren PolypDB karelerinde yüksek sınır hassasiyeti (`0.93–0.99`).
  - Yalnızca **%3.2** (`68` kare) `Dice < 0.50`: temel nedenler hareket bulanıklığı, güçlü ışık parlaması ve mukoza kıvrım kenarları.
- **Görsel:** `runs/plots/sample_predictions.png` ve `runs/plots/error_analysis.png` *(yan yana veya 2 slayt halinde sunulabilir)*

---

## Slayt 12 — Uygulama Katmanı: Gradio Web Arayüzü, CLI ve SQLite
- **Başlık:** Canlı Karar Destek Prototipi ve Kayıt Mimarisi
- **İçerik Maddeleri:**
  - **Gradio Web Arayüzü (`src/app_gradio.py`):** Görüntü yükleme, `0.30–0.90` eşik sürgüsü, yeşil yarı saydam overlay + kontur, ikili maske, alan (%) ve olasılık özeti.
  - **SQLite Veritabanı (`database/polip_kayitlari.db`):** Eğitim koşuları (`training_runs`) ve her web analizi (`inference_logs`) otomatik olarak saklanır, 2. sekmede son 20 kayıt izlenir.
  - **Terminal CLI (`src/predict_cli.py`):** Tek görüntü veya toplu klasör çıkarımı + klinik karar destek sorumluluk uyarısı (NFR-05).
- **Görsel:** *(Gradio web arayüzünün canlı ekran görüntüsü — `http://127.0.0.1:7860`)*

---

## Slayt 13 — Sonuç, Katkılar ve Gelecek Çalışmalar
- **Başlık:** Özet ve Yol Haritası
- **İçerik Maddeleri:**
  - 14 çok merkezli klinik veri setiyle eğitilen Swin-UNet, yerel 6 GB VRAM'li GPU'da **%92.88 Piksel Dice**, **%99.56 Specificity** ve **30.93 FPS** gerçek zamanlı hız elde etti.
  - Kod tabanı, 300 DPI akademik analiz grafikleri ve `v1.0` model ağırlıkları GitHub üzerinde tamamen tekrarlanabilir şekilde paylaşıldı.
  - **Gelecek Çalışmalar:** Video zamansal tutarlılık (temporal tracking), Test-Time Augmentation (TTA), `ONNX/TensorRT` optimizasyonu ve `YOLO-Seg` kıyaslaması.
- **Görsel:** *(Teşekkür & Soru-Cevap + GitHub QR / repo bağlantısı)*
