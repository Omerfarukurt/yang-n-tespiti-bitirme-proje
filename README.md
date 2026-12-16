# İHA Tabanlı Çok Kaynaklı Orman Yangını Tespit Sistemi

Bu projede **multispektral (Sentinel-2)**, **termal** ve **normal (RGB)** görüntülerden elde edilen veriler, gerekli ön işleme adımlarından geçirildikten sonra geliştirilen algoritmalarla **üç veri tipi aynı anda incelenerek** yangın tespiti yapılmaktadır. Her veri tipi kendi uzmanlık alanında bağımsız bir dedektörden geçer, ardından sonuçlar karar birleştirme (füzyon) aşamasında tek bir nihai karara dönüştürülür.

| Veri tipi | Yöntem | Ne yakalar? |
|---|---|---|
| Termal (°C, TIFF) | Kural tabanlı eşik + filtre zinciri + zamansal doğrulama | Yüksek sıcaklıklı aktif yanma bölgeleri |
| RGB (JPEG) | Hibrit derin öğrenme (MobileNetV2 + EfficientNet-B0) | Görsel alev ve duman |
| Multispektral (Sentinel-2, 12 bant, NPZ) | Spektral indeksler + bağlamsal anomali + maskeleme | SWIR bandında aktif yangın, yanık alan |

---

## 1. Sistem Mimarisi

```
 Termal TIFF ──► Sıcaklık analizi ─────────┐
                 (eşik, filtre, ardışık    │
                  frame doğrulama)         │
                                           │
 RGB JPEG ─────► Hibrit CNN sınıflandırıcı ├──► Karar birleştirme ──► YANGIN / ŞÜPHELİ / NORMAL
                 (MobileNetV2+EffNet-B0)   │      (oylama)
                                           │
 Sentinel-2 ───► Spektral indeksler ───────┘
 (12 bant NPZ)   (SWIR, NHI, NBR, maskeler)
```

---

## 2. Veri Setleri

Veri setleri farklı kaynaklardan toplanıp birleştirilmiştir. Boyutları nedeniyle bu depoda **bulunmaz**, aşağıdaki bağlantılardan indirilmelidir.

| Klasör | İçerik | Format |
|---|---|---|
| `data/` | Normal (RGB) görüntüler. `train/` ve `val/` altında `0_no_fire` ve `1_fire` sınıf klasörleri | JPEG |
| `geo_thermal_tiff_celsius/` | Sıcaklık değerleri °C cinsinden termal görüntüler | TIFF (`.tif`, float) |
| `Multi/` | Sentinel-2 multispektral yamalar. `fire/` ve `no_fire/` alt klasörleri | NPZ (12 bant) |

**İndirme bağlantıları:**

- `data/` → _[https://drive.google.com/drive/folders/1IdHlQi09bD9_wCr3dTL6JIoyXkYkcJ0y?usp=sharing]_
- `geo_thermal_tiff_celsius/` → _[https://drive.google.com/drive/folders/1oTSIYzT5dhkVZNnkSb4hQhovhU-UsEur?usp=sharing]_
- `Multi/` → _[https://drive.google.com/drive/folders/1s9CxL4vk7MdwuBYhow47Y0WlfqfSEEnb?usp=sharing]_

İndirdikten sonra klasörleri proje ana dizinine yerleştirin:

```
proje/
├── data/
│   ├── train/
│   │   ├── 0_no_fire/
│   │   └── 1_fire/
│   └── val/
│       ├── 0_no_fire/
│       └── 1_fire/
├── geo_thermal_tiff_celsius/
├── Multi/
│   ├── fire/
│   └── no_fire/
├── main_runner.py
├── thermal_fire_detection.py
├── sentinel2_fire_detection_v2.py
├── test_fire_model.py
├── 2_model.ipynb
└── fire_detection_best.pth
```

---

## 3. Yöntem

### 3.1 Termal Görüntü Analizi (`thermal_fire_detection.py`)

**Ön işleme**

- TIFF dosyaları `float32` matris olarak okunur; değerler doğrudan °C cinsindendir.
- **Ortam sıcaklığı tahmini:** Sıfırdan büyük piksellerin en soğuk %20'lik diliminin ortalaması alınır.
- **Sıcak piksel maskesi:** Mevsime göre belirlenen eşiğin üzerindeki pikseller seçilir (yaz için 120 °C, kış 100 °C, ilkbahar 120 °C, sonbahar 130 °C).
- **Bağlı bileşen analizi:** `scipy.ndimage.label` ile bitişik sıcak pikseller bölgelere ayrılır. Her bölge için alan, maksimum/ortalama sıcaklık, standart sapma, merkez ve sınırlayıcı kutu çıkarılır.

**Yanlış alarm filtreleri**

Her bölge sırasıyla şu filtrelerden geçer:

1. **Küçük alan filtresi:** 300 °C ve üzeri için 10 pikselden, 200 °C ve üzeri için 20 pikselden, daha düşük sıcaklıklar için 30 pikselden küçük bölgeler elenir.
2. **Pasif ısı kaynağı filtresi:** Sıcaklık standart sapması 10 °C'nin altındaki homojen bölgeler (metal yüzey, araç, sanayi atık ısısı) veya ortama göre kontrastı 1.5 katın altında kalan bölgeler elenir. 350 °C üzeri bölgeler bu filtreye takılmaz.
3. **Sabit kaynak filtresi:** Görüntüyü 10×10 pikselik hücrelere bölerek aynı hücrede 10 frame'den fazla görünen sıcak noktalar sabit ısı kaynağı sayılır.

**Karar mantığı**

| Maksimum sıcaklık | Karar |
|---|---|
| ≥ 350 °C | Anında `YANGIN VAR` |
| 200–350 °C | 3 ardışık frame'de tespit edilirse `YANGIN VAR` |
| < 200 °C | 5 ardışık frame gerekir |
| Tespit var ama süre dolmadı | `ŞÜPHELİ` |

**Güven skoru:** `0.50 × sıcaklık skoru (maks/400) + 0.30 × alan skoru (piksel/500) + 0.20 × ardışık frame skoru (n/3)`

### 3.2 RGB Görüntü Sınıflandırma (`2_model.ipynb`)

**Ön işleme ve veri artırma (eğitim)**

`RandomResizedCrop(224, scale 0.8–1.0)`, yatay ve dikey çevirme, ±15° döndürme, parlaklık/kontrast/doygunluk oynatma (0.2), ImageNet ortalama ve standart sapmasıyla normalleştirme. Doğrulama ve testte `Resize(256) + CenterCrop(224)` kullanılır.

**Model: `FireDetectionHybrid`**

- İki önceden eğitilmiş (ImageNet) özellik çıkarıcı paralel çalışır ve **dondurulmuştur**: MobileNetV2 (1280 özellik) ve EfficientNet-B0 (1280 özellik).
- Özellikler birleştirilir (2560) ve eğitilebilir karar katmanına verilir:
  `Linear(2560→1024) → BatchNorm → ReLU → Dropout(0.5) → Linear(1024→128) → ReLU → Linear(128→2)`
- İki sınıf: `0_no_fire`, `1_fire`.

**Eğitim ayarları**

| Parametre | Değer |
|---|---|
| Optimizer | Adam (lr = 0.000636, weight decay = 8e-6) |
| Kayıp fonksiyonu | CrossEntropy, sınıf ağırlıkları [1.3, 1.0], label smoothing 0.05 |
| Scheduler | ReduceLROnPlateau (doğrulama doğruluğu, factor 0.5, patience 3) |
| Batch boyutu | 128 |
| Epoch | En fazla 100, early stopping (patience = 10) |
| Hiperparametre arama | Optuna |

En yüksek doğrulama doğruluğuna ulaşan ağırlıklar `fire_detection_best.pth` olarak kaydedilir. Tahmin aşamasında yangın olasılığı (softmax çıktısı) hesaplanır; not defterindeki test hücresinde 0.3 eşiği kullanılmıştır.

### 3.3 Sentinel-2 Multispektral Analiz (`sentinel2_fire_detection_v2.py`)

**Ön işleme**

- NPZ dosyasından 12 bantlı veri okunur; `(12, H, W)` düzeni `(H, W, 12)` düzenine çevrilir.
- Değerler 0–10000 aralığındaysa 10000'e bölünerek 0–1 yansıma değerine normalleştirilir ve kırpılır.
- Bant sırası: B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11, B12.

**Spektral indeksler**

| İndeks | Formül | Kullanım |
|---|---|---|
| NDVI | (NIR − Red) / (NIR + Red) | Bitki örtüsü, bulut ayrımı, yanık alan |
| NBR | (NIR − SWIR2) / (NIR + SWIR2) | Yanık alan |
| NHI | (SWIR2 − NIR) / (SWIR2 + NIR) | Sıcak yüzey / aktif yangın |
| MNDWI | (Green − SWIR1) / (Green + SWIR1) | Su maskesi |
| BSI | (SWIR1 + Red − NIR − Blue) / (SWIR1 + Red + NIR + Blue) | Çıplak toprak maskesi |
| RENDVI | (B07 − B05) / (B07 + B05) | Yanık alan |
| SAVI, CRI | | Yardımcı indeksler |

**Aktif yangın tespiti**

Bir piksel yangın adayı olması için aynı anda şunları sağlamalıdır:

1. SWIR2 (B12) > 0.15
2. SWIR2 / NIR > 1.5
3. NHI > 0.1
4. SWIR2 − SWIR1 > 0.03
5. **Bağlamsal anomali:** 21×21 pencerede yerel ortalama + 3 standart sapmanın üzerinde olmalı
6. **Doku filtresi:** 5×5 pencerede SWIR2 yerel varyansı > 0.001 (homojen parlak yüzeyleri eler)

**Yanlış alarm maskeleri:** Su (MNDWI), çıplak toprak (BSI), bulut (görünür parlaklık + NDVI ve B09 sirrus), bulut gölgesi (düşük NIR ve SWIR1) bölgeleri dışlanır. 3 pikselden küçük kümeler temizlenir.

**Karar:** Kalan yangın pikseli sayısı **5 ve üzerindeyse** `YANGIN VAR`.

**Yanık alan ve şiddet:** NBR, NDVI, RENDVI ve SWIR koşullarıyla yanık alan maskesi çıkarılır. Yangın öncesi görüntü varsa dNBR hesaplanıp yanık şiddeti 5 sınıfa ayrılır (0.1 / 0.27 / 0.44 / 0.66 eşikleri).

### 3.4 Karar Birleştirme (`main_runner.py`)

`run_detection` fonksiyonunda her adımda üç dedektörün sonucu birlikte değerlendirilir:

| Yangın diyen dedektör sayısı | Nihai karar |
|---|---|
| 2 veya 3 | `YANGIN!` |
| 1 | `ŞÜPHELİ` |
| 0 | `NORMAL` |

Ayrıca `fuse_decisions` fonksiyonu termal ve RGB sonuçlarını ağırlıklı birleştirir (termal %60, RGB %40; termal ≥ 350 °C ise doğrudan yangın) ve JSON log sistemi (`FireLogger`) ile sonuçları `logs/` klasörüne yazar.

---

## 4. Kurulum

```bash
git clone https://github.com/KULLANICI_ADI/REPO_ADI.git
cd REPO_ADI
pip install -r requirements.txt
```

Ardından veri klasörlerini (bölüm 2) proje dizinine yerleştirin.

## 5. Kullanım

**Üç kaynaklı birleşik test:**

```bash
python main_runner.py --thermal_dir geo_thermal_tiff_celsius --rgb_dir data/val/1_fire --sentinel_dir Multi/fire --model_path fire_detection_best.pth --season summer --max_frames 50
```

| Parametre | Açıklama |
|---|---|
| `--thermal_dir` | Termal TIFF klasörü |
| `--rgb_dir` | RGB görüntü klasörü |
| `--sentinel_dir` | Sentinel-2 NPZ klasörü |
| `--model_path` | RGB model ağırlıkları (`.pth`) |
| `--season` | `winter`, `spring`, `summer`, `autumn` (termal eşikler için) |
| `--max_frames` | İşlenecek en fazla adım sayısı |

**Yalnızca termal canlı görselleştirme:**

```bash
python thermal_fire_detection.py geo_thermal_tiff_celsius
```

**Yalnızca Sentinel-2 analizi:**

```bash
python sentinel2_fire_detection_v2.py Multi/fire/ornek_dosya.npz
```

**RGB modeli eğitmek:** `2_model.ipynb` dosyasını açıp `DATA_DIR` değişkenini kendi `data/` klasör yolunuza ayarlayın.

---

## 6. Sonuçlar

> _Buraya eğitim/doğrulama doğruluğu, karışıklık matrisi (confusion matrix), örnek tespit görselleri ve termal / Sentinel-2 çıktı örnekleri eklenecek._

| Model | Doğruluk | Precision | Recall | F1 |
|---|---|---|---|---|
| RGB (Hibrit CNN) | _..._ | _..._ | _..._ | _..._ |

## 7. Sınırlılıklar

- Birleşik testte üç veri tipi dosya sırasına (indeks) göre eşleştirilir; veri setleri aynı olaya ait eşzamanlı çekimlerden oluşmuyorsa bu eşleştirme sistemin işleyişini gösteren bir demodur.
- Termal ve Sentinel-2 dedektörleri kural/eşik tabanlıdır; eşikler veri setine göre ayarlanmıştır ve farklı sensörlerde yeniden kalibre edilmelidir.
- RGB model yangın dışındaki turuncu/kırmızı sahnelerde (gün batımı vb.) hata yapabilir.

## 8. Kullanılan Teknolojiler

Python, NumPy, SciPy, Pillow, Matplotlib, PyTorch, torchvision, Optuna


