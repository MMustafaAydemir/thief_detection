# Perakende Hırsızlık Tespiti (Shoplifting Detection)

Tek bir spesifik ürünün takibine dayalı, deterministik Sonlu Durum Makinesi (FSM) ve POS ekranı yeşil onay doğrulaması kullanan gerçek zamanlı perakende hırsızlık tespit sistemi.

## Mimari Akış

Her video karesi sırasıyla şu bileşenlerden geçer:

1. **`SceneDetector` (`src/detector.py`)**: Kişi tespiti + ByteTrack takibi ve hedef ürün tespiti (`dev_coco` veya `dual_custom` modu).
2. **`PaymentDetector` (`src/payment_detector.py`)**: `KASA_EKRAN_ROI` içinde HSV yeşil sinyal maskesi + morfolojik açma + ardışık kare doğrulaması.
3. **`ShopliftingFSM` (`src/fsm.py`)**: Kişi başına `IDLE` -> `CARRYING` (saklama kilidi) -> `PAID` veya `IDLE` (sabit bırakma) / `ALARM` (ödemesiz çıkış) karar motoru.
4. **`ShopliftingPipeline` (`src/pipeline.py`)**: Canlı HUD çizimi, alarm anında `outputs/alarms/` altına kanıt `.jpg` ve `events.jsonl` kaydı.

---

## Kurulum

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

Testlerin tamamını doğrulamak için:

```bash
.venv/bin/pytest -v
```

---

## 1. `dev_coco` Moduyla Anında Webcam / Video Testi

Özel ürün modeli eğitmeden önce, `configs/config.yaml` içindeki varsayılan `model_mode: "dev_coco"` ve `dev_standin_class: "bottle"` ayarlarıyla sistemi hemen test edebilirsiniz:

```bash
# Canlı webcam (kamera indeksi 0)
.venv/bin/python main.py --config configs/config.yaml --source 0

# Kayıtlı test videosu + çıktıyı kaydetme
.venv/bin/python main.py --config configs/config.yaml --source path/to/test.mp4 --save-video outputs/demo.mp4

# Ekransız (headless) çalışma
.venv/bin/python main.py --config configs/config.yaml --source path/to/test.mp4 --headless
```

---

## 2. Etkileşimli Bölge (ROI) ve HSV Kalibrasyonu

Kameranızın açısına göre 4 bölgeyi (`RAF_ROI`, `KASA_MUSTERI_ROI`, `KASA_EKRAN_ROI`, `CIKIS_ROI`) ve kasa ekranı yeşil sinyal eşiğini kalibre edin:

### ROI Kalibrasyonu
```bash
.venv/bin/python scripts/calibrate_zones.py --source 0 --config configs/config.yaml
```
- **Sol tık:** Aktif poligona köşe noktası ekle
- **`n`:** Sonraki bölgeye geç
- **`r`:** Mevcut bölgeyi sıfırla
- **`s`:** Tüm bölgeleri `configs/config.yaml` içine kaydet
- **`q` / `ESC`:** Kaydetmeden çık

### Kasa Ekranı HSV Kalibrasyonu
```bash
.venv/bin/python scripts/calibrate_hsv.py --source 0 --config configs/config.yaml
```
- 6 trackbar (`H_min/max`, `S_min/max`, `V_min/max`) ile kasa ekranındaki yeşil onay sinyalini izole edin.
- **`s`:** Bulunan HSV sınırlarını `configs/config.yaml` içine kaydet
- **`q` / `ESC`:** Kaydetmeden çık

---

## 3. Özel Ürün Veri Seti Hazırlama ve Eğitim

### Adım 3.1: Videodan Keskin Kareler Çıkarma
Hedef ürünü farklı açılardan, el içinde/kısmen kapalı ve farklı ışıklarda kısa videolarla kaydedip bulanık kareleri eleyerek çıkarın:

```bash
.venv/bin/python scripts/extract_frames.py \
  --video path/to/product_video.mp4 \
  --output data/raw_frames \
  --every-n 5 \
  --min-sharpness 100.0
```

### Adım 3.2: Etiketleme ve `data.yaml`
`data/raw_frames/` içindeki görselleri tek sınıf (`hedef_urun`) olarak etiketleyin (örn. Label Studio, CVAT veya Roboflow) ve YOLO formatında `data/dataset/` altına yerleştirin:

```yaml
# data/dataset/data.yaml
path: data/dataset
train: images/train
val: images/val
names:
  0: hedef_urun
```

### Adım 3.3: Model Eğitimi (`YOLO11-L` veya `RT-DETR-L`)
Küçük ve elde kısmen gizlenmiş nesneler için varsayılan `imgsz=1024`, `amp=True`, `batch=4`, `erasing=0.25`, `hsv_v=0.4`, `scale=0.5`, `patience=20` ayarlarıyla eğitin:

```bash
# YOLO11-L ile eğitim
.venv/bin/python scripts/train_product.py --data data/dataset/data.yaml --arch yolo --batch 4

# RT-DETR-L ile eğitim
.venv/bin/python scripts/train_product.py --data data/dataset/data.yaml --arch rtdetr --batch 4
```

Eğitim tamamlandığında en iyi ağırlık otomatik olarak `weights/product_best.pt` konumuna kopyalanır ve doğrulama metrikleri (`mAP50`, `mAP50-95`, `Precision`, `Recall`) `outputs/train_metrics.json` dosyasına yazılır.

---

## 4. `dual_custom` Moduna Geçiş

`configs/config.yaml` dosyasında şu iki satırı güncelleyin:

```yaml
model_mode: "dual_custom"
product_model: "weights/product_best.pt"
```

Bu modda `person_model` yalnızca `person` (COCO sınıf 0) takibini ByteTrack ile yürütürken, `product_model` yüksek çözünürlükte yalnızca özel `hedef_urun` tespitini yapar. Ardından sistemi normal şekilde çalıştırın:

```bash
.venv/bin/python main.py --config configs/config.yaml --source 0
```

---

## 5. Senaryo Bazlı Değerlendirme ve Raporlama

Etiketli test videoları için bir `manifest.json` hazırlayın:

```json
[
  {"name": "normal_alisveris_01", "video": "normal_01.mp4", "alarm": false},
  {"name": "saklayarak_hirsizlik_01", "video": "theft_01.mp4", "alarm": true}
]
```

Ardından headless değerlendirmeyi çalıştırın:

```bash
.venv/bin/python scripts/evaluate_scenarios.py \
  --manifest data/eval/manifest.json \
  --config configs/config.yaml \
  --report outputs/evaluation_report.md
```

Üretilen `outputs/evaluation_report.md` raporu **TP, FP, FN, TN, FPR, Precision, Recall, Ortalama FPS** ve **Ortalama Karar Süresi** değerlerini özetler.
