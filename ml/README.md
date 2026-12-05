# Rupika ML

Pipeline model pendeteksi nominal uang kertas Rupiah: dataset publik Roboflow → gabung dan bersihkan → latih YOLO11n (pembanding YOLOv8n) → ekspor ONNX FP32, FP16, INT8 untuk ONNX Runtime Web.

Kelas (indeks = keluaran model, urut nilai): `0:1000, 1:2000, 2:5000, 3:10000, 4:20000, 5:50000, 6:100000`.

## Menjalankan di Colab
Buka [`notebooks/rupika_colab.ipynb`](notebooks/rupika_colab.ipynb) di Colab (GPU T4), isi Secret `ROBOFLOW_API_KEY`, jalankan berurutan. Hasil disalin ke Google Drive `MyDrive/rupika/`.

## Langkah manual
```bash
cd ml
pip install -r requirements.txt
export ROBOFLOW_API_KEY=...

# 1. Audit semua kandidat dataset (tanpa menyalin gambar)
python -m rupika_ml.download --all
python -m rupika_ml.merge --all --dry-run --out data/audit     # baca data/audit/report.md

# 2. Set use: true untuk sumber terpilih di configs/sources.yaml, lalu gabung
python -m rupika_ml.merge --out data/rupika

# 3. Latih (metrik test otomatis tersimpan di runs/<nama>/test_metrics.json)
python -m rupika_ml.train --model yolo11n.pt --name yolo11n
python -m rupika_ml.train --model yolov8n.pt --name yolov8n

# 4. Ekspor dan evaluasi ONNX
python -m rupika_ml.export --weights runs/yolo11n/weights/best.pt --out exports/yolo11n --naive
for f in exports/yolo11n/*.onnx; do
  python -m rupika_ml.evaluate --weights "$f" --out results/$(basename "$f" .onnx).json
done

# Tes unit (tanpa GPU / Ultralytics)
python -m pytest -q tests
```

## Keputusan penting
- **Penggabungan** (`rupika_ml/merge.py`): nama kelas tiap sumber dipetakan otomatis ke 7 kelas (`rupika_ml/classes.py`), koin/palsu/Rp75.000 dibuang kotaknya, kelas tak dikenal membuat gambarnya dibuang. Label poligon diubah ke bbox.
- **Dedup**: dHash 64-bit (juga versi cermin), jarak Hamming ≤ 4, ditambah pengelompokan salinan augmentasi Roboflow (`*_jpg.rf.<hash>`). Satu kelompok selalu masuk split yang sama, sehingga tidak ada gambar yang sama di train dan test.
- **Split** dibuat ulang 80/10/10 berstrata kelas, seed 0. Gambar test dari sumber `benchmark` (dataset awal) dipaksa masuk test dan dicatat di `bench.txt`/`data_bench.yaml` untuk membandingkan dengan hasil lama.
- **Training**: 100 epoch, patience 20, imgsz 640, batch 16, seed 0, `fliplr=0` (uang tidak simetris).
- **INT8**: `quantize_static` QDQ, MinMax, per-channel, 200 gambar kalibrasi dari train, semua node Detect head (`/model.<terakhir>/`) tetap float. `--naive` membuat INT8 penuh sebagai pembanding (sebelumnya mAP 0).
- Kecepatan dari `evaluate` diukur di mesin evaluasi; FPS sah diukur di ponsel lewat PWA.

## Struktur
- `configs/sources.yaml`: daftar sumber dataset, flag `use`, override kelas, rasio split.
- `rupika_ml/`: `download`, `merge`, `train`, `evaluate`, `export` (semua `python -m rupika_ml.<nama> --help`).
- `tests/`: tes pemetaan kelas, poligon→bbox, dedup, penggabungan.
- `notebooks/rupika_colab.ipynb`: alur lengkap di Colab.
