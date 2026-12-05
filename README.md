# Rupika

Aplikasi web progresif (PWA) yang menyebutkan nominal uang kertas Rupiah lewat suara, untuk penyandang tunanetra. Bagian dari skripsi "Rancang Bangun Aplikasi Asistif Pengenal Nominal Uang Rupiah bagi Penyandang Tunanetra Berbasis Progressive Web App Menggunakan YOLOv11 Nano Terkuantisasi INT8".

## Status
Dibangun ulang dari awal (Desember 2026). Tahap sekarang: pipeline data dan training model di [`ml/`](ml/README.md). Aplikasi PWA menyusul setelah model final.

## Struktur
- `ml/`: pemilihan dan penggabungan dataset, training YOLO11n (pembanding YOLOv8n), evaluasi, ekspor ONNX FP32/FP16/INT8.
