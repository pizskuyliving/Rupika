# Rupika

Aplikasi web progresif (PWA) yang menyebutkan nominal uang kertas Rupiah lewat suara, untuk penyandang tunanetra. Bagian dari skripsi "Rancang Bangun Aplikasi Asistif Pengenal Nominal Uang Rupiah bagi Penyandang Tunanetra Berbasis Progressive Web App Menggunakan YOLOv11 Nano Terkuantisasi INT8".

## Status
Dibangun ulang dari awal (Desember 2026). Pipeline data dan training model ada di [`ml/`](ml/README.md). PWA memakai model YOLO11n v2 (`public/models/`, INT8 bawaan; FP32/FP16 untuk perbandingan kecepatan).

## Menjalankan PWA
```bash
npm install
npm run dev     # server lokal dengan header COOP/COEP (WASM multi-thread)
npm test        # Vitest
npm run build
```

- Pilih model (INT8/FP16/FP32) dan jumlah thread di layar awal, atau lewat `?model=fp32&threads=1`.
- `?debug=1` menampilkan skor mentah.
- Halaman uji kecepatan: tombol "Uji kecepatan" atau `?bench=1`. Menguji ketiga model dengan 1 thread dan thread maksimum (5 pemanasan, 30 run) lalu hasilnya bisa disalin.

## Struktur
- `src/core`: logika tanpa UI (kelas, praproses, pascaproses, stabilisasi, statistik waktu), diuji dengan Vitest.
- `src/worker`: inferensi ONNX Runtime Web (WASM) di Web Worker.
- `src/ui`: antarmuka React, termasuk halaman uji kecepatan.
- `ml/`: pemilihan dan penggabungan dataset, training YOLO11n, evaluasi, ekspor ONNX FP32/FP16/INT8.
