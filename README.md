# Rupika

Aplikasi web progresif (PWA) yang menyebutkan nominal uang kertas Rupiah lewat suara, untuk penyandang tunanetra. Bagian dari skripsi "Rancang Bangun Aplikasi Asistif Pengenal Nominal Uang Rupiah bagi Penyandang Tunanetra Berbasis Progressive Web App Menggunakan YOLOv11 Nano Terkuantisasi INT8".

## Status
Kerangka awal. Sudah ada: inti deteksi (praproses, decode YOLO + NMS), stabilisasi multi-frame, worker inferensi ONNX Runtime Web (WASM), UI kamera dan suara dasar, konfigurasi PWA. Belum ada: panduan arah kamera, mode hitung dan cek kembalian, senter otomatis, pengujian di ponsel.

## Menjalankan
```bash
npm install
npm run dev     # server lokal dengan header COOP/COEP
npm test        # Vitest
npm run build
```

Model `public/models/yolo11n_int8c.onnx` (YOLO11n INT8, 7 kelas, 4,5 MB) sudah disertakan. Inferensi saat ini satu thread; multi-thread belum berjalan dan perlu diukur di ponsel.

## Struktur
- `src/core`: logika tanpa UI (kelas, praproses, pascaproses, stabilisasi), diuji dengan Vitest.
- `src/worker`: inferensi di Web Worker.
- `src/ui`: antarmuka React.
- `vercel.json`: header COOP/COEP untuk WASM multi-thread.

## Model dan data
YOLO11n dilatih pada dataset Roboflow "Indonesia Rupiah Detection" (CC BY 4.0). Hasil dan metode ada di catatan skripsi.
