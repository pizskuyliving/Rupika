import react from '@vitejs/plugin-react'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'
import { VitePWA } from 'vite-plugin-pwa'

// COOP/COEP diperlukan agar WASM multi-thread (SharedArrayBuffer) bisa dipakai.
const isolation = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
}

export default defineConfig({
  plugins: [
    react(),
    VitePWA({
      registerType: 'autoUpdate',
      manifest: {
        name: 'Rupika',
        short_name: 'Rupika',
        description: 'Arahkan kamera ke uang, Rupika menyebutkan nominalnya.',
        lang: 'id',
        start_url: '/',
        display: 'standalone',
        orientation: 'portrait',
        background_color: '#0b0f14',
        theme_color: '#0b0f14',
        icons: [
          { src: 'icon-192.png', sizes: '192x192', type: 'image/png' },
          { src: 'icon-512.png', sizes: '512x512', type: 'image/png', purpose: 'any maskable' },
        ],
      },
      workbox: {
        globPatterns: ['**/*.{js,css,html,svg,png,wasm,onnx,mjs}'],
        // Hanya model INT8 yang disimpan untuk offline; FP32/FP16 hanya untuk uji kecepatan.
        globIgnores: ['**/models/yolo11n_fp16.onnx', '**/models/yolo11n_fp32.onnx'],
        maximumFileSizeToCacheInBytes: 40 * 1024 * 1024,
      },
    }),
  ],
  resolve: {
    // Pakai build ORT tanpa WASM tertanam; berkas .mjs/.wasm dimuat dari public/ort/ (lihat scripts/copy-ort.mjs).
    alias: {
      'onnxruntime-web/wasm': fileURLToPath(new URL('node_modules/onnxruntime-web/dist/ort.wasm.min.mjs', import.meta.url)),
    },
  },
  worker: { format: 'es' },
  server: { headers: isolation, allowedHosts: ['.trycloudflare.com'] },
  preview: { headers: isolation, allowedHosts: ['.trycloudflare.com'] },
})
