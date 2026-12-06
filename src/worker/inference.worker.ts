/// <reference lib="webworker" />
import * as ort from 'onnxruntime-web/wasm'
import { CLASS_VALUES } from '../core/classes'
import { decodeYolo, type Detection } from '../core/postprocess'
import { MODEL_SIZE, rgbaToChw } from '../core/preprocess'

export type WorkerIn =
  | { type: 'init'; modelUrl: string; ortBase: string; numThreads: number }
  | { type: 'frame'; id: number; rgba: ArrayBuffer }
  /** Uji kecepatan: jalankan model berulang pada satu masukan tetap. */
  | { type: 'bench'; rgba: ArrayBuffer; warmup: number; runs: number }

export type WorkerOut =
  | { type: 'ready'; loadMs: number; numThreads: number }
  | { type: 'error'; message: string }
  | { type: 'result'; id: number; detections: Detection[]; ms: number; inferMs: number }
  | { type: 'bench-progress'; done: number; total: number }
  | { type: 'bench-done'; preMs: number[]; inferMs: number[]; postMs: number[] }

let session: ort.InferenceSession | null = null

const post = (msg: WorkerOut) => self.postMessage(msg)

async function runOnce(rgba: Uint8ClampedArray) {
  if (!session) throw new Error('Model belum dimuat')
  const t0 = performance.now()
  const input = new ort.Tensor('float32', rgbaToChw(rgba), [1, 3, MODEL_SIZE, MODEL_SIZE])
  const inputName = session.inputNames[0]
  if (!inputName) throw new Error('Model tidak punya masukan')
  const t1 = performance.now()
  const out = await session.run({ [inputName]: input })
  const t2 = performance.now()
  const first = out[session.outputNames[0] ?? '']
  if (!first) throw new Error('Model tidak menghasilkan keluaran')
  const numAnchors = first.dims[2] ?? 0
  const detections = decodeYolo(first.data as Float32Array, numAnchors, { numClasses: CLASS_VALUES.length })
  const t3 = performance.now()
  input.dispose()
  first.dispose()
  return { detections, preMs: t1 - t0, inferMs: t2 - t1, postMs: t3 - t2 }
}

self.onmessage = async (e: MessageEvent<WorkerIn>) => {
  const msg = e.data
  try {
    if (msg.type === 'init') {
      const t0 = performance.now()
      // Muat .mjs/.wasm ORT dari public/ort/ (bukan versi yang dibundel) agar worker pthread bisa dibuat.
      ort.env.wasm.wasmPaths = {
        mjs: new URL(`${msg.ortBase}ort-wasm-simd-threaded.mjs`, self.location.origin).href,
        wasm: new URL(`${msg.ortBase}ort-wasm-simd-threaded.wasm`, self.location.origin).href,
      }
      ort.env.wasm.numThreads = self.crossOriginIsolated ? msg.numThreads : 1
      session = await ort.InferenceSession.create(msg.modelUrl, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      })
      post({ type: 'ready', loadMs: performance.now() - t0, numThreads: ort.env.wasm.numThreads })
      return
    }
    if (msg.type === 'frame') {
      const t0 = performance.now()
      const r = await runOnce(new Uint8ClampedArray(msg.rgba))
      post({ type: 'result', id: msg.id, detections: r.detections, ms: performance.now() - t0, inferMs: r.inferMs })
      return
    }
    if (msg.type === 'bench') {
      const rgba = new Uint8ClampedArray(msg.rgba)
      const total = msg.warmup + msg.runs
      const preMs: number[] = []
      const inferMs: number[] = []
      const postMs: number[] = []
      for (let i = 0; i < total; i++) {
        const r = await runOnce(rgba)
        if (i >= msg.warmup) {
          preMs.push(r.preMs)
          inferMs.push(r.inferMs)
          postMs.push(r.postMs)
        }
        if (i % 5 === 4 || i === total - 1) post({ type: 'bench-progress', done: i + 1, total })
      }
      post({ type: 'bench-done', preMs, inferMs, postMs })
    }
  } catch (err) {
    post({ type: 'error', message: err instanceof Error ? err.message : String(err) })
  }
}
