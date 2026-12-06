import { MODEL_VARIANTS, modelUrl, type ModelVariant } from '../core/models'
import type { WorkerIn, WorkerOut } from '../worker/inference.worker'

export interface LoadedWorker {
  worker: Worker
  loadMs: number
  numThreads: number
}

/** Buat worker inferensi dan tunggu model selesai dimuat. */
export function loadWorker(variant: ModelVariant, numThreads: number): Promise<LoadedWorker> {
  const base = import.meta.env.BASE_URL
  const worker = new Worker(new URL('../worker/inference.worker.ts', import.meta.url), { type: 'module' })
  return new Promise((resolve, reject) => {
    worker.onmessage = (e: MessageEvent<WorkerOut>) => {
      const m = e.data
      if (m.type === 'ready') resolve({ worker, loadMs: m.loadMs, numThreads: m.numThreads })
      else if (m.type === 'error') {
        worker.terminate()
        reject(new Error(`${MODEL_VARIANTS[variant].file}: ${m.message}`))
      }
    }
    worker.onerror = (ev) => {
      worker.terminate()
      reject(new Error(ev.message || 'Worker gagal dimulai'))
    }
    const init: WorkerIn = { type: 'init', modelUrl: modelUrl(variant, base), ortBase: `${base}ort/`, numThreads }
    worker.postMessage(init)
  })
}
