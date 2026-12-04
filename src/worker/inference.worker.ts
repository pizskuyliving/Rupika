/// <reference lib="webworker" />
import * as ort from 'onnxruntime-web/wasm'
import { CLASS_VALUES } from '../core/classes'
import { decodeYolo, type Detection } from '../core/postprocess'
import { MODEL_SIZE, rgbaToChw } from '../core/preprocess'

export type WorkerIn =
  | { type: 'init'; modelUrl: string }
  | { type: 'frame'; id: number; rgba: ArrayBuffer }

export type WorkerOut =
  | { type: 'ready' }
  | { type: 'error'; message: string }
  | { type: 'result'; id: number; detections: Detection[]; ms: number }

let session: ort.InferenceSession | null = null

const post = (msg: WorkerOut) => self.postMessage(msg)

self.onmessage = async (e: MessageEvent<WorkerIn>) => {
  const msg = e.data
  if (msg?.type !== 'init' && msg?.type !== 'frame') return
  try {
    if (msg.type === 'init') {
      // TODO: multi-thread macet karena worker ORT memakai bundel worker ini; ukur di ponsel dulu
      ort.env.wasm.numThreads = 1
      session = await ort.InferenceSession.create(msg.modelUrl, { executionProviders: ['wasm'] })
      post({ type: 'ready' })
      return
    }
    if (!session) throw new Error('Model belum dimuat')
    const t0 = performance.now()
    const input = new ort.Tensor('float32', rgbaToChw(new Uint8ClampedArray(msg.rgba)), [1, 3, MODEL_SIZE, MODEL_SIZE])
    const inputName = session.inputNames[0]
    if (!inputName) throw new Error('Model tidak punya masukan')
    const out = await session.run({ [inputName]: input })
    const first = out[session.outputNames[0] ?? '']
    if (!first) throw new Error('Model tidak menghasilkan keluaran')
    const numAnchors = first.dims[2] ?? 0
    const detections = decodeYolo(first.data as Float32Array, numAnchors, { numClasses: CLASS_VALUES.length })
    post({ type: 'result', id: msg.id, detections, ms: performance.now() - t0 })
  } catch (err) {
    post({ type: 'error', message: err instanceof Error ? err.message : String(err) })
  }
}
