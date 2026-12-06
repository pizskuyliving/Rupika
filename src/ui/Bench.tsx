import { useState } from 'react'
import { MODEL_VARIANTS, maxThreads, type ModelVariant } from '../core/models'
import { MODEL_SIZE } from '../core/preprocess'
import { summarize, type TimingSummary } from '../core/stats'
import type { WorkerIn, WorkerOut } from '../worker/inference.worker'
import { loadWorker } from './worker-client'

const WARMUP = 5
const RUNS = 30

interface Row {
  variant: ModelVariant
  threads: number
  loadMs: number
  infer: TimingSummary
  pre: TimingSummary
  post: TimingSummary
}

/** Gambar uji tetap (derau berbenih). Waktu inferensi CNN tidak bergantung isi gambar. */
function testImage(): ArrayBuffer {
  const data = new Uint8ClampedArray(MODEL_SIZE * MODEL_SIZE * 4)
  let seed = 42
  for (let i = 0; i < data.length; i++) {
    seed = (seed * 1664525 + 1013904223) >>> 0
    data[i] = i % 4 === 3 ? 255 : seed >>> 24
  }
  return data.buffer
}

function bench(worker: Worker, onProgress: (done: number, total: number) => void) {
  return new Promise<{ preMs: number[]; inferMs: number[]; postMs: number[] }>((resolve, reject) => {
    worker.onmessage = (e: MessageEvent<WorkerOut>) => {
      const m = e.data
      if (m.type === 'bench-progress') onProgress(m.done, m.total)
      else if (m.type === 'bench-done') resolve(m)
      else if (m.type === 'error') reject(new Error(m.message))
    }
    const rgba = testImage()
    const msg: WorkerIn = { type: 'bench', rgba, warmup: WARMUP, runs: RUNS }
    worker.postMessage(msg, [rgba])
  })
}

const f1 = (x: number) => x.toFixed(1)

function deviceInfo(): string {
  return [
    navigator.userAgent,
    `inti CPU: ${navigator.hardwareConcurrency ?? '?'}`,
    `crossOriginIsolated: ${String(window.crossOriginIsolated)}`,
  ].join('\n')
}

function toText(rows: Row[]): string {
  const head = 'model\tthread\tmuat_ms\tinfer_median_ms\tinfer_mean_ms\tinfer_p90_ms\tFPS_model\tpra_ms\tpasca_ms'
  const lines = rows.map((r) =>
    [
      r.variant,
      r.threads,
      Math.round(r.loadMs),
      f1(r.infer.median),
      f1(r.infer.mean),
      f1(r.infer.p90),
      f1(r.infer.fps),
      f1(r.pre.median),
      f1(r.post.median),
    ].join('\t'),
  )
  return [`Rupika uji kecepatan (${RUNS} run, ${WARMUP} pemanasan)`, deviceInfo(), head, ...lines].join('\n')
}

export default function Bench({ onClose }: { onClose: () => void }) {
  const [rows, setRows] = useState<Row[]>([])
  const [status, setStatus] = useState('Tekan "Mulai uji". Tutup aplikasi lain dan biarkan layar menyala.')
  const [running, setRunning] = useState(false)
  const [copied, setCopied] = useState(false)

  const run = async () => {
    setRunning(true)
    setRows([])
    setCopied(false)
    const top = maxThreads(window.crossOriginIsolated, navigator.hardwareConcurrency)
    const threadOpts = [...new Set([1, top])]
    const variants = Object.keys(MODEL_VARIANTS) as ModelVariant[]
    const out: Row[] = []
    for (const threads of threadOpts) {
      for (const variant of variants) {
        const name = `${variant.toUpperCase()}, ${threads} thread`
        setStatus(`Memuat ${name}...`)
        try {
          const { worker, loadMs, numThreads } = await loadWorker(variant, threads)
          try {
            const r = await bench(worker, (d, t) => setStatus(`${name}: ${d}/${t}`))
            out.push({
              variant,
              threads: numThreads,
              loadMs,
              infer: summarize(r.inferMs),
              pre: summarize(r.preMs),
              post: summarize(r.postMs),
            })
            setRows([...out])
          } finally {
            worker.terminate()
          }
        } catch (err) {
          setStatus(`Galat ${name}: ${err instanceof Error ? err.message : String(err)}`)
          setRunning(false)
          return
        }
        await new Promise((r) => setTimeout(r, 1500)) // jeda agar ponsel tidak terlalu panas
      }
    }
    setStatus('Selesai. Tekan "Salin hasil" lalu tempel ke chat.')
    setRunning(false)
  }

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(toText(rows))
      setCopied(true)
    } catch {
      setStatus('Gagal menyalin; tangkap layar tabel saja.')
    }
  }

  return (
    <main className="app">
      <h1>Uji kecepatan</h1>
      <p role="status" aria-live="polite">
        {status}
      </p>
      <button type="button" className="btn" disabled={running} onClick={() => void run()}>
        {running ? 'Menguji...' : 'Mulai uji'}
      </button>
      {rows.length > 0 && (
        <table className="bench">
          <thead>
            <tr>
              <th>Model</th>
              <th>Thr</th>
              <th>Infer ms (median)</th>
              <th>p90</th>
              <th>FPS</th>
              <th>Muat ms</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={`${r.variant}-${r.threads}`}>
                <td>{r.variant.toUpperCase()}</td>
                <td>{r.threads}</td>
                <td>{f1(r.infer.median)}</td>
                <td>{f1(r.infer.p90)}</td>
                <td>{f1(r.infer.fps)}</td>
                <td>{Math.round(r.loadMs)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {rows.length > 0 && !running && (
        <button type="button" className="btn secondary" onClick={() => void copy()}>
          {copied ? 'Tersalin' : 'Salin hasil'}
        </button>
      )}
      <small style={{ whiteSpace: 'pre-wrap' }}>{deviceInfo()}</small>
      <button type="button" className="btn secondary" disabled={running} onClick={onClose}>
        Kembali
      </button>
    </main>
  )
}
