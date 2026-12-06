import { useCallback, useEffect, useRef, useState } from 'react'
import { classValue, speechText } from '../core/classes'
import { letterbox, MODEL_SIZE } from '../core/preprocess'
import { DEFAULT_VARIANT, isModelVariant, MODEL_VARIANTS, maxThreads, type ModelVariant } from '../core/models'
import { Stabilizer } from '../core/stabilizer'
import { FpsMeter } from '../core/stats'
import type { WorkerIn, WorkerOut } from '../worker/inference.worker'
import Bench from './Bench'
import { setTorch, torchSupported } from './torch'
import { loadWorker } from './worker-client'
import './App.css'

const params = new URLSearchParams(window.location.search)
const TOP_THREADS = maxThreads(window.crossOriginIsolated, navigator.hardwareConcurrency)

type Status = 'idle' | 'loading' | 'running' | 'error'

function speak(text: string) {
  if (!('speechSynthesis' in window)) return
  window.speechSynthesis.cancel()
  const u = new SpeechSynthesisUtterance(text)
  u.lang = 'id-ID'
  const voice = window.speechSynthesis.getVoices().find((v) => v.lang.replace('_', '-').startsWith('id'))
  if (voice) u.voice = voice
  window.speechSynthesis.speak(u)
}

/** iOS hanya mengizinkan suara setelah ada ucapan yang dipicu sentuhan pengguna. */
function unlockSpeech() {
  if (!('speechSynthesis' in window)) return
  const u = new SpeechSynthesisUtterance(' ')
  u.volume = 0
  window.speechSynthesis.speak(u)
}

/** Getar pendek (Android Chrome; iOS Safari tidak mendukung). */
function buzz() {
  if ('vibrate' in navigator) navigator.vibrate(150)
}

export default function App() {
  const [view, setView] = useState<'main' | 'bench'>(params.has('bench') ? 'bench' : 'main')
  if (view === 'bench') return <Bench onClose={() => setView('main')} />
  return <Detector onBench={() => setView('bench')} />
}

function Detector({ onBench }: { onBench: () => void }) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const workerRef = useRef<Worker | null>(null)
  const stabilizerRef = useRef(new Stabilizer())
  const busyRef = useRef(false)
  const frameIdRef = useRef(0)
  const rafRef = useRef(0)
  const [status, setStatus] = useState<Status>('idle')
  const [message, setMessage] = useState('Tekan Mulai, lalu arahkan kamera ke uang.')
  const lastAnnounceRef = useRef(Number.NEGATIVE_INFINITY)
  const debug = params.has('debug')
  const [raw, setRaw] = useState('')
  const [ms, setMs] = useState<number | null>(null)
  const [fps, setFps] = useState<number | null>(null)
  const fpsRef = useRef(new FpsMeter())
  const qModel = params.get('model')
  const [variant, setVariant] = useState<ModelVariant>(isModelVariant(qModel) ? qModel : DEFAULT_VARIANT)
  const [threads, setThreads] = useState(Math.min(TOP_THREADS, Number(params.get('threads')) || TOP_THREADS))
  const [loadInfo, setLoadInfo] = useState('')
  const [torchOk, setTorchOk] = useState(false)
  const [torchOn, setTorchOn] = useState(false)

  const stop = useCallback(() => {
    cancelAnimationFrame(rafRef.current)
    const v = videoRef.current
    ;(v?.srcObject as MediaStream | null)?.getTracks().forEach((t) => t.stop())
    if (v) v.srcObject = null
    setTorchOk(false)
    setTorchOn(false)
    workerRef.current?.terminate()
    workerRef.current = null
    busyRef.current = false
    stabilizerRef.current.reset()
    fpsRef.current.reset()
    setStatus('idle')
    setMessage('Dihentikan.')
  }, [])

  useEffect(() => stop, [stop])

  const sendFrame = useCallback(function tick() {
    const video = videoRef.current
    const canvas = canvasRef.current
    const worker = workerRef.current
    if (!video || !canvas || !worker) return
    rafRef.current = requestAnimationFrame(tick)
    if (busyRef.current || video.videoWidth === 0) return
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) return
    const { drawW, drawH, dx, dy } = letterbox(video.videoWidth, video.videoHeight)
    ctx.fillStyle = 'rgb(114,114,114)' // abu-abu letterbox standar Ultralytics
    ctx.fillRect(0, 0, MODEL_SIZE, MODEL_SIZE)
    ctx.drawImage(video, dx, dy, drawW, drawH)
    const { data } = ctx.getImageData(0, 0, MODEL_SIZE, MODEL_SIZE)
    busyRef.current = true
    const msg: WorkerIn = { type: 'frame', id: ++frameIdRef.current, rgba: data.buffer }
    worker.postMessage(msg, [data.buffer])
  }, [])

  const start = useCallback(async () => {
    unlockSpeech()
    setStatus('loading')
    setMessage('Memuat model dan kamera...')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      })
      const video = videoRef.current
      if (!video) return
      video.srcObject = stream
      await video.play()
      // Seperti Cash Reader: senter langsung menyala agar cahaya konsisten (matikan dengan ?torch=0).
      if (torchSupported(stream)) {
        setTorchOk(true)
        if (params.get('torch') !== '0') setTorchOn(await setTorch(stream, true))
      }

      const { worker, loadMs, numThreads } = await loadWorker(variant, threads)
      workerRef.current = worker
      setLoadInfo(`${variant.toUpperCase()}, ${numThreads} thread, dimuat ${Math.round(loadMs)} ms`)
      worker.onmessage = (e: MessageEvent<WorkerOut>) => {
        const m = e.data
        if (m.type === 'error') {
          setStatus('error')
          setMessage(`Galat: ${m.message}`)
        } else if (m.type === 'result') {
          busyRef.current = false
          setMs(Math.round(m.inferMs))
          setFps(fpsRef.current.tick(performance.now()))
          const top = m.detections[0] ? { classId: m.detections[0].classId, score: m.detections[0].score } : null
          if (debug) setRaw(m.detections.slice(0, 3).map((d) => `${classValue(d.classId)}:${d.score.toFixed(2)}`).join('  ') || '-')
          const now = performance.now()
          const announced = stabilizerRef.current.push(top, now)
          // Teks nominal hanya bertahan 3 detik agar tidak menyesatkan saat uang sudah berganti.
          if (announced === null && now - lastAnnounceRef.current > 3000) {
            setMessage(top ? 'Memeriksa...' : 'Mencari uang...')
          }
          if (announced !== null) {
            lastAnnounceRef.current = now
            const text = speechText(announced)
            setMessage(text)
            speak(text)
            buzz()
          }
        }
      }
      setStatus('running')
      setMessage('Siap. Arahkan kamera ke uang.')
      speak('Siap')
      rafRef.current = requestAnimationFrame(sendFrame)
    } catch (err) {
      setStatus('error')
      setMessage(err instanceof Error ? `Tidak bisa memulai: ${err.message}` : 'Tidak bisa memulai.')
    }
  }, [sendFrame, debug, variant, threads])

  return (
    <main className="app">
      <h1>Rupika</h1>
      <p className="live" role="status" aria-live="polite">
        {message}
      </p>
      <video ref={videoRef} playsInline muted className="preview" aria-hidden="true" />
      <canvas ref={canvasRef} width={MODEL_SIZE} height={MODEL_SIZE} hidden />
      {status === 'running' || status === 'loading' ? (
        <>
          <button type="button" className="btn" onClick={stop}>
            Berhenti
          </button>
          {torchOk && (
            <button
              type="button"
              className="btn secondary"
              aria-pressed={torchOn}
              onClick={() => {
                const stream = videoRef.current?.srcObject as MediaStream | null
                void setTorch(stream, !torchOn).then((ok) => ok && setTorchOn(!torchOn))
              }}
            >
              {torchOn ? 'Matikan senter' : 'Nyalakan senter'}
            </button>
          )}
        </>
      ) : (
        <button type="button" className="btn" onClick={() => void start()}>
          Mulai
        </button>
      )}
      {ms !== null && (
        <div className="stats" aria-label="Kinerja">
          <div>
            <b>{fps === null ? '-' : fps.toFixed(1)}</b>FPS
          </div>
          <div>
            <b>{ms}</b>ms inferensi
          </div>
          <div>
            <b>{variant.toUpperCase()}</b>model
          </div>
        </div>
      )}
      {loadInfo && <small>{loadInfo}</small>}
      {debug && <small>Mentah: {raw}</small>}
      {status !== 'running' && status !== 'loading' && (
        <>
          <div className="settings">
            <label>
              Model{' '}
              <select value={variant} onChange={(e) => isModelVariant(e.target.value) && setVariant(e.target.value)}>
                {(Object.keys(MODEL_VARIANTS) as ModelVariant[]).map((v) => (
                  <option key={v} value={v}>
                    {MODEL_VARIANTS[v].label}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Thread{' '}
              <select value={threads} onChange={(e) => setThreads(Number(e.target.value))}>
                {[...new Set([1, TOP_THREADS])].map((t) => (
                  <option key={t} value={t}>
                    {t}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <button type="button" className="btn secondary" onClick={onBench}>
            Uji kecepatan FP32/FP16/INT8
          </button>
        </>
      )}
    </main>
  )
}
