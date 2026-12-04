import { useCallback, useEffect, useRef, useState } from 'react'
import { classValue, speechText } from '../core/classes'
import { letterbox, MODEL_SIZE } from '../core/preprocess'
import { Stabilizer } from '../core/stabilizer'
import type { WorkerIn, WorkerOut } from '../worker/inference.worker'
import './App.css'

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
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const workerRef = useRef<Worker | null>(null)
  const stabilizerRef = useRef(new Stabilizer())
  const busyRef = useRef(false)
  const frameIdRef = useRef(0)
  const rafRef = useRef(0)
  const [status, setStatus] = useState<Status>('idle')
  const [message, setMessage] = useState('Tekan Mulai, lalu arahkan kamera ke uang.')
  const emptyRef = useRef(0)
  const debug = new URLSearchParams(window.location.search).has('debug')
  const [raw, setRaw] = useState('')
  const [ms, setMs] = useState<number | null>(null)

  const stop = useCallback(() => {
    cancelAnimationFrame(rafRef.current)
    const v = videoRef.current
    ;(v?.srcObject as MediaStream | null)?.getTracks().forEach((t) => t.stop())
    if (v) v.srcObject = null
    workerRef.current?.terminate()
    workerRef.current = null
    busyRef.current = false
    stabilizerRef.current.reset()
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

      const worker = new Worker(new URL('../worker/inference.worker.ts', import.meta.url), { type: 'module' })
      workerRef.current = worker
      worker.onmessage = (e: MessageEvent<WorkerOut>) => {
        const m = e.data
        if (m.type === 'ready') {
          setStatus('running')
          setMessage('Siap. Arahkan kamera ke uang.')
          speak('Siap')
          rafRef.current = requestAnimationFrame(sendFrame)
        } else if (m.type === 'error') {
          setStatus('error')
          setMessage(`Galat: ${m.message}`)
        } else {
          busyRef.current = false
          setMs(Math.round(m.ms))
          const top = m.detections[0] ? { classId: m.detections[0].classId, score: m.detections[0].score } : null
          if (debug) setRaw(m.detections.slice(0, 3).map((d) => `${classValue(d.classId)}:${d.score.toFixed(2)}`).join('  ') || '-')
          emptyRef.current = top ? 0 : emptyRef.current + 1
          if (emptyRef.current === 8) setMessage('Mencari uang...')
          const announced = stabilizerRef.current.push(top, performance.now())
          if (announced !== null) {
            const text = speechText(announced)
            setMessage(text)
            speak(text)
            buzz()
          }
        }
      }
      const init: WorkerIn = { type: 'init', modelUrl: `${import.meta.env.BASE_URL}models/yolo11n_int8c.onnx` }
      worker.postMessage(init)
    } catch (err) {
      setStatus('error')
      setMessage(err instanceof Error ? `Tidak bisa memulai: ${err.message}` : 'Tidak bisa memulai.')
    }
  }, [sendFrame, debug])

  return (
    <main className="app">
      <h1>Rupika</h1>
      <p className="live" role="status" aria-live="polite">
        {message}
      </p>
      <video ref={videoRef} playsInline muted className="preview" aria-hidden="true" />
      <canvas ref={canvasRef} width={MODEL_SIZE} height={MODEL_SIZE} hidden />
      {status === 'running' || status === 'loading' ? (
        <button type="button" className="btn" onClick={stop}>
          Berhenti
        </button>
      ) : (
        <button type="button" className="btn" onClick={() => void start()}>
          Mulai
        </button>
      )}
      {ms !== null && <small>Inferensi: {ms} ms per bingkai</small>}
      {debug && <small>Mentah: {raw}</small>}
    </main>
  )
}
