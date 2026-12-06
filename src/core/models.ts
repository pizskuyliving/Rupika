/** Varian model yang dibandingkan di skripsi. Berkas ada di public/models/. */
export const MODEL_VARIANTS = {
  int8: { file: 'yolo11n_int8.onnx', label: 'INT8 (4,5 MB)' },
  fp16: { file: 'yolo11n_fp16.onnx', label: 'FP16 (5,4 MB)' },
  fp32: { file: 'yolo11n_fp32.onnx', label: 'FP32 (10,7 MB)' },
} as const

export type ModelVariant = keyof typeof MODEL_VARIANTS

export const DEFAULT_VARIANT: ModelVariant = 'int8'

export function isModelVariant(v: unknown): v is ModelVariant {
  return typeof v === 'string' && v in MODEL_VARIANTS
}

export function modelUrl(variant: ModelVariant, base = '/'): string {
  return `${base}models/${MODEL_VARIANTS[variant].file}`
}

/** Jumlah thread WASM yang masuk akal: >1 hanya bila halaman cross-origin isolated. */
export function maxThreads(isolated: boolean, cores: number | undefined): number {
  if (!isolated) return 1
  return Math.max(1, Math.min(4, cores ?? 1))
}
