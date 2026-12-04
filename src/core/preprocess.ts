export const MODEL_SIZE = 640

/** Hitung penempatan letterbox (isi hitam) untuk bingkai w x h ke kanvas persegi. */
export function letterbox(width: number, height: number, size = MODEL_SIZE) {
  const scale = size / Math.max(width, height)
  const drawW = Math.round(width * scale)
  const drawH = Math.round(height * scale)
  return { scale, drawW, drawH, dx: Math.floor((size - drawW) / 2), dy: Math.floor((size - drawH) / 2) }
}

/** RGBA (size x size) -> Float32 CHW dinormalisasi 0..1, sama dengan praproses saat evaluasi. */
export function rgbaToChw(rgba: Uint8ClampedArray, size = MODEL_SIZE): Float32Array {
  const plane = size * size
  const out = new Float32Array(3 * plane)
  for (let i = 0; i < plane; i++) {
    out[i] = (rgba[i * 4] ?? 0) / 255
    out[plane + i] = (rgba[i * 4 + 1] ?? 0) / 255
    out[2 * plane + i] = (rgba[i * 4 + 2] ?? 0) / 255
  }
  return out
}
