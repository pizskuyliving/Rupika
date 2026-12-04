export interface Detection {
  classId: number
  score: number
  /** x1, y1, x2, y2 dalam piksel ruang masukan model (640x640). */
  box: [number, number, number, number]
}

export interface PostprocessOptions {
  numClasses: number
  /** Skor minimum kandidat sebelum NMS. */
  scoreThreshold?: number
  iouThreshold?: number
}

function iou(a: Detection['box'], b: Detection['box']): number {
  const x1 = Math.max(a[0], b[0])
  const y1 = Math.max(a[1], b[1])
  const x2 = Math.min(a[2], b[2])
  const y2 = Math.min(a[3], b[3])
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1)
  const areaA = (a[2] - a[0]) * (a[3] - a[1])
  const areaB = (b[2] - b[0]) * (b[3] - b[1])
  const union = areaA + areaB - inter
  return union <= 0 ? 0 : inter / union
}

/**
 * Decode keluaran YOLO11 ONNX berbentuk [1, 4 + numClasses, numAnchors]
 * (baris 0-3: cx, cy, w, h; sisanya skor kelas yang sudah sigmoid), lalu NMS per kelas.
 */
export function decodeYolo(
  output: Float32Array,
  numAnchors: number,
  { numClasses, scoreThreshold = 0.25, iouThreshold = 0.5 }: PostprocessOptions,
): Detection[] {
  const candidates: Detection[] = []
  for (let i = 0; i < numAnchors; i++) {
    let best = -1
    let bestScore = 0
    for (let c = 0; c < numClasses; c++) {
      const s = output[(4 + c) * numAnchors + i] ?? 0
      if (s > bestScore) {
        bestScore = s
        best = c
      }
    }
    if (best < 0 || bestScore < scoreThreshold) continue
    const cx = output[i] ?? 0
    const cy = output[numAnchors + i] ?? 0
    const w = output[2 * numAnchors + i] ?? 0
    const h = output[3 * numAnchors + i] ?? 0
    candidates.push({
      classId: best,
      score: bestScore,
      box: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
    })
  }
  candidates.sort((a, b) => b.score - a.score)
  const kept: Detection[] = []
  for (const cand of candidates) {
    const overlaps = kept.some((k) => k.classId === cand.classId && iou(k.box, cand.box) > iouThreshold)
    if (!overlaps) kept.push(cand)
  }
  return kept
}
