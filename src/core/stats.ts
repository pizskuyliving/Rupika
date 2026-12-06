export interface TimingSummary {
  n: number
  mean: number
  median: number
  p90: number
  min: number
  max: number
  /** Bingkai per detik dari median waktu inferensi. */
  fps: number
}

function quantile(sorted: number[], q: number): number {
  if (sorted.length === 0) return Number.NaN
  const pos = (sorted.length - 1) * q
  const lo = Math.floor(pos)
  const hi = Math.ceil(pos)
  const a = sorted[lo] ?? Number.NaN
  const b = sorted[hi] ?? Number.NaN
  return a + (b - a) * (pos - lo)
}

export function summarize(times: readonly number[]): TimingSummary {
  const sorted = [...times].sort((a, b) => a - b)
  const n = sorted.length
  const mean = n ? sorted.reduce((s, t) => s + t, 0) / n : Number.NaN
  const median = quantile(sorted, 0.5)
  return {
    n,
    mean,
    median,
    p90: quantile(sorted, 0.9),
    min: sorted[0] ?? Number.NaN,
    max: sorted[n - 1] ?? Number.NaN,
    fps: median > 0 ? 1000 / median : Number.NaN,
  }
}

/** Penghitung FPS end-to-end: jumlah hasil dalam jendela waktu terakhir. */
export class FpsMeter {
  private readonly stamps: number[] = []
  private readonly windowMs: number

  constructor(windowMs = 2000) {
    this.windowMs = windowMs
  }

  tick(now: number): number {
    this.stamps.push(now)
    while (this.stamps.length > 0 && now - (this.stamps[0] ?? now) > this.windowMs) this.stamps.shift()
    if (this.stamps.length < 2) return 0
    const span = now - (this.stamps[0] ?? now)
    return span > 0 ? ((this.stamps.length - 1) * 1000) / span : 0
  }

  reset(): void {
    this.stamps.length = 0
  }
}
