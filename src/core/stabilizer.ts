import { STRICT_CLASS_IDS } from './classes'

export interface TopDetection {
  classId: number
  score: number
}

export interface StabilizerConfig {
  window: number
  minVotes: number
  minScore: number
}

export interface StabilizerOptions {
  normal: StabilizerConfig
  strict: StabilizerConfig
  strictClassIds: readonly number[]
  cooldownMs: number
}

/** Nilai awal dari rancangan; disetel saat pengujian. */
export const DEFAULT_STABILIZER: StabilizerOptions = {
  normal: { window: 5, minVotes: 4, minScore: 0.6 },
  strict: { window: 7, minVotes: 6, minScore: 0.65 },
  strictClassIds: STRICT_CLASS_IDS,
  cooldownMs: 3000,
}

/**
 * Hanya mengumumkan nominal bila kelas yang sama muncul konsisten dalam beberapa bingkai
 * terakhir, supaya hasil tidak berubah-ubah. Waktu disuntikkan agar mudah diuji.
 */
export class Stabilizer {
  private readonly buffer: (TopDetection | null)[] = []
  private lastClass: number | null = null
  private lastTime = Number.NEGATIVE_INFINITY

  private readonly opts: StabilizerOptions

  constructor(opts: StabilizerOptions = DEFAULT_STABILIZER) {
    this.opts = opts
  }

  /** Masukkan deteksi teratas bingkai ini (atau null). Mengembalikan classId bila boleh diumumkan. */
  push(top: TopDetection | null, now: number): number | null {
    const maxWindow = Math.max(this.opts.normal.window, this.opts.strict.window)
    this.buffer.push(top)
    if (this.buffer.length > maxWindow) this.buffer.shift()

    const recentEmpty = this.buffer.slice(-this.opts.normal.window)
    if (recentEmpty.length === this.opts.normal.window && recentEmpty.every((e) => e === null)) {
      this.lastClass = null
    }

    if (top === null) return null
    const cfg = this.opts.strictClassIds.includes(top.classId) ? this.opts.strict : this.opts.normal
    const votes = this.buffer
      .slice(-cfg.window)
      .filter((e) => e !== null && e.classId === top.classId && e.score >= cfg.minScore).length
    if (votes < cfg.minVotes) return null
    if (this.lastClass === top.classId && now - this.lastTime < this.opts.cooldownMs) return null

    this.lastClass = top.classId
    this.lastTime = now
    return top.classId
  }

  reset(): void {
    this.buffer.length = 0
    this.lastClass = null
    this.lastTime = Number.NEGATIVE_INFINITY
  }
}
