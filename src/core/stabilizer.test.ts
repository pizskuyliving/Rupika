import { describe, expect, it } from 'vitest'
import { Stabilizer } from './stabilizer'

const det = (classId: number, score = 0.9) => ({ classId, score })

describe('Stabilizer', () => {
  it('belum mengumumkan sebelum suara cukup, lalu mengumumkan sekali', () => {
    const s = new Stabilizer()
    const results = [0, 1, 2, 3].map((t) => s.push(det(0), t * 100))
    expect(results).toEqual([null, null, null, 0])
    expect(s.push(det(0), 500)).toBeNull() // cooldown
  })

  it('mengumumkan lagi setelah cooldown berlalu', () => {
    const s = new Stabilizer()
    for (let t = 0; t < 4; t++) s.push(det(0), t * 100)
    expect(s.push(det(0), 3500)).toBe(0)
  })

  it('kelas ketat (Rp2.000/Rp20.000) butuh skor 0,65 dan jendela lebih panjang', () => {
    const s = new Stabilizer()
    const low = Array.from({ length: 7 }, (_, t) => s.push(det(3, 0.6), t * 100))
    expect(low.every((r) => r === null)).toBe(true)
    s.reset()
    const ok = Array.from({ length: 7 }, (_, t) => s.push(det(3, 0.8), t * 100))
    expect(ok.filter((r) => r === 3)).toHaveLength(1)
    expect(ok.indexOf(3)).toBe(5)
  })

  it('kelas yang berganti-ganti tidak diumumkan', () => {
    const s = new Stabilizer()
    const r = Array.from({ length: 8 }, (_, t) => s.push(det(t % 2 === 0 ? 0 : 1), t * 100))
    expect(r.every((x) => x === null)).toBe(true)
  })

  it('lembar yang diangkat lalu ditunjukkan lagi boleh diumumkan tanpa menunggu cooldown', () => {
    const s = new Stabilizer()
    for (let t = 0; t < 4; t++) s.push(det(0), t * 100)
    for (let t = 4; t < 9; t++) s.push(null, t * 100)
    const again = Array.from({ length: 4 }, (_, t) => s.push(det(0), 900 + t * 100))
    expect(again[3]).toBe(0)
  })
})
