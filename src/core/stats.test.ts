import { describe, expect, it } from 'vitest'
import { FpsMeter, summarize } from './stats'

describe('summarize', () => {
  it('menghitung median, p90, dan FPS dari median', () => {
    const s = summarize([40, 10, 20, 30, 50])
    expect(s.median).toBe(30)
    expect(s.mean).toBe(30)
    expect(s.min).toBe(10)
    expect(s.max).toBe(50)
    expect(s.p90).toBeCloseTo(46)
    expect(s.fps).toBeCloseTo(1000 / 30)
  })
})

describe('FpsMeter', () => {
  it('menghitung bingkai per detik dalam jendela', () => {
    const m = new FpsMeter(2000)
    let fps = 0
    for (let t = 0; t <= 1000; t += 100) fps = m.tick(t)
    expect(fps).toBeCloseTo(10)
  })

  it('membuang cap waktu di luar jendela', () => {
    const m = new FpsMeter(1000)
    for (let t = 0; t <= 1000; t += 500) m.tick(t)
    expect(m.tick(5000)).toBe(0)
  })
})
