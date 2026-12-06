import { describe, expect, it } from 'vitest'
import { CLASS_VALUES, STRICT_CLASS_IDS, classValue } from './classes'

describe('classes', () => {
  it('mengikuti urutan kelas model v2 (urut nilai)', () => {
    expect(CLASS_VALUES).toEqual([1000, 2000, 5000, 10000, 20000, 50000, 100000])
    expect(classValue(0)).toBe(1000)
    expect(classValue(6)).toBe(100000)
  })

  it('kelas ketat adalah Rp2.000 dan Rp20.000', () => {
    expect(STRICT_CLASS_IDS.map(classValue)).toEqual([2000, 20000])
  })
})
