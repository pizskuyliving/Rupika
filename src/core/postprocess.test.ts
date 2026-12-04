import { describe, expect, it } from 'vitest'
import { decodeYolo } from './postprocess'

/** Bangun keluaran [4+C, N] dengan satu kotak per anchor. */
function build(anchors: { box: [number, number, number, number]; scores: number[] }[], numClasses: number) {
  const n = anchors.length
  const out = new Float32Array((4 + numClasses) * n)
  anchors.forEach((a, i) => {
    out.set([a.box[0]], i)
    out.set([a.box[1]], n + i)
    out.set([a.box[2]], 2 * n + i)
    out.set([a.box[3]], 3 * n + i)
    a.scores.forEach((s, c) => out.set([s], (4 + c) * n + i))
  })
  return { out, n }
}

describe('decodeYolo', () => {
  it('mengubah cx,cy,w,h menjadi x1,y1,x2,y2 dan memilih kelas terbaik', () => {
    const { out, n } = build([{ box: [100, 200, 40, 60], scores: [0.1, 0.9, 0.2] }], 3)
    const res = decodeYolo(out, n, { numClasses: 3 })
    expect(res).toHaveLength(1)
    expect(res[0]).toMatchObject({ classId: 1, score: expect.closeTo(0.9, 5) })
    expect(res[0]?.box).toEqual([80, 170, 120, 230])
  })

  it('membuang skor di bawah ambang', () => {
    const { out, n } = build([{ box: [100, 100, 50, 50], scores: [0.1, 0.2] }], 2)
    expect(decodeYolo(out, n, { numClasses: 2 })).toHaveLength(0)
  })

  it('NMS menyisakan kotak tumpang tindih skor tertinggi pada kelas sama', () => {
    const { out, n } = build(
      [
        { box: [100, 100, 50, 50], scores: [0.9, 0] },
        { box: [102, 102, 50, 50], scores: [0.8, 0] },
      ],
      2,
    )
    const res = decodeYolo(out, n, { numClasses: 2 })
    expect(res).toHaveLength(1)
    expect(res[0]?.score).toBeCloseTo(0.9, 5)
  })

  it('NMS tidak membuang kotak kelas berbeda', () => {
    const { out, n } = build(
      [
        { box: [100, 100, 50, 50], scores: [0.9, 0] },
        { box: [100, 100, 50, 50], scores: [0, 0.8] },
      ],
      2,
    )
    expect(decodeYolo(out, n, { numClasses: 2 })).toHaveLength(2)
  })
})
