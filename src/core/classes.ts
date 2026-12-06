/** Urutan kelas model v2 (ml/rupika_ml/classes.py): indeks = keluaran model, urut menurut nilai. */
export const CLASS_VALUES = [1000, 2000, 5000, 10000, 20000, 50000, 100000] as const

export type ClassId = 0 | 1 | 2 | 3 | 4 | 5 | 6

/** Kelas yang mudah tertukar (Rp2.000 vs Rp20.000): ambang lebih ketat dan jendela lebih panjang. */
export const STRICT_CLASS_IDS: readonly number[] = [1, 4]

export function classValue(classId: number): number {
  const v = CLASS_VALUES[classId]
  if (v === undefined) throw new RangeError(`classId tidak dikenal: ${classId}`)
  return v
}

const FORMATTER = new Intl.NumberFormat('id-ID')

/** Teks yang diucapkan, contoh: "20.000 rupiah"; TTS id-ID membaca angkanya. */
export function speechText(classId: number): string {
  return `${FORMATTER.format(classValue(classId))} rupiah`
}
