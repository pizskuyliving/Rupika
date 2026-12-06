"""Coba beberapa resep kalibrasi INT8 dari model FP32 yang sudah diekspor.

Setiap resep menghasilkan <stem>_int8_<tag>.onnx. Pilih resep terbaik berdasarkan split VAL
(rupika_ml.evaluate --split val), baru laporkan angka test untuk resep terpilih saja.

Resep (gabungkan bebas):
  --method minmax|entropy|percentile   metode kalibrasi aktivasi
  --calib-images N                     jumlah gambar kalibrasi
  --stratified                         ambil gambar merata per nominal (dari label train)
  --keep-float /model.10/ ...          prefiks node tambahan yang dibiarkan float (selain Detect head)

Contoh:
    python -m rupika_ml.int8_tune --fp32 exports/yolo11n/yolo11n_fp32.onnx --out exports/int8_trials \\
        --tag mm500 --method minmax --calib-images 500 --stratified
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from .export import copy_metadata, head_nodes, make_reader

IMG_EXT = {".jpg", ".jpeg", ".png"}


def pick_calibration(img_dir: Path, n: int, seed: int, stratified: bool) -> list[Path]:
    """Pilih n gambar kalibrasi. Stratified: bagi rata per kelas utama gambar (dari file label)."""
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT)
    rng = random.Random(seed)
    if not stratified:
        rng.shuffle(images)
        return images[:n]
    label_dir = img_dir.parent.parent / "labels" / img_dir.name
    buckets: dict[str, list[Path]] = defaultdict(list)
    for p in images:
        lbl = label_dir / f"{p.stem}.txt"
        classes = [ln.split()[0] for ln in lbl.read_text().splitlines() if ln.strip()] if lbl.exists() else []
        key = max(set(classes), key=classes.count) if classes else "bg"
        buckets[key].append(p)
    for b in buckets.values():
        rng.shuffle(b)
    keys = sorted(buckets)
    chosen: list[Path] = []
    i = 0
    while len(chosen) < n and any(buckets[k] for k in keys):
        k = keys[i % len(keys)]
        if buckets[k]:
            chosen.append(buckets[k].pop())
        i += 1
    return chosen


def _chunk_histogram_calibration(chunk: int):
    """Ganti sementara HistogramCalibrater.collect_data agar membaca `chunk` gambar per putaran.
    Mengembalikan fungsi untuk memulihkan versi asli."""
    from onnxruntime.quantization import calibrate
    from onnxruntime.quantization.calibrate import CalibrationDataReader

    original = calibrate.HistogramCalibrater.collect_data

    class _Batch(CalibrationDataReader):
        def __init__(self, items):
            self._it = iter(items)

        def get_next(self):
            return next(self._it, None)

    def collect_in_chunks(self, data_reader):
        while True:
            batch = []
            while len(batch) < chunk:
                item = data_reader.get_next()
                if not item:
                    break
                batch.append(item)
            if not batch:
                break
            original(self, _Batch(batch))

    calibrate.HistogramCalibrater.collect_data = collect_in_chunks

    def restore():
        calibrate.HistogramCalibrater.collect_data = original

    return restore


def quantize(fp32: Path, dst: Path, images: list[Path], imgsz: int, method: str,
             keep_float: list[str], percentile: float, chunk: int = 25) -> int:
    import onnx
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    base = onnx.load(str(fp32))
    prep = dst.with_name(dst.stem + "_prep.onnx")
    quant_pre_process(str(fp32), str(prep))
    prep_model = onnx.load(str(prep))
    input_name = prep_model.graph.input[0].name
    exclude = set(head_nodes(prep_model))
    for prefix in keep_float:
        exclude.update(n.name for n in prep_model.graph.node if n.name.startswith(prefix))
    methods = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
    }
    # Batasi RAM saat mengumpulkan aktivasi. MinMax: ORT memproses per potongan sendiri, tapi gagal
    # ("No data is collected") bila jumlah gambar habis dibagi ukuran potongan, jadi pilih ukuran yang
    # menyisakan sisa. Entropy/percentile: ORT menyimpan aktivasi SEMUA gambar sebelum membuat
    # histogram (opsi potongan diabaikan) sehingga RAM habis; collect_data dibungkus agar histogram
    # dibangun bertahap per potongan (histogram ORT memang bisa digabung).
    extra = {}
    if method == "minmax":
        extra["CalibMaxIntermediateOutputs"] = next(k for k in range(max(chunk, 2), chunk + 40) if len(images) % k)
    if method == "percentile":
        extra["CalibPercentile"] = percentile
    restore = _chunk_histogram_calibration(chunk) if method != "minmax" else None
    try:
        quantize_static(
            str(prep),
            str(dst),
            make_reader(input_name, images, imgsz),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=methods[method],
            nodes_to_exclude=sorted(exclude),
            extra_options=extra,
        )
        copy_metadata(base, dst)
    finally:
        prep.unlink(missing_ok=True)
        if restore:
            restore()
    return len(exclude)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fp32", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--method", choices=["minmax", "entropy", "percentile"], default="minmax")
    ap.add_argument("--percentile", type=float, default=99.999)
    ap.add_argument("--calib-dir", type=Path, default=Path("data/rupika/images/train"))
    ap.add_argument("--calib-images", type=int, default=200)
    ap.add_argument("--stratified", action="store_true")
    ap.add_argument("--keep-float", nargs="*", default=[])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=25, help="gambar per potongan kalibrasi (kecilkan bila RAM habis)")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.fp32.stem.removesuffix("_fp32")
    images = pick_calibration(args.calib_dir, args.calib_images, args.seed, args.stratified)
    if not images:
        raise SystemExit(f"Tidak ada gambar kalibrasi di {args.calib_dir}")
    dst = args.out / f"{stem}_int8_{args.tag}.onnx"
    excluded = quantize(args.fp32, dst, images, args.imgsz, args.method, args.keep_float, args.percentile,
                        args.chunk)
    info = {
        "file": dst.name,
        "size_mb": round(dst.stat().st_size / 1e6, 2),
        "method": args.method,
        "percentile": args.percentile if args.method == "percentile" else None,
        "calib_images": len(images),
        "stratified": args.stratified,
        "keep_float": args.keep_float,
        "excluded_nodes": excluded,
    }
    dst.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
