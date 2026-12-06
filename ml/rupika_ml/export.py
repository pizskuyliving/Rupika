"""Ekspor best.pt ke ONNX FP32, FP16, dan INT8 untuk ONNX Runtime Web.

INT8 = quantize_static QDQ, kalibrasi MinMax, per-channel, dengan seluruh node
Detect head (/model.<terakhir>/) dibiarkan float. Kuantisasi penuh (--naive)
terbukti merusak keluaran kotak (mAP 0) dan hanya dibuat sebagai pembanding Bab 4.

Contoh:
    python -m rupika_ml.export --weights runs/yolo11n/weights/best.pt --out exports/yolo11n
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

HEAD_RE = re.compile(r"^/model\.(\d+)/")


def letterbox(path: Path, size: int) -> np.ndarray:
    """Praproses sama dengan Ultralytics/PWA: letterbox abu 114, RGB, 0..1, NCHW."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        r = min(size / w, size / h)
        nw, nh = round(w * r), round(h * r)
        im = im.resize((nw, nh), Image.BILINEAR)
        canvas = Image.new("RGB", (size, size), (114, 114, 114))
        canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    return arr.transpose(2, 0, 1)[None]


def head_nodes(model) -> list[str]:
    idx = [int(m.group(1)) for n in model.graph.node if (m := HEAD_RE.match(n.name))]
    if not idx:
        raise SystemExit("Nama node /model.N/ tidak ditemukan; tidak bisa menentukan Detect head.")
    prefix = f"/model.{max(idx)}/"
    return [n.name for n in model.graph.node if n.name.startswith(prefix)]


def copy_metadata(src, dst_path: Path) -> None:
    """Salin metadata Ultralytics (names, stride, imgsz) agar file tetap bisa di-val."""
    import onnx

    dst = onnx.load(str(dst_path))
    del dst.metadata_props[:]
    for p in src.metadata_props:
        dst.metadata_props.add(key=p.key, value=p.value)
    onnx.save(dst, str(dst_path))


def make_reader(input_name: str, images: list[Path], size: int):
    from onnxruntime.quantization import CalibrationDataReader

    class Reader(CalibrationDataReader):
        def __init__(self) -> None:
            self._it = iter(images)

        def get_next(self):
            p = next(self._it, None)
            return None if p is None else {input_name: letterbox(p, size)}

        def rewind(self) -> None:
            self._it = iter(images)

    return Reader()


def export_fp16(fp32: Path, dst: Path) -> None:
    import onnx
    from onnxconverter_common import float16

    base = onnx.load(str(fp32))
    # value_info lama (tipe float32) dibuang dulu; bila tidak, node Resize mendapat tipe
    # keluaran yang bentrok dan model FP16 gagal dimuat ONNX Runtime.
    work = onnx.ModelProto()
    work.CopyFrom(base)
    del work.graph.value_info[:]
    onnx.save(float16.convert_float_to_float16(work, keep_io_types=True), str(dst))
    copy_metadata(base, dst)


def export_int8(fp32: Path, out: Path, stem: str, images: list[Path], imgsz: int, naive: bool = False) -> int:
    """Buat <stem>_int8.onnx (Detect head float) dan, bila naive, <stem>_int8_naive.onnx.

    Mengembalikan jumlah node head yang dikecualikan.
    """
    import onnx
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    base = onnx.load(str(fp32))
    prep = out / f"{stem}_prep.onnx"
    quant_pre_process(str(fp32), str(prep))
    prep_model = onnx.load(str(prep))
    input_name = prep_model.graph.input[0].name
    excluded = head_nodes(prep_model)

    variants = {"int8": excluded}
    if naive:
        variants["int8_naive"] = []
    try:
        for tag, exclude in variants.items():
            dst = out / f"{stem}_{tag}.onnx"
            quantize_static(
                str(prep),
                str(dst),
                make_reader(input_name, images, imgsz),
                quant_format=QuantFormat.QDQ,
                per_channel=True,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                calibrate_method=CalibrationMethod.MinMax,
                nodes_to_exclude=exclude,
            )
            copy_metadata(base, dst)
    finally:
        prep.unlink(missing_ok=True)
    return len(excluded)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--calib-dir", type=Path, default=Path("data/rupika/images/train"))
    ap.add_argument("--calib-images", type=int, default=200)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--naive", action="store_true", help="juga buat INT8 penuh tanpa pengecualian head")
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.weights.parents[1].name if args.weights.parent.name == "weights" else args.weights.stem

    # 1) FP32
    exported = YOLO(str(args.weights)).export(
        format="onnx", imgsz=args.imgsz, simplify=True, dynamic=False, opset=args.opset
    )
    fp32 = args.out / f"{stem}_fp32.onnx"
    shutil.copyfile(exported, fp32)

    # 2) FP16 (masukan/keluaran tetap float32 supaya kode PWA sama)
    export_fp16(fp32, args.out / f"{stem}_fp16.onnx")

    # 3) INT8
    images = sorted(p for p in args.calib_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    random.Random(args.seed).shuffle(images)
    images = images[: args.calib_images]
    if not images:
        raise SystemExit(f"Tidak ada gambar kalibrasi di {args.calib_dir}")
    excluded = export_int8(fp32, args.out, stem, images, args.imgsz, naive=args.naive)

    manifest = {
        "weights": str(args.weights),
        "imgsz": args.imgsz,
        "calib_images": len(images),
        "int8": {"format": "QDQ", "calibration": "MinMax", "per_channel": True,
                 "excluded_head_nodes": excluded},
        "files_mb": {p.name: round(p.stat().st_size / 1e6, 2) for p in sorted(args.out.glob(f"{stem}_*.onnx"))},
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
