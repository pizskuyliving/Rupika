"""Hitung P, R, mAP50, mAP50-95 (total dan per kelas) untuk .pt atau .onnx.

Contoh:
    python -m rupika_ml.evaluate --weights runs/yolo11n/weights/best.pt --out results/yolo11n_pt.json
    python -m rupika_ml.evaluate --weights exports/yolo11n/yolo11n_int8.onnx --out results/yolo11n_int8.json
    python -m rupika_ml.evaluate --weights ... --data data/rupika/data_bench.yaml   # set test dataset lama
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data/rupika/data.yaml"))
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None, help="mis. cpu atau 0; default otomatis")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    is_onnx = args.weights.suffix == ".onnx"
    model = YOLO(str(args.weights), task="detect")
    out_dir = args.out.parent.resolve()
    m = model.val(
        data=str(args.data),
        split=args.split,
        imgsz=args.imgsz,
        batch=1 if is_onnx else 16,
        device="cpu" if (is_onnx and args.device is None) else args.device,
        plots=True,
        project=str(out_dir),
        name=args.out.stem,
        exist_ok=True,
    )
    names = m.names
    per_class = {}
    for k, cls_idx in enumerate(m.box.ap_class_index):
        p, r, ap50, ap = m.box.class_result(k)
        per_class[names[int(cls_idx)]] = {"P": p, "R": r, "mAP50": ap50, "mAP50-95": ap}
    result = {
        "weights": str(args.weights),
        "size_mb": round(args.weights.stat().st_size / 1e6, 2),
        "data": str(args.data),
        "split": args.split,
        "P": m.box.mp,
        "R": m.box.mr,
        "mAP50": m.box.map50,
        "mAP50-95": m.box.map,
        "per_class": per_class,
        "speed_ms": m.speed,
        "note": "kecepatan di sini = mesin evaluasi, bukan ponsel" if is_onnx else "",
    }
    result = json.loads(json.dumps(result, default=float))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("weights", "size_mb", "P", "R", "mAP50", "mAP50-95")}, indent=2))
    return result


if __name__ == "__main__":
    main()
