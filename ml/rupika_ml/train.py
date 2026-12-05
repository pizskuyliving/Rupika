"""Latih model deteksi (YOLO11n utama, YOLOv8n pembanding) dengan pengaturan yang sama.

Contoh:
    python -m rupika_ml.train --model yolo11n.pt --name yolo11n
    python -m rupika_ml.train --model yolov8n.pt --name yolov8n
Setelah selesai, metrik split test langsung dihitung (rupika_ml.evaluate).
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

from . import evaluate


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolo11n.pt", help="bobot pralatih Ultralytics, mis. yolo11n.pt / yolov8n.pt")
    ap.add_argument("--data", type=Path, default=Path("data/rupika/data.yaml"))
    ap.add_argument("--name", required=True, help="nama run, mis. yolo11n")
    ap.add_argument("--project", type=Path, default=Path("runs"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache", default="false", help="false | ram | disk")
    ap.add_argument("--resume", action="store_true", help="lanjutkan dari last.pt run ini")
    args = ap.parse_args(argv)

    import ultralytics
    from ultralytics import YOLO

    run_dir = (args.project / args.name).resolve()
    last = run_dir / "weights" / "last.pt"
    if args.resume:
        if not last.exists():
            raise SystemExit(f"{last} tidak ada, tidak bisa resume")
        YOLO(str(last)).train(resume=True)
    else:
        cache = {"false": False, "ram": "ram", "disk": "disk"}[args.cache]
        YOLO(args.model).train(
            data=str(args.data),
            epochs=args.epochs,
            patience=args.patience,
            imgsz=args.imgsz,
            batch=args.batch,
            seed=args.seed,
            deterministic=True,
            workers=args.workers,
            cache=cache,
            project=str(args.project.resolve()),
            name=args.name,
            exist_ok=True,
            # Uang kertas tidak simetris: flip horizontal menghasilkan gambar yang tak pernah ada.
            fliplr=0.0,
            plots=True,
        )

    best = run_dir / "weights" / "best.pt"
    (run_dir / "run_info.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "data": str(args.data),
                "epochs": args.epochs,
                "patience": args.patience,
                "imgsz": args.imgsz,
                "batch": args.batch,
                "seed": args.seed,
                "fliplr": 0.0,
                "ultralytics": ultralytics.__version__,
                "python": platform.python_version(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    evaluate.main(["--weights", str(best), "--data", str(args.data), "--split", "test",
                   "--out", str(run_dir / "test_metrics.json"), "--imgsz", str(args.imgsz)])


if __name__ == "__main__":
    main()
