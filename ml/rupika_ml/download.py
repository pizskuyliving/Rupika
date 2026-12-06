"""Unduh dataset dari Roboflow Universe sesuai sources.yaml.

Contoh:
    export ROBOFLOW_API_KEY=...
    python -m rupika_ml.download --all            # semua kandidat (untuk audit)
    python -m rupika_ml.download                  # hanya yang use: true
    python -m rupika_ml.download --sources irdv,money1
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from .config import DEFAULT_CONFIG, load_config

EXPORT_FORMAT = "yolov8"  # format teks YOLO; dipakai juga oleh YOLO11


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--sources", help="daftar id dipisah koma")
    ap.add_argument("--all", action="store_true", help="unduh semua kandidat, bukan hanya use: true")
    ap.add_argument("--force", action="store_true", help="unduh ulang walau folder sudah ada")
    args = ap.parse_args(argv)

    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        raise SystemExit("Set ROBOFLOW_API_KEY dulu (di Colab: Secrets -> ROBOFLOW_API_KEY).")

    from roboflow import Roboflow  # impor di sini agar modul lain tak butuh roboflow

    cfg = load_config(args.config)
    picked = cfg.pick(args.sources.split(",") if args.sources else None, everything=args.all)
    rf = Roboflow(api_key=key)
    for src in picked:
        dest = args.raw_dir / src.id
        if (dest / "data.yaml").exists() and not args.force:
            print(f"[lewati] {src.id}: sudah ada di {dest}")
            continue
        print(f"[unduh] {src.id}: {src.workspace}/{src.project} v{src.version}")
        try:
            rf.workspace(src.workspace).project(src.project).version(src.version).download(
                EXPORT_FORMAT, location=str(dest), overwrite=True
            )
        except Exception as e:  # satu sumber gagal tidak menghentikan yang lain
            print(f"[GAGAL] {src.id}: {e}")


if __name__ == "__main__":
    main()
