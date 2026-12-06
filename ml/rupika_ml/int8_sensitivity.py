"""Cari blok YOLO yang paling sensitif terhadap kuantisasi INT8.

Membandingkan aktivasi model FP32 dengan model INT8 (QDQ) pada beberapa gambar, lalu menghitung
SQNR (dB, makin kecil makin rusak) per tensor dan merangkumnya per blok `/model.N/`.
Blok dengan SQNR terendah adalah kandidat `--keep-float` di rupika_ml.int8_tune.

    python -m rupika_ml.int8_sensitivity --fp32 exports/yolo11n/yolo11n_fp32.onnx \\
        --qdq exports/int8_trials/yolo11n_int8_mm500s.onnx --images 16 --out exports/int8_trials/sens.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

from .export import make_reader
from .int8_tune import pick_calibration

BLOCK = re.compile(r"^/model\.(\d+)/")


def producer_blocks(model) -> dict[str, str]:
    """Nama tensor keluaran -> prefiks blok `/model.N/` node yang membuatnya."""
    out: dict[str, str] = {}
    for node in model.graph.node:
        m = BLOCK.match(node.name)
        if m:
            for t in node.output:
                out[t] = f"/model.{m.group(1)}/"
    return out


def summarize(errors: dict[str, dict[str, float]], blocks: dict[str, str]) -> list[dict]:
    """Rangkum SQNR per blok. qdq_err = galat lokal kuantisasi tensor itu; xmodel_err = galat
    terakumulasi dibanding FP32. Diurutkan dari blok paling rusak (qdq_err minimum terendah)."""
    per: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"qdq": [], "x": []})
    for name, err in errors.items():
        blk = blocks.get(name)
        if blk is None:
            continue
        if err.get("qdq_err") is not None:
            per[blk]["qdq"].append(float(err["qdq_err"]))
        if err.get("xmodel_err") is not None:
            per[blk]["x"].append(float(err["xmodel_err"]))
    rows = []
    for blk, v in per.items():
        if not v["qdq"]:
            continue
        rows.append({
            "block": blk,
            "tensors": len(v["qdq"]),
            "qdq_sqnr_min": round(min(v["qdq"]), 2),
            "qdq_sqnr_mean": round(sum(v["qdq"]) / len(v["qdq"]), 2),
            "xmodel_sqnr_min": round(min(v["x"]), 2) if v["x"] else None,
        })
    rows.sort(key=lambda r: r["qdq_sqnr_min"])
    return rows


def analyze(fp32: Path, qdq: Path, images: list[Path], imgsz: int) -> list[dict]:
    import onnx
    from onnxruntime.quantization.qdq_loss_debug import (
        collect_activations,
        compute_activation_error,
        create_activation_matching,
        modify_model_output_intermediate_tensors,
    )

    float_model = onnx.load(str(fp32))
    input_name = float_model.graph.input[0].name
    blocks = producer_blocks(float_model)
    with tempfile.TemporaryDirectory() as tmp:
        # ORT menulis <nama>-inferred.onnx di samping model; folder input Kaggle hanya-baca,
        # jadi salin dulu ke folder sementara.
        src_f = Path(tmp) / "float.onnx"
        src_q = Path(tmp) / "qdq.onnx"
        shutil.copy(fp32, src_f)
        shutil.copy(qdq, src_q)
        aug_f = Path(tmp) / "float_aug.onnx"
        aug_q = Path(tmp) / "qdq_aug.onnx"
        modify_model_output_intermediate_tensors(str(src_f), str(aug_f))
        modify_model_output_intermediate_tensors(str(src_q), str(aug_q))
        f_act = collect_activations(str(aug_f), make_reader(input_name, images, imgsz))
        q_act = collect_activations(str(aug_q), make_reader(input_name, images, imgsz))
    errors = compute_activation_error(create_activation_matching(q_act, f_act))
    return summarize(errors, blocks)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fp32", type=Path, required=True)
    ap.add_argument("--qdq", type=Path, required=True, help="model INT8 QDQ dari export/int8_tune")
    ap.add_argument("--img-dir", type=Path, default=Path("data/rupika/images/val"))
    ap.add_argument("--images", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    images = pick_calibration(args.img_dir, args.images, args.seed, stratified=True)
    rows = analyze(args.fp32, args.qdq, images, args.imgsz)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2))
    print(f"{'blok':<14}{'tensor':>7}{'SQNR min':>10}{'SQNR rata':>11}{'akumulasi':>11}")
    for r in rows:
        x = "-" if r["xmodel_sqnr_min"] is None else f"{r['xmodel_sqnr_min']:.1f}"
        print(f"{r['block']:<14}{r['tensors']:>7}{r['qdq_sqnr_min']:>10.1f}{r['qdq_sqnr_mean']:>11.1f}{x:>11}")
    print("Kandidat --keep-float (paling rusak dulu):", " ".join(r["block"] for r in rows[:4]))


if __name__ == "__main__":
    main()
