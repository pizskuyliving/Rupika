import json

import numpy as np
import yaml
from PIL import Image

from rupika_ml import merge


def _make_source(root, sid, names, items):
    """items: list of (split, stem, seed, label_lines)."""
    (root / sid).mkdir(parents=True)
    (root / sid / "data.yaml").write_text(yaml.safe_dump({"names": names}))
    for split, stem, seed, lines in items:
        (root / sid / split / "images").mkdir(parents=True, exist_ok=True)
        (root / sid / split / "labels").mkdir(parents=True, exist_ok=True)
        a = (np.random.default_rng(seed).random((48, 64, 3)) * 255).astype(np.uint8)
        Image.fromarray(a).resize((256, 192)).save(root / sid / split / "images" / f"{stem}.jpg", quality=95)
        (root / sid / split / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n")


def _config(tmp_path, bench="a"):
    cfg = {
        "benchmark": bench,
        "split": {"train": 0.8, "val": 0.1, "test": 0.1, "seed": 0},
        "dedupe": {"max_dist": 4},
        "sources": [
            {"id": "a", "workspace": "w", "project": "pa", "version": 1, "use": True},
            {"id": "b", "workspace": "w", "project": "pb", "version": 1, "use": True},
        ],
    }
    p = tmp_path / "sources.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_merge_end_to_end(tmp_path):
    raw = tmp_path / "raw"
    # sumber a: urutan kelas 1000,10000,...,2000 (seperti Roboflow)
    _make_source(raw, "a", ["1000", "10000", "100000", "2000", "20000", "5000", "50000"], [
        ("train", f"a{i}_jpg.rf.{i:032x}", 100 + i, [f"{i % 7} 0.5 0.5 0.3 0.3"]) for i in range(30)
    ] + [
        ("test", "t1_jpg.rf.aaaaaaaaaaaaaaaa", 999, ["3 0.5 0.5 0.3 0.3"]),
        # salinan augmentasi Roboflow dari a0 (nama dasar sama) -> satu kelompok
        ("valid", "a0_jpg.rf.bbbbbbbbbbbbbbbb", 555, ["0 0.5 0.5 0.3 0.3"]),
    ])
    # sumber b: nama kelas lain, poligon, koin, kelas tak dikenal, dan salinan gambar a1 & t1
    _make_source(raw, "b", ["1rb", "2rb", "koin_500", "Uang-Rupiah"], [
        ("train", "b_dup_a1", 101, ["0 0.1 0.1 0.6 0.1 0.6 0.7 0.1 0.7"]),
        ("train", "b_dup_t1", 999, ["1 0.5 0.5 0.3 0.3"]),
        ("train", "b_coin", 300, ["2 0.5 0.5 0.2 0.2", "1 0.3 0.3 0.2 0.2"]),
        ("train", "b_unknown", 301, ["3 0.5 0.5 0.2 0.2"]),
        ("train", "b_poly", 302, ["0 0.2 0.2 0.4 0.2 0.4 0.4"]),
    ])
    out = tmp_path / "out"
    merge.main(["--config", str(_config(tmp_path)), "--raw-dir", str(raw), "--out", str(out)])

    rep = json.loads((out / "report.json").read_text())
    a, b = rep["sources"]["a"], rep["sources"]["b"]
    assert a["images"] == 32 and b["images"] == 5
    assert b["dropped_unknown_class"] == 1
    # b_dup_t1 = salinan t1 dengan label sama -> dibuang; b_dup_a1 mirip a1 tapi labelnya beda -> disimpan
    assert b["dropped_duplicate"] == 1 and b["similar_but_different_labels"] == 1
    assert b["boxes_ignored"] == 1 and b["polygons_converted"] == 2
    assert rep["duplicate_groups_shared"] == {"a & b": 1}  # b_dup_t1 dibuang, b_dup_a1 sekelompok a1
    assert b["class_map"]["1rb"] == "1000" and b["class_map"]["koin_500"] == "ignore"

    # gambar test benchmark ada di test dan di bench.txt
    bench = (out / "bench.txt").read_text().split()
    assert len(bench) == 1 and "/images/test/a__t1_jpg" in bench[0]
    # a0 dan salinan augmentasinya berada di split yang sama
    splits = {p.parent.name for p in (out / "images").rglob("a__a0_jpg*")}
    assert len(splits) == 1
    # label dipetakan ulang: kelas sumber a idx 3 ("2000") -> kanonik idx 1
    lbl = next((out / "labels").rglob("a__t1_jpg*.txt")).read_text().split()
    assert lbl[0] == "1"
    # kelas sumber b "1rb" poligon -> kanonik 0 dengan bbox
    poly = next((out / "labels").rglob("b__b_poly.txt")).read_text().split()
    assert poly[0] == "0" and [round(float(v), 3) for v in poly[1:]] == [0.3, 0.3, 0.2, 0.2]
    # koin dibuang, kotak 2rb tersisa
    coin = next((out / "labels").rglob("b__b_coin.txt")).read_text().split()
    assert coin[0] == "1" and len(coin) == 5

    data = yaml.safe_load((out / "data.yaml").read_text())
    assert data["names"][0] == "1000" and data["names"][6] == "100000"
    n_imgs = sum(1 for _ in (out / "images").rglob("*.jpg"))
    n_lbls = sum(1 for _ in (out / "labels").rglob("*.txt"))
    assert n_imgs == n_lbls == a["kept"] + b["kept"] == 35
    # gambar mirip berlabel beda tetap satu split dengan pasangannya (tidak bocor)
    assert len({p.parent.name for p in (out / "images").rglob("*a1_jpg*")} |
               {p.parent.name for p in (out / "images").rglob("b__b_dup_a1*")}) == 1
    assert (out / "report.md").read_text().startswith("# Laporan")


def test_dry_run_writes_only_report(tmp_path):
    raw = tmp_path / "raw"
    _make_source(raw, "a", ["1000"], [("train", "x", 1, ["0 0.5 0.5 0.2 0.2"])])
    _make_source(raw, "b", ["2000"], [("train", "y", 2, ["0 0.5 0.5 0.2 0.2"])])
    out = tmp_path / "audit"
    merge.main(["--config", str(_config(tmp_path, bench="a")), "--raw-dir", str(raw), "--out", str(out), "--dry-run"])
    assert sorted(p.name for p in out.iterdir()) == ["report.json", "report.md"]


def test_similar_images_with_different_labels_are_kept(tmp_path):
    """Uang beda pecahan di latar polos yang sama: hash mirip, tapi bukan duplikat."""
    raw = tmp_path / "raw"
    _make_source(raw, "a", ["1000", "2000"], [
        ("train", "x1", 7, ["0 0.5 0.5 0.3 0.3"]),
        ("train", "x2", 7, ["1 0.5 0.5 0.3 0.3"]),  # gambar sama persis, label beda
        ("train", "x3", 7, ["0 0.5 0.5 0.3 0.3"]),  # duplikat sungguhan dari x1
    ])
    _make_source(raw, "b", ["1000"], [("train", "y", 8, ["0 0.5 0.5 0.2 0.2"])])
    out = tmp_path / "out"
    merge.main(["--config", str(_config(tmp_path, bench="a")), "--raw-dir", str(raw), "--out", str(out), "--dry-run"])
    a = json.loads((out / "report.json").read_text())["sources"]["a"]
    assert a["kept"] == 2 and a["dropped_duplicate"] == 1
    assert a["similar_but_different_labels"] == 1  # x2 bergabung ke pemimpin x1


def test_assign_splits_by_image_count():
    from pathlib import Path

    from rupika_ml.config import load_config
    from rupika_ml.labels import Box

    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "sources.yaml")
    cfg.benchmark = None
    recs = []
    # satu kelompok raksasa (500 gambar) + 500 kelompok tunggal, semua kelas sama
    for i in range(500):
        recs.append(merge.Record("x", "train", Path(f"big{i}.jpg"), [Box(0, .5, .5, .2, .2)], "big", group=0))
    for i in range(500):
        recs.append(merge.Record("x", "train", Path(f"s{i}.jpg"), [Box(0, .5, .5, .2, .2)], f"s{i}", group=i + 1))
    merge.assign_splits(recs, cfg)
    n = {sp: sum(r.split == sp for r in recs) for sp in ("train", "val", "test")}
    assert n["test"] == 100 and n["val"] == 100 and n["train"] == 800
    assert all(r.split == "train" for r in recs if r.group == 0)


def test_dedupe_caps_group_size():
    from collections import Counter
    from pathlib import Path

    from rupika_ml.labels import Box

    recs = []
    for i in range(120):
        # hash hampir sama (beda 1 bit), label berbeda posisi -> tidak dibuang, hanya dikelompokkan
        boxes = [Box(i % 7, 0.5, 0.5, 0.1, 0.1)] * (1 + i // 7)  # tanda label unik per gambar
        r = merge.Record("x", "train", Path(f"f{i:03d}.jpg"), boxes, f"f{i:03d}")
        r.hashes = (0xF0F0F0F0F0F0F0F0 ^ (1 << (i % 64)), 0)
        recs.append(r)
    stats = {"x": merge.SourceStats()}
    kept, _ = merge.dedupe(recs, ["x"], 4, stats, max_group=50)
    assert len(kept) == 120
    assert max(Counter(r.group for r in kept).values()) <= 50
    assert stats["x"].links_skipped > 0
