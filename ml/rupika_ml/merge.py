"""Gabungkan beberapa dataset jadi satu dataset YOLO 7 kelas yang bersih.

Langkah:
1. Petakan nama kelas tiap sumber ke 7 kelas kanonik (koin, palsu, Rp75.000 dibuang kotaknya;
   kelas tak dikenal -> gambar dibuang).
2. Ubah label poligon menjadi bbox.
3. Cari duplikat / hampir sama (dHash, termasuk versi cermin) di dalam dan antar sumber,
   juga salinan augmentasi Roboflow (nama "..._jpg.rf.<hash>").
4. Split ulang train/val/test per kelompok duplikat (tidak ada kebocoran), berstrata kelas.
   Gambar test dari sumber benchmark dipaksa masuk test.
5. Tulis dataset + data.yaml + laporan (report.md / report.json).

Mode audit (tanpa menyalin gambar), untuk memilih dataset:
    python -m rupika_ml.merge --all --dry-run --out data/audit
Gabung sungguhan dari sumber use: true:
    python -m rupika_ml.merge --out data/rupika
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .classes import CLASSES, IGNORE, NAME_TO_ID, build_class_map
from .config import DEFAULT_CONFIG, Config, Source, load_config
from .dedupe import UnionFind, dhash_pair, hamming, leader_groups
from .labels import Box, read_label_file

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_DIRS = {"train": "train", "valid": "val", "val": "val", "test": "test"}
RF_SUFFIX = re.compile(r"\.rf\.[0-9a-f]{8,}$")
BG = "background"


@dataclass
class Record:
    source: str
    orig_split: str
    image: Path
    boxes: list[Box]
    base: str  # nama asli sebelum akhiran augmentasi Roboflow
    hashes: tuple[int, int] = (0, 0)
    group: int = -1
    split: str = ""


@dataclass
class SourceStats:
    images: int = 0
    kept: int = 0
    dropped_unknown_class: int = 0
    dropped_unreadable: int = 0
    dropped_duplicate: int = 0
    similar_but_different_labels: int = 0
    links_skipped: int = 0
    boxes_ignored: int = 0
    polygons_converted: int = 0
    invalid_lines: int = 0
    class_map: dict[str, str] = field(default_factory=dict)


def _read_names(data_yaml: Path) -> list[str]:
    names = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))["names"]
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=int)]
    return [str(n) for n in names]


def collect(src: Source, raw_dir: Path, stats: SourceStats) -> list[Record]:
    root = raw_dir / src.id
    data_yaml = root / "data.yaml"
    if not data_yaml.exists():
        raise SystemExit(f"{data_yaml} tidak ada. Jalankan rupika_ml.download dulu.")
    names = _read_names(data_yaml)
    cmap = build_class_map(names, src.class_overrides)
    stats.class_map = {
        n: ("ignore" if cmap[i] == IGNORE else (cmap[i] or "TIDAK DIKENAL -> gambar dibuang"))
        for i, n in enumerate(names)
    }
    records: list[Record] = []
    for split_dir, split in SPLIT_DIRS.items():
        img_dir = root / split_dir / "images"
        if not img_dir.is_dir():
            continue
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in IMG_EXTS:
                continue
            stats.images += 1
            parsed = read_label_file(root / split_dir / "labels" / f"{img.stem}.txt")
            stats.polygons_converted += parsed.polygons_converted
            stats.invalid_lines += parsed.invalid
            boxes: list[Box] = []
            unknown = False
            for b in parsed.boxes:
                target = cmap.get(b.cls)
                if target is None:
                    unknown = True
                    break
                if target == IGNORE:
                    stats.boxes_ignored += 1
                    continue
                boxes.append(Box(NAME_TO_ID[target], b.cx, b.cy, b.w, b.h))
            if unknown:
                stats.dropped_unknown_class += 1
                continue
            base = RF_SUFFIX.sub("", img.stem)
            records.append(Record(src.id, split, img, boxes, base))
    return records


def _hash_all(records: list[Record], stats: dict[str, SourceStats], workers: int) -> list[Record]:
    def work(r: Record) -> tuple[Record, tuple[int, int] | None]:
        try:
            return r, dhash_pair(r.image)
        except Exception:
            return r, None

    ok: list[Record] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r, h in ex.map(work, records, chunksize=64):
            if h is None:
                stats[r.source].dropped_unreadable += 1
            else:
                r.hashes = h
                ok.append(r)
    return ok


def label_signature(r: Record) -> tuple[int, ...]:
    """Kelas yang ada di gambar (urut, dengan jumlah). Dua gambar hanya dianggap sama bila tanda ini sama."""
    return tuple(sorted(b.cls for b in r.boxes))


def dedupe(records: list[Record], order: list[str], max_dist: int, stats: dict[str, SourceStats],
           max_group: int = 50):
    """Kelompokkan duplikat; buang salinan yang identik, simpan variasi dalam kelompok yang sama.

    Urutan penggabungan: (1) salinan augmentasi `.rf.` dari foto asli yang sama, (2) pasangan
    gambar-pemimpin dHash dari yang paling mirip. Ukuran kelompok dibatasi max_group: tautan yang
    akan melampaui batas dilewati (dicatat di stats.links_skipped) supaya rantai kemiripan pada latar
    polos tidak membentuk satu kelompok raksasa yang merusak pembagian 80/10/10.
    dHash 8x8 hanya menangkap bentuk kasar: gambar mirip yang labelnya berbeda tetap satu kelompok
    (satu split, tidak bocor) tetapi tidak dibuang.
    """
    prio = {s: k for k, s in enumerate(order)}
    ordering = sorted(range(len(records)), key=lambda i: (prio[records[i].source], str(records[i].image)))
    records[:] = [records[i] for i in ordering]
    sigs = [label_signature(r) for r in records]
    leader = leader_groups([r.hashes for r in records], max_dist)

    def dist(i: int, g: int) -> int:
        h, hf = records[i].hashes
        return min(hamming(h, records[g].hashes[0]), hamming(hf, records[g].hashes[0]))

    # 1) duplikat murni: mirip pemimpinnya DAN labelnya sama -> dibuang (tidak bergantung batas kelompok)
    dropped = set()
    for i, g in enumerate(leader):
        if g != i:
            if sigs[i] == sigs[g]:
                dropped.add(i)
                stats[records[i].source].dropped_duplicate += 1
            else:
                stats[records[i].source].similar_but_different_labels += 1
    # 2) pengelompokan sisa gambar untuk pembagian split
    uf = UnionFind(len(records))
    by_base: dict[tuple[str, str], int] = {}
    for i, r in enumerate(records):
        if i in dropped:
            continue
        key = (r.source, r.base)
        if key in by_base:
            uf.union(by_base[key], i)
        else:
            by_base[key] = i
    links = sorted((dist(i, g), i, g) for i, g in enumerate(leader) if g != i and i not in dropped)
    for _, i, g in links:
        if not uf.union(i, g, max_group):
            stats[records[i].source].links_skipped += 1
    roots = uf.groups()
    members: dict[int, list[int]] = defaultdict(list)
    for i, g in enumerate(roots):
        if i not in dropped:
            members[g].append(i)

    kept: list[Record] = []
    overlap: Counter[tuple[str, str]] = Counter()
    for gid, idxs in members.items():
        srcs = sorted({records[i].source for i in idxs})
        for a in range(len(srcs)):
            for b in range(a + 1, len(srcs)):
                overlap[(srcs[a], srcs[b])] += 1
        idxs.sort(key=lambda i: (prio[records[i].source], str(records[i].image)))
        chosen: list[Record] = []
        for i in idxs:
            r = records[i]
            sig = label_signature(r)
            dup = any(
                label_signature(c) == sig
                and (hamming(r.hashes[0], c.hashes[0]) <= max_dist or hamming(r.hashes[1], c.hashes[0]) <= max_dist)
                for c in chosen
            )
            if dup:
                stats[r.source].dropped_duplicate += 1
                continue
            r.group = gid
            chosen.append(r)
        kept.extend(chosen)
    return kept, overlap


def _primary_class(recs: list[Record]) -> str:
    c = Counter(b.cls for r in recs for b in r.boxes)
    return CLASSES[c.most_common(1)[0][0]] if c else BG


def assign_splits(records: list[Record], cfg: Config) -> None:
    """Bagi kelompok ke train/val/test per strata kelas, diisi menurut JUMLAH GAMBAR (bukan kelompok).

    Kelompok yang memuat gambar test benchmark dipaksa ke test. Kelompok lain diacak (seed) lalu
    dimasukkan ke test/val selama masih muat di kuota gambar; kelompok yang terlalu besar untuk sisa
    kuota jatuh ke train, sehingga satu kelompok raksasa tidak menggelembungkan test.
    """
    groups: dict[int, list[Record]] = defaultdict(list)
    for r in records:
        groups[r.group].append(r)
    forced = {
        g for g, rs in groups.items()
        if cfg.benchmark and any(r.source == cfg.benchmark and r.orig_split == "test" for r in rs)
    }
    strata: dict[str, list[int]] = defaultdict(list)
    for g, rs in groups.items():
        strata[_primary_class(rs)].append(g)

    rng = random.Random(cfg.seed)
    split_of: dict[int, str] = {}
    for _, gids in sorted(strata.items()):
        gids.sort()
        rng.shuffle(gids)
        total = sum(len(groups[g]) for g in gids)
        room = {
            "test": round(total * cfg.split["test"]) - sum(len(groups[g]) for g in gids if g in forced),
            "val": round(total * cfg.split["val"]),
        }
        for g in gids:
            if g in forced:
                split_of[g] = "test"
                continue
            size = len(groups[g])
            for sp in ("test", "val"):
                if size <= room[sp]:
                    split_of[g] = sp
                    room[sp] -= size
                    break
            else:
                split_of[g] = "train"
    for r in records:
        r.split = split_of[r.group]


def largest_groups(records: list[Record], k: int = 3) -> list[dict]:
    """Ringkasan kelompok terbesar: ukuran, split, asal sumber, dan contoh nama berkas."""
    groups: dict[int, list[Record]] = defaultdict(list)
    for r in records:
        groups[r.group].append(r)
    out = []
    for g in sorted(groups, key=lambda g: -len(groups[g]))[:k]:
        rs = groups[g]
        out.append({
            "size": len(rs),
            "split": rs[0].split,
            "sources": dict(Counter(r.source for r in rs)),
            "bases": len({(r.source, r.base) for r in rs}),
            "examples": [f"{r.source}/{r.image.name}" for r in rs[:5]],
        })
    return out


def write_dataset(records: list[Record], out: Path, cfg: Config) -> None:
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    bench: list[str] = []
    for r in records:
        name = f"{r.source}__{r.image.stem}"
        dst = out / "images" / r.split / f"{name}{r.image.suffix.lower()}"
        shutil.copyfile(r.image, dst)
        (out / "labels" / r.split / f"{name}.txt").write_text(
            "".join(b.to_line() + "\n" for b in r.boxes), encoding="utf-8"
        )
        if cfg.benchmark and r.source == cfg.benchmark and r.orig_split == "test":
            bench.append(str(dst.resolve()))
    base = {"path": str(out.resolve()), "names": {i: n for i, n in enumerate(CLASSES)}}
    (out / "data.yaml").write_text(
        yaml.safe_dump({**base, "train": "images/train", "val": "images/val", "test": "images/test"},
                       sort_keys=False),
        encoding="utf-8",
    )
    if bench:
        (out / "bench.txt").write_text("\n".join(sorted(bench)) + "\n", encoding="utf-8")
        (out / "data_bench.yaml").write_text(
            yaml.safe_dump({**base, "train": "images/train", "val": "images/val", "test": "bench.txt"},
                           sort_keys=False),
            encoding="utf-8",
        )


def build_report(records, stats, overlap, cfg, sources) -> dict:
    per_split: dict[str, Counter] = {s: Counter() for s in ("train", "val", "test")}
    imgs_split: Counter = Counter()
    per_source_cls: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        imgs_split[r.split] += 1
        if not r.boxes:
            per_split[r.split][BG] += 1
        for b in r.boxes:
            per_split[r.split][CLASSES[b.cls]] += 1
            per_source_cls[r.source][CLASSES[b.cls]] += 1
    group_sizes = Counter(r.group for r in records)
    return {
        "largest_group": max(group_sizes.values(), default=0),
        "largest_groups": largest_groups(records),
        "groups": len(group_sizes),
        "sources": {
            s.id: {
                "dataset": f"{s.workspace}/{s.project} v{s.version}",
                "url": s.url,
                "license": s.license,
                **stats[s.id].__dict__,
                "boxes_kept_per_class": dict(per_source_cls[s.id]),
            }
            for s in sources
        },
        "duplicate_groups_shared": {f"{a} & {b}": n for (a, b), n in sorted(overlap.items())},
        "images_per_split": dict(imgs_split),
        "boxes_per_split": {k: dict(v) for k, v in per_split.items()},
        "benchmark": cfg.benchmark,
        "seed": cfg.seed,
        "dedupe_max_dist": cfg.dedupe_max_dist,
        "dedupe_max_group": cfg.dedupe_max_group,
        "links_skipped": sum(stats[s.id].links_skipped for s in sources),
    }


def report_markdown(rep: dict) -> str:
    cols = list(CLASSES) + [BG]
    lines = ["# Laporan penggabungan dataset Rupika", ""]
    lines += ["## Per sumber", "",
              "| Sumber | Gambar | Dipakai | Duplikat | Mirip tapi beda label | Kelas tak dikenal | Rusak "
              "| Poligon->bbox | Kotak diabaikan | Lisensi |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for sid, s in rep["sources"].items():
        lines.append(f"| {sid} | {s['images']} | {s['kept']} | {s['dropped_duplicate']} | "
                     f"{s['similar_but_different_labels']} | "
                     f"{s['dropped_unknown_class']} | {s['dropped_unreadable']} | {s['polygons_converted']} | "
                     f"{s['boxes_ignored']} | {s['license']} |")
    lines += ["", "## Kotak per kelas per sumber (setelah dedup)", "",
              "| Sumber | " + " | ".join(CLASSES) + " |", "|---" * (len(CLASSES) + 1) + "|"]
    for sid, s in rep["sources"].items():
        c = s["boxes_kept_per_class"]
        lines.append(f"| {sid} | " + " | ".join(str(c.get(k, 0)) for k in CLASSES) + " |")
    lines += ["", "## Pemetaan kelas", ""]
    for sid, s in rep["sources"].items():
        lines.append(f"- **{sid}**: " + ", ".join(f"`{k}`→{v}" for k, v in s["class_map"].items()))
    lines += ["", "## Kelompok duplikat yang muncul di dua sumber", ""]
    shared = rep["duplicate_groups_shared"]
    lines += [f"- {k}: {v}" for k, v in shared.items()] or ["- tidak ada"]
    lines += ["", "## Split hasil gabungan", "",
              "| Split | Gambar | " + " | ".join(cols) + " |", "|---" * (len(cols) + 2) + "|"]
    for sp in ("train", "val", "test"):
        c = rep["boxes_per_split"].get(sp, {})
        lines.append(f"| {sp} | {rep['images_per_split'].get(sp, 0)} | "
                     + " | ".join(str(c.get(k, 0)) for k in cols) + " |")
    lines.append("")
    lines.append(f"Kelompok: {rep['groups']}, terbesar {rep['largest_group']} gambar. "
                 f"Kolom {BG} = jumlah gambar tanpa kotak. Seed {rep['seed']}, "
                 f"ambang dHash {rep['dedupe_max_dist']}, batas kelompok {rep.get('dedupe_max_group')} "
                 f"({rep.get('links_skipped', 0)} tautan kemiripan dilewati), "
                 f"benchmark: {rep['benchmark'] or '-'}.")
    for lg in rep.get("largest_groups", []):
        src = ", ".join(f"{k} {v}" for k, v in lg["sources"].items())
        lines.append(f"- kelompok {lg['size']} gambar ({lg['split']}; {src}; {lg['bases']} nama dasar), "
                     f"contoh: {', '.join(lg['examples'][:3])}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/rupika"))
    ap.add_argument("--sources", help="daftar id dipisah koma (urutan = prioritas saat dedup)")
    ap.add_argument("--all", action="store_true", help="pakai semua kandidat (untuk audit)")
    ap.add_argument("--dry-run", action="store_true", help="hanya laporan, tanpa menyalin gambar")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    sources = cfg.pick(args.sources.split(",") if args.sources else None, everything=args.all)
    if not sources:
        raise SystemExit("Tidak ada sumber terpilih. Set use: true di sources.yaml atau pakai --sources/--all.")
    if cfg.benchmark and cfg.benchmark not in {s.id for s in sources}:
        print(f"[info] benchmark {cfg.benchmark} tidak ikut dipilih; split test murni acak.")
        cfg.benchmark = None

    stats = {s.id: SourceStats() for s in sources}
    records: list[Record] = []
    for s in sources:
        recs = collect(s, args.raw_dir, stats[s.id])
        print(f"[baca] {s.id}: {stats[s.id].images} gambar, {len(recs)} lolos pemetaan kelas")
        records.extend(recs)
    records = _hash_all(records, stats, args.workers)
    records, overlap = dedupe(records, [s.id for s in sources], cfg.dedupe_max_dist, stats,
                              cfg.dedupe_max_group)
    for r in records:
        stats[r.source].kept += 1
    assign_splits(records, cfg)
    n = Counter(r.split for r in records)
    for sp, want in cfg.split.items():
        got = n[sp] / max(1, len(records))
        if abs(got - want) > 0.05:
            print(f"[PERINGATAN] split {sp} {got:.0%} (target {want:.0%}); cek kelompok terbesar di laporan")

    if args.out.exists() and not args.dry_run:
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.dry_run:
        write_dataset(records, args.out, cfg)
    rep = build_report(records, stats, overlap, cfg, sources)
    (args.out / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    md = report_markdown(rep)
    (args.out / "report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
