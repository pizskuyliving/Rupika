"""Deteksi gambar duplikat / hampir sama antar dataset dengan difference hash.

Banyak dataset Roboflow Universe adalah salinan (fork) satu sama lain. Tanpa
dedup, gambar yang sama bisa masuk train dan test sekaligus (kebocoran data).
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

HASH_BITS = 64
N_BANDS = 8  # pigeonhole: jarak <= N_BANDS-1 menjamin ada satu pita 8-bit yang sama


def dhash_pair(path: Path, size: int = 8) -> tuple[int, int]:
    """dHash 64-bit gambar dan cerminannya (untuk menangkap salinan hasil flip)."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("L").resize((size + 1, size), Image.BILINEAR)
        a = np.asarray(im, dtype=np.int16)
    return _bits(a[:, 1:] > a[:, :-1]), _bits(a[:, ::-1][:, 1:] > a[:, ::-1][:, :-1])


def _bits(mask: np.ndarray) -> int:
    v = 0
    for b in mask.flatten():
        v = (v << 1) | int(b)
    return v


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int, max_size: int | None = None) -> bool:
        """Gabungkan dua himpunan. Dengan max_size, batalkan bila hasilnya melebihi batas (False)."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return True
        if max_size is not None and self.size[ra] + self.size[rb] > max_size:
            return False
        lo, hi = min(ra, rb), max(ra, rb)
        self.parent[hi] = lo
        self.size[lo] += self.size[hi]
        return True

    def groups(self) -> list[int]:
        return [self.find(i) for i in range(len(self.parent))]


def near_duplicate_pairs(
    hashes: list[tuple[int, int]], max_dist: int = 4
) -> list[tuple[int, int]]:
    """Pasangan indeks (i, j) yang hash-nya berjarak <= max_dist (termasuk versi cermin)."""
    if max_dist >= N_BANDS:
        raise ValueError(f"max_dist harus < {N_BANDS}")
    shift = HASH_BITS // N_BANDS
    mask = (1 << shift) - 1
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, (h, _) in enumerate(hashes):
        for band in range(N_BANDS):
            buckets[(band, (h >> (band * shift)) & mask)].append(i)
    pairs: set[tuple[int, int]] = set()
    for i, (h, hf) in enumerate(hashes):
        cands: set[int] = set()
        for q in (h, hf):
            for band in range(N_BANDS):
                cands.update(buckets.get((band, (q >> (band * shift)) & mask), ()))
        for j in cands:
            if j <= i:
                continue
            hj = hashes[j][0]
            if hamming(h, hj) <= max_dist or hamming(hf, hj) <= max_dist:
                pairs.add((i, j))
    return sorted(pairs)


def leader_groups(hashes: list[tuple[int, int]], max_dist: int = 4) -> list[int]:
    """Kelompokkan gambar ke "pemimpin" terdekat (diproses sesuai urutan daftar).

    Tidak seperti union-find, cara ini tidak berantai: setiap anggota berjarak <= max_dist dari
    pemimpinnya, sehingga ribuan bingkai video berlatar polos tidak menyatu jadi satu kelompok raksasa.
    Mengembalikan indeks pemimpin untuk tiap gambar (pemimpin menunjuk dirinya sendiri).
    """
    if max_dist >= N_BANDS:
        raise ValueError(f"max_dist harus < {N_BANDS}")
    shift = HASH_BITS // N_BANDS
    mask = (1 << shift) - 1
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    group = [-1] * len(hashes)
    for i, (h, hf) in enumerate(hashes):
        best, best_d = -1, max_dist + 1
        seen: set[int] = set()
        for q in (h, hf):
            for band in range(N_BANDS):
                for j in buckets.get((band, (q >> (band * shift)) & mask), ()):
                    if j in seen:
                        continue
                    seen.add(j)
                    d = min(hamming(h, hashes[j][0]), hamming(hf, hashes[j][0]))
                    if d < best_d or (d == best_d and j < best):
                        best, best_d = j, d
        if best >= 0:
            group[i] = best
        else:
            group[i] = i
            for band in range(N_BANDS):
                buckets[(band, (h >> (band * shift)) & mask)].append(i)
    return group
