import numpy as np
from PIL import Image, ImageOps

from rupika_ml.dedupe import UnionFind, dhash_pair, hamming, near_duplicate_pairs


def _img(path, seed, flip=False, bright=0):
    rng = np.random.default_rng(seed)
    a = (rng.random((64, 96, 3)) * 200).astype(np.uint8)
    im = Image.fromarray(np.clip(a.astype(int) + bright, 0, 255).astype(np.uint8)).resize((320, 240))
    if flip:
        im = ImageOps.mirror(im)
    im.save(path)
    return path


def test_dhash_detects_copies_and_flips(tmp_path):
    a = dhash_pair(_img(tmp_path / "a.png", 1))
    b = dhash_pair(_img(tmp_path / "b.png", 1, bright=10))
    c = dhash_pair(_img(tmp_path / "c.png", 1, flip=True))
    d = dhash_pair(_img(tmp_path / "d.png", 2))
    assert hamming(a[0], b[0]) <= 4
    assert hamming(c[1], a[0]) <= 4
    assert hamming(a[0], d[0]) > 10
    assert near_duplicate_pairs([a, b, c, d]) == [(0, 1), (0, 2), (1, 2)]


def test_pairs_brute_force_agree():
    rng = np.random.default_rng(0)
    base = [int(x) for x in rng.integers(0, 2**63, 50)]
    hashes = []
    for h in base:
        hashes.append((h, h ^ 0xFFFF))
        hashes.append((h ^ 0b1011, 0))  # jarak 3
    got = near_duplicate_pairs(hashes, max_dist=4)
    want = sorted(
        (i, j)
        for i in range(len(hashes))
        for j in range(i + 1, len(hashes))
        if hamming(hashes[i][0], hashes[j][0]) <= 4 or hamming(hashes[i][1], hashes[j][0]) <= 4
    )
    assert got == want


def test_union_find():
    uf = UnionFind(5)
    uf.union(0, 3)
    uf.union(3, 4)
    g = uf.groups()
    assert g[0] == g[3] == g[4] and g[1] != g[0] and g[2] != g[1]


def test_leader_groups_do_not_chain():
    from rupika_ml.dedupe import leader_groups

    # rantai: tiap hash berjarak 3 bit dari sebelumnya; union-find akan menyatukan semuanya
    hs, h = [], 0
    for k in range(10):
        hs.append((h, 0xFFFF_FFFF_FFFF_FFFF))
        h ^= 0b111 << (3 * k)
    g = leader_groups(hs, max_dist=4)
    assert len(set(g)) > 1
    for i, lead in enumerate(g):
        assert hamming(hs[i][0], hs[lead][0]) <= 4
    # salinan persis masuk ke pemimpin yang sama
    assert leader_groups([(5, 0), (5, 0), (5 ^ 1, 0)]) == [0, 0, 0]
