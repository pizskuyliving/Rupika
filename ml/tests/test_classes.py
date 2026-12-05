import pytest

from rupika_ml.classes import CLASSES, IGNORE, build_class_map, normalize_class_name


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("1000", "1000"), ("20000", "20000"), ("100000", "100000"), ("2000", "2000"),
        ("1k", "1000"), ("20k", "20000"), ("100K", "100000"),
        ("1rb", "1000"), ("100rb", "100000"), ("50rb", "50000"),
        ("Rp. 5000", "5000"), ("Rp20000", "20000"), ("1000IndonesianRupiah", "1000"),
        ("seribu rupiah", "1000"), ("dua ribu rupiah", "2000"), ("dua puluh ribu", "20000"),
        ("lima ribu rupiah", "5000"), ("lima puluh ribu rupiah", "50000"),
        ("sepuluh ribu", "10000"), ("Seratus Ribu Rupiah", "100000"),
        ("Uang 100 Ribu", "100000"), ("DUA PULUH RIBU ASLI", "20000"),
        ("20000_e2022", "20000"), ("uang 1000 tahun 2016", "1000"),
    ],
)
def test_known_names(raw, expected):
    assert normalize_class_name(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["koin_500", "coin_1000_e2016", "DUA PULUH RIBU PALSU", "75000", "Tujuh Puluh Lima Ribu Rupiah",
     "500", "lima ratus perak koin", "100"],
)
def test_ignored(raw):
    assert normalize_class_name(raw) == IGNORE


@pytest.mark.parametrize("raw", ["Uang-Rupiah", "objects", "money", "0", "UANG", "cash", "1000k"])
def test_unknown(raw):
    assert normalize_class_name(raw) is None


def test_class_order_is_by_value():
    assert [int(c) for c in CLASSES] == sorted(int(c) for c in CLASSES)


def test_overrides_win():
    m = build_class_map(["0", "1", "koin"], {"0": "1000", "1": "drop_image"})
    assert m == {0: "1000", 1: None, 2: IGNORE}
    with pytest.raises(ValueError):
        build_class_map(["0"], {"0": "999"})
