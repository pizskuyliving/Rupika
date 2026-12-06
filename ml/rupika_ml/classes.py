"""Kelas kanonik Rupika dan normalisasi nama kelas dari dataset publik.

Urutan CLASSES = indeks keluaran model. Diurutkan menurut nilai nominal,
jadi aplikasi cukup memetakan indeks -> nilai dengan CLASS_VALUES.
"""

from __future__ import annotations

import re

CLASS_VALUES: tuple[int, ...] = (1000, 2000, 5000, 10000, 20000, 50000, 100000)
CLASSES: tuple[str, ...] = tuple(str(v) for v in CLASS_VALUES)
NAME_TO_ID: dict[str, int] = {name: i for i, name in enumerate(CLASSES)}

# Penanda kelas yang sengaja dibuang kotaknya (bukan target model):
# koin, uang palsu, pecahan khusus Rp75.000, dan pecahan di bawah Rp1.000.
IGNORE = "__ignore__"

_IGNORE_WORDS = ("koin", "coin", "palsu", "fake", "75000", "75k", "75rb", "tujuhpuluhlima")
_WORD_VALUES = {
    "seribu": 1000,
    "saturibu": 1000,
    "duaribu": 2000,
    "limaribu": 5000,
    "sepuluhribu": 10000,
    "duapuluhribu": 20000,
    "limapuluhribu": 50000,
    "seratusribu": 100000,
}
_NOISE = ("indonesianrupiah", "rupiah", "uang", "asli", "kertas", "idr", "rp")
_NON_TARGET_VALUES = {50, 100, 200, 500, 75000}  # koin & pecahan khusus
_NUM_RE = re.compile(r"^(\d+)(k|rb|ribu)?$")
_EMISSION_RE = re.compile(r"(tahun|te|e)(19|20)\d\d$")  # akhiran emisi, mis. _e2016


def _compact(raw: str) -> str:
    s = raw.lower()
    s = re.sub(r"[^a-z0-9]", "", s)  # buang spasi, titik, garis bawah, tanda hubung
    return s


def normalize_class_name(raw: str) -> str | None:
    """Petakan nama kelas mentah ke nama kanonik ("1000".."100000").

    Mengembalikan IGNORE untuk kelas yang memang bukan target (koin, palsu,
    Rp75.000, pecahan < Rp1.000), dan None bila nama tidak dikenali sama sekali.
    """
    s = _compact(raw)
    if not s:
        return None
    if any(w in s for w in _IGNORE_WORDS):
        return IGNORE
    s = _EMISSION_RE.sub("", s)
    for noise in _NOISE:
        s = s.replace(noise, "")
    if s in _WORD_VALUES:
        return str(_WORD_VALUES[s])
    m = _NUM_RE.match(s)
    if not m:
        return None
    value = int(m.group(1))
    if m.group(2):
        value *= 1000
    if value in CLASS_VALUES:
        return str(value)
    if value in _NON_TARGET_VALUES:
        return IGNORE
    return None


def build_class_map(
    source_names: list[str], overrides: dict[str, str] | None = None
) -> dict[int, str | None]:
    """Peta indeks kelas sumber -> nama kanonik / IGNORE / None (tak dikenal).

    `overrides` dari sources.yaml menang atas tebakan otomatis. Nilai override
    boleh nama kanonik, "ignore", atau "drop_image".
    """
    overrides = {str(k): str(v) for k, v in (overrides or {}).items()}
    result: dict[int, str | None] = {}
    for idx, name in enumerate(source_names):
        if name in overrides:
            v = overrides[name]
            if v == "ignore":
                result[idx] = IGNORE
            elif v == "drop_image":
                result[idx] = None
            elif v in NAME_TO_ID:
                result[idx] = v
            else:
                raise ValueError(f"override tidak sah untuk kelas {name!r}: {v!r}")
        else:
            result[idx] = normalize_class_name(name)
    return result
