"""Baca dan rapikan label format YOLO (kotak maupun poligon)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MIN_SIZE = 1e-3  # lebar/tinggi minimum (ternormalisasi) agar kotak tidak dianggap rusak


@dataclass(frozen=True)
class Box:
    cls: int
    cx: float
    cy: float
    w: float
    h: float

    def to_line(self) -> str:
        return f"{self.cls} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f}"


@dataclass
class ParseResult:
    boxes: list[Box]
    polygons_converted: int = 0
    invalid: int = 0


def _clip(v: float) -> float:
    return min(1.0, max(0.0, v))


def parse_line(line: str) -> tuple[Box | None, bool]:
    """Ubah satu baris label jadi Box. Poligon (>=3 titik) diubah ke bbox.

    Mengembalikan (box, was_polygon). box None bila baris rusak.
    """
    parts = line.split()
    if len(parts) < 5:
        return None, False
    try:
        cls = int(float(parts[0]))
        vals = [float(p) for p in parts[1:]]
    except ValueError:
        return None, False
    if len(vals) == 4:
        cx, cy, w, h = vals
        x1, y1 = _clip(cx - w / 2), _clip(cy - h / 2)
        x2, y2 = _clip(cx + w / 2), _clip(cy + h / 2)
        polygon = False
    elif len(vals) >= 6 and len(vals) % 2 == 0:
        xs = [_clip(v) for v in vals[0::2]]
        ys = [_clip(v) for v in vals[1::2]]
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        polygon = True
    else:
        return None, False
    w, h = x2 - x1, y2 - y1
    if w < MIN_SIZE or h < MIN_SIZE:
        return None, polygon
    return Box(cls, (x1 + x2) / 2, (y1 + y2) / 2, w, h), polygon


def read_label_file(path: Path) -> ParseResult:
    res = ParseResult(boxes=[])
    if not path.exists():
        return res
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        box, was_poly = parse_line(line)
        if box is None:
            res.invalid += 1
            continue
        res.boxes.append(box)
        res.polygons_converted += int(was_poly)
    return res
