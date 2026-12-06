"""Muat ml/configs/sources.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

ML_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ML_ROOT / "configs" / "sources.yaml"


@dataclass
class Source:
    id: str
    workspace: str
    project: str
    version: int
    url: str = ""
    license: str = ""
    use: bool = False
    note: str = ""
    class_overrides: dict[str, str] = field(default_factory=dict)


@dataclass
class Config:
    sources: list[Source]
    benchmark: str | None
    split: dict[str, float]
    seed: int
    dedupe_max_dist: int
    dedupe_max_group: int

    def pick(self, ids: list[str] | None = None, everything: bool = False) -> list[Source]:
        if ids:
            known = {s.id: s for s in self.sources}
            missing = [i for i in ids if i not in known]
            if missing:
                raise SystemExit(f"Sumber tidak ada di sources.yaml: {', '.join(missing)}")
            return [known[i] for i in ids]
        return [s for s in self.sources if everything or s.use]


def load_config(path: Path = DEFAULT_CONFIG) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    sources = [Source(**s) for s in raw["sources"]]
    ids = [s.id for s in sources]
    if len(ids) != len(set(ids)):
        raise SystemExit("id sumber di sources.yaml harus unik")
    split = raw.get("split", {})
    ratios = {k: float(split.get(k, d)) for k, d in (("train", 0.8), ("val", 0.1), ("test", 0.1))}
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise SystemExit("rasio split harus berjumlah 1")
    bench = raw.get("benchmark")
    if bench and bench not in ids:
        raise SystemExit(f"benchmark {bench!r} tidak ada di daftar sumber")
    return Config(
        sources=sources,
        benchmark=bench,
        split=ratios,
        seed=int(split.get("seed", 0)),
        dedupe_max_dist=int(raw.get("dedupe", {}).get("max_dist", 4)),
        dedupe_max_group=int(raw.get("dedupe", {}).get("max_group", 50)),
    )
