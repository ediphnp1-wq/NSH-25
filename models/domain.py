from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


@dataclass(slots=True)
class Item:
    id: str
    w: int
    h: int
    d: int
    weight: float
    priority: int
    preferred_zone: str | None
    usage_limit: int
    expiry_date: date
    waste_flag: bool = False

    @property
    def volume(self) -> int:
        return self.w * self.h * self.d

    def orientations(self) -> list[tuple[int, int, int]]:
        dims = [self.w, self.h, self.d]
        out: set[tuple[int, int, int]] = set()
        for a in range(3):
            for b in range(3):
                if b == a:
                    continue
                c = 3 - a - b
                out.add((dims[a], dims[b], dims[c]))
        return sorted(out, key=lambda t: t[2])


@dataclass(slots=True)
class Container:
    id: str
    w: int
    h: int
    d: int
    zone: str
    max_weight: float
    used_weight: float = 0.0


@dataclass(slots=True)
class Placement:
    item_id: str
    container_id: str
    x: int
    y: int
    z: int
    w: int
    h: int
    d: int


@dataclass(slots=True)
class FreeBox:
    x: int
    y: int
    z: int
    w: int
    h: int
    d: int

    @property
    def volume(self) -> int:
        return self.w * self.h * self.d


@dataclass(slots=True)
class IndexCell:
    item_ids: set[str] = field(default_factory=set)
