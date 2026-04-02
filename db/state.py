from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime

from models.domain import Container, FreeBox, IndexCell, Item, Placement
from models.schemas import LogEntry


class SpatialIndex:
    """Sparse hashmap-backed 3D grid index for fast collision candidate lookup."""

    def __init__(self, cell_size: int = 5) -> None:
        self.cell_size = cell_size
        self.cells: dict[tuple[str, int, int, int], IndexCell] = {}

    def _iter_cells(self, container_id: str, x: int, y: int, z: int, w: int, h: int, d: int):
        cs = self.cell_size
        x0, x1 = x // cs, (x + w - 1) // cs
        y0, y1 = y // cs, (y + h - 1) // cs
        z0, z1 = z // cs, (z + d - 1) // cs
        for ix in range(x0, x1 + 1):
            for iy in range(y0, y1 + 1):
                for iz in range(z0, z1 + 1):
                    yield (container_id, ix, iy, iz)

    def add(self, placement: Placement):
        for key in self._iter_cells(
            placement.container_id,
            placement.x,
            placement.y,
            placement.z,
            placement.w,
            placement.h,
            placement.d,
        ):
            self.cells.setdefault(key, IndexCell()).item_ids.add(placement.item_id)

    def remove(self, placement: Placement):
        for key in self._iter_cells(
            placement.container_id,
            placement.x,
            placement.y,
            placement.z,
            placement.w,
            placement.h,
            placement.d,
        ):
            cell = self.cells.get(key)
            if cell:
                cell.item_ids.discard(placement.item_id)
                if not cell.item_ids:
                    self.cells.pop(key, None)

    def candidates(self, container_id: str, x: int, y: int, z: int, w: int, h: int, d: int) -> set[str]:
        ids: set[str] = set()
        for key in self._iter_cells(container_id, x, y, z, w, h, d):
            cell = self.cells.get(key)
            if cell:
                ids |= cell.item_ids
        return ids


@dataclass
class AdaptiveWeights:
    retrieval_weight_boost: float = 0.0
    fragmentation_weight_boost: float = 0.0


@dataclass
class Metrics:
    placement_attempts: int = 0
    placement_successes: int = 0
    retrieval_requests: int = 0
    retrieval_steps_total: int = 0
    rearrangement_moves: int = 0
    waste_identified_total: int = 0
    waste_undocked_total: int = 0


@dataclass
class InMemoryDB:
    items: dict[str, Item] = field(default_factory=dict)
    containers: dict[str, Container] = field(default_factory=dict)
    placements: dict[str, Placement] = field(default_factory=dict)
    free_boxes: dict[str, list[FreeBox]] = field(default_factory=lambda: defaultdict(list))
    waste_ids: set[str] = field(default_factory=set)
    logs: list[LogEntry] = field(default_factory=list)
    index: SpatialIndex = field(default_factory=SpatialIndex)
    # container_id -> item_id -> set(blocking_item_ids)
    blocking_graph: dict[str, dict[str, set[str]]] = field(default_factory=lambda: defaultdict(dict))
    blocker_counts: dict[str, int] = field(default_factory=dict)
    zone_congestion: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    metrics: Metrics = field(default_factory=Metrics)
    emergency_mode: bool = False
    adaptive_weights: AdaptiveWeights = field(default_factory=AdaptiveWeights)
    recent_priorities: deque[int] = field(default_factory=lambda: deque(maxlen=200))

    def log(self, event: str, details: dict, user_id: str | None = None, item_id: str | None = None) -> None:
        self.logs.append(LogEntry(ts=datetime.utcnow(), event=event, user_id=user_id, item_id=item_id, details=details))


db = InMemoryDB()
