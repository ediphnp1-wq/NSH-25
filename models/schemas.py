from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field


class Dimensions(BaseModel):
    w: int = Field(gt=0)
    h: int = Field(gt=0)
    d: int = Field(gt=0)

    @property
    def volume(self) -> int:
        return self.w * self.h * self.d


class ItemIn(BaseModel):
    id: str
    dimensions: Dimensions
    weight: float = Field(ge=0)
    priority: int = Field(ge=0)
    preferred_zone: str | None = None
    usage_limit: int = Field(ge=0)
    expiry_date: date


class ContainerIn(BaseModel):
    id: str
    dimensions: Dimensions
    zone: str
    max_weight: float = Field(gt=0)


class PlacementRequest(BaseModel):
    item_ids: list[str] | None = None
    priority_weight: float = 4.0
    depth_penalty: float = 2.0
    wasted_space_penalty: float = 1.0


class DecisionExplanation(BaseModel):
    score: float
    score_breakdown: dict[str, float]
    reason: str
    tradeoffs: str


class PlacedItem(BaseModel):
    item_id: str
    container_id: str
    x: int
    y: int
    z: int
    w: int
    h: int
    d: int
    decisionExplanation: DecisionExplanation | None = None


class PlacementResponse(BaseModel):
    placed: list[PlacedItem]
    unplaced: list[str]


class RetrieveRequest(BaseModel):
    item_id: str
    user_id: str


class RetrievalStep(BaseModel):
    action: Literal["remove", "setAside", "retrieve", "placeBack"]
    item_id: str
    container_id: str | None = None


class RetrieveResponse(BaseModel):
    can_retrieve: bool
    blockers: list[str]
    steps: list[RetrievalStep]
    decisionExplanation: DecisionExplanation | None = None


class PlaceRequest(BaseModel):
    item_id: str


class EmergencyModeRequest(BaseModel):
    enabled: bool


class SearchResponse(BaseModel):
    results: list[PlacedItem]


class WasteItem(BaseModel):
    item_id: str
    reason: Literal["expired", "usage_limit_zero"]


class ReturnPlanRequest(BaseModel):
    maxWeight: float = Field(gt=0)


class ReturnManifest(BaseModel):
    total_weight: float
    total_volume: int
    item_ids: list[str]


class ReturnPlanResponse(BaseModel):
    steps: list[RetrievalStep]
    manifest: ReturnManifest


class CompleteUndockingRequest(BaseModel):
    item_ids: list[str]


class SimulateDayRequest(BaseModel):
    days: int = Field(gt=0, le=3650)


class ImportItemsRequest(BaseModel):
    items: list[ItemIn]


class ImportContainersRequest(BaseModel):
    containers: list[ContainerIn]


class LogEntry(BaseModel):
    ts: datetime
    event: str
    user_id: str | None = None
    item_id: str | None = None
    details: dict
