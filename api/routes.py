from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from core.engine import engine
from db.state import db
from models.schemas import (
    CompleteUndockingRequest,
    EmergencyModeRequest,
    ImportContainersRequest,
    ImportItemsRequest,
    PlaceRequest,
    PlacementRequest,
    PlacementResponse,
    PlacedItem,
    RetrieveRequest,
    RetrieveResponse,
    ReturnManifest,
    ReturnPlanRequest,
    ReturnPlanResponse,
    SearchResponse,
    SimulateDayRequest,
    WasteItem,
)

router = APIRouter()


@router.post("/import/items")
def import_items(req: ImportItemsRequest):
    count = engine.import_items(req.items)
    return {"imported": count}


@router.post("/import/containers")
def import_containers(req: ImportContainersRequest):
    count = engine.import_containers(req.containers)
    return {"imported": count}


@router.post("/placement", response_model=PlacementResponse)
def placement(req: PlacementRequest):
    placed, unplaced_info = engine.place_items(req.item_ids)
    return PlacementResponse(
        placed=[
            PlacedItem(
                item_id=p.item_id,
                container_id=p.container_id,
                x=p.x,
                y=p.y,
                z=p.z,
                w=p.w,
                h=p.h,
                d=p.d,
                decisionExplanation=engine.last_placement_decisions.get(p.item_id),
            )
            for p in placed
        ],
        unplaced=[u["item_id"] for u in unplaced_info],
    )


@router.get("/search", response_model=SearchResponse)
def search(item_id: str | None = None, container_id: str | None = None, min_priority: int | None = Query(default=None, ge=0)):
    results = []
    for p in db.placements.values():
        item = db.items[p.item_id]
        if item_id and p.item_id != item_id:
            continue
        if container_id and p.container_id != container_id:
            continue
        if min_priority is not None and item.priority < min_priority:
            continue
        results.append(
            PlacedItem(
                item_id=p.item_id,
                container_id=p.container_id,
                x=p.x,
                y=p.y,
                z=p.z,
                w=p.w,
                h=p.h,
                d=p.d,
                decisionExplanation=engine.last_placement_decisions.get(p.item_id),
            )
        )
    return SearchResponse(results=results)


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve(req: RetrieveRequest):
    can_retrieve, blockers, steps, explanation = engine.retrieve_steps(req.item_id, req.user_id)
    if not can_retrieve:
        raise HTTPException(status_code=404, detail="item not found in placement")
    return RetrieveResponse(can_retrieve=True, blockers=blockers, steps=steps, decisionExplanation=explanation)


@router.post("/place")
def place(req: PlaceRequest):
    placed, unplaced = engine.place_items([req.item_id])
    if unplaced:
        return {"placed": False, "item_id": req.item_id, "reason": unplaced[0]["reason"]}
    p = placed[0]
    return {
        "placed": True,
        "placement": PlacedItem(
            item_id=p.item_id,
            container_id=p.container_id,
            x=p.x,
            y=p.y,
            z=p.z,
            w=p.w,
            h=p.h,
            d=p.d,
            decisionExplanation=engine.last_placement_decisions.get(p.item_id),
        ),
    }


@router.post("/mode/emergency")
def mode_emergency(req: EmergencyModeRequest):
    engine.set_emergency_mode(req.enabled)
    return {"emergency_mode": req.enabled}


@router.get("/waste/identify")
def waste_identify():
    waste = engine.identify_waste()
    return {"waste": [WasteItem(item_id=i, reason=r) for i, r in waste]}


@router.post("/waste/return-plan", response_model=ReturnPlanResponse)
def waste_return_plan(req: ReturnPlanRequest):
    steps, w, v, item_ids = engine.return_plan(req.maxWeight)
    return ReturnPlanResponse(steps=steps, manifest=ReturnManifest(total_weight=w, total_volume=v, item_ids=item_ids))


@router.post("/waste/complete-undocking")
def waste_complete_undocking(req: CompleteUndockingRequest):
    removed = engine.complete_undocking(req.item_ids)
    return {"removed": removed}


@router.post("/simulate/day")
def simulate_day(req: SimulateDayRequest):
    updated = engine.simulate_days(req.days)
    return {"updated": updated}


@router.get("/export/arrangement")
def export_arrangement():
    return {
        "placements": [p.__dict__ for p in db.placements.values()],
        "containers": [c.__dict__ for c in db.containers.values()],
        "blocker_counts": db.blocker_counts,
    }


@router.get("/logs")
def logs(
    userId: str | None = None,
    itemId: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
):
    out = []
    for entry in db.logs:
        if userId and entry.user_id != userId:
            continue
        if itemId and entry.item_id != itemId:
            continue
        ts = entry.ts.date().isoformat()
        if date_from and ts < date_from:
            continue
        if date_to and ts > date_to:
            continue
        out.append(entry)
    return {"logs": out}


@router.get("/metrics")
def metrics():
    return engine.metrics()
