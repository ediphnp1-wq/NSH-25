from __future__ import annotations

from dataclasses import asdict
from datetime import date, timedelta

from db.state import db
from models.domain import Container, FreeBox, Item, Placement
from models.schemas import DecisionExplanation, RetrievalStep
from utils.geometry import fits_in_box, intersects_xy, overlap_3d


class CargoEngine:
    """Core cargo orchestration engine with optimized retrieval-aware placement heuristics."""

    def __init__(self) -> None:
        self.last_placement_decisions: dict[str, DecisionExplanation] = {}

    def import_items(self, payload_items: list) -> int:
        """Import items into inventory without placement."""
        inserted = 0
        for p in payload_items:
            db.items[p.id] = Item(
                id=p.id,
                w=p.dimensions.w,
                h=p.dimensions.h,
                d=p.dimensions.d,
                weight=p.weight,
                priority=p.priority,
                preferred_zone=p.preferred_zone,
                usage_limit=p.usage_limit,
                expiry_date=p.expiry_date,
            )
            db.recent_priorities.append(p.priority)
            inserted += 1
        db.log("import_items", {"count": inserted})
        return inserted

    def import_containers(self, payload_containers: list) -> int:
        """Import container definitions and initialize free-space pools."""
        inserted = 0
        for c in payload_containers:
            db.containers[c.id] = Container(
                id=c.id,
                w=c.dimensions.w,
                h=c.dimensions.h,
                d=c.dimensions.d,
                zone=c.zone,
                max_weight=c.max_weight,
            )
            db.free_boxes[c.id] = [FreeBox(x=0, y=0, z=0, w=c.dimensions.w, h=c.dimensions.h, d=c.dimensions.d)]
            inserted += 1
        self._recompute_zone_congestion()
        db.log("import_containers", {"count": inserted})
        return inserted

    def set_emergency_mode(self, enabled: bool) -> None:
        """Enable/disable emergency mode prioritizing fastest retrieval access."""
        db.emergency_mode = enabled
        db.log("mode_emergency", {"enabled": enabled})

    def _adaptive_tune(self) -> None:
        """Rule-based tuning: boost retrieval/fragment penalties when KPIs degrade."""
        avg_steps = (db.metrics.retrieval_steps_total / db.metrics.retrieval_requests) if db.metrics.retrieval_requests else 0
        total_cap = sum(c.w * c.h * c.d for c in db.containers.values())
        used_cap = sum(p.w * p.h * p.d for p in db.placements.values())
        utilization = (used_cap / total_cap) if total_cap else 1.0

        if avg_steps > 2.0:
            db.adaptive_weights.retrieval_weight_boost = min(2.5, db.adaptive_weights.retrieval_weight_boost + 0.2)
        elif avg_steps < 1.6:
            db.adaptive_weights.retrieval_weight_boost = max(0.0, db.adaptive_weights.retrieval_weight_boost - 0.1)

        if utilization < 0.6:
            db.adaptive_weights.fragmentation_weight_boost = min(2.5, db.adaptive_weights.fragmentation_weight_boost + 0.1)
        elif utilization > 0.8:
            db.adaptive_weights.fragmentation_weight_boost = max(0.0, db.adaptive_weights.fragmentation_weight_boost - 0.05)

    def _priority_class_weights(self, priority: int) -> tuple[float, float, float, float, float]:
        """Return dynamic scoring weights based on priority class and current mode/tuning."""
        rb = db.adaptive_weights.retrieval_weight_boost
        fb = db.adaptive_weights.fragmentation_weight_boost
        if db.emergency_mode:
            return 3.5, 6.0, 6.0 + rb, 0.4 + fb, 1.2
        if priority >= 8:
            return 4.5, 4.5, 4.0 + rb, 1.0 + fb, 2.2
        if priority >= 4:
            return 3.0, 2.2, 2.5 + rb, 1.8 + fb, 1.5
        return 2.0, 1.0, 1.4 + rb, 2.8 + fb, 1.0

    def _predictive_front_reservation_penalty(self, item: Item, container: Container, z: int) -> float:
        """Reserve shallow depth capacity for likely upcoming high-priority demand."""
        if not db.recent_priorities:
            return 0.0
        high_ratio = sum(1 for p in db.recent_priorities if p >= 8) / len(db.recent_priorities)
        front_threshold = max(1, container.d // 3)
        if high_ratio >= 0.35 and item.priority < 6 and z <= front_threshold:
            return 1.0 + high_ratio
        return 0.0

    def _guillotine_split(self, box: FreeBox, x: int, y: int, z: int, w: int, h: int, d: int) -> list[FreeBox]:
        """Split free box into orthogonal residual boxes after placement."""
        rem: list[FreeBox] = []
        if box.w - w > 0:
            rem.append(FreeBox(x=x + w, y=y, z=z, w=box.w - w, h=box.h, d=box.d))
        if box.h - h > 0:
            rem.append(FreeBox(x=x, y=y + h, z=z, w=w, h=box.h - h, d=box.d))
        if box.d - d > 0:
            rem.append(FreeBox(x=x, y=y, z=z + d, w=w, h=h, d=box.d - d))
        return [b for b in rem if b.w > 0 and b.h > 0 and b.d > 0]

    def _check_overlap(self, container_id: str, x: int, y: int, z: int, w: int, h: int, d: int) -> bool:
        """Check overlap by querying only spatially relevant candidates."""
        candidate_ids = db.index.candidates(container_id, x, y, z, w, h, d)
        for item_id in candidate_ids:
            placement = db.placements[item_id]
            if overlap_3d(placement, x, y, z, w, h, d):
                return True
        return False

    def _estimate_retrieval_cost(self, container_id: str, x: int, y: int, z: int, w: int, h: int) -> int:
        """Estimate blockers using cached blocker counts and local XY/front intersections."""
        candidate_ids = db.index.candidates(container_id, x, y, 0, w, h, z + 1)
        projected_blockers = 0
        for iid in candidate_ids:
            p = db.placements[iid]
            if p.z < z and max(p.x, x) < min(p.x + p.w, x + w) and max(p.y, y) < min(p.y + p.h, y + h):
                projected_blockers += 1

        local_cache = db.blocking_graph.get(container_id, {})
        cache_cost = 0
        for iid in candidate_ids:
            cache_cost += len(local_cache.get(iid, set()))
        return projected_blockers + int(0.15 * cache_cost)

    def _fragmentation_penalty(self, box: FreeBox, w: int, h: int, d: int) -> float:
        """Penalize residual free-space fragments that are likely unusable."""
        fragments = self._guillotine_split(box, box.x, box.y, box.z, w, h, d)
        tiny_cutoff = 8
        tiny_vol = sum(f.volume for f in fragments if min(f.w, f.h, f.d) <= 1 or f.volume < tiny_cutoff)
        long_sliver = sum(f.volume for f in fragments if sorted((f.w, f.h, f.d))[0] == 1)
        return (tiny_vol + 0.5 * long_sliver) / max(box.volume, 1)

    def _preferred_zone_bonus(self, item: Item, container: Container) -> float:
        """Reward preferred zone matches while reserving congested preferred zones for high-priority items."""
        if item.preferred_zone != container.zone:
            return 0.0
        congestion = db.zone_congestion.get(container.zone, 0.0)
        if congestion > 0.8 and item.priority < 5:
            return -1.5
        return 1.6 if congestion < 0.85 else 0.5

    def _placement_score(self, item: Item, container: Container, box: FreeBox, coords: tuple[int, int, int, int, int, int]) -> tuple[float, dict[str, float]]:
        """Compute multi-factor score with dynamic weights and explanation breakdown."""
        x, y, z, w, h, d = coords
        w1, w2, w3, w4, w5 = self._priority_class_weights(item.priority)
        max_depth = max(container.d, 1)
        normalized_priority = item.priority / 10.0
        depth_norm = z / max_depth
        retrieval_norm = self._estimate_retrieval_cost(container.id, x, y, z, w, h) / max(len(db.placements), 1)
        frag_penalty = self._fragmentation_penalty(box, w, h, d)
        zone_bonus = self._preferred_zone_bonus(item, container)
        reserve_penalty = self._predictive_front_reservation_penalty(item, container, z)

        breakdown = {
            "priority": w1 * normalized_priority,
            "depth_penalty": w2 * depth_norm,
            "retrieval_penalty": w3 * retrieval_norm,
            "fragmentation_penalty": w4 * frag_penalty,
            "zone_bonus": w5 * zone_bonus,
            "reservation_penalty": reserve_penalty,
        }
        score = breakdown["priority"] - breakdown["depth_penalty"] - breakdown["retrieval_penalty"] - breakdown["fragmentation_penalty"] + breakdown["zone_bonus"] - reserve_penalty
        return score, breakdown

    def _lookahead_adjustment(self, container: Container, box: FreeBox, coords: tuple[int, int, int, int, int, int]) -> tuple[float, float]:
        """Lightweight lookahead across up to 3 simulated residual options."""
        x, y, z, w, h, d = coords
        splits = self._guillotine_split(box, x, y, z, w, h, d)
        if not splits:
            return 0.0, 0.0
        sample = sorted(splits, key=lambda b: b.volume, reverse=True)[:3]
        future_block_risk = 0.0
        future_frag = 0.0
        for s in sample:
            density = len(db.index.candidates(container.id, s.x, s.y, 0, s.w, s.h, container.d)) / max(len(db.placements), 1)
            depth_risk = s.z / max(container.d, 1)
            future_block_risk += 0.7 * density + 0.3 * depth_risk
            if min(s.w, s.h, s.d) <= 1:
                future_frag += 1.0
        return future_block_risk / len(sample), future_frag / len(sample)

    def _best_placement_for_item(self, item: Item):
        """Find best non-overlapping placement with scoring, lookahead, and explanation output."""
        preliminary = []
        for container in db.containers.values():
            if container.used_weight + item.weight > container.max_weight:
                continue
            boxes = db.free_boxes.get(container.id, [])
            for box_idx, box in enumerate(boxes):
                for ow, oh, od in item.orientations():
                    if not fits_in_box(box, ow, oh, od):
                        continue
                    x, y, z = box.x, box.y, box.z
                    if self._check_overlap(container.id, x, y, z, ow, oh, od):
                        continue
                    coords = (x, y, z, ow, oh, od)
                    raw_score, breakdown = self._placement_score(item, container, box, coords)
                    preliminary.append((raw_score, container.id, box_idx, coords, box, breakdown))

        if not preliminary:
            return None

        top_candidates = sorted(preliminary, key=lambda c: c[0], reverse=True)[:3]
        best = None
        for raw_score, container_id, box_idx, coords, box, breakdown in top_candidates:
            container = db.containers[container_id]
            lookahead_risk, lookahead_frag = self._lookahead_adjustment(container, box, coords)
            final = raw_score - lookahead_risk - 0.4 * lookahead_frag
            reason = "prioritized accessibility and low projected blockers" if db.emergency_mode or item.priority >= 8 else "balanced retrieval risk and space fragmentation"
            explanation = DecisionExplanation(
                score=round(final, 4),
                score_breakdown={**{k: round(v, 4) for k, v in breakdown.items()}, "lookahead_block_risk": round(lookahead_risk, 4), "lookahead_frag_risk": round(lookahead_frag, 4)},
                reason=reason,
                tradeoffs="Lower depth and blocker risk were favored over perfect fill ratio." if item.priority >= 8 else "Moderate fragmentation accepted to protect future retrieval efficiency.",
            )
            cand = (final, container_id, box_idx, coords, explanation)
            if best is None or cand[0] > best[0]:
                best = cand
        return best

    def _recompute_zone_congestion(self) -> None:
        """Refresh zone congestion ratios to support adaptive zone utilization."""
        total: dict[str, float] = {}
        used: dict[str, float] = {}
        for c in db.containers.values():
            total[c.zone] = total.get(c.zone, 0.0) + (c.w * c.h * c.d)
        for p in db.placements.values():
            c = db.containers[p.container_id]
            used[c.zone] = used.get(c.zone, 0.0) + (p.w * p.h * p.d)
        for zone, tv in total.items():
            db.zone_congestion[zone] = (used.get(zone, 0.0) / tv) if tv > 0 else 0.0

    def _add_blocking_relations_for(self, placed: Placement) -> None:
        """Incrementally update blocking graph for a newly placed item and impacted neighbors."""
        g = db.blocking_graph[placed.container_id]
        g.setdefault(placed.item_id, set())
        nearby = db.index.candidates(placed.container_id, placed.x, placed.y, 0, placed.w, placed.h, db.containers[placed.container_id].d)
        for other_id in nearby:
            if other_id == placed.item_id or other_id not in db.placements:
                continue
            other = db.placements[other_id]
            if not intersects_xy(placed, other):
                continue
            g.setdefault(other.item_id, set())
            if placed.z < other.z:
                g[other.item_id].add(placed.item_id)
            elif other.z < placed.z:
                g[placed.item_id].add(other.item_id)
        db.blocker_counts[placed.item_id] = len(g.get(placed.item_id, set()))
        for other_id in nearby:
            if other_id in g:
                db.blocker_counts[other_id] = len(g[other_id])

    def _remove_blocking_relations_for(self, removed: Placement) -> None:
        """Incrementally remove all graph edges tied to a removed item."""
        g = db.blocking_graph[removed.container_id]
        g.pop(removed.item_id, None)
        for item_id, blockers in g.items():
            if removed.item_id in blockers:
                blockers.discard(removed.item_id)
                db.blocker_counts[item_id] = len(blockers)
        db.blocker_counts.pop(removed.item_id, None)

    def _commit_placement(
        self,
        item: Item,
        container_id: str,
        box_idx: int,
        coords: tuple[int, int, int, int, int, int],
        explanation: DecisionExplanation,
    ) -> Placement:
        """Apply placement, update free space/index/cache metrics, and store explanation."""
        x, y, z, w, h, d = coords
        placement = Placement(item_id=item.id, container_id=container_id, x=x, y=y, z=z, w=w, h=h, d=d)
        db.placements[item.id] = placement
        db.index.add(placement)

        box = db.free_boxes[container_id].pop(box_idx)
        db.free_boxes[container_id].extend(self._guillotine_split(box, x, y, z, w, h, d))
        db.containers[container_id].used_weight += item.weight
        self._add_blocking_relations_for(placement)
        self._recompute_zone_congestion()

        db.metrics.placement_successes += 1
        self.last_placement_decisions[item.id] = explanation
        db.log("placement", {**asdict(placement), "decisionExplanation": explanation.model_dump()}, item_id=item.id)
        return placement

    def _high_friction_candidates(self) -> list[Placement]:
        """Return low-priority high-obstruction items sorted by obstruction ratio."""
        cands = []
        for p in db.placements.values():
            blockers_caused = 0
            g = db.blocking_graph.get(p.container_id, {})
            for blockers in g.values():
                if p.item_id in blockers:
                    blockers_caused += 1
            priority = max(db.items[p.item_id].priority, 1)
            obstruction_score = blockers_caused / priority
            cands.append((obstruction_score, db.items[p.item_id].priority, p))
        cands.sort(key=lambda t: (-t[0], t[1]))
        return [p for _, _, p in cands]

    def rearrange_for_item(self, item: Item) -> bool:
        """Smart minimal rearrangement: relocate high-friction, low-priority blockers first."""
        window = 12 if db.emergency_mode else 8
        for p in self._high_friction_candidates()[:window]:
            moved_item = db.items[p.item_id]
            if moved_item.priority >= item.priority and not db.emergency_mode:
                continue
            self.remove_item_from_container(p.item_id, log_event=False)
            new_spot = self._best_placement_for_item(moved_item)
            if new_spot:
                _, c_id, box_idx, coords, explanation = new_spot
                self._commit_placement(moved_item, c_id, box_idx, coords, explanation)
                db.metrics.rearrangement_moves += 1
                db.log("rearrangement", {"moved_item": moved_item.id, "to_container": c_id}, item_id=moved_item.id)
                if self._best_placement_for_item(item):
                    return True
            else:
                db.placements[p.item_id] = p
                db.index.add(p)
                db.free_boxes[p.container_id].append(FreeBox(p.x, p.y, p.z, p.w, p.h, p.d))
                self._add_blocking_relations_for(p)
        return False

    def _system_saturated(self) -> bool:
        """Check if all free-space pools are empty."""
        return all(not boxes for boxes in db.free_boxes.values())

    def _item_too_large(self, item: Item) -> bool:
        """Detect if item cannot fit any container in any orientation."""
        for c in db.containers.values():
            for o in item.orientations():
                if o[0] <= c.w and o[1] <= c.h and o[2] <= c.d:
                    return False
        return True

    def place_items(self, item_ids: list[str] | None):
        """Place selected items using retrieval-aware heuristics and bounded lookahead."""
        items = [db.items[iid] for iid in (item_ids or db.items.keys()) if iid in db.items and iid not in db.placements and iid not in db.waste_ids]
        items.sort(key=lambda i: (-i.priority, -i.volume))

        placed: list[Placement] = []
        unplaced: list[dict] = []
        db.metrics.placement_attempts += len(items)
        for item in items:
            best = self._best_placement_for_item(item)
            if best is None:
                if self._item_too_large(item):
                    unplaced.append({"item_id": item.id, "reason": "item_too_large"})
                    continue
                if self._system_saturated():
                    unplaced.append({"item_id": item.id, "reason": "system_saturated"})
                    continue
                if self.rearrange_for_item(item):
                    best = self._best_placement_for_item(item)
            if best is None:
                unplaced.append({"item_id": item.id, "reason": "no_feasible_space"})
                continue
            _, container_id, box_idx, coords, explanation = best
            placed.append(self._commit_placement(item, container_id, box_idx, coords, explanation))
        self._adaptive_tune()
        return placed, unplaced

    def get_blockers(self, target: Placement) -> list[Placement]:
        """Get blockers from graph cache; fallback to geometric recomputation when missing."""
        cached = db.blocking_graph.get(target.container_id, {}).get(target.item_id)
        if cached is not None:
            blockers = [db.placements[iid] for iid in cached if iid in db.placements]
            blockers.sort(key=lambda p: p.z)
            return blockers
        blockers = []
        for p in db.placements.values():
            if p.container_id != target.container_id or p.item_id == target.item_id:
                continue
            if p.z < target.z and intersects_xy(p, target):
                blockers.append(p)
        blockers.sort(key=lambda p: p.z)
        return blockers

    def retrieve_steps(self, item_id: str, user_id: str):
        """Create an ordered retrieval plan and lightweight explanation for operational clarity."""
        db.metrics.retrieval_requests += 1
        target = db.placements.get(item_id)
        if not target:
            return False, [], [], None

        blockers = self.get_blockers(target)
        if db.emergency_mode and blockers:
            blockers = sorted(blockers, key=lambda p: (db.items[p.item_id].priority, p.z))

        steps: list[RetrievalStep] = []
        for b in blockers:
            steps.append(RetrievalStep(action="remove", item_id=b.item_id, container_id=b.container_id))
            steps.append(RetrievalStep(action="setAside", item_id=b.item_id, container_id=None))

        steps.append(RetrievalStep(action="retrieve", item_id=item_id, container_id=target.container_id))

        for b in reversed(blockers):
            steps.append(RetrievalStep(action="placeBack", item_id=b.item_id, container_id=b.container_id))

        db.metrics.retrieval_steps_total += len(steps)
        self._adaptive_tune()

        explanation = DecisionExplanation(
            score=round(1.0 / (1 + len(blockers)), 4),
            score_breakdown={
                "blockers": float(len(blockers)),
                "depth": float(target.z),
                "estimated_step_count": float(len(steps)),
            },
            reason="Retrieval path chosen with minimal blocker removals." if not blockers else "Blockers removed in nearest-first order to minimize handling time.",
            tradeoffs="Some temporary set-aside operations were required to preserve stowage integrity.",
        )

        db.log(
            "retrieval",
            {"target": item_id, "blockers": [b.item_id for b in blockers], "decisionExplanation": explanation.model_dump()},
            user_id=user_id,
            item_id=item_id,
        )
        return True, [b.item_id for b in blockers], steps, explanation

    def remove_item_from_container(self, item_id: str, log_event: bool = True) -> bool:
        """Remove placed item and update index/free boxes/graph/cache state."""
        p = db.placements.get(item_id)
        if not p:
            return False
        db.index.remove(p)
        self._remove_blocking_relations_for(p)
        db.free_boxes[p.container_id].append(FreeBox(x=p.x, y=p.y, z=p.z, w=p.w, h=p.h, d=p.d))
        db.containers[p.container_id].used_weight -= db.items[item_id].weight
        db.placements.pop(item_id, None)
        self._recompute_zone_congestion()
        if log_event:
            db.log("remove", {"item_id": item_id, "container_id": p.container_id}, item_id=item_id)
        return True

    def identify_waste(self):
        """Mark items as waste when expired or usage exhausted."""
        today = date.today()
        waste = []
        for item in db.items.values():
            reason = None
            if item.expiry_date < today:
                reason = "expired"
            elif item.usage_limit == 0:
                reason = "usage_limit_zero"
            if reason:
                item.waste_flag = True
                db.waste_ids.add(item.id)
                waste.append((item.id, reason))
        db.metrics.waste_identified_total += len(waste)
        db.log("waste_identified", {"count": len(waste)})
        return waste

    def return_plan(self, max_weight: float):
        """Generate impact-maximizing constrained return plan using impact score heuristic."""
        waste_items = [db.items[iid] for iid in db.waste_ids if iid in db.placements]

        def utility(i: Item) -> float:
            expiry_urgency = max((date.today() - i.expiry_date).days, 0) + 1
            return (expiry_urgency * max(i.priority, 1)) / max(i.weight, 0.01)

        waste_items.sort(key=utility, reverse=True)
        chosen = []
        cur_w = 0.0
        for i in waste_items:
            if cur_w + i.weight <= max_weight:
                chosen.append(i)
                cur_w += i.weight

        steps = []
        total_volume = 0
        for i in chosen:
            ok, blockers, retrieve_steps, _ = self.retrieve_steps(i.id, user_id="system_return_planner")
            if ok:
                steps.extend(retrieve_steps)
                total_volume += i.volume
                db.log("disposal", {"item_id": i.id, "blockers": blockers, "impact_score": utility(i)}, item_id=i.id)
        return steps, cur_w, total_volume, [i.id for i in chosen]

    def complete_undocking(self, item_ids: list[str]) -> int:
        """Finalize undocking by removing selected waste items from placements."""
        removed = 0
        for iid in item_ids:
            if iid in db.waste_ids and self.remove_item_from_container(iid):
                removed += 1
        db.metrics.waste_undocked_total += removed
        db.log("complete_undocking", {"removed": removed})
        return removed

    def simulate_days(self, days: int):
        """Advance simulation clock by decrementing usage and expiry counters."""
        updated = 0
        for item in db.items.values():
            if item.usage_limit > 0:
                item.usage_limit = max(0, item.usage_limit - days)
            item.expiry_date = item.expiry_date - timedelta(days=days)
            updated += 1
        db.log("simulate_day", {"days": days, "updated_items": updated})
        self.identify_waste()
        return updated

    def _retrieval_heatmap(self) -> dict[str, dict[str, int]]:
        """Compute per-container depth distribution (low/medium/deep)."""
        heatmap: dict[str, dict[str, int]] = {}
        for c in db.containers.values():
            heatmap[c.id] = {"low": 0, "medium": 0, "deep": 0}
        for p in db.placements.values():
            c = db.containers[p.container_id]
            depth_ratio = p.z / max(c.d, 1)
            band = "low" if depth_ratio <= 0.33 else "medium" if depth_ratio <= 0.66 else "deep"
            heatmap[p.container_id][band] += 1
        return heatmap

    def metrics(self) -> dict:
        """Expose system KPIs for judging retrieval/placement/rearrangement/waste efficiency."""
        self._adaptive_tune()
        m = db.metrics
        avg_retrieval_steps = (m.retrieval_steps_total / m.retrieval_requests) if m.retrieval_requests else 0.0
        total_cap = sum(c.w * c.h * c.d for c in db.containers.values())
        used_cap = sum(p.w * p.h * p.d for p in db.placements.values())
        placement_eff = (used_cap / total_cap * 100.0) if total_cap else 0.0
        rearrangement_cost = (m.rearrangement_moves / m.placement_successes) if m.placement_successes else 0.0
        waste_eff = (m.waste_undocked_total / m.waste_identified_total) if m.waste_identified_total else 0.0
        return {
            "avg_retrieval_steps": round(avg_retrieval_steps, 3),
            "placement_efficiency_pct": round(placement_eff, 3),
            "rearrangement_cost_moves_per_placement": round(rearrangement_cost, 3),
            "waste_handling_efficiency": round(waste_eff, 3),
            "zone_congestion": dict(db.zone_congestion),
            "active_blocker_cache_size": len(db.blocker_counts),
            "retrieval_heatmap": self._retrieval_heatmap(),
            "emergency_mode": db.emergency_mode,
            "adaptive_weights": {
                "retrieval_weight_boost": round(db.adaptive_weights.retrieval_weight_boost, 3),
                "fragmentation_weight_boost": round(db.adaptive_weights.fragmentation_weight_boost, 3),
            },
        }


engine = CargoEngine()
