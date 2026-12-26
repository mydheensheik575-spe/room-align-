"""
FastAPI route for What-If Dynamic Spatial Reasoning.
Temporarily removes/adds furniture items and recalculates layout under new walkway rules.
"""

import copy
from fastapi import APIRouter, HTTPException

from backend.helpers import layout_to_dict, schema_to_furniture, schema_to_room
from backend.schemas import WhatIfRequest
from core.optimizer import LayoutOptimizer


router = APIRouter(prefix="/api", tags=["whatif"])


@router.post("/whatif")
def run_whatif(req: WhatIfRequest):
    """Recalculates layout after applying temporary add/remove and walkway changes."""
    remove_set = set(req.remove_ids)
    base_items = [copy.deepcopy(schema_to_furniture(f)) for f in req.furniture if f.id not in remove_set]
    added_items = [schema_to_furniture(f) for f in req.add_items]
    combined = base_items + added_items

    if not combined:
        raise HTTPException(status_code=400, detail="At least one furniture item must remain in the What-If scenario.")

    room = schema_to_room(req.room)
    optimizer = LayoutOptimizer(
        min_walkway_cm=req.min_walkway_cm,
        min_door_clearance_cm=req.min_door_clearance_cm,
        min_furniture_clearance_cm=req.min_furniture_clearance_cm,
    )
    top_layouts, rejected = optimizer.optimize_layouts(
        room=room,
        furniture_list=combined,
        mode=req.mode,
        seed=req.seed if req.seed != 42 else 99,
        min_walkway_cm=req.min_walkway_cm,
        min_door_clearance_cm=req.min_door_clearance_cm,
        min_furniture_clearance_cm=req.min_furniture_clearance_cm,
    )

    return {
        "success": len(top_layouts) > 0,
        "layout": layout_to_dict(top_layouts[0]) if top_layouts else None,
        "alternatives": [layout_to_dict(ev) for ev in top_layouts],
        "rejected": [layout_to_dict(ev) for ev in rejected],
        "summary": {
            "total_items": len(combined),
            "removed_count": len(remove_set),
            "added_count": len(added_items),
            "min_walkway_cm": req.min_walkway_cm,
        },
        "message": (
            f"What-If recalculated for {len(combined)} item(s) with walkway ≥ {req.min_walkway_cm:.0f} cm."
            if top_layouts
            else "No feasible layout found for this What-If scenario."
        ),
    }
