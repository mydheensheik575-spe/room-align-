"""
FastAPI routes for Furniture Presets, Sample Images, and CV Dimension Estimation.
"""

import uuid
from typing import Optional
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.helpers import (
    decode_upload_to_rgb,
    encode_rgb_to_data_url,
    furniture_to_dict,
    load_sample_rgb,
)
from config import FURNITURE_PRESETS
from core.furniture_detector import FurnitureDetector


router = APIRouter(prefix="/api/furniture", tags=["furniture"])

SAMPLE_FURNITURE_IMAGES = [
    {"id": "sofa_calibrated", "label": "Sofa (with ArUco Card)", "path": "furniture/sofa_front_calibrated.png"},
    {"id": "desk_calibrated", "label": "Work Desk (with ArUco Card)", "path": "furniture/desk_front_calibrated.png"},
    {"id": "wardrobe_calibrated", "label": "Wardrobe (with ArUco Card)", "path": "furniture/wardrobe_front_calibrated.png"},
    {"id": "table_uncalibrated", "label": "Coffee Table (uncalibrated)", "path": "furniture/table_front.png"},
]


@router.get("/presets")
def get_furniture_presets():
    """Returns built-in furniture catalog presets from config.py."""
    presets = []
    for name, info in FURNITURE_PRESETS.items():
        presets.append({
            "name": name,
            "width": float(info["width"]),
            "depth": float(info["depth"]),
            "height": float(info["height"]),
            "category": info["category"],
            "clearance_front": float(info.get("clearance_front", 40.0)),
            "wall_preference": bool(info.get("wall_preference", True)),
            "color": info.get("color", "#3B82F6"),
        })
    return {"presets": presets}


@router.get("/samples")
def get_sample_furniture():
    """Returns bundled sample furniture photos for testing CV dimension estimation."""
    samples = []
    for item in SAMPLE_FURNITURE_IMAGES:
        try:
            rgb, _ = load_sample_rgb(item["path"])
            preview = encode_rgb_to_data_url(rgb, fmt="JPEG", quality=82)
        except Exception:
            preview = None
        samples.append({
            "id": item["id"],
            "label": item["label"],
            "image_data_url": preview,
        })
    return {"samples": samples}


@router.post("/estimate")
async def estimate_furniture(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    user_label: Optional[str] = Form(None),
    given_scale_px_per_cm: Optional[float] = Form(None),
):
    """Runs core/furniture_detector.py on an uploaded or sample furniture photo."""
    if file is None and not sample_id:
        raise HTTPException(status_code=400, detail="Provide either a furniture image file or sample_id.")

    try:
        if file is not None:
            raw = await file.read()
            if len(raw) > 25 * 1024 * 1024:
                raise HTTPException(status_code=413, detail="Image exceeds 25 MB limit.")
            rgb = decode_upload_to_rgb(raw)
        else:
            match = next((s for s in SAMPLE_FURNITURE_IMAGES if s["id"] == sample_id), None)
            if not match:
                raise HTTPException(status_code=404, detail=f"Unknown sample_id: {sample_id}")
            rgb, _ = load_sample_rgb(match["path"])
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    detector = FurnitureDetector()
    res = detector.detect_and_measure(
        rgb,
        user_label=(user_label.strip() if user_label and user_label.strip() else None),
        given_scale_px_per_cm=(given_scale_px_per_cm if given_scale_px_per_cm and given_scale_px_per_cm > 0 else None),
        input_is_bgr=False,
    )

    furn_dict = None
    if res.success and res.furniture is not None:
        res.furniture.id = f"furn_{uuid.uuid4().hex[:6]}"
        furn_dict = furniture_to_dict(res.furniture)

    return {
        "success": res.success,
        "message": res.message,
        "furniture": furn_dict,
        "classified_category": res.classified_category,
        "confidence": res.confidence,
        "calibration_used": res.calibration_used,
        "measurement_sources": res.measurement_sources,
        "warnings": res.warnings,
        "annotated_image_url": encode_rgb_to_data_url(res.annotated_front, fmt="JPEG", quality=85),
        "input_image_url": encode_rgb_to_data_url(rgb, fmt="JPEG", quality=82),
    }
