"""
FastAPI routes for Room Input, Video Frame Extraction, and OpenCV Room Analysis.
"""

import json
import os
import tempfile
from typing import Optional
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from backend.helpers import (
    decode_data_url_to_rgb,
    decode_upload_to_rgb,
    encode_rgb_to_data_url,
    load_sample_rgb,
    room_to_dict,
    schema_to_room,
)
from backend.schemas import RoomSchema
from core.room_analyzer import RoomAnalyzer
from utils.video_utils import extract_video_frames


router = APIRouter(prefix="/api/room", tags=["room"])

SAMPLE_ROOMS = [
    {
        "id": "living_room",
        "label": "Living Room (4.0m × 5.0m)",
        "image_path": "rooms/sample_living_room.png",
        "room": {
            "width": 400.0, "length": 500.0, "height": 260.0,
            "doors": [{"wall": "south", "position_along_wall": 40.0, "width": 90.0, "swing_direction": "inward", "confidence": None, "source": "preset"}],
            "windows": [{"wall": "north", "position_along_wall": 140.0, "width": 120.0, "sill_height": 80.0, "height": 120.0, "confidence": None, "source": "preset"}],
            "scale_px_per_cm": None, "scale_confidence": None, "scale_source": "none", "dimension_source": "default",
        },
    },
    {
        "id": "bedroom",
        "label": "Studio Bedroom (3.8m × 4.5m)",
        "image_path": "rooms/sample_bedroom.png",
        "room": {
            "width": 380.0, "length": 450.0, "height": 260.0,
            "doors": [{"wall": "west", "position_along_wall": 50.0, "width": 90.0, "swing_direction": "inward", "confidence": None, "source": "preset"}],
            "windows": [{"wall": "north", "position_along_wall": 120.0, "width": 140.0, "sill_height": 80.0, "height": 120.0, "confidence": None, "source": "preset"}],
            "scale_px_per_cm": None, "scale_confidence": None, "scale_source": "none", "dimension_source": "default",
        },
    },
]


@router.get("/samples")
def list_sample_rooms():
    """Returns bundled sample rooms with base64 previews."""
    out = []
    for item in SAMPLE_ROOMS:
        try:
            rgb, _ = load_sample_rgb(item["image_path"])
            preview = encode_rgb_to_data_url(rgb, fmt="JPEG", quality=85)
        except Exception:
            preview = None
        out.append({
            "id": item["id"],
            "label": item["label"],
            "room": item["room"],
            "image_data_url": preview,
        })
    return {"samples": out}


@router.post("/upload-image")
async def upload_room_image(file: UploadFile = File(...)):
    """Validates and converts an uploaded room photograph into an RGB preview."""
    raw = await file.read()
    if len(raw) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image exceeds 25 MB limit.")
    try:
        rgb = decode_upload_to_rgb(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    h, w = rgb.shape[:2]
    return {
        "success": True,
        "filename": file.filename or "room.png",
        "width_px": int(w),
        "height_px": int(h),
        "image_data_url": encode_rgb_to_data_url(rgb, fmt="JPEG", quality=88),
    }


@router.post("/extract-frames")
async def extract_room_video_frames(
    file: UploadFile = File(...),
    sample_rate: int = Form(10),
    blur_threshold: float = Form(60.0),
    max_frames: int = Form(12),
):
    """Extracts representative frames from an uploaded room video using OpenCV."""
    if sample_rate < 1 or sample_rate > 120:
        raise HTTPException(status_code=400, detail="sample_rate must be between 1 and 120.")
    if max_frames < 1 or max_frames > 24:
        raise HTTPException(status_code=400, detail="max_frames must be between 1 and 24.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded video is empty.")
    if len(raw) > 120 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Video exceeds 120 MB limit.")

    suffix = os.path.splitext(file.filename or "room.mp4")[1] or ".mp4"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name

        frames, message = extract_video_frames(
            tmp_path,
            sample_rate=int(sample_rate),
            max_frames=int(max_frames),
            blur_threshold=float(blur_threshold),
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    if not frames:
        return {
            "success": False,
            "message": message,
            "frames": [],
        }

    serialized = [
        {
            "index": idx,
            "frame_index": f.frame_index,
            "timestamp_sec": f.timestamp_sec,
            "sharpness": f.sharpness,
            "is_blurry": f.is_blurry,
            "image_data_url": encode_rgb_to_data_url(f.frame_rgb, fmt="JPEG", quality=82),
        }
        for idx, f in enumerate(frames)
    ]
    return {
        "success": True,
        "message": message,
        "frames": serialized,
    }


@router.post("/analyze")
async def analyze_room(
    file: Optional[UploadFile] = File(None),
    image_data_url: Optional[str] = Form(None),
    sample_id: Optional[str] = Form(None),
    room_json: Optional[str] = Form(None),
):
    """Runs core/room_analyzer.py on an uploaded photo, video frame, or sample room."""
    fallback_room = None
    if room_json:
        try:
            fallback_room = schema_to_room(RoomSchema.model_validate(json.loads(room_json)))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid room_json: {exc}") from exc

    rgb = None
    try:
        if file is not None:
            rgb = decode_upload_to_rgb(await file.read())
        elif image_data_url:
            rgb = decode_data_url_to_rgb(image_data_url)
        elif sample_id:
            match = next((s for s in SAMPLE_ROOMS if s["id"] == sample_id), None)
            if not match:
                raise HTTPException(status_code=404, detail=f"Unknown sample_id: {sample_id}")
            rgb, _ = load_sample_rgb(match["image_path"])
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    analyzer = RoomAnalyzer()
    res = analyzer.analyze(
        rgb,
        scale_px_per_cm=fallback_room.scale_px_per_cm if fallback_room else None,
        scale_confidence=fallback_room.scale_confidence if fallback_room else None,
        scale_source=fallback_room.scale_source if fallback_room else "none",
        input_is_bgr=False,
        fallback_room=fallback_room,
    )

    return {
        "success": res.success,
        "message": res.message,
        "room": room_to_dict(res.room),
        "confidence_scores": res.confidence_scores,
        "value_sources": res.value_sources,
        "detected_features": res.detected_features,
        "warnings": res.warnings,
        "door_candidate_found": res.door_candidate_found,
        "window_candidate_found": res.window_candidate_found,
        "floor_polygon_px": res.floor_polygon_px,
        "ceiling_y_px": res.ceiling_y_px,
        "floor_y_px": res.floor_y_px,
        "vanishing_point_px": res.vanishing_point_px,
        "perspective_level": res.perspective_level,
        "detected_objects": [o.to_dict() for o in res.detected_objects],
        "empty_floor_pct": res.empty_floor_pct,
        "occupied_floor_pct": res.occupied_floor_pct,
        "placement_regions_cm": res.placement_regions_cm,
        "analysis_report": res.analysis_report,
        "annotated_image_url": encode_rgb_to_data_url(res.annotated_frame, fmt="JPEG", quality=86),
    }
