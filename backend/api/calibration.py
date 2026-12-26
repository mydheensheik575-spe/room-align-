"""
FastAPI routes for ArUco Calibration Card detection, manual scale estimation,
and downloadable printable A4 calibration card PNG.
"""

import os
from typing import Optional
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from backend.helpers import DATA_DIR, decode_upload_to_rgb, encode_rgb_to_data_url, load_sample_rgb
from backend.schemas import ManualScaleRequest
from core.calibration import CardCalibrator
from core.scale_estimator import ScaleEstimator


router = APIRouter(prefix="/api/calibration", tags=["calibration"])


@router.get("/card-download")
def download_calibration_card():
    """Serves the printable RoomAlign ArUco Calibration Card PNG."""
    card_path = os.path.join(DATA_DIR, "calibration", "roomalign_calibration_card.png")
    if not os.path.exists(card_path):
        raise HTTPException(status_code=404, detail="Calibration card asset not found.")
    return FileResponse(
        card_path,
        media_type="image/png",
        filename="roomalign_calibration_card.png",
    )


@router.get("/sample-card")
def get_sample_card_preview():
    """Returns a base64 preview of the bundled calibration card."""
    try:
        rgb, _ = load_sample_rgb("calibration/roomalign_calibration_card.png")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "image_data_url": encode_rgb_to_data_url(rgb, fmt="JPEG", quality=85),
    }


@router.post("/detect")
async def detect_calibration_card(
    file: Optional[UploadFile] = File(None),
    use_sample: bool = Form(False),
):
    """Detects DICT_4X4_50 ArUco markers (0, 1, 2, 3) and computes px/cm scale."""
    if file is None and not use_sample:
        raise HTTPException(status_code=400, detail="Upload a calibration card image or set use_sample=true.")

    try:
        if file is not None:
            raw = await file.read()
            if len(raw) > 25 * 1024 * 1024:
                raise HTTPException(status_code=413, detail="Image exceeds 25 MB limit.")
            rgb = decode_upload_to_rgb(raw)
        else:
            rgb, _ = load_sample_rgb("calibration/roomalign_calibration_card.png")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    calibrator = CardCalibrator()
    res = calibrator.calibrate(rgb, input_is_bgr=False)

    return {
        "success": res.success,
        "message": res.message,
        "scale_px_per_cm": res.scale_px_per_cm,
        "scale_cm_per_px": res.scale_cm_per_px,
        "confidence": res.confidence if res.success else None,
        "scale_source": "calibration_card" if res.success else "none",
        "detected_marker_ids": res.detected_marker_ids,
        "missing_marker_ids": res.missing_marker_ids,
        "perspective_skew_deg": res.perspective_skew_deg,
        "annotated_image_url": encode_rgb_to_data_url(res.annotated_image, fmt="JPEG", quality=84),
    }


@router.post("/manual")
def estimate_manual_scale(req: ManualScaleRequest):
    """Computes scale from a known physical reference measurement (e.g. 90 cm door)."""
    est = ScaleEstimator().estimate_from_known_reference(
        pixel_extent=req.pixel_extent,
        known_dimension_cm=req.known_dimension_cm,
        reference_name=req.reference_name,
    )
    return {
        "success": est.method != "fallback",
        "scale_px_per_cm": est.scale_px_per_cm,
        "scale_cm_per_px": est.scale_cm_per_px,
        "confidence": est.confidence,
        "scale_source": "reference_dimension",
        "reference_name": est.reference_name,
        "message": est.message,
    }
