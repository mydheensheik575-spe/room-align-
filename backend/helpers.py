"""
Shared conversion helpers for RoomAlign AI FastAPI backend.
Translates between Pydantic schemas, existing core dataclasses, and base64 RGB PNG data URLs.
"""

import base64
import io
import os
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image

from backend.schemas import DoorSchema, FurnitureSchema, RoomSchema, WindowSchema
from core.spatial_model import Door, Furniture, LayoutEvaluation, Room, Window


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")


def decode_upload_to_rgb(file_bytes: bytes) -> np.ndarray:
    """Decodes uploaded image bytes (JPG/PNG/WebP) into an RGB uint8 numpy array."""
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")
    try:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except Exception as exc:
        raise ValueError(f"Invalid or unsupported image file: {exc}") from exc
    return np.array(img, dtype=np.uint8)


def decode_data_url_to_rgb(data_url: str) -> np.ndarray:
    """Decodes a base64 data URL (e.g. data:image/png;base64,...) into an RGB uint8 array."""
    if not data_url:
        raise ValueError("Missing image data.")
    payload = data_url.split(",", 1)[1] if "," in data_url else data_url
    try:
        raw = base64.b64decode(payload)
    except Exception as exc:
        raise ValueError(f"Invalid base64 image payload: {exc}") from exc
    return decode_upload_to_rgb(raw)


def encode_rgb_to_data_url(image_rgb: Optional[np.ndarray], fmt: str = "JPEG", quality: int = 86) -> Optional[str]:
    """Encodes an RGB uint8 numpy array to a compact base64 data URL for JSON transport."""
    if image_rgb is None or not isinstance(image_rgb, np.ndarray) or image_rgb.size == 0:
        return None
    arr = np.clip(image_rgb, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    pil_img = Image.fromarray(arr)
    if fmt.upper() == "JPEG":
        pil_img.save(buf, format="JPEG", quality=quality, optimize=True)
        mime = "image/jpeg"
    else:
        pil_img.save(buf, format="PNG")
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def load_sample_rgb(rel_path: str) -> Tuple[np.ndarray, str]:
    """Safely loads a bundled sample image under data/ as RGB numpy array."""
    abs_path = os.path.normpath(os.path.join(DATA_DIR, rel_path))
    if not abs_path.startswith(os.path.normpath(DATA_DIR)):
        raise ValueError("Invalid sample path.")
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Sample asset not found: {rel_path}")
    return np.array(Image.open(abs_path).convert("RGB"), dtype=np.uint8), abs_path


def schema_to_room(s: RoomSchema) -> Room:
    doors = [
        Door(
            wall=d.wall,
            position_along_wall=d.position_along_wall,
            width=d.width,
            swing_direction=d.swing_direction,
            confidence=d.confidence,
            source=d.source,
        )
        for d in s.doors
    ]
    windows = [
        Window(
            wall=w.wall,
            position_along_wall=w.position_along_wall,
            width=w.width,
            sill_height=w.sill_height,
            height=w.height,
            confidence=w.confidence,
            source=w.source,
        )
        for w in s.windows
    ]
    obstacles = [schema_to_furniture(o) for o in s.obstacles]
    return Room(
        width=s.width,
        length=s.length,
        height=s.height,
        doors=doors,
        windows=windows,
        obstacles=obstacles,
        scale_px_per_cm=s.scale_px_per_cm,
        scale_confidence=s.scale_confidence,
        scale_source=s.scale_source,
        dimension_source=s.dimension_source,
    )


def room_to_dict(r: Room) -> Dict[str, Any]:
    return {
        "width": round(float(r.width), 1),
        "length": round(float(r.length), 1),
        "height": round(float(r.height), 1),
        "doors": [
            {
                "wall": d.wall,
                "position_along_wall": round(float(d.position_along_wall), 1),
                "width": round(float(d.width), 1),
                "swing_direction": d.swing_direction,
                "confidence": d.confidence,
                "source": d.source,
            }
            for d in r.doors
        ],
        "windows": [
            {
                "wall": w.wall,
                "position_along_wall": round(float(w.position_along_wall), 1),
                "width": round(float(w.width), 1),
                "sill_height": round(float(w.sill_height), 1),
                "height": round(float(w.height), 1),
                "confidence": w.confidence,
                "source": w.source,
            }
            for w in r.windows
        ],
        "obstacles": [furniture_to_dict(o) for o in (r.obstacles or [])],
        "scale_px_per_cm": r.scale_px_per_cm,
        "scale_confidence": r.scale_confidence,
        "scale_source": r.scale_source,
        "dimension_source": r.dimension_source,
    }


def schema_to_furniture(f: FurnitureSchema) -> Furniture:
    return Furniture(
        id=f.id,
        name=f.name,
        width=f.width,
        depth=f.depth,
        height=f.height,
        x=f.x,
        y=f.y,
        rotation=f.rotation,
        category=f.category,
        color=f.color,
        confidence=f.confidence,
        source=f.source,
        is_fixed=f.is_fixed,
        clearance_front=f.clearance_front,
        wall_preference=f.wall_preference,
    )


def furniture_to_dict(f: Furniture) -> Dict[str, Any]:
    return {
        "id": f.id,
        "name": f.name,
        "width": round(float(f.width), 1),
        "depth": round(float(f.depth), 1),
        "height": round(float(f.height), 1),
        "x": round(float(f.x), 1),
        "y": round(float(f.y), 1),
        "rotation": round(float(f.rotation), 1),
        "category": f.category,
        "color": f.color,
        "confidence": f.confidence,
        "source": f.source,
        "is_fixed": bool(f.is_fixed),
        "clearance_front": round(float(f.clearance_front), 1),
        "wall_preference": bool(f.wall_preference),
        "footprint": [[round(float(px), 2), round(float(py), 2)] for px, py in f.footprint()],
    }


def layout_to_dict(ev: LayoutEvaluation) -> Dict[str, Any]:
    return {
        "layout_id": ev.layout_id,
        "name": ev.name,
        "score": ev.score,
        "mode": ev.mode,
        "is_feasible": ev.is_feasible,
        "metrics": ev.metrics,
        "placements": [furniture_to_dict(f) for f in ev.placements],
        "walking_path": [[round(float(px), 1), round(float(py), 1)] for px, py in ev.walking_path],
        "violations": list(ev.violations),
        "reasons_chosen": list(ev.reasons_chosen),
        "reasons_rejected": list(ev.reasons_rejected),
    }


def to_jsonable(obj: Any) -> Any:
    """Recursively converts numpy scalars/arrays to native Python types for JSON responses."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj
