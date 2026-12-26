"""
Pydantic request/response schemas for the RoomAlign AI FastAPI backend.
Validates all incoming dimensions, openings, furniture items, and clearances.
"""

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


WallName = Literal["north", "south", "east", "west"]
OptMode = Literal["normal", "accessibility", "open_floor"]


class DoorSchema(BaseModel):
    wall: WallName = "south"
    position_along_wall: float = Field(40.0, ge=0.0, le=1500.0)
    width: float = Field(90.0, ge=50.0, le=200.0)
    swing_direction: str = "inward"
    confidence: Optional[float] = None
    source: str = "default"


class WindowSchema(BaseModel):
    wall: WallName = "north"
    position_along_wall: float = Field(140.0, ge=0.0, le=1500.0)
    width: float = Field(120.0, ge=40.0, le=400.0)
    sill_height: float = Field(80.0, ge=0.0, le=250.0)
    height: float = Field(120.0, ge=30.0, le=260.0)
    confidence: Optional[float] = None
    source: str = "default"


class FurnitureSchema(BaseModel):
    id: str = Field(..., min_length=1, max_length=64)
    name: str = Field(..., min_length=1, max_length=80)
    width: float = Field(..., ge=10.0, le=400.0)
    depth: float = Field(..., ge=10.0, le=400.0)
    height: float = Field(..., ge=10.0, le=300.0)
    x: float = 0.0
    y: float = 0.0
    rotation: float = 0.0
    category: str = "general"
    color: str = "#3B82F6"
    confidence: Optional[float] = None
    source: str = "manual"
    is_fixed: bool = False
    clearance_front: float = Field(40.0, ge=0.0, le=200.0)
    wall_preference: bool = True


class RoomSchema(BaseModel):
    width: float = Field(400.0, ge=150.0, le=1500.0)
    length: float = Field(500.0, ge=150.0, le=2000.0)
    height: float = Field(260.0, ge=180.0, le=600.0)
    doors: List[DoorSchema] = Field(default_factory=list)
    windows: List[WindowSchema] = Field(default_factory=list)
    obstacles: List[FurnitureSchema] = Field(default_factory=list)
    scale_px_per_cm: Optional[float] = Field(None, gt=0.0)
    scale_confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    scale_source: str = "none"
    dimension_source: str = "default"


class ManualScaleRequest(BaseModel):
    pixel_extent: float = Field(..., gt=0.0, le=20000.0)
    known_dimension_cm: float = Field(..., gt=0.0, le=2000.0)
    reference_name: str = Field("Standard Interior Door", min_length=1, max_length=100)


class OptimizationRequest(BaseModel):
    room: RoomSchema
    furniture: List[FurnitureSchema]
    mode: OptMode = "normal"
    min_walkway_cm: float = Field(70.0, ge=40.0, le=160.0)
    min_door_clearance_cm: float = Field(90.0, ge=50.0, le=180.0)
    min_furniture_clearance_cm: float = Field(12.0, ge=0.0, le=60.0)
    seed: int = 42


class WhatIfRequest(OptimizationRequest):
    remove_ids: List[str] = Field(default_factory=list)
    add_items: List[FurnitureSchema] = Field(default_factory=list)


class RenderOverlayRequest(BaseModel):
    room: RoomSchema
    placements: List[FurnitureSchema]
    layout_name: str = "Selected Layout"
    image_data_url: str
    floor_polygon_px: Optional[List[List[int]]] = None


class Render2DRequest(BaseModel):
    room: RoomSchema
    placements: List[FurnitureSchema]
    walking_path: List[List[float]] = Field(default_factory=list)
    door_clearance_cm: float = Field(90.0, ge=50.0, le=180.0)
    layout_name: str = "Selected Layout"
    score: float = 0.0
    is_feasible: bool = True


class Render3DRequest(BaseModel):
    room: RoomSchema
    placements: List[FurnitureSchema]
    walking_path: List[List[float]] = Field(default_factory=list)
    door_clearance_cm: float = Field(90.0, ge=50.0, le=180.0)
    layout_name: str = "Selected Layout"
