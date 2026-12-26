"""
RoomAlign AI — FastAPI Backend Entry Point
Exposes the existing Python Computer Vision, ArUco Calibration, Collision,
Pathfinding, Optimization, and Visualization modules via REST APIs.

Run from project root:
    .\pyenv\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
"""

import os
import sys
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Ensure project root is importable regardless of working directory
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.demo_data_generator import ensure_demo_assets
from backend.api.room import router as room_router
from backend.api.furniture import router as furniture_router
from backend.api.calibration import router as calibration_router
from backend.api.optimization import router as optimization_router
from backend.api.whatif import router as whatif_router


ensure_demo_assets(os.path.join(PROJECT_ROOT, "data"))

app = FastAPI(
    title="RoomAlign AI API",
    description="Vision-Based Intelligent Furniture Spatial Alignment & Layout Optimization",
    version="2.0.0",
)

# Allow local Vanilla JS frontend served from any localhost port
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(room_router)
app.include_router(furniture_router)
app.include_router(calibration_router)
app.include_router(optimization_router)
app.include_router(whatif_router)


@app.get("/api/health")
def health_check():
    """Simple backend readiness probe."""
    return {
        "status": "ok",
        "service": "RoomAlign AI Backend",
        "version": "2.0.0",
    }
