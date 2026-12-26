"""
End-to-end tests for RoomAlign AI FastAPI endpoints.
Tests every REST API route directly through ASGI (no external server dependency needed).
"""

import asyncio
import io
import json
import os
import tempfile
import unittest
import cv2
import numpy as np
from PIL import Image

from backend.main import app


def _multipart_request(method: str, path: str, fields: dict = None, files: dict = None):
    """Minimal ASGI multipart/form-data test helper (avoids needing httpx)."""
    boundary = "----RoomAlignTestBoundary"
    parts = []
    for k, v in (fields or {}).items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8")
        )
    for k, (filename, content, mime) in (files or {}).items():
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: {mime}\r\n\r\n".encode("utf-8")
            + content
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)
    headers = [(b"content-type", f"multipart/form-data; boundary={boundary}".encode("ascii"))]
    return _call_asgi(method, path, body=body, headers=headers)


def _json_request(method: str, path: str, payload: dict = None):
    body = json.dumps(payload).encode("utf-8") if payload is not None else b""
    headers = [(b"content-type", b"application/json")] if payload is not None else []
    return _call_asgi(method, path, body=body, headers=headers)


def _call_asgi(method: str, path: str, body: bytes = b"", headers=None):
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers or [],
        "server": ("127.0.0.1", 8000),
        "client": ("127.0.0.1", 50000),
    }
    sent_body = False
    status_code = 0
    resp_headers = []
    resp_chunks = []

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status_code, resp_headers
        if message["type"] == "http.response.start":
            status_code = message["status"]
            resp_headers = message.get("headers", [])
        elif message["type"] == "http.response.body":
            resp_chunks.append(message.get("body", b""))

    asyncio.run(app(scope, receive, send))
    raw = b"".join(resp_chunks)
    return status_code, dict(resp_headers), raw


class TestFastAPIBackend(unittest.TestCase):

    def test_health_and_catalogs(self):
        st, _, raw = _json_request("GET", "/api/health")
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw)["status"], "ok")

        st, _, raw = _json_request("GET", "/api/room/samples")
        self.assertEqual(st, 200)
        self.assertGreaterEqual(len(json.loads(raw)["samples"]), 2)

        st, _, raw = _json_request("GET", "/api/furniture/presets")
        self.assertEqual(st, 200)
        self.assertGreaterEqual(len(json.loads(raw)["presets"]), 10)

        st, _, raw = _json_request("GET", "/api/furniture/samples")
        self.assertEqual(st, 200)
        self.assertGreaterEqual(len(json.loads(raw)["samples"]), 4)

    def test_room_upload_video_and_analyze(self):
        # Photo upload
        img_path = os.path.join("data", "rooms", "sample_living_room.png")
        with open(img_path, "rb") as f:
            img_bytes = f.read()
        st, _, raw = _multipart_request("POST", "/api/room/upload-image", files={"file": ("room.png", img_bytes, "image/png")})
        self.assertEqual(st, 200)
        up = json.loads(raw)
        self.assertTrue(up["success"])
        self.assertTrue(up["image_data_url"].startswith("data:image/jpeg;base64,"))

        # Analyze uploaded frame
        st, _, raw = _multipart_request("POST", "/api/room/analyze", fields={"image_data_url": up["image_data_url"]})
        self.assertEqual(st, 200)
        an = json.loads(raw)
        self.assertTrue(an["success"])
        self.assertIsNotNone(an["annotated_image_url"])
        self.assertIsNone(an["confidence_scores"]["floor"])  # honest None, not fake %

        # Video extract
        with tempfile.TemporaryDirectory() as td:
            vp = os.path.join(td, "sample.mp4")
            wr = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
            for i in range(20):
                fr = np.ones((240, 320, 3), dtype=np.uint8) * 200
                if i < 10:
                    for y in range(20, 220, 20):
                        cv2.line(fr, (20, y), (300, y), (20, 20, 20), 2)
                wr.write(fr)
            wr.release()
            with open(vp, "rb") as f:
                vid_bytes = f.read()
            st, _, raw = _multipart_request(
                "POST", "/api/room/extract-frames",
                fields={"sample_rate": "5", "blur_threshold": "50"},
                files={"file": ("sample.mp4", vid_bytes, "video/mp4")},
            )
            self.assertEqual(st, 200)
            vres = json.loads(raw)
            self.assertTrue(vres["success"])
            self.assertGreaterEqual(len(vres["frames"]), 1)

    def test_furniture_estimate_and_calibration(self):
        st, _, raw = _multipart_request("POST", "/api/furniture/estimate", fields={"sample_id": "sofa_calibrated"})
        self.assertEqual(st, 200)
        fres = json.loads(raw)
        self.assertTrue(fres["success"])
        self.assertIsNotNone(fres["furniture"])
        self.assertIsNotNone(fres["annotated_image_url"])

        # Calibration card detect
        st, _, raw = _multipart_request("POST", "/api/calibration/detect", fields={"use_sample": "true"})
        self.assertEqual(st, 200)
        cres = json.loads(raw)
        self.assertTrue(cres["success"])
        self.assertEqual(sorted(cres["detected_marker_ids"]), [0, 1, 2, 3])
        self.assertGreater(cres["scale_px_per_cm"], 0)

        # Manual scale
        st, _, raw = _json_request("POST", "/api/calibration/manual", {
            "pixel_extent": 270,
            "known_dimension_cm": 90,
            "reference_name": "Door",
        })
        self.assertEqual(st, 200)
        mres = json.loads(raw)
        self.assertTrue(mres["success"])
        self.assertAlmostEqual(mres["scale_px_per_cm"], 3.0, places=1)

        # Card download
        st, hdrs, raw = _json_request("GET", "/api/calibration/card-download")
        self.assertEqual(st, 200)
        self.assertGreater(len(raw), 10000)

    def test_optimize_2d_3d_overlay_and_whatif(self):
        room = {
            "width": 400.0, "length": 500.0, "height": 260.0,
            "doors": [{"wall": "south", "position_along_wall": 40.0, "width": 90.0}],
            "windows": [{"wall": "north", "position_along_wall": 140.0, "width": 120.0, "sill_height": 80.0}],
        }
        furniture = [
            {"id": "f1", "name": "Sofa", "width": 180, "depth": 85, "height": 85, "wall_preference": True},
            {"id": "f2", "name": "Work Desk", "width": 130, "depth": 65, "height": 75, "wall_preference": True},
            {"id": "f3", "name": "Coffee Table", "width": 100, "depth": 55, "height": 45, "wall_preference": False},
            {"id": "f4", "name": "Wardrobe", "width": 120, "depth": 60, "height": 200, "wall_preference": True},
        ]

        st, _, raw = _json_request("POST", "/api/optimize", {
            "room": room, "furniture": furniture, "mode": "normal",
            "min_walkway_cm": 75.0, "min_door_clearance_cm": 90.0, "min_furniture_clearance_cm": 12.0,
        })
        self.assertEqual(st, 200)
        ores = json.loads(raw)
        self.assertTrue(ores["success"])
        self.assertEqual(len(ores["layouts"]), 3)
        lay = ores["layouts"][0]

        # 2D Plotly JSON
        st, _, raw = _json_request("POST", "/api/optimize/2d", {
            "room": room, "placements": lay["placements"], "walking_path": lay["walking_path"],
            "door_clearance_cm": 90.0, "layout_name": lay["name"], "score": lay["score"],
        })
        self.assertEqual(st, 200)
        p2d = json.loads(raw)
        self.assertIn("data", p2d["plotly_figure"])

        # 3D scene JSON
        st, _, raw = _json_request("POST", "/api/optimize/3d", {
            "room": room, "placements": lay["placements"], "walking_path": lay["walking_path"],
            "door_clearance_cm": 90.0, "layout_name": lay["name"],
        })
        self.assertEqual(st, 200)
        p3d = json.loads(raw)
        self.assertEqual(len(p3d["furniture"]), 4)
        self.assertGreater(p3d["plotly_3d_trace_count"], 0)

        # What-If
        st, _, raw = _json_request("POST", "/api/whatif", {
            "room": room, "furniture": furniture, "remove_ids": ["f3"],
            "add_items": [{"id": "wi1", "name": "Bookshelf", "width": 90, "depth": 35, "height": 180, "wall_preference": True}],
            "min_walkway_cm": 95.0, "min_door_clearance_cm": 90.0, "min_furniture_clearance_cm": 12.0,
        })
        self.assertEqual(st, 200)
        wres = json.loads(raw)
        self.assertTrue(wres["success"])
        self.assertEqual(wres["summary"]["total_items"], 4)
        self.assertEqual(wres["layout"]["metrics"]["target_corridor_cm"], 95.0)

        # Overlay
        buf = io.BytesIO()
        Image.open(os.path.join("data", "rooms", "sample_living_room.png")).convert("RGB").save(buf, format="PNG")
        import base64
        durl = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        st, _, raw = _json_request("POST", "/api/optimize/overlay", {
            "room": room, "placements": lay["placements"], "layout_name": lay["name"], "image_data_url": durl,
        })
        self.assertEqual(st, 200)
        self.assertTrue(json.loads(raw)["overlay_image_url"].startswith("data:image/jpeg;base64,"))


if __name__ == "__main__":
    unittest.main()
