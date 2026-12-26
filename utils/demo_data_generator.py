"""
RoomAlign AI - Demo Asset Generator
Synthesizes sample room imagery, furniture photos with embedded ArUco calibration cards,
and printable reference cards for instant hackathon demonstrations.
"""

import os
import math
import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2
except ImportError:
    cv2 = None

from utils.image_utils import generate_roomalign_calibration_card, generate_aruco_marker


def ensure_demo_assets(base_dir: str = "data"):
    """Generates all necessary sample demo assets if they don't already exist."""
    os.makedirs(os.path.join(base_dir, "calibration"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "rooms"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "furniture"), exist_ok=True)

    # 1. Printable RoomAlign Calibration Card
    card_path = os.path.join(base_dir, "calibration", "roomalign_calibration_card.png")
    if not os.path.exists(card_path):
        card_img = generate_roomalign_calibration_card()
        if cv2 is not None:
            cv2.imwrite(card_path, card_img)
        else:
            Image.fromarray(card_img).save(card_path)

    # 2. Sample Room Photo: Living Room (4m x 5m)
    room_living_path = os.path.join(base_dir, "rooms", "sample_living_room.png")
    if not os.path.exists(room_living_path):
        _generate_sample_room(room_living_path, title="Living Room 4.0m x 5.0m", has_door=True, has_window=True)

    # 3. Sample Room Photo: Bedroom / Studio (3.8m x 4.5m)
    room_bed_path = os.path.join(base_dir, "rooms", "sample_bedroom.png")
    if not os.path.exists(room_bed_path):
        _generate_sample_room(room_bed_path, title="Studio Bedroom 3.8m x 4.5m", has_door=True, has_window=True)

    # 4. Sample Furniture Photos with ArUco Calibration Card beside them
    _generate_sample_furniture(
        os.path.join(base_dir, "furniture", "sofa_front_calibrated.png"),
        name="3-Seater Sofa", color=(60, 130, 240), w=450, h=220, add_card=True
    )
    _generate_sample_furniture(
        os.path.join(base_dir, "furniture", "sofa_side.png"),
        name="Sofa Side View", color=(50, 110, 210), w=230, h=220, add_card=False
    )
    _generate_sample_furniture(
        os.path.join(base_dir, "furniture", "desk_front_calibrated.png"),
        name="Work Desk", color=(30, 180, 120), w=340, h=200, add_card=True
    )
    _generate_sample_furniture(
        os.path.join(base_dir, "furniture", "table_front.png"),
        name="Coffee Table", color=(240, 160, 20), w=260, h=120, add_card=False
    )
    _generate_sample_furniture(
        os.path.join(base_dir, "furniture", "wardrobe_front_calibrated.png"),
        name="Wardrobe Cabinet", color=(235, 60, 95), w=310, h=480, add_card=True
    )


def _generate_sample_room(out_path: str, title: str, has_door: bool = True, has_window: bool = True,
                          w: int = 1000, h: int = 700):
    """Draws a clean perspective room interior."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Wall color: soft muted grey/slate
    img[0 : int(h * 0.58), :] = [215, 220, 225]
    # Floor color: light oak wood grain tint
    img[int(h * 0.58) :, :] = [160, 180, 205]

    if cv2 is not None:
        # Perspective floor perspective lines
        cv2.line(img, (0, int(h * 0.58)), (w, int(h * 0.58)), (120, 140, 160), 3)
        for x_floor in range(100, w, 150):
            cv2.line(img, (x_floor, int(h * 0.58)), (int(x_floor * 1.3 - 150), h), (140, 160, 180), 2)

        # Draw Window on North wall (center top)
        if has_window:
            wx, wy, ww, wh = int(w * 0.35), int(h * 0.15), int(w * 0.32), int(h * 0.32)
            cv2.rectangle(img, (wx, wy), (wx + ww, wy + wh), (255, 255, 255), -1)
            cv2.rectangle(img, (wx, wy), (wx + ww, wy + wh), (80, 80, 80), 4)
            # Window panes
            cv2.line(img, (wx + ww // 2, wy), (wx + ww // 2, wy + wh), (80, 80, 80), 3)
            cv2.line(img, (wx, wy + wh // 2), (wx + ww, wy + wh // 2), (80, 80, 80), 3)
            # Soft blue sky inside window
            cv2.rectangle(img, (wx + 4, wy + 4), (wx + ww - 4, wy + wh - 4), (240, 220, 180), -1)
            cv2.putText(img, "NORTH WINDOW", (wx + 20, wy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 2)

        # Draw Door on Left wall (West/South entrance)
        if has_door:
            dx, dy, dw, dh = int(w * 0.08), int(h * 0.28), int(w * 0.16), int(h * 0.55)
            cv2.rectangle(img, (dx, dy), (dx + dw, dy + dh), (110, 130, 150), -1)
            cv2.rectangle(img, (dx, dy), (dx + dw, dy + dh), (40, 40, 40), 4)
            # Door knob
            cv2.circle(img, (dx + dw - 20, dy + dh // 2), 6, (200, 200, 50), -1)
            cv2.putText(img, "MAIN ENTRANCE", (dx, dy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 2)

        # Room info badge
        cv2.rectangle(img, (w - 320, 20), (w - 20, 70), (30, 41, 59), -1)
        cv2.putText(img, title, (w - 305, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (56, 189, 248), 2)

        cv2.imwrite(out_path, img)


def _generate_sample_furniture(out_path: str, name: str, color: tuple, w: int, h: int,
                               add_card: bool = False, canvas_w: int = 800, canvas_h: int = 600):
    """Draws a clean synthetic furniture object on neutral studio floor."""
    canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 245
    # Light studio floor
    canvas[int(canvas_h * 0.7) :, :] = [225, 230, 235]

    if cv2 is not None:
        # Horizon
        cv2.line(canvas, (0, int(canvas_h * 0.7)), (canvas_w, int(canvas_h * 0.7)), (200, 205, 210), 2)

        # Furniture item in center
        fx = (canvas_w - w) // 2
        fy = int(canvas_h * 0.7) - h
        
        # Shadow
        cv2.ellipse(canvas, (canvas_w // 2, int(canvas_h * 0.7) + 10), (w // 2 + 20, 25), 0, 0, 360, (190, 195, 200), -1)
        
        # Furniture body
        bgr = (color[2], color[1], color[0])
        cv2.rectangle(canvas, (fx, fy), (fx + w, fy + h), bgr, -1)
        cv2.rectangle(canvas, (fx, fy), (fx + w, fy + h), (40, 40, 40), 3)

        # Cushion lines / details
        if "Sofa" in name:
            cv2.line(canvas, (fx, fy + int(h * 0.45)), (fx + w, fy + int(h * 0.45)), (30, 30, 30), 2)
            cv2.line(canvas, (fx + w // 3, fy + int(h * 0.45)), (fx + w // 3, fy + h), (30, 30, 30), 2)
            cv2.line(canvas, (fx + 2 * w // 3, fy + int(h * 0.45)), (fx + 2 * w // 3, fy + h), (30, 30, 30), 2)

        cv2.putText(canvas, name, (fx + 20, fy - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2)

        # Add ArUco Calibration Card beside the furniture if requested
        if add_card:
            card_full = generate_roomalign_calibration_card()
            cw, ch = 180, 250
            if cv2 is not None:
                card_scaled = cv2.resize(card_full, (cw, ch), interpolation=cv2.INTER_AREA)
            else:
                card_scaled = np.array(Image.fromarray(card_full).resize((cw, ch)))
            # Place on floor to the right of the furniture
            card_x = min(canvas_w - cw - 20, fx + w + 30)
            card_y = int(canvas_h * 0.7) - ch + 60
            if card_x + cw <= canvas_w and card_y >= 0:
                canvas[card_y : card_y + ch, card_x : card_x + cw] = card_scaled
                if cv2 is not None:
                    cv2.rectangle(canvas, (card_x, card_y), (card_x + cw, card_y + ch), (0, 200, 0), 2)
                    cv2.putText(canvas, "ArUco Card (14x19cm)", (card_x - 10, card_y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 180, 0), 2)

        cv2.imwrite(out_path, canvas)
