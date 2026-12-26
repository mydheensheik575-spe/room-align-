"""
RoomAlign AI - Vision-Based Intelligent Furniture Spatial Alignment & Layout Optimization
Clean 6-step beginner-friendly Streamlit interface.
"""

import copy
import os
import uuid
import numpy as np
from PIL import Image
import streamlit as st

st.set_page_config(
    page_title="RoomAlign AI",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded"
)

from config import DEFAULT_CLEARANCE, FURNITURE_PRESETS
from core.spatial_model import Room, Furniture, Door, Window
from core.calibration import CardCalibrator
from core.scale_estimator import ScaleEstimator
from core.room_analyzer import RoomAnalyzer
from core.furniture_detector import FurnitureDetector
from core.optimizer import LayoutOptimizer
from visualization.floorplan import create_floorplan_figure
from visualization.visualization_3d import create_3d_room_figure
from visualization.overlay import create_perspective_overlay
from utils.video_utils import extract_video_frames
from utils.demo_data_generator import ensure_demo_assets
from ui.styles import CUSTOM_CSS
from ui.components import (
    WORKFLOW_STEPS,
    render_header,
    render_pipeline_stepper,
    render_confidence_badges,
    render_metrics_panel,
    render_xai_explanation,
    render_layout_comparison_table,
    render_furniture_positions_table,
)

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
ensure_demo_assets()


# -------------------------------------------------------------
# HELPERS & SESSION STATE
# -------------------------------------------------------------
def _new_uid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:6]}"


def _default_room() -> Room:
    return Room(
        width=400.0,
        length=500.0,
        height=260.0,
        doors=[Door(wall="south", position_along_wall=40.0, width=90.0, confidence=None, source="default")],
        windows=[Window(wall="north", position_along_wall=140.0, width=120.0, sill_height=80.0, confidence=None, source="default")],
        scale_px_per_cm=None,
        scale_confidence=None,
        scale_source="none",
        dimension_source="default",
    )


def _default_furniture() -> list:
    return [
        Furniture(id="furn_sofa", name="Sofa", width=180.0, depth=85.0, height=85.0,
                  category="seating", color="#3B82F6", wall_preference=True, clearance_front=50.0,
                  confidence=None, source="preset"),
        Furniture(id="furn_desk", name="Work Desk", width=130.0, depth=65.0, height=75.0,
                  category="workspace", color="#10B981", wall_preference=True, clearance_front=65.0,
                  confidence=None, source="preset"),
        Furniture(id="furn_table", name="Coffee Table", width=100.0, depth=55.0, height=45.0,
                  category="surface", color="#F59E0B", wall_preference=False, clearance_front=20.0,
                  confidence=None, source="preset"),
        Furniture(id="furn_wardrobe", name="Wardrobe", width=120.0, depth=60.0, height=200.0,
                  category="storage", color="#F43F5E", wall_preference=True, clearance_front=70.0,
                  confidence=None, source="preset"),
    ]


def _input_signature(room: Room, furn_list: list, mode: str, walk: float, door: float, gap: float):
    door_sig = tuple((d.wall, d.position_along_wall, d.width) for d in room.doors)
    win_sig = tuple((w.wall, w.position_along_wall, w.width, w.sill_height) for w in room.windows)
    furn_sig = tuple((f.id, f.name, f.width, f.depth, f.height, f.wall_preference, f.clearance_front) for f in furn_list)
    return (room.width, room.length, room.height, door_sig, win_sig, furn_sig, mode, walk, door, gap)


def _go_to_step(step_num: int):
    step_num = max(1, min(len(WORKFLOW_STEPS), step_num))
    st.session_state.current_step = step_num
    st.session_state.nav_step_radio = WORKFLOW_STEPS[step_num - 1]


def _on_nav_change():
    chosen = st.session_state.nav_step_radio
    st.session_state.current_step = WORKFLOW_STEPS.index(chosen) + 1


def _render_step_footer(step_num: int):
    st.markdown("---")
    c_prev, c_mid, c_next = st.columns([1, 3, 1])
    with c_prev:
        if step_num > 1:
            st.button(
                "← Previous",
                key=f"prev_step_{step_num}",
                width="stretch",
                on_click=_go_to_step,
                args=(step_num - 1,),
            )
    with c_next:
        if step_num < len(WORKFLOW_STEPS):
            st.button(
                "Next Step →",
                key=f"next_step_{step_num}",
                type="primary",
                width="stretch",
                on_click=_go_to_step,
                args=(step_num + 1,),
            )


def _init_state():
    defaults = {
        "current_step": 1,
        "nav_step_radio": WORKFLOW_STEPS[0],
        "room": _default_room(),
        "furniture_list": _default_furniture(),
        "top_layouts": [],
        "rejected_layouts": [],
        "selected_layout_idx": 0,
        "last_opt_sig": None,
        "video_frames": [],
        "video_status_msg": "",
        "last_video_sig": None,
        "room_analysis_res": None,
        "last_furn_det": None,
        "calib_result": None,
        "what_if_layout": None,
        "what_if_rejected": [],
        "what_if_summary": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if "room_image" not in st.session_state:
        sample_p = os.path.join("data", "rooms", "sample_living_room.png")
        st.session_state.room_image = np.array(Image.open(sample_p).convert("RGB")) if os.path.exists(sample_p) else None


_init_state()


# -------------------------------------------------------------
# SIDEBAR (SIMPLE NAVIGATION + SETTINGS)
# -------------------------------------------------------------
with st.sidebar:
    st.markdown("### Workflow")
    st.radio(
        "Go to step",
        WORKFLOW_STEPS,
        key="nav_step_radio",
        on_change=_on_nav_change,
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### Settings")
    mode_options = {
        "Balanced Optimal": "normal",
        "Accessibility (Wide Path)": "accessibility",
        "Open Floor": "open_floor",
    }
    selected_mode_label = st.selectbox("Optimization Mode", list(mode_options.keys()), key="opt_mode_sel")
    current_mode = mode_options[selected_mode_label]

    default_walk = int(
        DEFAULT_CLEARANCE.min_walkway_accessibility
        if current_mode == "accessibility"
        else DEFAULT_CLEARANCE.min_walkway_normal
    )
    c_walk = st.slider("Min Walkway (cm)", 50, 120, default_walk, key="slider_walk")
    c_door = st.slider("Door Clearance (cm)", 70, 130, int(DEFAULT_CLEARANCE.min_door_clearance), key="slider_door")
    c_furn = st.slider("Furniture Gap (cm)", 5, 30, int(DEFAULT_CLEARANCE.min_furniture_clearance), key="slider_gap")

    st.markdown("---")
    st.markdown("### Quick Scenarios")
    sc1, sc2 = st.columns(2)
    with sc1:
        if st.button("Living Room", width="stretch", key="btn_scen_living"):
            st.session_state.room = _default_room()
            st.session_state.furniture_list = _default_furniture()
            st.session_state.top_layouts = []
            st.session_state.rejected_layouts = []
            st.session_state.room_analysis_res = None
            st.session_state.last_opt_sig = None
            sample_p = os.path.join("data", "rooms", "sample_living_room.png")
            if os.path.exists(sample_p):
                st.session_state.room_image = np.array(Image.open(sample_p).convert("RGB"))
            st.rerun()
    with sc2:
        if st.button("Bedroom", width="stretch", key="btn_scen_bed"):
            st.session_state.room = Room(
                width=380.0, length=450.0, height=260.0,
                doors=[Door(wall="west", position_along_wall=50.0, width=90.0, confidence=None, source="preset")],
                windows=[Window(wall="north", position_along_wall=120.0, width=140.0, sill_height=80.0, confidence=None, source="preset")],
                scale_px_per_cm=None, scale_confidence=None, scale_source="none", dimension_source="default",
            )
            st.session_state.furniture_list = [
                Furniture(id="furn_bed", name="Bed (Queen)", width=160.0, depth=200.0, height=90.0, category="bed", color="#8B5CF6", wall_preference=True, confidence=None, source="preset"),
                Furniture(id="furn_desk", name="Work Desk", width=120.0, depth=60.0, height=75.0, category="workspace", color="#10B981", wall_preference=True, confidence=None, source="preset"),
                Furniture(id="furn_bookshelf", name="Bookshelf", width=90.0, depth=35.0, height=180.0, category="storage", color="#EC4899", wall_preference=True, confidence=None, source="preset"),
                Furniture(id="furn_chair", name="Armchair", width=75.0, depth=75.0, height=85.0, category="seating", color="#60A5FA", wall_preference=False, confidence=None, source="preset"),
            ]
            st.session_state.top_layouts = []
            st.session_state.rejected_layouts = []
            st.session_state.room_analysis_res = None
            st.session_state.last_opt_sig = None
            sample_p = os.path.join("data", "rooms", "sample_bedroom.png")
            if os.path.exists(sample_p):
                st.session_state.room_image = np.array(Image.open(sample_p).convert("RGB"))
            st.rerun()

    st.markdown("---")
    card_path = os.path.join("data", "calibration", "roomalign_calibration_card.png")
    if os.path.exists(card_path):
        with open(card_path, "rb") as f:
            st.download_button(
                label="Download Calibration Card",
                data=f.read(),
                file_name="roomalign_calibration_card.png",
                mime="image/png",
                width="stretch",
                key="btn_dl_card_sidebar",
            )


# -------------------------------------------------------------
# HEADER & PROGRESS BAR
# -------------------------------------------------------------
room = st.session_state.room
if room.scale_px_per_cm:
    scale_badge = f"Scale: {room.scale_px_per_cm:.2f} px/cm ({room.scale_source.replace('_', ' ')})"
else:
    scale_badge = "Scale: Not calibrated"

render_header(active_scale_text=scale_badge)
render_pipeline_stepper(st.session_state.current_step)
st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

active_step = st.session_state.current_step
current_sig = _input_signature(room, st.session_state.furniture_list, current_mode, float(c_walk), float(c_door), float(c_furn))
layouts_stale = bool(st.session_state.top_layouts) and (st.session_state.last_opt_sig != current_sig)


# =============================================================
# STEP 1 — ROOM INPUT
# =============================================================
if active_step == 1:
    st.subheader("Step 1 — Room Input")
    st.caption("Upload a room photo or video, pick the clearest frame, analyze it, and verify your room dimensions.")

    col_left, col_right = st.columns([1.05, 1.15], gap="large")

    with col_left:
        input_mode = st.radio(
            "Room source",
            ["Sample Room", "Upload Photo", "Upload Video"],
            horizontal=True,
            key="room_source_radio",
        )

        if input_mode == "Sample Room":
            sample_choice = st.selectbox(
                "Choose a sample room",
                ["Living Room (4.0m × 5.0m)", "Studio Bedroom (3.8m × 4.5m)"],
                key="sample_room_sel",
            )
            fname = "sample_living_room.png" if "Living" in sample_choice else "sample_bedroom.png"
            sample_path = os.path.join("data", "rooms", fname)
            if st.session_state.get("last_sample_choice") != sample_choice and os.path.exists(sample_path):
                st.session_state.room_image = np.array(Image.open(sample_path).convert("RGB"))
                st.session_state.room_analysis_res = None
                st.session_state.last_sample_choice = sample_choice
            st.session_state.video_frames = []

        elif input_mode == "Upload Photo":
            uploaded_photo = st.file_uploader("Upload room photo (JPG/PNG)", type=["jpg", "jpeg", "png"], key="room_photo_up")
            if uploaded_photo is not None:
                photo_sig = (uploaded_photo.name, uploaded_photo.size)
                if st.session_state.get("last_photo_sig") != photo_sig:
                    try:
                        st.session_state.room_image = np.array(Image.open(uploaded_photo).convert("RGB"))
                        st.session_state.room_analysis_res = None
                        st.session_state.last_photo_sig = photo_sig
                        st.success(f"Loaded photo: {uploaded_photo.name}")
                    except Exception as exc:
                        st.error(f"Could not read image: {exc}")
            st.session_state.video_frames = []

        else:
            uploaded_vid = st.file_uploader("Upload room video (MP4/MOV/AVI)", type=["mp4", "mov", "avi"], key="room_vid_up")
            vc1, vc2 = st.columns(2)
            with vc1:
                sample_every = st.number_input("Sample every N frames", 1, 60, 10, step=1, key="vid_sample_rate")
            with vc2:
                blur_thresh = st.number_input("Sharpness threshold", 10.0, 300.0, 60.0, step=10.0, key="vid_blur_thresh")

            if uploaded_vid is not None:
                vid_bytes = uploaded_vid.getvalue()
                vid_sig = (uploaded_vid.name, len(vid_bytes), int(sample_every), float(blur_thresh))
                if st.session_state.last_video_sig != vid_sig:
                    os.makedirs("data", exist_ok=True)
                    tfile = os.path.join("data", "temp_vid.mp4")
                    with open(tfile, "wb") as f:
                        f.write(vid_bytes)
                    with st.spinner("Extracting video frames..."):
                        extracted, status_msg = extract_video_frames(
                            tfile, sample_rate=int(sample_every), max_frames=12, blur_threshold=float(blur_thresh)
                        )
                    st.session_state.video_frames = extracted
                    st.session_state.video_status_msg = status_msg
                    st.session_state.last_video_sig = vid_sig
                    st.session_state.room_analysis_res = None
                    if extracted:
                        st.session_state.selected_video_frame_idx = 0

                if st.session_state.video_frames:
                    if "Warning:" in st.session_state.video_status_msg:
                        st.warning(st.session_state.video_status_msg)
                    else:
                        st.success(st.session_state.video_status_msg)

                    v_frames = st.session_state.video_frames
                    for row_start in range(0, len(v_frames), 3):
                        rcols = st.columns(3)
                        for ci, col in enumerate(rcols):
                            fi = row_start + ci
                            if fi < len(v_frames):
                                vf = v_frames[fi]
                                tag = "Blurry" if vf.is_blurry else "Sharp"
                                with col:
                                    st.image(vf.frame_rgb, caption=f"#{fi+1} · {vf.timestamp_sec}s · {tag}", width="stretch")

                    labels = [
                        f"Frame #{i+1} ({vf.timestamp_sec}s, sharpness {vf.sharpness:.0f}, {'Blurry' if vf.is_blurry else 'Sharp'})"
                        for i, vf in enumerate(v_frames)
                    ]
                    idx = st.selectbox(
                        "Select best frame",
                        options=list(range(len(v_frames))),
                        format_func=lambda i: labels[i],
                        key="selected_video_frame_idx",
                    )
                    st.session_state.room_image = v_frames[idx].frame_rgb
                else:
                    st.error(st.session_state.video_status_msg or "No valid frames found.")

        if st.button("Analyze Room Image", type="primary", width="stretch", key="btn_analyze_room"):
            analyzer = RoomAnalyzer()
            with st.spinner("Analyzing room image..."):
                res = analyzer.analyze(
                    st.session_state.room_image,
                    scale_px_per_cm=room.scale_px_per_cm,
                    scale_confidence=room.scale_confidence,
                    scale_source=room.scale_source,
                    input_is_bgr=False,
                    fallback_room=room,
                )
            st.session_state.room = res.room
            st.session_state.room_analysis_res = res
            if res.success:
                st.info(res.message)
            else:
                st.warning(res.message)

        with st.expander("Room Dimensions & Openings (Manual Edit)", expanded=True):
            st.caption("Default values are placeholders until you enter your actual room measurements.")
            d1, d2, d3 = st.columns(3)
            with d1:
                in_w = st.number_input("Width (cm)", 200.0, 1200.0, float(st.session_state.room.width), step=10.0, key="in_room_w")
            with d2:
                in_l = st.number_input("Length (cm)", 200.0, 1500.0, float(st.session_state.room.length), step=10.0, key="in_room_l")
            with d3:
                in_h = st.number_input("Height (cm)", 200.0, 500.0, float(st.session_state.room.height), step=10.0, key="in_room_h")

            walls = ["south", "north", "west", "east"]
            cur_d = st.session_state.room.doors[0] if st.session_state.room.doors else Door(wall="south", position_along_wall=40.0, width=90.0)
            dw1, dw2, dw3 = st.columns(3)
            with dw1:
                in_dw = st.selectbox("Door Wall", walls, index=walls.index(cur_d.wall), key="in_door_wall")
            with dw2:
                in_dp = st.number_input("Door Offset (cm)", 0.0, 1200.0, float(cur_d.position_along_wall), step=10.0, key="in_door_pos")
            with dw3:
                in_dwid = st.number_input("Door Width (cm)", 60.0, 150.0, float(cur_d.width), step=5.0, key="in_door_w")

            cur_win = st.session_state.room.windows[0] if st.session_state.room.windows else Window(wall="north", position_along_wall=140.0, width=120.0, sill_height=80.0)
            ww1, ww2, ww3 = st.columns(3)
            with ww1:
                in_ww = st.selectbox("Window Wall", walls, index=walls.index(cur_win.wall), key="in_win_wall")
            with ww2:
                in_wp = st.number_input("Window Offset (cm)", 0.0, 1200.0, float(cur_win.position_along_wall), step=10.0, key="in_win_pos")
            with ww3:
                in_wwid = st.number_input("Window Width (cm)", 50.0, 300.0, float(cur_win.width), step=10.0, key="in_win_w")

            if st.button("Save Room Dimensions", width="stretch", key="btn_save_room"):
                r = st.session_state.room
                r.width = float(in_w)
                r.length = float(in_l)
                r.height = float(in_h)
                r.dimension_source = "manual"
                r.doors = [Door(wall=in_dw, position_along_wall=float(in_dp), width=float(in_dwid), confidence=None, source="manual")]
                r.windows = [Window(wall=in_ww, position_along_wall=float(in_wp), width=float(in_wwid), sill_height=cur_win.sill_height, confidence=None, source="manual")]
                st.success(f"Saved room: {in_w:.0f} × {in_l:.0f} × {in_h:.0f} cm (manual).")

    with col_right:
        st.markdown("#### Preview")
        ares = st.session_state.room_analysis_res
        if ares is not None and ares.annotated_frame is not None:
            st.image(ares.annotated_frame, caption="OpenCV analysis overlay (Detected vs Estimated)", width="stretch")
            for feat in ares.detected_features:
                st.write(f"- {feat}")
            for warn in ares.warnings:
                st.warning(warn)
            render_confidence_badges(
                {
                    "Floor": ares.confidence_scores.get("floor"),
                    "Door": ares.confidence_scores.get("door"),
                    "Window": ares.confidence_scores.get("window"),
                    "Scale": ares.confidence_scores.get("scale"),
                },
                sources={
                    "Floor": ares.value_sources.get("floor_boundary", "unknown").replace("_", " ").title(),
                    "Door": ares.value_sources.get("door", "unknown").replace("_", " ").title(),
                    "Window": ares.value_sources.get("window", "unknown").replace("_", " ").title(),
                    "Scale": ares.value_sources.get("scale", "none").replace("_", " ").title(),
                },
            )
        elif st.session_state.room_image is not None:
            st.image(st.session_state.room_image, caption="Selected room image (click 'Analyze Room Image' to inspect)", width="stretch")
            render_confidence_badges(
                {
                    "Size": None,
                    "Door": None,
                    "Window": None,
                    "Scale": st.session_state.room.scale_confidence,
                },
                sources={
                    "Size": st.session_state.room.dimension_source.title(),
                    "Door": (st.session_state.room.doors[0].source if st.session_state.room.doors else "none").title(),
                    "Window": (st.session_state.room.windows[0].source if st.session_state.room.windows else "none").title(),
                    "Scale": st.session_state.room.scale_source.replace("_", " ").title(),
                },
            )
        else:
            st.info("Upload a room photo or video frame to preview it here.")

    _render_step_footer(1)


# =============================================================
# STEP 2 — FURNITURE SELECTION
# =============================================================
elif active_step == 2:
    st.subheader("Step 2 — Furniture Selection")
    st.caption("Add furniture from presets, upload a furniture photo, or enter custom dimensions. You can edit or remove any item.")

    col_add, col_list = st.columns([1.05, 1.15], gap="large")

    with col_add:
        add_mode = st.radio("Add furniture using", ["Preset", "Image Upload", "Custom"], horizontal=True, key="furn_add_mode")

        if add_mode == "Preset":
            preset_name = st.selectbox("Choose item", list(FURNITURE_PRESETS.keys()), key="furn_preset_sel")
            p = FURNITURE_PRESETS[preset_name]
            st.write(f"Default size: **{p['width']} × {p['depth']} × {p['height']} cm** (W × D × H)")
            if st.button("Add Preset", type="primary", width="stretch", key="btn_add_preset"):
                st.session_state.furniture_list.append(Furniture(
                    id=_new_uid("furn"),
                    name=preset_name,
                    width=float(p["width"]),
                    depth=float(p["depth"]),
                    height=float(p["height"]),
                    category=p["category"],
                    color=p["color"],
                    wall_preference=bool(p["wall_preference"]),
                    clearance_front=float(p.get("clearance_front", 40.0)),
                    confidence=None,
                    source="preset",
                ))
                st.success(f"Added {preset_name}.")
                st.rerun()

        elif add_mode == "Image Upload":
            photo_map = {
                "Sample: Sofa (with ArUco Card)": "sofa_front_calibrated.png",
                "Sample: Work Desk (with ArUco Card)": "desk_front_calibrated.png",
                "Sample: Wardrobe (with ArUco Card)": "wardrobe_front_calibrated.png",
                "Sample: Coffee Table (uncalibrated)": "table_front.png",
            }
            sample_pick = st.selectbox("Or test with sample image", list(photo_map.keys()), key="furn_sample_sel")
            uploaded_f = st.file_uploader("Upload furniture photo (JPG/PNG)", type=["jpg", "jpeg", "png"], key="furn_photo_up")

            f_img = None
            if uploaded_f is not None:
                try:
                    f_img = np.array(Image.open(uploaded_f).convert("RGB"))
                except Exception as exc:
                    st.error(f"Could not read furniture image: {exc}")
            else:
                p_img = os.path.join("data", "furniture", photo_map[sample_pick])
                if os.path.exists(p_img):
                    f_img = np.array(Image.open(p_img).convert("RGB"))

            optional_label = st.text_input("Optional item label (leave blank to guess from aspect ratio)", "", key="furn_opt_lbl")

            if f_img is not None:
                st.image(f_img, caption="Furniture photo preview", width="stretch")

            if st.button("Estimate & Add Furniture", type="primary", width="stretch", key="btn_est_furn") and f_img is not None:
                detector = FurnitureDetector()
                with st.spinner("Segmenting contour and estimating dimensions..."):
                    det = detector.detect_and_measure(
                        f_img,
                        user_label=optional_label.strip() or None,
                        given_scale_px_per_cm=room.scale_px_per_cm,
                        input_is_bgr=False,
                    )
                st.session_state.last_furn_det = det
                if det.success and det.furniture is not None:
                    det.furniture.id = _new_uid("furn")
                    st.session_state.furniture_list.append(det.furniture)
                    st.success(det.message)
                    for w in det.warnings:
                        st.warning(w)
                    st.rerun()
                else:
                    st.error(det.message)

            last_det = st.session_state.last_furn_det
            if last_det is not None and last_det.annotated_front is not None:
                st.image(last_det.annotated_front, caption="Last estimated segmentation mask", width="stretch")

        else:
            cn = st.text_input("Item Name", "Study Table", key="cust_furn_name")
            cc1, cc2, cc3 = st.columns(3)
            with cc1:
                cw = st.number_input("Width (cm)", 20.0, 350.0, 120.0, step=5.0, key="cust_furn_w")
            with cc2:
                cd = st.number_input("Depth (cm)", 20.0, 300.0, 60.0, step=5.0, key="cust_furn_d")
            with cc3:
                ch = st.number_input("Height (cm)", 20.0, 260.0, 75.0, step=5.0, key="cust_furn_h")
            c_wall = st.checkbox("Prefer placing near a wall", value=True, key="cust_furn_wall")
            if st.button("Add Custom Item", type="primary", width="stretch", key="btn_add_custom"):
                if not cn.strip():
                    st.error("Please enter an item name.")
                else:
                    st.session_state.furniture_list.append(Furniture(
                        id=_new_uid("furn"),
                        name=cn.strip(),
                        width=float(cw),
                        depth=float(cd),
                        height=float(ch),
                        color="#0EA5E9",
                        wall_preference=bool(c_wall),
                        confidence=None,
                        source="manual",
                    ))
                    st.success(f"Added {cn.strip()}.")
                    st.rerun()

    with col_list:
        st.markdown(f"#### Added Furniture ({len(st.session_state.furniture_list)})")
        if not st.session_state.furniture_list:
            st.info("No furniture added yet. Use the form on the left to add items.")
        else:
            for item in list(st.session_state.furniture_list):
                src_text = item.source.replace("_", " ").title()
                conf_text = f" · {int(item.confidence*100)}%" if item.confidence is not None else ""
                st.markdown(
                    f"<div class='ra-furn-row' style='border-left:4px solid {item.color};'>"
                    f"<strong>{item.name}</strong>"
                    f"<span style='color:#94A3B8; font-size:0.86rem; margin-left:10px;'>"
                    f"{item.width:.0f} × {item.depth:.0f} × {item.height:.0f} cm</span>"
                    f"<span style='float:right;' class='ra-pill ra-pill-muted'>{src_text}{conf_text}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                with st.expander(f"Edit / Remove {item.name}", expanded=False):
                    en = st.text_input("Name", value=item.name, key=f"ed_n_{item.id}")
                    ec1, ec2, ec3 = st.columns(3)
                    with ec1:
                        ew = st.number_input("Width (cm)", 20.0, 350.0, float(item.width), step=5.0, key=f"ed_w_{item.id}")
                    with ec2:
                        ed = st.number_input("Depth (cm)", 20.0, 300.0, float(item.depth), step=5.0, key=f"ed_d_{item.id}")
                    with ec3:
                        eh = st.number_input("Height (cm)", 20.0, 260.0, float(item.height), step=5.0, key=f"ed_h_{item.id}")
                    ewall = st.checkbox("Prefer wall", value=bool(item.wall_preference), key=f"ed_wall_{item.id}")

                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("Save Changes", key=f"btn_save_{item.id}", width="stretch"):
                            item.name = en.strip() or item.name
                            item.width = float(ew)
                            item.depth = float(ed)
                            item.height = float(eh)
                            item.wall_preference = bool(ewall)
                            item.source = "manual"
                            item.confidence = None
                            st.success(f"Updated {item.name}.")
                            st.rerun()
                    with b2:
                        if st.button("Delete Item", key=f"btn_del_{item.id}", width="stretch"):
                            st.session_state.furniture_list = [x for x in st.session_state.furniture_list if x.id != item.id]
                            st.rerun()

    _render_step_footer(2)


# =============================================================
# STEP 3 — CALIBRATION
# =============================================================
elif active_step == 3:
    st.subheader("Step 3 — Calibration")
    st.caption("Convert image pixels to centimeters using the printable RoomAlign ArUco card, or use a manual reference measurement.")

    col_c1, col_c2 = st.columns([1.05, 1.15], gap="large")

    with col_c1:
        method = st.radio(
            "Calibration method",
            ["RoomAlign ArUco Card", "Manual Reference Fallback"],
            horizontal=True,
            key="calib_method_radio",
        )

        if method == "RoomAlign ArUco Card":
            st.write("Requires all 4 `DICT_4X4_50` markers (**IDs 0, 1, 2, 3**): 14.0 cm horizontal × 19.0 cm vertical.")
            card_upload = st.file_uploader("Upload calibration card photo (JPG/PNG)", type=["jpg", "jpeg", "png"], key="calib_card_up")
            sample_card_p = os.path.join("data", "calibration", "roomalign_calibration_card.png")

            card_img = None
            if card_upload is not None:
                try:
                    card_img = np.array(Image.open(card_upload).convert("RGB"))
                except Exception as exc:
                    st.error(f"Could not read calibration image: {exc}")
            elif os.path.exists(sample_card_p):
                card_img = np.array(Image.open(sample_card_p).convert("RGB"))
                st.caption("Using bundled sample calibration card for testing.")

            if st.button("Detect ArUco Markers & Calibrate", type="primary", width="stretch", key="btn_run_calib") and card_img is not None:
                cal = CardCalibrator()
                with st.spinner("Detecting ArUco markers..."):
                    res = cal.calibrate(card_img, input_is_bgr=False)
                st.session_state.calib_result = res
                if res.success:
                    st.session_state.room.scale_px_per_cm = res.scale_px_per_cm
                    st.session_state.room.scale_confidence = res.confidence
                    st.session_state.room.scale_source = "calibration_card"
                    st.success(res.message)
                else:
                    st.warning(res.message)

            if os.path.exists(sample_card_p):
                with open(sample_card_p, "rb") as f:
                    st.download_button(
                        "Download Printable Calibration Card (PNG)",
                        data=f.read(),
                        file_name="roomalign_calibration_card.png",
                        mime="image/png",
                        width="stretch",
                        key="btn_dl_card_step3",
                    )

        else:
            ref_name = st.text_input("Reference object name", "Standard Interior Door", key="ref_name_in")
            ref_cm = st.number_input("Known real size (cm)", 10.0, 500.0, 90.0, step=5.0, key="ref_cm_in")
            ref_px = st.number_input("Measured pixel length (px)", 10.0, 4000.0, 225.0, step=10.0, key="ref_px_in")

            if st.button("Apply Manual Scale", type="primary", width="stretch", key="btn_manual_scale"):
                est = ScaleEstimator().estimate_from_known_reference(float(ref_px), float(ref_cm), ref_name)
                st.session_state.room.scale_px_per_cm = est.scale_px_per_cm
                st.session_state.room.scale_confidence = est.confidence
                st.session_state.room.scale_source = "reference_dimension"
                st.session_state.calib_result = None
                st.success(est.message)

    with col_c2:
        st.markdown("#### Calibration Status")
        r = st.session_state.room
        if r.scale_px_per_cm:
            st.markdown(
                f"<div class='ra-card' style='border-left:4px solid #10B981;'>"
                f"<span class='ra-pill ra-pill-ok'>Calibrated</span> "
                f"<span style='margin-left:8px; color:#CBD5E1;'>{r.scale_source.replace('_', ' ').title()}</span><br><br>"
                f"<strong>Scale:</strong> <code>{r.scale_px_per_cm:.3f} px/cm</code> "
                f"(<code>{1.0 / r.scale_px_per_cm:.4f} cm/px</code>)<br>"
                f"<strong>Confidence:</strong> {f'{int(r.scale_confidence * 100)}%' if r.scale_confidence is not None else 'N/A'}"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.info("Not calibrated yet. Run ArUco calibration or apply a manual reference measurement.")

        cres = st.session_state.calib_result
        if cres is not None and cres.annotated_image is not None:
            st.image(cres.annotated_image, caption="ArUco detection output", width="stretch")
            if cres.success:
                st.write(f"- Detected marker IDs: `{cres.detected_marker_ids}`")
                st.write(f"- Perspective skew: `{cres.perspective_skew_deg}°`")
        else:
            sample_card_p = os.path.join("data", "calibration", "roomalign_calibration_card.png")
            if os.path.exists(sample_card_p):
                st.image(sample_card_p, caption="RoomAlign Calibration Card preview", width="stretch")

    _render_step_footer(3)


# =============================================================
# STEP 4 — OPTIMIZE LAYOUT
# =============================================================
elif active_step == 4:
    st.subheader("Step 4 — Optimize Layout")
    st.caption(
        f"Room: **{room.width:.0f} × {room.length:.0f} cm** · "
        f"Furniture: **{len(st.session_state.furniture_list)} item(s)** · "
        f"Mode: **{selected_mode_label}** · "
        f"Walkway ≥ **{c_walk} cm**, Door ≥ **{c_door} cm**, Gap ≥ **{c_furn} cm**"
    )

    if layouts_stale:
        st.warning("Your room, furniture, or clearance settings changed. Click **GENERATE LAYOUTS** to refresh.")

    if st.button("GENERATE LAYOUTS", type="primary", width="stretch", key="btn_generate_layouts"):
        if not st.session_state.furniture_list:
            st.error("Add at least one furniture item in Step 2 before generating layouts.")
        else:
            optimizer = LayoutOptimizer(
                min_walkway_cm=float(c_walk),
                min_door_clearance_cm=float(c_door),
                min_furniture_clearance_cm=float(c_furn),
            )
            with st.spinner("Generating and evaluating layouts..."):
                top_3, rejected = optimizer.optimize_layouts(
                    room,
                    st.session_state.furniture_list,
                    mode=current_mode,
                    min_walkway_cm=float(c_walk),
                    min_door_clearance_cm=float(c_door),
                    min_furniture_clearance_cm=float(c_furn),
                )
            st.session_state.top_layouts = top_3
            st.session_state.rejected_layouts = rejected
            st.session_state.selected_layout_idx = 0
            st.session_state.last_opt_sig = current_sig
            if top_3:
                st.success(f"Generated {len(top_3)} layout option(s).")
            else:
                st.warning("No feasible layout found. Try reducing clearance sliders or removing an item.")

    if st.session_state.top_layouts:
        st.markdown("#### Layout Options")
        cols = st.columns(len(st.session_state.top_layouts))
        for idx, (col, lay) in enumerate(zip(cols, st.session_state.top_layouts)):
            is_sel = (idx == min(st.session_state.selected_layout_idx, len(st.session_state.top_layouts) - 1))
            card_cls = "ra-card-selected" if is_sel else "ra-card"
            pill_cls = "ra-pill-ok" if lay.is_feasible else "ra-pill-err"
            pill_txt = "Feasible" if lay.is_feasible else "Has Violations"
            with col:
                st.markdown(f"""
                <div class="{card_cls}">
                    <span class="ra-pill {pill_cls}">{pill_txt}</span>
                    <div style="font-weight:700; font-size:1rem; color:#F8FAFC; margin:8px 0 4px 0;">{lay.name}</div>
                    <div style="font-size:1.7rem; font-weight:700; color:#38BDF8; font-family:'JetBrains Mono',monospace;">
                        {lay.score}<span style="font-size:0.9rem; color:#64748B;">/100</span>
                    </div>
                    <div style="font-size:0.82rem; color:#94A3B8; margin-top:4px;">
                        Corridor: {int(lay.metrics.get('min_corridor_cm', 0))} cm · Floor used: {lay.metrics.get('occupancy_pct', 0)}%
                    </div>
                </div>
                """, unsafe_allow_html=True)
                if st.button(f"Select {lay.layout_id.replace('_', ' ').title()}", key=f"btn_pick_lay_{idx}", width="stretch"):
                    st.session_state.selected_layout_idx = idx
                    st.rerun()

        sel_idx = min(st.session_state.selected_layout_idx, len(st.session_state.top_layouts) - 1)
        active_layout = st.session_state.top_layouts[sel_idx]
        render_xai_explanation(active_layout, st.session_state.rejected_layouts)
    else:
        st.info("Click **GENERATE LAYOUTS** above to compute three distinct furniture arrangements.")

    _render_step_footer(4)


# =============================================================
# STEP 5 — VIEW RESULTS
# =============================================================
elif active_step == 5:
    st.subheader("Step 5 — View Results")

    if not st.session_state.top_layouts:
        st.info("No layouts generated yet. Go to **Step 4 — Optimize Layout** and click **GENERATE LAYOUTS**.")
    else:
        if layouts_stale:
            st.warning("Inputs changed since these layouts were generated. Re-run **GENERATE LAYOUTS** in Step 4 for updated results.")

        layout_names = [f"{lay.name} ({lay.score}/100)" for lay in st.session_state.top_layouts]
        sel_idx = min(st.session_state.selected_layout_idx, len(st.session_state.top_layouts) - 1)
        c_sel, c_view = st.columns([1.4, 1.0])
        with c_sel:
            chosen = st.selectbox("Active layout", list(range(len(layout_names))), index=sel_idx, format_func=lambda i: layout_names[i], key="results_lay_sel")
            st.session_state.selected_layout_idx = chosen
        with c_view:
            viz_mode = st.radio("View mode", ["2D Floor Plan", "3D Room View", "Photo Overlay"], horizontal=True, key="results_viz_mode")

        active_layout = st.session_state.top_layouts[chosen]
        render_metrics_panel(active_layout)

        if viz_mode == "2D Floor Plan":
            fig2d = create_floorplan_figure(room, active_layout, door_clearance_cm=float(c_door))
            st.plotly_chart(fig2d, width="stretch")
        elif viz_mode == "3D Room View":
            fig3d = create_3d_room_figure(room, active_layout)
            st.plotly_chart(fig3d, width="stretch")
        else:
            if st.session_state.room_image is not None:
                ov = create_perspective_overlay(st.session_state.room_image, room, active_layout, input_is_bgr=False)
                st.image(ov, caption="Approximate floor perspective overlay", width="stretch")
            else:
                st.info("Upload a room photo in Step 1 to view the overlay.")

        # Collisions, door clearance, and walking path summary
        if active_layout.is_feasible:
            st.success(
                f"Feasible layout: 0 collisions, door clearance unobstructed ({c_door} cm zone), "
                f"minimum corridor {active_layout.metrics.get('min_corridor_cm', 0):.1f} cm."
            )
        else:
            st.error("Violations found: " + "; ".join(active_layout.violations))

        st.markdown("#### Furniture Positions")
        render_furniture_positions_table(active_layout.placements)

        st.markdown("#### Compare All Layouts")
        render_layout_comparison_table(st.session_state.top_layouts)

    _render_step_footer(5)


# =============================================================
# STEP 6 — WHAT-IF ANALYSIS
# =============================================================
elif active_step == 6:
    st.subheader("Step 6 — What-If Analysis")
    st.caption("Test adding or removing furniture and changing walkway requirements without modifying your main catalog.")

    col_wi_l, col_wi_r = st.columns([1.0, 1.2], gap="large")

    with col_wi_l:
        current_names = [f"{f.name} ({f.id})" for f in st.session_state.furniture_list]
        id_by_label = {f"{f.name} ({f.id})": f.id for f in st.session_state.furniture_list}

        remove_labels = st.multiselect("Temporarily remove items", options=current_names, key="wi_remove_sel")
        add_preset = st.selectbox(
            "Temporarily add a preset item",
            ["None"] + list(FURNITURE_PRESETS.keys()),
            key="wi_add_sel",
        )
        wi_walkway = st.slider("Required minimum walkway (cm)", 50, 120, max(c_walk, 85), key="wi_walk_slider")

        if st.button("RECALCULATE WHAT-IF", type="primary", width="stretch", key="btn_run_whatif"):
            removed_ids = {id_by_label[lbl] for lbl in remove_labels}
            test_furn = [copy.deepcopy(f) for f in st.session_state.furniture_list if f.id not in removed_ids]
            if add_preset != "None":
                p = FURNITURE_PRESETS[add_preset]
                test_furn.append(Furniture(
                    id=_new_uid("wi"),
                    name=add_preset,
                    width=float(p["width"]),
                    depth=float(p["depth"]),
                    height=float(p["height"]),
                    category=p["category"],
                    color=p["color"],
                    wall_preference=bool(p["wall_preference"]),
                    clearance_front=float(p.get("clearance_front", 40.0)),
                    confidence=None,
                    source="preset",
                ))

            if not test_furn:
                st.error("At least one furniture item must remain in the What-If scenario.")
            else:
                opt = LayoutOptimizer(
                    min_walkway_cm=float(wi_walkway),
                    min_door_clearance_cm=float(c_door),
                    min_furniture_clearance_cm=float(c_furn),
                )
                with st.spinner("Recalculating What-If layout..."):
                    wi_top, wi_rej = opt.optimize_layouts(
                        room,
                        test_furn,
                        mode=current_mode,
                        seed=99,
                        min_walkway_cm=float(wi_walkway),
                        min_door_clearance_cm=float(c_door),
                        min_furniture_clearance_cm=float(c_furn),
                    )
                st.session_state.what_if_layout = wi_top[0] if wi_top else None
                st.session_state.what_if_rejected = wi_rej
                st.session_state.what_if_summary = (
                    f"{len(test_furn)} item(s) · walkway ≥ {wi_walkway} cm · "
                    f"removed {len(removed_ids)} · added {add_preset}"
                )
                if wi_top:
                    st.success("What-If scenario recalculated.")
                else:
                    st.warning("No feasible layout found for this What-If scenario.")

    with col_wi_r:
        st.markdown("#### Updated What-If Result")
        wi_lay = st.session_state.what_if_layout
        if wi_lay is not None:
            st.caption(st.session_state.what_if_summary)
            wi_view = st.radio("Preview mode", ["2D Floor Plan", "3D Room View"], horizontal=True, key="wi_viz_mode")
            if wi_view == "2D Floor Plan":
                st.plotly_chart(create_floorplan_figure(room, wi_lay, door_clearance_cm=float(c_door)), width="stretch")
            else:
                st.plotly_chart(create_3d_room_figure(room, wi_lay), width="stretch")
            render_metrics_panel(wi_lay)

            # Quick comparison vs main layout
            if st.session_state.top_layouts:
                base_lay = st.session_state.top_layouts[min(st.session_state.selected_layout_idx, len(st.session_state.top_layouts) - 1)]
                delta_score = round(wi_lay.score - base_lay.score, 1)
                delta_corr = round(wi_lay.metrics.get("min_corridor_cm", 0) - base_lay.metrics.get("min_corridor_cm", 0), 1)
                st.info(
                    f"vs. current layout (**{base_lay.name}**): "
                    f"Score **{delta_score:+.1f}**, Min Corridor **{delta_corr:+.1f} cm**."
                )

            render_xai_explanation(wi_lay, st.session_state.what_if_rejected)
        else:
            st.info("Choose your changes on the left and click **RECALCULATE WHAT-IF**.")

    _render_step_footer(6)


st.markdown(
    "<div class='ra-footer'>RoomAlign AI · OpenCV · Streamlit · NumPy · Shapely · Plotly</div>",
    unsafe_allow_html=True,
)
