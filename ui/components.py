"""
RoomAlign AI - Reusable Streamlit UI Components
Clean, compact components for the 6-step beginner-friendly workflow.
"""

from typing import Dict, List, Optional
import streamlit as st
from core.spatial_model import Furniture, LayoutEvaluation


WORKFLOW_STEPS = [
    "1. Room Input",
    "2. Furniture",
    "3. Calibration",
    "4. Optimize",
    "5. View Results",
    "6. What-If",
]


def render_header(active_scale_text: str = "Scale: Not calibrated"):
    """Renders a compact application header."""
    st.markdown(f"""
    <div class="ra-header">
        <div>
            <p class="ra-title">RoomAlign <span>AI</span></p>
            <p class="ra-subtitle">Smart furniture alignment & layout optimization in 6 simple steps.</p>
        </div>
        <div>
            <span class="ra-pill ra-pill-info">{active_scale_text}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_pipeline_stepper(current_step: int = 1):
    """Renders the compact 6-step workflow progress strip."""
    cols = st.columns(len(WORKFLOW_STEPS))
    for idx, (col, label) in enumerate(zip(cols, WORKFLOW_STEPS)):
        step_num = idx + 1
        with col:
            if step_num < current_step:
                style = "background:#10251F; border:1px solid #10B98166; color:#34D399;"
                prefix = "✓ "
            elif step_num == current_step:
                style = "background:#0F2942; border:1px solid #0EA5E9; color:#38BDF8; font-weight:700;"
                prefix = ""
            else:
                style = "background:#111A2E; border:1px solid #1E293B; color:#64748B;"
                prefix = ""
            st.markdown(
                f"<div style='text-align:center; padding:6px 4px; border-radius:7px; font-size:0.78rem; {style}'>"
                f"{prefix}{label}</div>",
                unsafe_allow_html=True
            )


def render_confidence_badges(scores: Dict[str, Optional[float]],
                             sources: Optional[Dict[str, str]] = None):
    """
    Renders honest confidence/source chips.
    Displays 'N/A' when a score is None instead of fabricating a percentage.
    """
    cols = st.columns(len(scores))
    source_labels = sources or {}
    for col, (label, conf) in zip(cols, scores.items()):
        src = source_labels.get(label, "")
        if conf is None:
            border = "#334155"
            val_color = "#CBD5E1"
            display = "N/A"
        else:
            pct = int(conf * 100) if conf <= 1.0 else int(conf)
            val_color = "#34D399" if pct >= 85 else ("#FBBF24" if pct >= 70 else "#F87171")
            border = val_color + "66"
            display = f"{pct}%"
        src_html = (
            f"<div style='font-size:0.7rem; color:#94A3B8; margin-top:2px;'>{src}</div>"
            if src else ""
        )
        with col:
            st.markdown(f"""
            <div style="background:#131C31; border:1px solid {border}; border-radius:8px; padding:8px; text-align:center; margin-top:8px;">
                <div style="font-size:0.68rem; color:#94A3B8; text-transform:uppercase; font-weight:600;">{label}</div>
                <div style="font-size:1.1rem; font-weight:700; color:{val_color}; font-family:'JetBrains Mono',monospace;">{display}</div>
                {src_html}
            </div>
            """, unsafe_allow_html=True)


def render_metrics_panel(layout: LayoutEvaluation):
    """Renders 4 clean, high-signal layout metrics."""
    m = layout.metrics
    c1, c2, c3, c4 = st.columns(4)
    items = [
        (c1, "Score", f"{layout.score}/100", "#0EA5E9"),
        (c2, "Floor Used", f"{m.get('occupancy_pct', 0)}%", "#3B82F6"),
        (c3, "Door Clearance", f"{m.get('door_clearance', 0)}/100", "#10B981"),
        (c4, "Min Corridor", f"{int(m.get('min_corridor_cm', 0))} cm", "#A78BFA"),
    ]
    for col, label, val, accent in items:
        with col:
            st.markdown(f"""
            <div class="ra-metric" style="border-top-color:{accent};">
                <div class="ra-metric-label">{label}</div>
                <div class="ra-metric-val">{val}</div>
            </div>
            """, unsafe_allow_html=True)


def render_xai_explanation(layout: LayoutEvaluation, rejected_layouts: List[LayoutEvaluation]):
    """Renders concise, strictly real explanations for selected and rejected candidates."""
    col_pass, col_fail = st.columns(2)

    with col_pass:
        st.markdown(f"""
        <div class="ra-card" style="border-left:3px solid #10B981;">
            <div style="font-weight:600; color:#34D399; margin-bottom:6px;">Why {layout.name}</div>
        """, unsafe_allow_html=True)
        if layout.reasons_chosen:
            for reason in layout.reasons_chosen:
                st.markdown(f"<div class='reason-pass'>✓ {reason}</div>", unsafe_allow_html=True)
        elif layout.violations:
            for v in layout.violations:
                st.markdown(f"<div class='reason-fail'>✗ {v}</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div style='color:#94A3B8; font-size:0.86rem;'>No explanation available.</div>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_fail:
        st.markdown("""
        <div class="ra-card" style="border-left:3px solid #EF4444;">
            <div style="font-weight:600; color:#F87171; margin-bottom:6px;">Rejected Candidates</div>
        """, unsafe_allow_html=True)
        shown = 0
        if rejected_layouts:
            for rej in rejected_layouts[:3]:
                for fail_reason in rej.reasons_rejected[:2]:
                    st.markdown(f"<div class='reason-fail'>✗ {fail_reason}</div>", unsafe_allow_html=True)
                    shown += 1
        if shown == 0:
            st.markdown(
                "<div style='color:#94A3B8; font-size:0.86rem;'>"
                "No candidate layouts were rejected during this run."
                "</div>",
                unsafe_allow_html=True
            )
        st.markdown("</div>", unsafe_allow_html=True)


def render_layout_comparison_table(layouts: List[LayoutEvaluation]):
    """Displays a simple side-by-side comparison table for generated layouts."""
    if not layouts:
        return
    rows = []
    for lay in layouts:
        m = lay.metrics
        rows.append({
            "Layout": lay.name,
            "Feasible": "Yes" if lay.is_feasible else "No",
            "Score": lay.score,
            "Floor Used (%)": m.get("occupancy_pct", 0.0),
            "Open Center": m.get("open_center", 0.0),
            "Min Corridor (cm)": m.get("min_corridor_cm", 0.0),
            "Door Score": m.get("door_clearance", 0.0),
            "Light Score": m.get("natural_light", 0.0),
        })
    st.dataframe(rows, width="stretch", hide_index=True)


def render_furniture_positions_table(placements: List[Furniture]):
    """Displays exact placed furniture coordinates and dimensions."""
    if not placements:
        st.info("No placed furniture items.")
        return
    rows = []
    for f in placements:
        rows.append({
            "Item": f.name,
            "Size W×D×H (cm)": f"{f.width:.0f} × {f.depth:.0f} × {f.height:.0f}",
            "Center X (cm)": round(f.x, 1),
            "Center Y (cm)": round(f.y, 1),
            "Rotation (°)": int(f.rotation),
            "Source": f.source.replace("_", " ").title(),
        })
    st.dataframe(rows, width="stretch", hide_index=True)
