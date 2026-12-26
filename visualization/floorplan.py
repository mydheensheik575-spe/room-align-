"""
RoomAlign AI - 2D Floor Plan Visualization Engine
Renders high-definition interactive 2D floor plans using Plotly,
with room boundaries, doors, windows, clearance zones, walking paths,
and dimension annotations.
"""

from typing import List, Tuple, Optional
import math
import plotly.graph_objects as go
from core.spatial_model import Room, Furniture, LayoutEvaluation, Door, Window
from utils.geometry_utils import rotated_rectangle_vertices


def create_floorplan_figure(room: Room, layout: LayoutEvaluation,
                            show_clearance: bool = True,
                            show_walking_path: bool = True,
                            door_clearance_cm: float = 90.0) -> go.Figure:
    """
    Builds an interactive Plotly 2D floor plan for the specified layout.
    """
    fig = go.Figure()

    # 1. Floor background
    fig.add_shape(
        type="rect",
        x0=0, y0=0, x1=room.width, y1=room.length,
        fillcolor="rgba(30, 41, 59, 0.4)",  # slate-800 translucent
        line=dict(color="#94A3B8", width=3),  # room wall boundary
        layer="below"
    )

    # 2. Door clearance zones and Door swing
    for door in room.doors:
        d_start, d_end = door.get_door_segment(room.width, room.length)
        
        # Door opening marker
        fig.add_trace(go.Scatter(
            x=[d_start[0], d_end[0]],
            y=[d_start[1], d_end[1]],
            mode="lines+text",
            line=dict(color="#10B981", width=8),
            text=["", f"DOOR ({int(door.width)}cm)"],
            textposition="bottom center",
            textfont=dict(color="#10B981", size=11, family="Arial Black"),
            name="Entrance Door",
            hoverinfo="text"
        ))

        # Clearance zone
        if show_clearance:
            czone = door.get_clearance_zone(room.width, room.length, depth=door_clearance_cm)
            cx = [p[0] for p in czone] + [czone[0][0]]
            cy = [p[1] for p in czone] + [czone[0][1]]
            fig.add_trace(go.Scatter(
                x=cx, y=cy,
                fill="toself",
                fillcolor="rgba(239, 68, 68, 0.15)",  # soft red warning
                line=dict(color="#EF4444", width=1.5, dash="dash"),
                name="Door Clearance Zone",
                hoverinfo="text",
                hovertext="Door Swing Zone (Must remain unblocked)"
            ))

    # 3. Windows and Natural Light zones
    for win in room.windows:
        w_start, w_end = win.get_window_segment(room.width, room.length)
        fig.add_trace(go.Scatter(
            x=[w_start[0], w_end[0]],
            y=[w_start[1], w_end[1]],
            mode="lines+text",
            line=dict(color="#38BDF8", width=8),
            text=["", f"WINDOW ({int(win.width)}cm)"],
            textposition="top center",
            textfont=dict(color="#38BDF8", size=11, family="Arial Black"),
            name="Window",
            hoverinfo="text"
        ))

        if show_clearance:
            lzone = win.get_light_zone(room.width, room.length, depth=50.0)
            lx = [p[0] for p in lzone] + [lzone[0][0]]
            ly = [p[1] for p in lzone] + [lzone[0][1]]
            fig.add_trace(go.Scatter(
                x=lx, y=ly,
                fill="toself",
                fillcolor="rgba(56, 189, 248, 0.12)",
                line=dict(color="#38BDF8", width=1.5, dash="dot"),
                name="Window Light Zone",
                hoverinfo="text",
                hovertext="Natural Daylight Zone"
            ))

    # 4. Walking paths
    if show_walking_path and layout.walking_path:
        wx = [p[0] for p in layout.walking_path]
        wy = [p[1] for p in layout.walking_path]
        fig.add_trace(go.Scatter(
            x=wx, y=wy,
            mode="markers+lines",
            marker=dict(size=6, color="#06B6D4"),
            line=dict(color="#06B6D4", width=3, dash="dot"),
            name="Walking Corridor",
            hoverinfo="text",
            hovertext=[f"Walking path (Corridor: >{layout.metrics.get('min_corridor_cm', 70)} cm)" for _ in wx]
        ))

    # 4b. Existing fixed room obstacles
    for obs in getattr(room, "obstacles", []) or []:
        opoly = obs.footprint()
        ox = [p[0] for p in opoly] + [opoly[0][0]]
        oy = [p[1] for p in opoly] + [opoly[0][1]]
        fig.add_trace(go.Scatter(
            x=ox, y=oy,
            fill="toself",
            fillcolor="rgba(239, 68, 68, 0.35)",
            line=dict(color="#F87171", width=2, dash="dash"),
            name=f"Obstacle: {obs.name}",
            hoverinfo="text",
            hovertext=f"<b>Obstacle: {obs.name}</b><br>{int(obs.width)} x {int(obs.depth)} cm (Fixed)"
        ))
        fig.add_trace(go.Scatter(
            x=[obs.x], y=[obs.y],
            mode="text",
            text=[f"<b>OBS</b><br>{obs.name}"],
            textposition="middle center",
            textfont=dict(color="#FECACA", size=10, family="Arial"),
            showlegend=False,
            hoverinfo="skip"
        ))

    # 5. Furniture Placements
    for f in layout.placements:
        poly = f.footprint()
        fx = [p[0] for p in poly] + [poly[0][0]]
        fy = [p[1] for p in poly] + [poly[0][1]]

        # Front clearance zone (e.g. legroom or desk chair)
        if show_clearance:
            fczone = f.front_clearance_polygon()
            fcx = [p[0] for p in fczone] + [fczone[0][0]]
            fcy = [p[1] for p in fczone] + [fczone[0][1]]
            fig.add_trace(go.Scatter(
                x=fcx, y=fcy,
                fill="toself",
                fillcolor="rgba(245, 158, 11, 0.12)",  # amber tint
                line=dict(color="#F59E0B", width=1, dash="dot"),
                showlegend=False,
                hoverinfo="skip"
            ))

        # Furniture body
        fig.add_trace(go.Scatter(
            x=fx, y=fy,
            fill="toself",
            fillcolor=f.color,
            line=dict(color="#FFFFFF", width=2),
            name=f.name,
            hoverinfo="text",
            hovertext=(f"<b>{f.name}</b><br>"
                       f"Dimensions: {int(f.width)} x {int(f.depth)} x {int(f.height)} cm<br>"
                       f"Position: ({int(f.x)}, {int(f.y)}) cm<br>"
                       f"Rotation: {int(f.rotation)}°")
        ))

        # Center label and orientation arrow
        rad = math.radians(f.rotation)
        arrow_dx = -math.sin(rad) * (f.depth * 0.3)
        arrow_dy = math.cos(rad) * (f.depth * 0.3)
        
        # Label in center
        fig.add_trace(go.Scatter(
            x=[f.x], y=[f.y],
            mode="text",
            text=[f"<b>{f.name}</b><br>{int(f.width)}x{int(f.depth)}"],
            textposition="middle center",
            textfont=dict(color="#FFFFFF", size=11, family="Arial"),
            showlegend=False,
            hoverinfo="skip"
        ))

    # Layout styling
    fig.update_layout(
        title=dict(
            text=f"<b>{layout.name}</b> (Score: {layout.score}/100)",
            x=0.5,
            font=dict(size=18, color="#F8FAFC", family="Arial")
        ),
        paper_bgcolor="#0F172A",  # dark navy
        plot_bgcolor="#1E293B",
        xaxis=dict(
            title="Room Width (cm)",
            range=[-25, room.width + 25],
            gridcolor="#334155",
            zerolinecolor="#475569",
            color="#94A3B8"
        ),
        yaxis=dict(
            title="Room Length (cm)",
            range=[-30, room.length + 30],
            gridcolor="#334155",
            zerolinecolor="#475569",
            color="#94A3B8",
            scaleanchor="x",
            scaleratio=1
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.16,
            xanchor="center",
            x=0.5,
            font=dict(color="#CBD5E1", size=11),
            bgcolor="rgba(15, 23, 42, 0.85)"
        ),
        margin=dict(l=45, r=40, t=60, b=115),
        height=640
    )

    return fig
