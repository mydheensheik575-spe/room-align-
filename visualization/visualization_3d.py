"""
RoomAlign AI - Interactive 3D Spatial Visualizer
Renders an interactive 3D digital twin of the room, walls, doors, windows,
and extruded physical 3D furniture models using Plotly 3D Mesh geometries.
"""

import math
from typing import List, Tuple
import plotly.graph_objects as go
from core.spatial_model import Room, Furniture, LayoutEvaluation
from utils.geometry_utils import rotated_rectangle_vertices


def _create_box_mesh(cx: float, cy: float, cz: float,
                     width: float, depth: float, height: float,
                     rotation_deg: float, color: str, name: str) -> go.Mesh3d:
    """Creates a 3D extruded rectangular cuboid mesh."""
    # 4 bottom corners
    corners_2d = rotated_rectangle_vertices(cx, cy, width, depth, rotation_deg)
    
    # 8 3D vertices (0-3 bottom, 4-7 top)
    x = [p[0] for p in corners_2d] + [p[0] for p in corners_2d]
    y = [p[1] for p in corners_2d] + [p[1] for p in corners_2d]
    z = [cz] * 4 + [cz + height] * 4

    # 12 triangular faces of cuboid
    i = [0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3]
    j = [1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4]
    k = [2, 3, 6, 7, 5, 4, 6, 5, 7, 6, 4, 7]

    return go.Mesh3d(
        x=x, y=y, z=z,
        i=i, j=j, k=k,
        color=color,
        opacity=0.92,
        name=name,
        flatshading=True,
        lighting=dict(ambient=0.6, diffuse=0.8, specular=0.2),
        hoverinfo="text",
        hovertext=f"<b>{name}</b><br>{int(width)}x{int(depth)}x{int(height)} cm"
    )


def create_3d_room_figure(room: Room, layout: LayoutEvaluation) -> go.Figure:
    """Constructs the complete 3D interactive room visualization."""
    fig = go.Figure()

    # 1. Floor Plane (z = 0)
    fig.add_trace(go.Mesh3d(
        x=[0, room.width, room.width, 0],
        y=[0, 0, room.length, room.length],
        z=[0, 0, 0, 0],
        i=[0, 0], j=[1, 2], k=[2, 3],
        color="#334155",  # dark slate wood/tile
        opacity=0.95,
        name="Floor",
        hoverinfo="skip"
    ))

    # 2. Semi-transparent Wall outlines for spatial containment
    wall_h = room.height
    wall_color = "rgba(148, 163, 184, 0.25)"
    wall_lines_x = [0, room.width, room.width, 0, 0, 0, room.width, room.width, 0, 0,
                    0, 0, room.width, room.width, room.width, room.width, 0, 0]
    wall_lines_y = [0, 0, room.length, room.length, 0, 0, 0, room.length, room.length, 0,
                    0, 0, 0, 0, room.length, room.length, room.length, room.length]
    wall_lines_z = [0, 0, 0, 0, 0, wall_h, wall_h, wall_h, wall_h, wall_h,
                    0, wall_h, 0, wall_h, 0, wall_h, 0, wall_h]

    fig.add_trace(go.Scatter3d(
        x=wall_lines_x, y=wall_lines_y, z=wall_lines_z,
        mode="lines",
        line=dict(color="#64748B", width=4),
        name="Room Perimeter Walls",
        hoverinfo="skip"
    ))

    # 3. Door Opening in 3D
    for door in room.doors:
        d_start, d_end = door.get_door_segment(room.width, room.length)
        fig.add_trace(go.Scatter3d(
            x=[d_start[0], d_end[0]],
            y=[d_start[1], d_end[1]],
            z=[0, 0],
            mode="lines",
            line=dict(color="#10B981", width=12),
            name="Door Entry (Ground)",
            hovertext=f"Entrance: {int(door.width)} cm"
        ))

    # 4. Window Openings in 3D
    for win in room.windows:
        w_start, w_end = win.get_window_segment(room.width, room.length)
        # 3D window frame floating at sill_height
        sill = win.sill_height
        w_top = sill + win.height
        fig.add_trace(go.Scatter3d(
            x=[w_start[0], w_end[0], w_end[0], w_start[0], w_start[0]],
            y=[w_start[1], w_end[1], w_end[1], w_start[1], w_start[1]],
            z=[sill, sill, w_top, w_top, sill],
            mode="lines",
            line=dict(color="#38BDF8", width=8),
            name="Window Opening"
        ))

    # 4b. Existing Fixed Room Obstacles
    for obs in getattr(room, "obstacles", []) or []:
        fig.add_trace(_create_box_mesh(
            cx=obs.x, cy=obs.y, cz=0.0,
            width=obs.width, depth=obs.depth, height=obs.height,
            rotation_deg=obs.rotation,
            color="#DC2626",
            name=f"Obstacle: {obs.name}"
        ))

    # 5. Extruded 3D Furniture Items
    for f in layout.placements:
        mesh = _create_box_mesh(
            cx=f.x, cy=f.y, cz=0.0,
            width=f.width, depth=f.depth, height=f.height,
            rotation_deg=f.rotation,
            color=f.color,
            name=f.name
        )
        fig.add_trace(mesh)

    # 6. Elevated 3D Walking Path
    if layout.walking_path:
        wx = [p[0] for p in layout.walking_path]
        wy = [p[1] for p in layout.walking_path]
        wz = [5.0] * len(wx)  # slightly above floor
        fig.add_trace(go.Scatter3d(
            x=wx, y=wy, z=wz,
            mode="lines+markers",
            line=dict(color="#06B6D4", width=6),
            marker=dict(size=4, color="#06B6D4"),
            name="Walking Corridor"
        ))

    fig.update_layout(
        title=dict(
            text=f"<b>3D Spatial Model: {layout.name}</b>",
            x=0.5,
            font=dict(color="#F8FAFC", size=18)
        ),
        paper_bgcolor="#0F172A",
        scene=dict(
            xaxis=dict(title="Width (cm)", backgroundcolor="#1E293B", gridcolor="#334155", color="#94A3B8"),
            yaxis=dict(title="Length (cm)", backgroundcolor="#1E293B", gridcolor="#334155", color="#94A3B8"),
            zaxis=dict(title="Height (cm)", range=[0, room.height + 20], backgroundcolor="#1E293B", gridcolor="#334155", color="#94A3B8"),
            camera=dict(
                eye=dict(x=1.35, y=-1.5, z=1.2),
                center=dict(x=0, y=0, z=-0.2)
            ),
            aspectratio=dict(x=1.0, y=room.length / room.width, z=room.height / room.width)
        ),
        legend=dict(
            font=dict(color="#E2E8F0"),
            bgcolor="rgba(15, 23, 42, 0.8)",
            orientation="h",
            y=-0.1
        ),
        margin=dict(l=0, r=0, t=40, b=40),
        height=620
    )

    return fig
