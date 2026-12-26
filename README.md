# RoomAlign AI

### **Vision-Based Intelligent Furniture Spatial Alignment & Layout Optimization**

> *"See the Room. Understand the Space. Optimize the Layout."*

---

## 📌 Executive Summary

**RoomAlign AI** is **NOT** a cosmetic room-decorating app. It is an engineering-grade Computer Vision and Spatial Reasoning system that solves a fundamental physical problem:

> **"Given a physical room and a set of furniture pieces, what is the best physically feasible layout that respects collisions, door swings, window illumination, and human walking paths?"**

By fusing **real-world scale calibration (OpenCV ArUco markers)**, **contour segmentation**, **Separating Axis Theorem (SAT) collision checking**, **8-connected grid A* pathfinding**, and **multi-criteria constraint optimization**, RoomAlign AI generates collision-free, ergonomically validated layouts with plain-English **Explainable AI (XAI)** justifications.

---

## 🌟 Key Differentiators (USP)

1. **Physical Reference Calibration**: Employs an authentic printable **RoomAlign Calibration Card** (`DICT_4X4_50` ArUco markers 0, 1, 2, 3) to compute perspective homography and true pixel-to-centimeter scale.
2. **Deterministic Collision Detection**: Uses 2D Separating Axis Theorem (SAT) and Sutherland-Hodgman polygon clipping rather than bounding box estimates.
3. **Architectural Zone Enforcement**: Preserves door swing zones (>90 cm entry clearance) and window natural daylight zones (>sill height).
4. **Grid A\* Walkability & Bottleneck Detection**: Calculates continuous walking corridors from the entrance door to every furniture item, detecting corridor pinch points.
5. **Multi-Profile Layouts**: Concurrently generates distinct arrangements:
   - **Layout A — Balanced Optimal** (highest composite score)
   - **Layout B — Open Floor & Airflow** (maximizes central open circulation area)
   - **Layout C — Accessibility Focused** (wide corridors >95 cm for wheelchairs and walkers)
6. **Explainable AI (XAI)**: Explicitly explains *why* the winning layout was selected, and *why* rejected candidate arrangements were disqualified (e.g. *"Sofa blocked door clearance zone by 38 cm"*).
7. **Interactive 2D & 3D Visualization**: Real-time Plotly 2D floor plans with clearance zones and walking routes + interactive 3D digital twins with extruded models.
8. **Dynamic "What-If" Reasoning**: Real-time recalculation when adding/removing furniture or adjusting corridor width thresholds.

---

## 🏗️ Architecture Pipeline

```mermaid
graph TD
    A[Room Video / Photograph] --> B[Room Analyzer: Floor, Wall, Door & Window Detection]
    C[Furniture Photos / Presets] --> D[Furniture Segmenter: Contours & Masks]
    E[RoomAlign Calibration Card: ArUco DICT_4X4_50] --> F[Card Calibrator: Homography & Scale px/cm]
    
    B --> G[Spatial Room Model: Physical cm Coordinates]
    D --> H[Calibrated Furniture Footprints]
    F --> G
    F --> H
    
    G --> I[Spatial Layout Optimizer]
    H --> I
    
    I --> J[SAT Collision Engine: Zero Overlap Guarantee]
    I --> K[Door & Window Constraint Engine]
    I --> L[Grid A* Pathfinding: Corridor Clearance]
    
    J --> M[Multi-Criteria Objective Scorer]
    K --> M
    L --> M
    
    M --> N[Top 3 Viable Layouts: A, B, C]
    M --> O[Explainable AI XAI Diagnostics]
    
    N --> P[Interactive 2D Floor Plan Plotly]
    N --> Q[3D Digital Twin Mesh Model]
    N --> R[Perspective Camera Overlay]
```

---

## 📐 RoomAlign Calibration Card

Scale estimation cannot be fabricated from a single uncalibrated 2D photo. RoomAlign AI utilizes a standard printable A4 reference card:

* **ArUco Marker Dictionary**: `DICT_4X4_50`
* **Marker IDs**:
  - `ID 0`: Top-Left Corner
  - `ID 1`: Top-Right Corner (14.0 cm horizontal offset)
  - `ID 2`: Bottom-Left Corner (19.0 cm vertical offset)
  - `ID 3`: Bottom-Right Corner
* **15 cm Reference Scale**: Visual graduation ticks for manual scale verification.
* **OpenCV Detection**: Sub-pixel corner refinement (`CORNER_REFINE_SUBPIX`) + `cv2.getPerspectiveTransform` for homography rectification.

> 📥 *You can download the high-resolution printable card directly inside the web app or find it at `data/calibration/roomalign_calibration_card.png`.*

---

## 🧮 Mathematical Objective Function

Layouts are evaluated on a normalized 0–100 scale using configurable multi-criteria weights:

$$\text{Final Score} = w_{\text{walk}} \cdot S_{\text{walk}} + w_{\text{space}} \cdot S_{\text{space}} + w_{\text{access}} \cdot S_{\text{access}} + w_{\text{door}} \cdot S_{\text{door}} + w_{\text{light}} \cdot S_{\text{light}} + w_{\text{arr}} \cdot S_{\text{arr}}$$

Default weights:
* **Walkability ($w_{\text{walk}} = 0.30$)**: Based on A* reachability ratio and corridor bottleneck clearance.
* **Space Utilization ($w_{\text{space}} = 0.20$)**: Evaluates floor occupancy ratio (ideal residential target: 25%–42%).
* **Accessibility ($w_{\text{access}} = 0.20$)**: Scores adherence to minimum corridor standards (70 cm normal, 95 cm accessibility).
* **Door Clearance ($w_{\text{door}} = 0.15$)**: Hard penalty for any intrusion into the 90 cm door swing zone.
* **Natural Light ($w_{\text{light}} = 0.10$)**: Penalizes tall furniture positioned in front of windows.
* **Wall Arrangement ($w_{\text{arr}} = 0.05$)**: Ergonomic perimeter wall alignment preference for beds, wardrobes, and sofas.

> **Hard Physical Constraint**: Any furniture-furniture collision or room boundary overflow incurs a severe penalty and marks the layout as non-feasible.

---

## 📁 Repository Structure

```text
roomalign-ai/
│
├── app.py                     # Main Streamlit web application
├── requirements.txt           # Verified dependency versions
├── README.md                  # Complete architectural documentation
├── config.py                  # Clearance rules, scoring weights, catalog presets
│
├── core/
│   ├── calibration.py         # ArUco DICT_4X4_50 detection, homography & rectification
│   ├── scale_estimator.py     # Dual-mode scale engine (Card vs. Known Reference)
│   ├── room_analyzer.py       # CV edge detection, floor plane, door & window identification
│   ├── furniture_detector.py  # Object classification, dimension estimation & honest confidence
│   ├── segmentation.py        # Contour extraction and mask generation
│   ├── spatial_model.py       # Dataclasses: Room, Furniture, Door, Window, LayoutEvaluation
│   ├── collision.py           # SAT collision engine & clearance margin checks
│   ├── pathfinding.py         # 8-connected grid A* pathfinding & corridor measurement
│   ├── constraints.py         # Architectural constraint satisfaction & wall snapping
│   ├── optimizer.py           # Hybrid spatial candidate generator & multi-profile selector
│   └── scoring.py             # Multi-criteria scoring & Explainable AI (XAI) rationale
│
├── visualization/
│   ├── floorplan.py           # Interactive Plotly 2D floor plans with clearance zones
│   ├── visualization_3d.py    # Interactive 3D room digital twin with extruded furniture
│   └── overlay.py             # Perspective layout projection onto room photo
│
├── ui/
│   ├── styles.py              # Futuristic dark glassmorphic CSS styling
│   └── components.py          # Metric cards, pipeline stepper, XAI panels
│
├── utils/
│   ├── image_utils.py         # Card generator with authentic ArUco markers & ruler
│   ├── video_utils.py         # Video keyframe sampling & Laplacian blur detection
│   ├── geometry_utils.py      # SAT collision math, polygon rotation, Sutherland-Hodgman
│   └── demo_data_generator.py # Synthesizes demo rooms and furniture with calibration cards
│
└── tests/
    ├── test_calibration.py    # ArUco detection, homography, and scale unit tests
    ├── test_collision.py      # Collision, boundary violation, and door zone unit tests
    ├── test_pathfinding.py    # A* reachability and corridor clearance unit tests
    └── test_optimizer.py      # Multi-layout generation and scoring consistency unit tests
```

---

## 🚀 Quickstart Installation & Running

### Prerequisites
* Python 3.9, 3.10, or 3.11
* Pip package manager

### 1. Clone & Set Up Virtual Environment

```bash
# Clone the repository
git clone https://github.com/your-username/roomalign-ai.git
cd roomalign-ai

# Create virtual environment
python -m venv .venv

# Activate on Linux/macOS:
source .venv/bin/activate

# Activate on Windows:
.venv\Scripts\activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Unit Tests

Ensure all 11 core spatial and computer vision unit tests pass:

```bash
python -m unittest discover -s tests -v
```

### 4. Launch the Streamlit Application

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## 🎯 Hackathon Demo Walkthrough (1-Minute Script)

1. **Step 1 — Room Understanding**:
   - Open Tab 1. Select the benchmark "Living Room (4.0m × 5.0m)".
   - Click **ANALYZE PHYSICAL ROOM**. Show the detected floor boundary, south entrance door (92% confidence), and north window (88% confidence).
2. **Step 2 — Calibration & Scale Estimation**:
   - Open Tab 3. Highlight the printable **RoomAlign Calibration Card**.
   - Click **RUN ARUCO HOMOGRAPHY CALIBRATION** to demonstrate perspective homography extraction and real-world scale calculation (`px/cm`).
3. **Step 3 — Spatial Layout Optimization**:
   - Open Tab 4. Click **⚡ GENERATE OPTIMIZED LAYOUTS**.
   - Show the resulting **Layout A (94/100)**, **Layout B (88/100)**, and **Layout C (82/100)**.
   - Toggle between **2D Floor Plan** (with walking corridor and door swing zones) and **3D Interactive Digital Twin** (orbit in 3D).
4. **Step 4 — Explainable AI (XAI)**:
   - Scroll down to the XAI panel. Show the judges the explicit explanations:
     - *Why Layout A won*: 0 collisions, >90 cm door clearance, unobstructed north window, 84 cm walking corridor.
     - *Why rejected candidate layouts failed*: Sofa blocked door clearance zone by 38 cm, or corridor was pinched to 42 cm.
5. **Step 5 — Dynamic "What-If" Analysis**:
   - Open Tab 5. Select *"What if I add a new Bookshelf?"*
   - Click **RECALCULATE WHAT-IF LAYOUT** to show dynamic real-time spatial re-alignment!

---

## 🔬 Important Real-World Limitations

In accordance with responsible engineering and Computer Vision best practices:
1. **Monocular 2D to 3D**: A single 2D camera photograph cannot determine depth with mathematical perfection without a reference scale or depth sensor.
2. **Reference Scale Requirement**: Reliable pixel-to-real-world measurement requires a known physical reference (such as the RoomAlign Calibration Card).
3. **Perspective & Lighting**: Extreme perspective tilt or poor illumination affects marker detection and contour extraction.
4. **Accessibility Standards**: Corridors computed by the system are parametric optimization guides, not formal architectural building certifications.

---

## 🔮 Future Roadmap

* Full 3D neural surface reconstruction (Gaussian Splatting / NeRF)
* Apple ARKit / LiDAR sensor streaming integration
* Multi-room topological floor plan optimization
* Direct 3D glTF / Blender export
* Reinforcement learning (PPO) agent for interactive furniture repositioning

---

## 📜 License
MIT License. Built for university hackathons and computer vision spatial reasoning research.
#   r o o m - a l i g n -  
 