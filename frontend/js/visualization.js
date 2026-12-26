/**
 * Step 5 — Interactive 2D Floor Plan (Plotly.js), Basic 3D Viewer (Three.js),
 * Perspective Photo Overlay, Positions Table, and Layout Comparison Table.
 */

import { apiPostJson } from "./api.js";

let threeState = null;

function disposeThree() {
  if (!threeState) return;
  cancelAnimationFrame(threeState.rafId);
  window.removeEventListener("resize", threeState.onResize);
  threeState.renderer.dispose();
  threeState.host.innerHTML = "";
  threeState = null;
}

async function renderThreeScene(sceneData) {
  const host = document.getElementById("threeCanvasHost");
  disposeThree();

  let THREE;
  let OrbitControls;
  try {
    THREE = await import("three");
    ({ OrbitControls } = await import("three/addons/controls/OrbitControls.js"));
  } catch (err) {
    host.innerHTML = `<div class="preview-empty">Three.js could not load (check internet connection): ${err.message}</div>`;
    return;
  }

  const width = host.clientWidth || 720;
  const height = host.clientHeight || 440;
  const rw = sceneData.room.width;
  const rl = sceneData.room.length;
  const rh = sceneData.room.height;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color("#0b1325");

  const camera = new THREE.PerspectiveCamera(45, width / height, 1, 5000);
  camera.position.set(rw * 1.15, Math.max(rw, rl) * 0.85, rl * 1.25);

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setSize(width, height);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  host.innerHTML = "";
  host.appendChild(renderer.domElement);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.target.set(0, rh * 0.2, 0);
  controls.update();

  // Simple lighting (non-photorealistic engineering view)
  scene.add(new THREE.AmbientLight(0xffffff, 0.72));
  const dir = new THREE.DirectionalLight(0xffffff, 0.65);
  dir.position.set(rw, rh * 2.5, rl);
  scene.add(dir);

  // Map room (x in [0,rw], y in [0,rl], z=up) -> Three.js (x - rw/2, z, -(y - rl/2))
  const toThree = (x, y, z = 0) => [x - rw / 2, z, -(y - rl / 2)];

  // Floor plane
  const floorGeo = new THREE.PlaneGeometry(rw, rl);
  const floorMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.9, side: THREE.DoubleSide });
  const floor = new THREE.Mesh(floorGeo, floorMat);
  floor.rotation.x = -Math.PI / 2;
  scene.add(floor);

  // Subtle floor grid
  const gridHelper = new THREE.GridHelper(Math.max(rw, rl), 10, 0x475569, 0x1e293b);
  gridHelper.position.y = 0.5;
  scene.add(gridHelper);

  // Semi-transparent perimeter wall wireframe box
  const wallBox = new THREE.BoxGeometry(rw, rh, rl);
  const wallEdges = new THREE.EdgesGeometry(wallBox);
  const wallLines = new THREE.LineSegments(wallEdges, new THREE.LineBasicMaterial({ color: 0x64748b }));
  wallLines.position.set(0, rh / 2, 0);
  scene.add(wallLines);

  // Doors (green bar + translucent clearance zone on floor)
  (sceneData.doors || []).forEach((d) => {
    const [p1, p2] = d.segment;
    const t1 = toThree(p1[0], p1[1], 4);
    const t2 = toThree(p2[0], p2[1], 4);
    const lineGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(...t1),
      new THREE.Vector3(...t2),
    ]);
    scene.add(new THREE.Line(lineGeo, new THREE.LineBasicMaterial({ color: 0x10b981, linewidth: 3 })));

    if (d.clearance_zone?.length >= 4) {
      const shape = new THREE.Shape();
      d.clearance_zone.forEach((pt, idx) => {
        const [tx, , tz] = toThree(pt[0], pt[1], 0);
        if (idx === 0) shape.moveTo(tx, -tz);
        else shape.lineTo(tx, -tz);
      });
      shape.closePath();
      const zoneMesh = new THREE.Mesh(
        new THREE.ShapeGeometry(shape),
        new THREE.MeshBasicMaterial({ color: 0xef4444, opacity: 0.22, transparent: true, side: THREE.DoubleSide })
      );
      zoneMesh.rotation.x = -Math.PI / 2;
      zoneMesh.position.y = 1.2;
      scene.add(zoneMesh);
    }
  });

  // Windows (cyan rectangle frames)
  (sceneData.windows || []).forEach((w) => {
    const [p1, p2] = w.segment;
    const sill = w.sill_height || 80;
    const top = sill + (w.height || 120);
    const pts = [
      toThree(p1[0], p1[1], sill),
      toThree(p2[0], p2[1], sill),
      toThree(p2[0], p2[1], top),
      toThree(p1[0], p1[1], top),
      toThree(p1[0], p1[1], sill),
    ].map((p) => new THREE.Vector3(...p));
    scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0x38bdf8 })));
  });

  // Walking path line
  if ((sceneData.walking_path || []).length > 1) {
    const wp = sceneData.walking_path.map((pt) => new THREE.Vector3(...toThree(pt[0], pt[1], 3)));
    scene.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(wp), new THREE.LineBasicMaterial({ color: 0x06b6d4 })));
  }

  // Fixed room obstacles (distinct translucent red boxes)
  (sceneData.obstacles || []).forEach((o) => {
    const geo = new THREE.BoxGeometry(o.width, o.height, o.depth);
    const mat = new THREE.MeshStandardMaterial({
      color: new THREE.Color("#dc2626"),
      opacity: 0.55,
      transparent: true,
      roughness: 0.85,
    });
    const mesh = new THREE.Mesh(geo, mat);
    const [tx, ty, tz] = toThree(o.x, o.y, o.height / 2);
    mesh.position.set(tx, ty, tz);
    mesh.rotation.y = ((o.rotation || 0) * Math.PI) / 180;
    scene.add(mesh);
    mesh.add(
      new THREE.LineSegments(
        new THREE.EdgesGeometry(geo),
        new THREE.LineBasicMaterial({ color: 0xfca5a5 })
      )
    );
  });

  // Furniture simple extruded boxes
  (sceneData.furniture || []).forEach((f) => {
    const geo = new THREE.BoxGeometry(f.width, f.height, f.depth);
    const mat = new THREE.MeshStandardMaterial({ color: new THREE.Color(f.color || "#3b82f6"), roughness: 0.65 });
    const mesh = new THREE.Mesh(geo, mat);
    const [tx, ty, tz] = toThree(f.x, f.y, f.height / 2);
    mesh.position.set(tx, ty, tz);
    mesh.rotation.y = (f.rotation * Math.PI) / 180;
    scene.add(mesh);

    // Edge outline for clarity
    const edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(geo),
      new THREE.LineBasicMaterial({ color: 0xe2e8f0, opacity: 0.45, transparent: true })
    );
    mesh.add(edges);
  });

  const defaultPos = camera.position.clone();
  document.getElementById("btnReset3DCamera").onclick = () => {
    camera.position.copy(defaultPos);
    controls.target.set(0, rh * 0.2, 0);
    controls.update();
  };

  const onResize = () => {
    const w = host.clientWidth || 720;
    const h = host.clientHeight || 440;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h);
  };
  window.addEventListener("resize", onResize);

  const animate = () => {
    if (!threeState) return;
    threeState.rafId = requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
  };

  threeState = { host, renderer, onResize, rafId: 0 };
  animate();
}

function renderTables(ctx, active) {
  const posTable = document.getElementById("positionsTable");
  posTable.innerHTML =
    `<thead><tr><th>Item</th><th>Size (W×D×H cm)</th><th>X (cm)</th><th>Y (cm)</th><th>Rotation</th><th>Source</th></tr></thead><tbody>` +
    active.placements
      .map(
        (f) => `<tr>
          <td><strong>${f.name}</strong></td>
          <td>${Math.round(f.width)} × ${Math.round(f.depth)} × ${Math.round(f.height)}</td>
          <td>${f.x}</td>
          <td>${f.y}</td>
          <td>${Math.round(f.rotation)}°</td>
          <td>${String(f.source || "manual").replaceAll("_", " ")}</td>
        </tr>`
      )
      .join("") +
    `</tbody>`;

  const cmpTable = document.getElementById("comparisonTable");
  cmpTable.innerHTML =
    `<thead><tr><th>Layout</th><th>Feasible</th><th>Score</th><th>Floor Used</th><th>Open Center</th><th>Min Corridor</th><th>Door</th><th>Light</th></tr></thead><tbody>` +
    ctx.state.layouts
      .map(
        (l) => `<tr>
          <td><strong>${l.name}</strong></td>
          <td><span class="pill ${l.is_feasible ? "pill-ok" : "pill-err"}">${l.is_feasible ? "Yes" : "No"}</span></td>
          <td>${l.score}/100</td>
          <td>${l.metrics?.occupancy_pct ?? 0}%</td>
          <td>${l.metrics?.open_center ?? 0}</td>
          <td>${Math.round(l.metrics?.min_corridor_cm ?? 0)} cm</td>
          <td>${l.metrics?.door_clearance ?? 0}</td>
          <td>${l.metrics?.natural_light ?? 0}</td>
        </tr>`
      )
      .join("") +
    `</tbody>`;
}

export async function renderResultsView(ctx) {
  const emptyEl = document.getElementById("resultsEmpty");
  const contentEl = document.getElementById("resultsContent");
  if (!ctx.state.layouts.length) {
    emptyEl.classList.remove("hidden");
    contentEl.classList.add("hidden");
    return;
  }
  emptyEl.classList.add("hidden");
  contentEl.classList.remove("hidden");

  const sel = document.getElementById("resultsLayoutSelect");
  sel.innerHTML = ctx.state.layouts
    .map((l, i) => `<option value="${i}">${l.name} (${l.score}/100)</option>`)
    .join("");
  const idx = Math.min(ctx.state.selectedLayoutIdx, ctx.state.layouts.length - 1);
  sel.value = String(idx);
  const active = ctx.state.layouts[idx];
  const s = ctx.getSettings();

  const m = active.metrics || {};
  document.getElementById("resultsMetrics").innerHTML = `
    <div class="metric-box"><div class="metric-lbl">Score</div><div class="metric-val">${active.score}/100</div></div>
    <div class="metric-box" style="border-top-color:#3b82f6;"><div class="metric-lbl">Floor Used</div><div class="metric-val">${m.occupancy_pct ?? 0}%</div></div>
    <div class="metric-box" style="border-top-color:#10b981;"><div class="metric-lbl">Door Clearance</div><div class="metric-val">${m.door_clearance ?? 0}/100</div></div>
    <div class="metric-box" style="border-top-color:#a78bfa;"><div class="metric-lbl">Min Corridor</div><div class="metric-val">${Math.round(m.min_corridor_cm ?? 0)} cm</div></div>
  `;

  const feasEl = document.getElementById("resultsFeasibility");
  if (active.is_feasible) {
    feasEl.className = "inline-msg msg-ok mt-12";
    feasEl.textContent = `Feasible: 0 collisions, door clearance unobstructed (${s.min_door_clearance_cm} cm zone), minimum corridor ${m.min_corridor_cm ?? 0} cm.`;
  } else {
    feasEl.className = "inline-msg msg-err mt-12";
    feasEl.textContent = `Violations: ${(active.violations || []).join("; ")}`;
  }

  renderTables(ctx, active);

  const pane2d = document.getElementById("plotly2dContainer");
  const pane3d = document.getElementById("three3dContainer");
  const paneOv = document.getElementById("overlayContainer");
  const vizMode = ctx.state.vizMode || "2d";

  pane2d.classList.toggle("hidden", vizMode !== "2d");
  pane3d.classList.toggle("hidden", vizMode !== "3d");
  paneOv.classList.toggle("hidden", vizMode !== "overlay");

  try {
    if (vizMode === "2d") {
      const res = await apiPostJson("/api/optimize/2d", {
        room: ctx.state.room,
        placements: active.placements,
        walking_path: active.walking_path || [],
        door_clearance_cm: s.min_door_clearance_cm,
        layout_name: active.name,
        score: active.score,
        is_feasible: active.is_feasible,
      }, "render-2d");
      if (window.Plotly && res.plotly_figure) {
        window.Plotly.newPlot(pane2d, res.plotly_figure.data, res.plotly_figure.layout, { responsive: true });
      }
    } else if (vizMode === "3d") {
      const res = await apiPostJson("/api/optimize/3d", {
        room: ctx.state.room,
        placements: active.placements,
        walking_path: active.walking_path || [],
        door_clearance_cm: s.min_door_clearance_cm,
        layout_name: active.name,
      }, "render-3d");
      await renderThreeScene(res);
    } else {
      if (!ctx.state.roomImageDataUrl) {
        ctx.toast("Upload or select a room image in Step 1 for the overlay.", "warn");
        return;
      }
      const res = await apiPostJson("/api/optimize/overlay", {
        room: ctx.state.room,
        placements: active.placements,
        layout_name: active.name,
        image_data_url: ctx.state.roomImageDataUrl,
        floor_polygon_px: ctx.state.roomAnalysis?.floor_polygon_px || null,
      }, "render-overlay");
      document.getElementById("overlayResultImg").src = res.overlay_image_url;
    }
  } catch (err) {
    ctx.toast(err.message, "err");
  }
}

export function initVisualizationModule(ctx) {
  document.getElementById("resultsLayoutSelect").addEventListener("change", (e) => {
    ctx.state.selectedLayoutIdx = Number(e.target.value);
    renderResultsView(ctx);
  });

  const vizBtns = document.querySelectorAll("#vizModeToggle .seg-btn");
  vizBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      vizBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      ctx.state.vizMode = btn.dataset.viz;
      renderResultsView(ctx);
    });
  });
}
