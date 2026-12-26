/**
 * RoomAlign AI — Main Vanilla JS Application Orchestrator
 * Manages global state, step navigation, sidebar settings, quick scenarios, and API bootstrap.
 */

import { apiGet } from "./api.js";
import { initRoomModule, loadSampleRooms, renderRoomPreview, syncRoomInputsFromState } from "./room.js";
import { initFurnitureModule, loadFurnitureCatalog, renderFurnitureList } from "./furniture.js";
import { initCalibrationModule, loadSampleCard, renderCalibrationStatus } from "./calibration.js";
import { initOptimizerModule, renderLayoutCards, renderOptimizeSummary, renderWhatIfChecklist } from "./optimizer.js";
import { initVisualizationModule, renderResultsView } from "./visualization.js";

const STEP_META = {
  1: ["Step 1 — Room Input", "Upload a room photo or video, pick the best frame, and verify dimensions."],
  2: ["Step 2 — Furniture Selection", "Add items from presets, upload photos for estimation, or enter custom dimensions."],
  3: ["Step 3 — Scale Calibration", "Detect the printable RoomAlign ArUco card or use a manual reference measurement."],
  4: ["Step 4 — Optimize Layout", "Generate and compare three distinct, collision-free furniture layout profiles."],
  5: ["Step 5 — View Results", "Inspect interactive 2D floor plans, basic 3D boxes, and layout comparison metrics."],
  6: ["Step 6 — What-If Analysis", "Temporarily add/remove items or change walkway limits and compare the outcome."],
};

function defaultRoom() {
  return {
    width: 400, length: 500, height: 260,
    doors: [{ wall: "south", position_along_wall: 40, width: 90, swing_direction: "inward", confidence: null, source: "default" }],
    windows: [{ wall: "north", position_along_wall: 140, width: 120, sill_height: 80, height: 120, confidence: null, source: "default" }],
    obstacles: [],
    scale_px_per_cm: null, scale_confidence: null, scale_source: "none", dimension_source: "default",
  };
}

function defaultFurniture() {
  return [
    { id: "furn_sofa", name: "Sofa", width: 180, depth: 85, height: 85, x: 0, y: 0, rotation: 0, category: "seating", color: "#3B82F6", confidence: null, source: "preset", is_fixed: false, clearance_front: 50, wall_preference: true },
    { id: "furn_desk", name: "Work Desk", width: 130, depth: 65, height: 75, x: 0, y: 0, rotation: 0, category: "workspace", color: "#10B981", confidence: null, source: "preset", is_fixed: false, clearance_front: 65, wall_preference: true },
    { id: "furn_table", name: "Coffee Table", width: 100, depth: 55, height: 45, x: 0, y: 0, rotation: 0, category: "surface", color: "#F59E0B", confidence: null, source: "preset", is_fixed: false, clearance_front: 20, wall_preference: false },
    { id: "furn_wardrobe", name: "Wardrobe", width: 120, depth: 60, height: 200, x: 0, y: 0, rotation: 0, category: "storage", color: "#F43F5E", confidence: null, source: "preset", is_fixed: false, clearance_front: 70, wall_preference: true },
  ];
}

const state = {
  currentStep: 1,
  room: defaultRoom(),
  furniture: defaultFurniture(),
  sampleRooms: [],
  presets: [],
  furnitureSamples: [],
  roomSourceMode: "sample",
  roomSampleId: "living_room",
  roomImageDataUrl: null,
  roomAnalysis: null,
  videoFrames: [],
  sampleCardUrl: null,
  calibResult: null,
  layouts: [],
  rejected: [],
  selectedLayoutIdx: 0,
  lastOptSig: null,
  vizMode: "2d",
  visitedSteps: new Set([1]),
  whatIfDone: false,
};

const NAV_LABELS = {
  1: "Room Input",
  2: "Furniture",
  3: "Calibration",
  4: "Optimize Layout",
  5: "View Results",
  6: "What-If Analysis",
};

const STATUS_LABELS = {
  completed: "Completed",
  in_progress: "In Progress",
  not_started: "Not Started",
};

function getStepStatus(stepNum) {
  switch (stepNum) {
    case 1:
      if (state.roomAnalysis !== null || state.room.dimension_source === "manual") return "completed";
      if (state.visitedSteps.has(1) || Boolean(state.roomImageDataUrl)) return "in_progress";
      return "not_started";
    case 2:
      if (state.furniture.length > 0) return "completed";
      if (state.visitedSteps.has(2)) return "in_progress";
      return "not_started";
    case 3:
      if (Boolean(state.room.scale_px_per_cm)) return "completed";
      if (state.visitedSteps.has(3) || state.calibResult !== null) return "in_progress";
      return "not_started";
    case 4: {
      const stale = Boolean(state.layouts.length) && state.lastOptSig !== ctx.computeInputSig();
      if (state.layouts.length > 0 && !stale) return "completed";
      if (state.visitedSteps.has(4) || state.layouts.length > 0) return "in_progress";
      return "not_started";
    }
    case 5:
      if (state.layouts.length > 0 && state.visitedSteps.has(5)) return "completed";
      if (state.layouts.length > 0 || state.visitedSteps.has(5)) return "in_progress";
      return "not_started";
    case 6:
      if (state.whatIfDone) return "completed";
      if (state.visitedSteps.has(6)) return "in_progress";
      return "not_started";
    default:
      return "not_started";
  }
}

function getMissingGuidance(stepNum) {
  const missing = [];
  const actions = [];
  const roomNeedsSetup = state.roomAnalysis === null && state.room.dimension_source === "default";

  if (stepNum === 3 && !state.room.scale_px_per_cm) {
    missing.push("Real-world scale is not calibrated yet (optional for layout preview, recommended for accurate photos).");
  } else if (stepNum === 4) {
    if (state.furniture.length === 0) {
      missing.push("Add at least one furniture item before generating layouts.");
      actions.push({ step: 2, label: "Go to Furniture" });
    }
    if (roomNeedsSetup) {
      missing.push("Room dimensions are currently defaults (400 × 500 cm).");
      actions.push({ step: 1, label: "Edit Room Input" });
    }
    if (!state.room.scale_px_per_cm) {
      missing.push("Scale calibration is optional if dimensions were entered manually.");
      actions.push({ step: 3, label: "Open Calibration" });
    }
  } else if (stepNum === 5) {
    if (state.layouts.length === 0) {
      missing.push("No layouts have been generated yet. Run GENERATE LAYOUTS to view 2D, 3D, and comparison results.");
      actions.push({ step: 4, label: "Go to Optimize Layout" });
    } else if (state.lastOptSig !== ctx.computeInputSig()) {
      missing.push("Inputs or sliders changed since these results were generated.");
      actions.push({ step: 4, label: "Re-run Optimize" });
    }
  } else if (stepNum === 6) {
    if (state.furniture.length === 0) {
      missing.push("Your main furniture list is empty. Add items in Step 2 or pick a temporary item below to test What-If.");
      actions.push({ step: 2, label: "Go to Furniture" });
    }
    if (state.layouts.length === 0) {
      missing.push("Tip: Generating a base layout in Step 4 lets What-If show score & corridor deltas.");
      actions.push({ step: 4, label: "Go to Optimize" });
    }
  }

  return { missing, actions };
}

function renderStepGuidance() {
  const box = document.getElementById("stepGuidanceBox");
  if (!box) return;
  const { missing, actions } = getMissingGuidance(state.currentStep);
  if (!missing.length) {
    box.classList.add("hidden");
    box.innerHTML = "";
    return;
  }
  const linksHtml = actions
    .map((a) => `<button type="button" class="btn btn-secondary btn-sm guidance-jump" data-step="${a.step}">${a.label}</button>`)
    .join("");
  box.innerHTML = `
    <div><strong>Note:</strong> ${missing.join(" ")}</div>
    <div class="guidance-links">${linksHtml}</div>
  `;
  box.classList.remove("hidden");
  box.querySelectorAll(".guidance-jump").forEach((btn) => {
    btn.addEventListener("click", () => goToStep(Number(btn.dataset.step)));
  });
}

function renderSidebarNav() {
  document.querySelectorAll("#stepNav .nav-btn").forEach((btn) => {
    const n = Number(btn.dataset.step);
    const status = getStepStatus(n);
    btn.disabled = false;
    btn.classList.remove("active", "done", "status-completed", "status-in_progress", "status-not_started");
    btn.classList.add(`status-${status}`);
    if (n === state.currentStep) btn.classList.add("active");
    btn.innerHTML = `
      <span class="nav-btn-left">
        <span class="nav-num">${n}</span>
        <span>${NAV_LABELS[n]}</span>
      </span>
      <span class="nav-status-tag nav-status-${status}">${STATUS_LABELS[status]}</span>
    `;
  });
}

const ctx = {
  state,
  getSettings() {
    return {
      mode: document.getElementById("optMode").value,
      min_walkway_cm: Number(document.getElementById("sliderWalk").value),
      min_door_clearance_cm: Number(document.getElementById("sliderDoor").value),
      min_furniture_clearance_cm: Number(document.getElementById("sliderGap").value),
    };
  },
  computeInputSig() {
    return JSON.stringify({
      r: state.room,
      f: state.furniture.map((x) => [x.id, x.name, x.width, x.depth, x.height, x.wall_preference]),
      s: ctx.getSettings(),
    });
  },
  markStaleCheck() {
    const stale = Boolean(state.layouts.length) && state.lastOptSig !== ctx.computeInputSig();
    document.getElementById("optStaleWarning").classList.toggle("hidden", !stale);
    renderOptimizeSummary(ctx);
    renderSidebarNav();
    renderProgressStrip();
    renderStepGuidance();
  },
  refreshNavigation() {
    renderSidebarNav();
    renderProgressStrip();
    renderStepGuidance();
  },
  updateHeaderScale() {
    const badge = document.getElementById("headerScaleBadge");
    if (state.room.scale_px_per_cm) {
      badge.textContent = `Scale: ${Number(state.room.scale_px_per_cm).toFixed(2)} px/cm (${state.room.scale_source.replaceAll("_", " ")})`;
      badge.className = "pill pill-ok";
    } else {
      badge.textContent = "Scale: Not calibrated";
      badge.className = "pill pill-info";
    }
  },
  setLoading(show, text = "Processing...") {
    document.getElementById("loadingText").textContent = text;
    document.getElementById("loadingOverlay").classList.toggle("hidden", !show);
  },
  toast(message, kind = "info") {
    const area = document.getElementById("toastArea");
    const el = document.createElement("div");
    el.className = `toast inline-msg msg-${kind}`;
    el.textContent = message;
    area.prepend(el);
    while (area.children.length > 3) area.lastChild.remove();
    setTimeout(() => el.remove(), 5500);
  },
  renderWhatIfChecklist() {
    renderWhatIfChecklist(ctx);
  },
  async syncResultsView() {
    await renderResultsView(ctx);
  },
};

function renderProgressStrip() {
  const host = document.getElementById("progressStrip");
  host.innerHTML = Object.keys(STEP_META)
    .map((nStr) => {
      const n = Number(nStr);
      const status = getStepStatus(n);
      const activeCls = n === state.currentStep ? "active" : "";
      const icon = status === "completed" ? "✓ " : status === "in_progress" ? "● " : "";
      const label = STEP_META[n][0].replace(/^Step \d+ — /, `${n}. `);
      return `<button type="button" class="prog-item status-${status} ${activeCls}" data-step="${n}">${icon}${label}<span class="prog-sub">${STATUS_LABELS[status]}</span></button>`;
    })
    .join("");
  host.querySelectorAll(".prog-item").forEach((el) => {
    el.addEventListener("click", () => goToStep(Number(el.dataset.step)));
  });
}

function goToStep(stepNum) {
  state.currentStep = Math.max(1, Math.min(6, stepNum));
  state.visitedSteps.add(state.currentStep);
  document.querySelectorAll(".step-panel").forEach((p) => p.classList.remove("active"));
  document.getElementById(`step-${state.currentStep}`).classList.add("active");

  document.getElementById("topbarTitle").textContent = STEP_META[state.currentStep][0];
  document.getElementById("topbarSub").textContent = STEP_META[state.currentStep][1];
  document.getElementById("btnPrevStep").disabled = state.currentStep === 1;
  document.getElementById("btnNextStep").disabled = state.currentStep === 6;

  renderSidebarNav();
  renderProgressStrip();
  renderStepGuidance();

  if (state.currentStep === 4) {
    renderOptimizeSummary(ctx);
    renderLayoutCards(ctx);
  } else if (state.currentStep === 5) {
    renderResultsView(ctx);
  } else if (state.currentStep === 6) {
    renderWhatIfChecklist(ctx);
  }
}

function bindGlobalControls() {
  document.querySelectorAll("#stepNav .nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => goToStep(Number(btn.dataset.step)));
  });
  document.getElementById("btnPrevStep").addEventListener("click", () => goToStep(state.currentStep - 1));
  document.getElementById("btnNextStep").addEventListener("click", () => goToStep(state.currentStep + 1));

  // Settings sliders
  const wireSlider = (id, labelId) => {
    const el = document.getElementById(id);
    const lbl = document.getElementById(labelId);
    el.addEventListener("input", () => {
      lbl.textContent = el.value;
      ctx.markStaleCheck();
    });
  };
  wireSlider("sliderWalk", "valWalk");
  wireSlider("sliderDoor", "valDoor");
  wireSlider("sliderGap", "valGap");

  document.getElementById("optMode").addEventListener("change", (e) => {
    if (e.target.value === "accessibility") {
      document.getElementById("sliderWalk").value = "95";
      document.getElementById("valWalk").textContent = "95";
    }
    ctx.markStaleCheck();
  });

  // Quick scenarios
  document.getElementById("btnScenarioLiving").addEventListener("click", () => {
    state.room = defaultRoom();
    state.furniture = defaultFurniture();
    state.layouts = [];
    state.rejected = [];
    state.roomAnalysis = null;
    state.lastOptSig = null;
    state.whatIfDone = false;
    const match = state.sampleRooms.find((s) => s.id === "living_room");
    if (match) state.roomImageDataUrl = match.image_data_url;
    syncRoomInputsFromState(ctx);
    renderRoomPreview(ctx);
    renderFurnitureList(ctx);
    renderCalibrationStatus(ctx);
    renderWhatIfChecklist(ctx);
    renderLayoutCards(ctx);
    ctx.updateHeaderScale();
    ctx.refreshNavigation();
    ctx.toast("Loaded Living Room scenario.", "info");
  });

  document.getElementById("btnScenarioBedroom").addEventListener("click", () => {
    const match = state.sampleRooms.find((s) => s.id === "bedroom");
    state.room = match
      ? JSON.parse(JSON.stringify(match.room))
      : {
          width: 380, length: 450, height: 260,
          doors: [{ wall: "west", position_along_wall: 50, width: 90, swing_direction: "inward", confidence: null, source: "preset" }],
          windows: [{ wall: "north", position_along_wall: 120, width: 140, sill_height: 80, height: 120, confidence: null, source: "preset" }],
          scale_px_per_cm: null, scale_confidence: null, scale_source: "none", dimension_source: "default",
        };
    state.furniture = [
      { id: "furn_bed", name: "Bed (Queen)", width: 160, depth: 200, height: 90, x: 0, y: 0, rotation: 0, category: "bed", color: "#8B5CF6", confidence: null, source: "preset", is_fixed: false, clearance_front: 60, wall_preference: true },
      { id: "furn_desk", name: "Work Desk", width: 120, depth: 60, height: 75, x: 0, y: 0, rotation: 0, category: "workspace", color: "#10B981", confidence: null, source: "preset", is_fixed: false, clearance_front: 65, wall_preference: true },
      { id: "furn_book", name: "Bookshelf", width: 90, depth: 35, height: 180, x: 0, y: 0, rotation: 0, category: "storage", color: "#EC4899", confidence: null, source: "preset", is_fixed: false, clearance_front: 40, wall_preference: true },
      { id: "furn_chair", name: "Armchair", width: 75, depth: 75, height: 85, x: 0, y: 0, rotation: 0, category: "seating", color: "#60A5FA", confidence: null, source: "preset", is_fixed: false, clearance_front: 40, wall_preference: false },
    ];
    state.layouts = [];
    state.rejected = [];
    state.roomAnalysis = null;
    state.lastOptSig = null;
    state.whatIfDone = false;
    if (match) state.roomImageDataUrl = match.image_data_url;
    syncRoomInputsFromState(ctx);
    renderRoomPreview(ctx);
    renderFurnitureList(ctx);
    renderCalibrationStatus(ctx);
    renderWhatIfChecklist(ctx);
    renderLayoutCards(ctx);
    ctx.updateHeaderScale();
    ctx.refreshNavigation();
    ctx.toast("Loaded Studio Bedroom scenario.", "info");
  });
}

async function checkBackendHealth() {
  const el = document.getElementById("backendStatus");
  try {
    const res = await apiGet("/api/health");
    el.innerHTML = `<span class="dot dot-ok"></span> API online (${res.version})`;
    return true;
  } catch (err) {
    el.innerHTML = `<span class="dot dot-err"></span> API offline (start FastAPI on :8000)`;
    ctx.toast("Cannot reach FastAPI backend at http://localhost:8000. Run run_web.ps1 or uvicorn backend.main:app.", "err");
    return false;
  }
}

async function bootstrap() {
  bindGlobalControls();
  initRoomModule(ctx);
  initFurnitureModule(ctx);
  initCalibrationModule(ctx);
  initOptimizerModule(ctx);
  initVisualizationModule(ctx);

  syncRoomInputsFromState(ctx);
  renderFurnitureList(ctx);
  renderWhatIfChecklist(ctx);
  renderLayoutCards(ctx);
  ctx.updateHeaderScale();
  goToStep(1);

  const ok = await checkBackendHealth();
  if (ok) {
    try {
      await Promise.all([loadSampleRooms(ctx), loadFurnitureCatalog(ctx), loadSampleCard(ctx)]);
    } catch (err) {
      ctx.toast(`Failed to load initial data: ${err.message}`, "err");
    }
  }
}

bootstrap();
