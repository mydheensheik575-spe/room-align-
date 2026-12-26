/**
 * Step 2 — Furniture Catalog, Presets, CV Image Estimation, Inline Edit & Delete.
 */

import { apiGet, apiPostForm } from "./api.js";

function uid(prefix = "furn") {
  return `${prefix}_${Math.random().toString(36).slice(2, 8)}`;
}

export function renderFurnitureList(ctx) {
  const listEl = document.getElementById("furnitureList");
  const countEl = document.getElementById("furnCount");
  const items = ctx.state.furniture;
  countEl.textContent = String(items.length);

  if (!items.length) {
    listEl.innerHTML = `<div class="muted-text">No furniture added yet. Add items from the left panel.</div>`;
    return;
  }

  listEl.innerHTML = items
    .map((f) => {
      const srcLabel = String(f.source || "manual").replaceAll("_", " ");
      const confBadge = f.confidence !== null && f.confidence !== undefined ? ` · ${Math.round(f.confidence * 100)}%` : "";
      return `
        <div class="furn-card" style="border-left-color:${f.color || "#3b82f6"};" data-fid="${f.id}">
          <div class="furn-card-head">
            <div>
              <span class="furn-name">${f.name}</span>
              <span class="furn-dims">${Math.round(f.width)} × ${Math.round(f.depth)} × ${Math.round(f.height)} cm</span>
            </div>
            <span class="pill pill-muted">${srcLabel}${confBadge}</span>
          </div>
          <div class="furn-actions">
            <button class="btn btn-secondary btn-sm btn-edit-toggle" data-fid="${f.id}">Edit</button>
            <button class="btn btn-danger btn-sm btn-del-item" data-fid="${f.id}">Delete</button>
          </div>
          <div class="furn-edit-pane hidden" id="edit-pane-${f.id}">
            <label class="field-label">Name</label>
            <input class="input ed-name" value="${f.name}" />
            <div class="grid-3-tight">
              <div><label class="field-label">W (cm)</label><input type="number" min="10" max="400" class="input ed-w" value="${f.width}" /></div>
              <div><label class="field-label">D (cm)</label><input type="number" min="10" max="400" class="input ed-d" value="${f.depth}" /></div>
              <div><label class="field-label">H (cm)</label><input type="number" min="10" max="300" class="input ed-h" value="${f.height}" /></div>
            </div>
            <label class="checkbox-row"><input type="checkbox" class="ed-wall" ${f.wall_preference ? "checked" : ""} /> Prefer wall placement</label>
            <button class="btn btn-primary btn-sm mt-8 btn-save-edit" data-fid="${f.id}">Save Changes</button>
          </div>
        </div>
      `;
    })
    .join("");

  listEl.querySelectorAll(".btn-edit-toggle").forEach((btn) => {
    btn.addEventListener("click", () => {
      const pane = document.getElementById(`edit-pane-${btn.dataset.fid}`);
      pane.classList.toggle("hidden");
    });
  });

  listEl.querySelectorAll(".btn-save-edit").forEach((btn) => {
    btn.addEventListener("click", () => {
      const fid = btn.dataset.fid;
      const card = listEl.querySelector(`.furn-card[data-fid="${fid}"]`);
      const target = ctx.state.furniture.find((x) => x.id === fid);
      if (!target || !card) return;
      const nw = Number(card.querySelector(".ed-w").value);
      const nd = Number(card.querySelector(".ed-d").value);
      const nh = Number(card.querySelector(".ed-h").value);
      if (!(nw >= 10 && nd >= 10 && nh >= 10)) {
        ctx.toast("Dimensions must be at least 10 cm.", "err");
        return;
      }
      target.name = card.querySelector(".ed-name").value.trim() || target.name;
      target.width = nw;
      target.depth = nd;
      target.height = nh;
      target.wall_preference = card.querySelector(".ed-wall").checked;
      target.source = "manual";
      target.confidence = null;
      renderFurnitureList(ctx);
      ctx.renderWhatIfChecklist();
      ctx.markStaleCheck();
      ctx.toast(`Updated ${target.name}.`, "ok");
    });
  });

  listEl.querySelectorAll(".btn-del-item").forEach((btn) => {
    btn.addEventListener("click", () => {
      const fid = btn.dataset.fid;
      ctx.state.furniture = ctx.state.furniture.filter((x) => x.id !== fid);
      renderFurnitureList(ctx);
      ctx.renderWhatIfChecklist();
      ctx.markStaleCheck();
      ctx.toast("Removed furniture item.", "info");
    });
  });
}

export async function loadFurnitureCatalog(ctx) {
  const [pData, sData] = await Promise.all([
    apiGet("/api/furniture/presets"),
    apiGet("/api/furniture/samples"),
  ]);
  ctx.state.presets = pData.presets || [];
  ctx.state.furnitureSamples = sData.samples || [];

  const presetSel = document.getElementById("furnPresetSelect");
  presetSel.innerHTML = ctx.state.presets.map((p) => `<option value="${p.name}">${p.name}</option>`).join("");

  const wiAddSel = document.getElementById("wiAddPreset");
  wiAddSel.innerHTML =
    `<option value="">None</option>` +
    ctx.state.presets.map((p) => `<option value="${p.name}">${p.name} (${p.width}×${p.depth} cm)</option>`).join("");

  const sampleSel = document.getElementById("furnSampleSelect");
  sampleSel.innerHTML = ctx.state.furnitureSamples.map((s) => `<option value="${s.id}">${s.label}</option>`).join("");

  const catSel = document.getElementById("furnCategorySelect");
  if (catSel) {
    catSel.innerHTML =
      `<option value="">Auto-detect (from aspect ratio)</option>` +
      ctx.state.presets.map((p) => `<option value="${p.name}">${p.name}</option>`).join("");
  }

  updatePresetMeta(ctx);
}

function updatePresetMeta(ctx) {
  const name = document.getElementById("furnPresetSelect").value;
  const p = ctx.state.presets.find((x) => x.name === name);
  const el = document.getElementById("furnPresetMeta");
  if (p) {
    el.textContent = `Default size: ${p.width} × ${p.depth} × ${p.height} cm (W × D × H) · Wall preferred: ${p.wall_preference ? "Yes" : "No"}`;
  }
}

export function initFurnitureModule(ctx) {
  const modeBtns = document.querySelectorAll("#furnModeToggle .seg-btn");
  const panes = {
    preset: document.getElementById("furnPanePreset"),
    upload: document.getElementById("furnPaneUpload"),
    custom: document.getElementById("furnPaneCustom"),
  };
  modeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      modeBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const m = btn.dataset.fmode;
      Object.entries(panes).forEach(([k, el]) => el.classList.toggle("hidden", k !== m));
    });
  });

  document.getElementById("furnPresetSelect").addEventListener("change", () => updatePresetMeta(ctx));

  document.getElementById("btnAddPreset").addEventListener("click", () => {
    const name = document.getElementById("furnPresetSelect").value;
    const p = ctx.state.presets.find((x) => x.name === name);
    if (!p) return;
    ctx.state.furniture.push({
      id: uid("furn"),
      name: p.name,
      width: p.width,
      depth: p.depth,
      height: p.height,
      x: 0, y: 0, rotation: 0,
      category: p.category,
      color: p.color,
      confidence: null,
      source: "preset",
      is_fixed: false,
      clearance_front: p.clearance_front,
      wall_preference: p.wall_preference,
    });
    renderFurnitureList(ctx);
    ctx.renderWhatIfChecklist();
    ctx.markStaleCheck();
    ctx.toast(`Added ${p.name}.`, "ok");
  });

  document.getElementById("btnEstimateFurn").addEventListener("click", async () => {
    const file = document.getElementById("furnPhotoInput").files?.[0];
    const sampleId = document.getElementById("furnSampleSelect").value;
    const catPick = document.getElementById("furnCategorySelect")?.value || "";
    const optLabel = document.getElementById("furnOptLabel").value.trim() || catPick;

    const fd = new FormData();
    if (file) {
      fd.append("file", file);
    } else if (sampleId) {
      fd.append("sample_id", sampleId);
    } else {
      ctx.toast("Select a sample photo or upload an image.", "warn");
      return;
    }
    if (optLabel) fd.append("user_label", optLabel);
    if (ctx.state.room.scale_px_per_cm) {
      fd.append("given_scale_px_per_cm", String(ctx.state.room.scale_px_per_cm));
    }

    ctx.setLoading(true, "Segmenting furniture & estimating dimensions...");
    try {
      const res = await apiPostForm("/api/furniture/estimate", fd, "furn-estimate");
      const box = document.getElementById("furnEstResult");
      const msg = document.getElementById("furnEstMsg");
      const img = document.getElementById("furnMaskImg");
      box.classList.remove("hidden");
      if (res.annotated_image_url) img.src = res.annotated_image_url;

      msg.className = `inline-msg mt-8 ${res.success ? "msg-ok" : "msg-err"}`;
      const warningsText = (res.warnings || []).length ? ` | Note: ${res.warnings.join(" ")}` : "";
      msg.textContent = res.message + warningsText;

      if (res.success && res.furniture) {
        ctx.state.furniture.push(res.furniture);
        renderFurnitureList(ctx);
        ctx.renderWhatIfChecklist();
        ctx.markStaleCheck();
        ctx.toast(`Added estimated ${res.furniture.name}.`, "ok");
      } else {
        ctx.toast(res.message, "err");
      }
    } catch (err) {
      ctx.toast(err.message, "err");
    } finally {
      ctx.setLoading(false);
    }
  });

  document.getElementById("btnAddCustomFurn").addEventListener("click", () => {
    const name = document.getElementById("custFurnName").value.trim();
    const w = Number(document.getElementById("custFurnW").value);
    const d = Number(document.getElementById("custFurnD").value);
    const h = Number(document.getElementById("custFurnH").value);
    const wall = document.getElementById("custFurnWall").checked;
    if (!name) {
      ctx.toast("Please enter a furniture item name.", "err");
      return;
    }
    if (!(w >= 10 && d >= 10 && h >= 10)) {
      ctx.toast("All dimensions must be at least 10 cm.", "err");
      return;
    }
    ctx.state.furniture.push({
      id: uid("furn"),
      name,
      width: w, depth: d, height: h,
      x: 0, y: 0, rotation: 0,
      category: "general",
      color: "#0ea5e9",
      confidence: null,
      source: "manual",
      is_fixed: false,
      clearance_front: 40,
      wall_preference: wall,
    });
    renderFurnitureList(ctx);
    ctx.renderWhatIfChecklist();
    ctx.markStaleCheck();
    ctx.toast(`Added custom item: ${name}.`, "ok");
  });
}
