/**
 * Step 3 — ArUco Calibration Card Detection & Manual Reference Scale Fallback.
 */

import { apiGet, apiPostForm, apiPostJson } from "./api.js";

export function renderCalibrationStatus(ctx) {
  const r = ctx.state.room;
  const box = document.getElementById("calibStatusBox");
  const meta = document.getElementById("calibMetaList");
  const img = document.getElementById("calibPreviewImg");
  const empty = document.getElementById("calibPreviewEmpty");

  if (r.scale_px_per_cm) {
    const conf = r.scale_confidence !== null && r.scale_confidence !== undefined
      ? `${Math.round(r.scale_confidence * 100)}%`
      : "N/A";
    box.innerHTML = `
      <span class="pill pill-ok">Calibrated</span>
      <span style="margin-left:8px; color:#cbd5e1;">${r.scale_source.replaceAll("_", " ")}</span>
      <div style="margin-top:8px;">
        <strong>Scale:</strong> <code>${Number(r.scale_px_per_cm).toFixed(3)} px/cm</code>
        (<code>${(1 / Number(r.scale_px_per_cm)).toFixed(4)} cm/px</code>)<br />
        <strong>Confidence:</strong> ${conf}
      </div>
    `;
  } else {
    box.textContent = "Not calibrated yet. Run ArUco calibration or apply a manual reference.";
  }

  const cres = ctx.state.calibResult;
  const previewUrl = cres?.annotated_image_url || ctx.state.sampleCardUrl;
  if (previewUrl) {
    img.src = previewUrl;
    img.classList.remove("hidden");
    empty.classList.add("hidden");
  }

  if (cres?.success) {
    meta.innerHTML = `
      <div class="inline-msg msg-ok">Detected Marker IDs: <strong>[${cres.detected_marker_ids.join(", ")}]</strong> · Perspective skew: <strong>${cres.perspective_skew_deg}°</strong></div>
    `;
  } else if (cres && !cres.success) {
    meta.innerHTML = `<div class="inline-msg msg-warn">${cres.message}</div>`;
  } else {
    meta.innerHTML = "";
  }
}

export async function loadSampleCard(ctx) {
  try {
    const res = await apiGet("/api/calibration/sample-card");
    ctx.state.sampleCardUrl = res.image_data_url;
    renderCalibrationStatus(ctx);
  } catch {
    // Non-fatal
  }
}

export function initCalibrationModule(ctx) {
  const modeBtns = document.querySelectorAll("#calibModeToggle .seg-btn");
  const panes = {
    card: document.getElementById("calibPaneCard"),
    manual: document.getElementById("calibPaneManual"),
  };
  modeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      modeBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const m = btn.dataset.cmode;
      Object.entries(panes).forEach(([k, el]) => el.classList.toggle("hidden", k !== m));
    });
  });

  document.getElementById("btnRunCalib").addEventListener("click", async () => {
    const file = document.getElementById("calibFileInput").files?.[0];
    const fd = new FormData();
    if (file) {
      fd.append("file", file);
    } else {
      fd.append("use_sample", "true");
    }
    ctx.setLoading(true, "Detecting ArUco markers...");
    try {
      const res = await apiPostForm("/api/calibration/detect", fd, "calib-detect");
      ctx.state.calibResult = res;
      if (res.success) {
        ctx.state.room.scale_px_per_cm = res.scale_px_per_cm;
        ctx.state.room.scale_confidence = res.confidence;
        ctx.state.room.scale_source = "calibration_card";
        ctx.updateHeaderScale();
        ctx.toast(res.message, "ok");
      } else {
        ctx.toast(res.message, "warn");
      }
      renderCalibrationStatus(ctx);
      ctx.refreshNavigation();
    } catch (err) {
      ctx.toast(err.message, "err");
    } finally {
      ctx.setLoading(false);
    }
  });

  document.getElementById("btnApplyManualScale").addEventListener("click", async () => {
    const refName = document.getElementById("refName").value.trim() || "Reference";
    const refCm = Number(document.getElementById("refCm").value);
    const refPx = Number(document.getElementById("refPx").value);
    if (!(refCm > 0 && refPx > 0)) {
      ctx.toast("Enter positive values for reference size and pixel length.", "err");
      return;
    }
    ctx.setLoading(true, "Calculating scale...");
    try {
      const res = await apiPostJson("/api/calibration/manual", {
        pixel_extent: refPx,
        known_dimension_cm: refCm,
        reference_name: refName,
      });
      ctx.state.room.scale_px_per_cm = res.scale_px_per_cm;
      ctx.state.room.scale_confidence = res.confidence;
      ctx.state.room.scale_source = "reference_dimension";
      ctx.state.calibResult = null;
      ctx.updateHeaderScale();
      renderCalibrationStatus(ctx);
      ctx.refreshNavigation();
      ctx.toast(res.message, "ok");
    } catch (err) {
      ctx.toast(err.message, "err");
    } finally {
      ctx.setLoading(false);
    }
  });
}
