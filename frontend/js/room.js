/**
 * Step 1 — Room Input, Video Frame Extraction, OpenCV Analysis, and Manual Editor.
 */

import { apiGet, apiPostForm } from "./api.js";

function renderBadges(container, scores, sources) {
  const entries = Object.keys(scores || {});
  container.innerHTML = entries
    .map((label) => {
      const val = scores[label];
      const src = sources?.[label] || "unknown";
      const display = val === null || val === undefined ? "N/A" : `${Math.round(val <= 1 ? val * 100 : val)}%`;
      let color = "#cbd5e1";
      if (val !== null && val !== undefined) {
        const pct = val <= 1 ? val * 100 : val;
        color = pct >= 85 ? "#34d399" : pct >= 70 ? "#fbbf24" : "#f87171";
      }
      return `
        <div class="badge-card">
          <div class="badge-lbl">${label}</div>
          <div class="badge-val" style="color:${color};">${display}</div>
          <div class="badge-src">${String(src).replaceAll("_", " ")}</div>
        </div>
      `;
    })
    .join("");
}

export function syncRoomInputsFromState(ctx) {
  const r = ctx.state.room;
  document.getElementById("roomWidth").value = r.width;
  document.getElementById("roomLength").value = r.length;
  document.getElementById("roomHeight").value = r.height;

  const d = r.doors?.[0] || { wall: "south", position_along_wall: 40, width: 90 };
  document.getElementById("doorWall").value = d.wall;
  document.getElementById("doorPos").value = Math.round(Number(d.position_along_wall) || 0);
  document.getElementById("doorWidth").value = Math.round(Number(d.width) || 90);

  const w = r.windows?.[0] || { wall: "north", position_along_wall: 140, width: 120 };
  document.getElementById("winWall").value = w.wall;
  document.getElementById("winPos").value = Math.round(Number(w.position_along_wall) || 0);
  document.getElementById("winWidth").value = Math.round(Number(w.width) || 120);
}

function buildTopDownSvg(room, zones, objs) {
  const rw = Math.max(100, Number(room.width) || 400);
  const rl = Math.max(100, Number(room.length) || 500);
  const pad = 26;
  const maxW = 300;
  const scale = Math.min(maxW / rw, 220 / rl);
  const svgW = Math.round(rw * scale + pad * 2);
  const svgH = Math.round(rl * scale + pad * 2);
  const tx = (x) => pad + x * scale;
  const ty = (y) => pad + (rl - y) * scale; // Y=0 South at bottom, Y=rl North at top

  const zoneShapes = (zones || [])
    .map((z) => {
      const pts = (z.polygon_cm || []).map(([x, y]) => `${tx(x).toFixed(1)},${ty(y).toFixed(1)}`).join(" ");
      return pts ? `<polygon points="${pts}" fill="rgba(16,185,129,0.18)" stroke="#10b981" stroke-dasharray="4,3" stroke-width="1.2"/>` : "";
    })
    .join("");

  const doorShapes = (room.doors || [])
    .map((d) => {
      const p = d.position_along_wall || 0;
      const w = d.width || 90;
      if (d.wall === "south") return `<line x1="${tx(p)}" y1="${ty(0)}" x2="${tx(p+w)}" y2="${ty(0)}" stroke="#34d399" stroke-width="5"/>`;
      if (d.wall === "north") return `<line x1="${tx(p)}" y1="${ty(rl)}" x2="${tx(p+w)}" y2="${ty(rl)}" stroke="#34d399" stroke-width="5"/>`;
      if (d.wall === "west") return `<line x1="${tx(0)}" y1="${ty(p)}" x2="${tx(0)}" y2="${ty(p+w)}" stroke="#34d399" stroke-width="5"/>`;
      return `<line x1="${tx(rw)}" y1="${ty(p)}" x2="${tx(rw)}" y2="${ty(p+w)}" stroke="#34d399" stroke-width="5"/>`;
    })
    .join("");

  const winShapes = (room.windows || [])
    .map((w) => {
      const p = w.position_along_wall || 0;
      const ww = w.width || 120;
      if (w.wall === "south") return `<line x1="${tx(p)}" y1="${ty(0)}" x2="${tx(p+ww)}" y2="${ty(0)}" stroke="#38bdf8" stroke-width="5"/>`;
      if (w.wall === "north") return `<line x1="${tx(p)}" y1="${ty(rl)}" x2="${tx(p+ww)}" y2="${ty(rl)}" stroke="#38bdf8" stroke-width="5"/>`;
      if (w.wall === "west") return `<line x1="${tx(0)}" y1="${ty(p)}" x2="${tx(0)}" y2="${ty(p+ww)}" stroke="#38bdf8" stroke-width="5"/>`;
      return `<line x1="${tx(rw)}" y1="${ty(p)}" x2="${tx(rw)}" y2="${ty(p+ww)}" stroke="#38bdf8" stroke-width="5"/>`;
    })
    .join("");

  const obsShapes = (objs || [])
    .filter((o) => o.room_xy_cm && o.room_footprint_cm)
    .map((o) => {
      const [cx, cy] = o.room_xy_cm;
      const [fw, fd] = o.room_footprint_cm;
      const rx = tx(cx - fw / 2);
      const ry = ty(cy + fd / 2);
      return `<rect x="${rx.toFixed(1)}" y="${ry.toFixed(1)}" width="${(fw*scale).toFixed(1)}" height="${(fd*scale).toFixed(1)}" fill="rgba(239,68,68,0.42)" stroke="#f87171" stroke-width="1.5"/>` +
             `<text x="${tx(cx).toFixed(1)}" y="${ty(cy).toFixed(1)}" fill="#fff" font-size="9" text-anchor="middle" dominant-baseline="middle">${o.id}</text>`;
    })
    .join("");

  return `
    <svg width="${svgW}" height="${svgH}" viewBox="0 0 ${svgW} ${svgH}" style="background:#0b1325; border:1px solid #24324d; border-radius:8px; display:block; margin:6px 0;">
      <rect x="${tx(0)}" y="${ty(rl)}" width="${(rw*scale).toFixed(1)}" height="${(rl*scale).toFixed(1)}" fill="#131c31" stroke="#94a3b8" stroke-width="2"/>
      ${zoneShapes}${obsShapes}${doorShapes}${winShapes}
      <text x="${svgW/2}" y="${svgH-7}" fill="#94a3b8" font-size="10" text-anchor="middle">${Math.round(rw)} cm (X)</text>
      <text x="${pad-14}" y="${svgH/2}" fill="#94a3b8" font-size="10" text-anchor="middle" transform="rotate(-90 ${pad-14} ${svgH/2})">${Math.round(rl)} cm (Y)</text>
      <text x="${tx(0)}" y="${ty(0)+12}" fill="#64748b" font-size="9">(0,0)</text>
    </svg>
  `;
}

function renderAnalysisReport(reportEl, ares, ctx) {
  const rep = ares?.analysis_report;
  if (!rep) {
    reportEl.classList.add("hidden");
    reportEl.innerHTML = "";
    return;
  }
  const geo = rep.room_geometry || {};
  const sm = rep.spatial_metrics || {};
  const objs = rep.detected_objects || [];
  const zones = rep.placement_regions_cm || [];
  const uncertain = rep.uncertain_measurements || [];
  const manual = rep.manual_correction_needed || [];
  const lims = rep.limitations || [];
  const wallRegs = rep.detected_elements?.wall_regions || {};
  const activeObsIds = new Set((ctx.state.room.obstacles || []).map((o) => o.id));

  const objRows = objs.length
    ? objs
        .map(
          (o) => `<tr>
            <td><input type="checkbox" class="obs-toggle-chk" data-oid="${o.id}" ${activeObsIds.has(o.id) ? "checked" : ""} ${o.room_xy_cm ? "" : "disabled"} /></td>
            <td><strong>${o.id}</strong></td>
            <td>${String(o.category).replaceAll("_", " ")}</td>
            <td>${String(o.mobility).replaceAll("_", " ")}</td>
            <td>${o.room_xy_cm ? `${o.room_xy_cm[0]}, ${o.room_xy_cm[1]} cm` : "N/A"}</td>
            <td>${o.width_cm && o.height_cm ? `${o.width_cm}×${o.height_cm} cm` : "Needs scale"}</td>
          </tr>`
        )
        .join("")
    : `<tr><td colspan="6" class="muted-text">No floor obstacles detected above noise threshold.</td></tr>`;

  const detectedWalls = ["ceiling", "back_wall", "left_wall", "right_wall"].filter((k) => Boolean(wallRegs[k]));
  const zoneText = zones.length
    ? zones.map((z) => `<li><strong>${z.id}</strong>: ${z.area_m2} m² (bounds: [${z.bounds_cm.join(", ")}] cm)</li>`).join("")
    : `<li class="muted-text">No free zones computed.</li>`;

  const uncertainHtml = uncertain.length
    ? `<ul class="reason-list">${uncertain.map((u) => `<li>${u}</li>`).join("")}</ul>`
    : `<p class="muted-text">None flagged.</p>`;

  const manualHtml = manual.length
    ? `<ul class="reason-list">${manual.map((m) => `<li>${m}</li>`).join("")}</ul>`
    : `<p class="muted-text">All core geometry manually confirmed.</p>`;

  const limHtml = lims.map((l) => `<li>${l}</li>`).join("");

  reportEl.innerHTML = `
    <div class="card" style="background:#0e1629; margin-top:10px;">
      <h3 class="card-subtitle">Deep Room Analysis Report</h3>
      <div class="metrics-grid" style="margin-bottom:10px;">
        <div class="metric-box"><div class="metric-lbl">Empty Floor</div><div class="metric-val">${sm.visible_empty_floor_pct ?? "N/A"}%</div></div>
        <div class="metric-box" style="border-top-color:#ef4444;"><div class="metric-lbl">Obstacles</div><div class="metric-val">${sm.obstacle_count ?? 0}</div></div>
        <div class="metric-box" style="border-top-color:#10b981;"><div class="metric-lbl">Avail. Area</div><div class="metric-val">${sm.estimated_available_area_m2 ?? "N/A"} m²</div></div>
        <div class="metric-box" style="border-top-color:#a78bfa;"><div class="metric-lbl">Perspective</div><div class="metric-val" style="font-size:0.86rem;">${String(geo.perspective_level || "unknown").replaceAll("_", " ")}</div></div>
      </div>

      <p class="muted-text"><strong>Coordinate System:</strong> ${geo.coordinate_system || "SW origin (cm)"}</p>
      <p class="muted-text"><strong>Shape:</strong> ${geo.shape || "N/A"} · <strong>Regions:</strong> ${detectedWalls.length ? detectedWalls.join(", ").replaceAll("_", " ") : "floor only"}</p>

      <h4 class="card-subtitle mt-12">Top-Down Room Coordinate Map (Green = Free Zone, Red = Obstacle)</h4>
      ${buildTopDownSvg(ctx.state.room, zones, objs)}

      <h4 class="card-subtitle mt-12">Detected Floor Objects / Obstacles (check to block in optimizer)</h4>
      <div class="table-wrap">
        <table class="data-table">
          <thead><tr><th>Use</th><th>ID</th><th>Category (CV Hint)</th><th>Mobility</th><th>Room X, Y</th><th>Size</th></tr></thead>
          <tbody>${objRows}</tbody>
        </table>
      </div>

      <h4 class="card-subtitle mt-12">Available Placement Regions (Top-Down)</h4>
      <ul class="reason-list">${zoneText}</ul>

      <div class="grid-2-tight mt-12">
        <div>
          <h4 class="card-subtitle" style="color:#fbbf24;">Uncertain Measurements</h4>
          ${uncertainHtml}
        </div>
        <div>
          <h4 class="card-subtitle" style="color:#38bdf8;">Manual Verification Needed</h4>
          ${manualHtml}
        </div>
      </div>

      <details class="mt-8">
        <summary class="muted-text" style="cursor:pointer;">Single-image CV limitations</summary>
        <ul class="reason-list muted-text">${limHtml}</ul>
      </details>
    </div>
  `;
  reportEl.classList.remove("hidden");

  // Wire per-obstacle optimizer lock checkboxes
  reportEl.querySelectorAll(".obs-toggle-chk").forEach((chk) => {
    chk.addEventListener("change", () => {
      const oid = chk.dataset.oid;
      const srcObj = objs.find((o) => o.id === oid);
      if (!srcObj || !srcObj.room_xy_cm || !srcObj.room_footprint_cm) return;
      const existing = (ctx.state.room.obstacles || []).filter((o) => o.id !== oid);
      if (chk.checked) {
        existing.push({
          id: srcObj.id,
          name: srcObj.id,
          width: srcObj.room_footprint_cm[0],
          depth: srcObj.room_footprint_cm[1],
          height: srcObj.height_cm || 90,
          x: srcObj.room_xy_cm[0],
          y: srcObj.room_xy_cm[1],
          rotation: 0,
          category: "obstacle",
          color: "#DC2626",
          confidence: null,
          source: "detected_cv",
          is_fixed: true,
          clearance_front: 15,
          wall_preference: false,
        });
      }
      ctx.state.room.obstacles = existing;
      ctx.markStaleCheck();
      ctx.toast(
        chk.checked ? `Locked ${oid} as a fixed obstacle for optimization.` : `Removed ${oid} from optimizer obstacles.`,
        "info"
      );
    });
  });
}

export function renderRoomPreview(ctx) {
  const origEl = document.getElementById("roomOriginalImg");
  const origEmpty = document.getElementById("roomOriginalEmpty");
  const imgEl = document.getElementById("roomPreviewImg");
  const emptyEl = document.getElementById("roomPreviewEmpty");
  const badgesEl = document.getElementById("roomSourceBadges");
  const detailsEl = document.getElementById("roomAnalysisDetails");
  const reportEl = document.getElementById("roomAnalysisReport");

  if (origEl && origEmpty) {
    if (ctx.state.roomImageDataUrl) {
      origEl.src = ctx.state.roomImageDataUrl;
      origEl.classList.remove("hidden");
      origEmpty.classList.add("hidden");
    } else {
      origEl.classList.add("hidden");
      origEmpty.classList.remove("hidden");
    }
  }

  const ares = ctx.state.roomAnalysis;
  const srcUrl = ares?.annotated_image_url || null;

  if (srcUrl) {
    imgEl.src = srcUrl;
    imgEl.classList.remove("hidden");
    emptyEl.classList.add("hidden");
  } else {
    imgEl.classList.add("hidden");
    emptyEl.classList.remove("hidden");
  }

  if (ares) {
    renderBadges(
      badgesEl,
      {
        Size: null,
        Floor: ares.confidence_scores?.floor ?? null,
        Door: ares.confidence_scores?.door ?? null,
        Window: ares.confidence_scores?.window ?? null,
      },
      {
        Size: ares.value_sources?.room_dimensions || ctx.state.room.dimension_source || "default",
        Floor: ares.value_sources?.floor_boundary || "unknown",
        Door: ares.value_sources?.door || "unknown",
        Window: ares.value_sources?.window || "unknown",
      }
    );
    const items = [];
    (ares.detected_features || []).forEach((f) => items.push(`<div class="inline-msg msg-ok">${f}</div>`));
    (ares.warnings || []).forEach((w) => items.push(`<div class="inline-msg msg-warn">${w}</div>`));
    detailsEl.innerHTML = items.join("");
    if (reportEl) renderAnalysisReport(reportEl, ares, ctx);
  } else {
    const r = ctx.state.room;
    renderBadges(
      badgesEl,
      {
        Size: null,
        Floor: null,
        Door: null,
        Window: null,
      },
      {
        Size: r.dimension_source || "default",
        Floor: "not_analyzed",
        Door: r.doors?.[0]?.source || "default",
        Window: r.windows?.[0]?.source || "default",
      }
    );
    detailsEl.innerHTML = "";
    if (reportEl) {
      reportEl.classList.add("hidden");
      reportEl.innerHTML = "";
    }
  }
}

export async function loadSampleRooms(ctx) {
  const sel = document.getElementById("sampleRoomSelect");
  const data = await apiGet("/api/room/samples");
  ctx.state.sampleRooms = data.samples || [];
  sel.innerHTML = ctx.state.sampleRooms
    .map((s) => `<option value="${s.id}">${s.label}</option>`)
    .join("");
  if (ctx.state.sampleRooms.length && !ctx.state.roomImageDataUrl) {
    const first = ctx.state.sampleRooms[0];
    ctx.state.roomImageDataUrl = first.image_data_url;
    ctx.state.roomSampleId = first.id;
    renderRoomPreview(ctx);
  }
}

export function initRoomModule(ctx) {
  const sourceBtns = document.querySelectorAll("#roomSourceToggle .seg-btn");
  const panes = {
    sample: document.getElementById("roomSourceSample"),
    photo: document.getElementById("roomSourcePhoto"),
    video: document.getElementById("roomSourceVideo"),
  };

  sourceBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      sourceBtns.forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const target = btn.dataset.source;
      Object.entries(panes).forEach(([k, el]) => el.classList.toggle("hidden", k !== target));
      ctx.state.roomSourceMode = target;
    });
  });

  document.getElementById("sampleRoomSelect").addEventListener("change", (e) => {
    const match = ctx.state.sampleRooms.find((s) => s.id === e.target.value);
    if (match) {
      ctx.state.roomSampleId = match.id;
      ctx.state.roomImageDataUrl = match.image_data_url;
      ctx.state.roomAnalysis = null;
      renderRoomPreview(ctx);
    }
  });

  document.getElementById("roomPhotoInput").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    ctx.setLoading(true, "Uploading room photo...");
    try {
      const res = await apiPostForm("/api/room/upload-image", fd, "room-upload");
      ctx.state.roomImageDataUrl = res.image_data_url;
      ctx.state.roomSampleId = null;
      ctx.state.roomAnalysis = null;
      renderRoomPreview(ctx);
      ctx.toast(`Loaded room photo: ${res.filename} (${res.width_px}×${res.height_px}px)`, "ok");
    } catch (err) {
      ctx.toast(err.message, "err");
    } finally {
      ctx.setLoading(false);
    }
  });

  document.getElementById("btnExtractFrames").addEventListener("click", async () => {
    const file = document.getElementById("roomVideoInput").files?.[0];
    if (!file) {
      ctx.toast("Please choose a room video file first.", "warn");
      return;
    }
    const sampleRate = Number(document.getElementById("vidSampleRate").value) || 10;
    const blurThresh = Number(document.getElementById("vidBlurThresh").value) || 60;
    const fd = new FormData();
    fd.append("file", file);
    fd.append("sample_rate", String(sampleRate));
    fd.append("blur_threshold", String(blurThresh));
    fd.append("max_frames", "12");

    const statusEl = document.getElementById("videoStatus");
    const gridEl = document.getElementById("videoFramesGrid");
    ctx.setLoading(true, "Extracting frames with OpenCV...");
    try {
      const res = await apiPostForm("/api/room/extract-frames", fd, "video-extract");
      statusEl.classList.remove("hidden", "msg-ok", "msg-warn", "msg-err");
      if (!res.success || !res.frames?.length) {
        statusEl.classList.add("msg-err");
        statusEl.textContent = res.message || "No valid frames extracted.";
        gridEl.innerHTML = "";
        return;
      }
      statusEl.classList.add(res.message.includes("Warning:") ? "msg-warn" : "msg-ok");
      statusEl.textContent = res.message;
      ctx.state.videoFrames = res.frames;

      gridEl.innerHTML = res.frames
        .map(
          (f, i) => `
          <div class="frame-thumb ${i === 0 ? "selected" : ""}" data-vidx="${i}">
            <img src="${f.image_data_url}" alt="Frame ${i + 1}" />
            <div class="frame-cap">#${i + 1} · ${f.timestamp_sec}s · ${f.is_blurry ? "Blurry" : "Sharp"} (${f.sharpness})</div>
          </div>`
        )
        .join("");

      ctx.state.roomImageDataUrl = res.frames[0].image_data_url;
      ctx.state.roomSampleId = null;
      ctx.state.roomAnalysis = null;
      renderRoomPreview(ctx);

      gridEl.querySelectorAll(".frame-thumb").forEach((card) => {
        card.addEventListener("click", () => {
          gridEl.querySelectorAll(".frame-thumb").forEach((c) => c.classList.remove("selected"));
          card.classList.add("selected");
          const idx = Number(card.dataset.vidx);
          ctx.state.roomImageDataUrl = ctx.state.videoFrames[idx].image_data_url;
          ctx.state.roomAnalysis = null;
          renderRoomPreview(ctx);
          ctx.toast(`Selected video frame #${idx + 1}.`, "info");
        });
      });
    } catch (err) {
      ctx.toast(err.message, "err");
    } finally {
      ctx.setLoading(false);
    }
  });

  document.getElementById("btnAnalyzeRoom").addEventListener("click", async () => {
    const fd = new FormData();
    fd.append("room_json", JSON.stringify(ctx.state.room));
    if (ctx.state.roomImageDataUrl) {
      fd.append("image_data_url", ctx.state.roomImageDataUrl);
    } else if (ctx.state.roomSampleId) {
      fd.append("sample_id", ctx.state.roomSampleId);
    }
    ctx.setLoading(true, "Analyzing room geometry...");
    try {
      const res = await apiPostForm("/api/room/analyze", fd, "room-analyze");
      ctx.state.room = res.room;
      ctx.state.roomAnalysis = res;
      syncRoomInputsFromState(ctx);
      renderRoomPreview(ctx);
      ctx.updateHeaderScale();
      ctx.markStaleCheck();
      ctx.toast(res.message, res.success ? "info" : "warn");
    } catch (err) {
      ctx.toast(err.message, "err");
    } finally {
      ctx.setLoading(false);
    }
  });

  document.getElementById("btnSaveRoom").addEventListener("click", () => {
    const w = Number(document.getElementById("roomWidth").value);
    const l = Number(document.getElementById("roomLength").value);
    const h = Number(document.getElementById("roomHeight").value);
    if (!(w >= 150 && l >= 150 && h >= 180)) {
      ctx.toast("Enter realistic room dimensions (W/L ≥ 150 cm, Ceiling ≥ 180 cm).", "err");
      return;
    }
    const r = ctx.state.room;
    r.width = w;
    r.length = l;
    r.height = h;
    r.dimension_source = "manual";
    r.doors = [
      {
        wall: document.getElementById("doorWall").value,
        position_along_wall: Number(document.getElementById("doorPos").value) || 0,
        width: Number(document.getElementById("doorWidth").value) || 90,
        swing_direction: "inward",
        confidence: null,
        source: "manual",
      },
    ];
    const prevSill = r.windows?.[0]?.sill_height ?? 80;
    const prevH = r.windows?.[0]?.height ?? 120;
    r.windows = [
      {
        wall: document.getElementById("winWall").value,
        position_along_wall: Number(document.getElementById("winPos").value) || 0,
        width: Number(document.getElementById("winWidth").value) || 120,
        sill_height: prevSill,
        height: prevH,
        confidence: null,
        source: "manual",
      },
    ];
    if (ctx.state.roomAnalysis) {
      const a = ctx.state.roomAnalysis;
      a.room = r;
      a.value_sources = {
        ...(a.value_sources || {}),
        room_dimensions: "manual",
        door: "manual",
        window: "manual",
      };
      a.warnings = (a.warnings || []).filter(
        (msg) =>
          !msg.includes("DEFAULT assumptions") &&
          !msg.includes("DEFAULT placeholders") &&
          !msg.includes("Enter exact dimensions manually") &&
          !msg.includes("set door wall") &&
          !msg.includes("confirm window position")
      );
      if (a.analysis_report) {
        a.analysis_report.placement_regions_cm = [
          {
            id: "zone_1",
            area_m2: Math.round(((w - 24) * (l - 24)) / 100) / 100,
            bounds_cm: [12, 12, Math.round((w - 12) * 10) / 10, Math.round((l - 12) * 10) / 10],
            polygon_cm: [
              [12, 12],
              [w - 12, 12],
              [w - 12, l - 12],
              [12, l - 12],
            ],
          },
        ];
      }
      if (a.analysis_report?.room_geometry) {
        a.analysis_report.room_geometry.width_cm = w;
        a.analysis_report.room_geometry.length_cm = l;
        a.analysis_report.room_geometry.height_cm = h;
        a.analysis_report.room_geometry.dimension_source = "manual";
      }
      if (a.analysis_report?.spatial_metrics) {
        const total = Math.round((w * l) / 100) / 100;
        a.analysis_report.spatial_metrics.total_room_area_m2 = total;
        if (a.analysis_report.spatial_metrics.visible_empty_floor_pct !== null && a.analysis_report.spatial_metrics.visible_empty_floor_pct !== undefined) {
          a.analysis_report.spatial_metrics.estimated_available_area_m2 =
            Math.round(total * (a.analysis_report.spatial_metrics.visible_empty_floor_pct / 100) * 100) / 100;
        }
      }
      if (a.analysis_report?.manual_correction_needed) {
        a.analysis_report.manual_correction_needed = a.analysis_report.manual_correction_needed.filter(
          (m) => !m.includes("Exact room width") && !m.includes("Door wall") && !m.includes("Window wall")
        );
      }
      a.detected_features = [
        ...(a.detected_features || []).filter((msg) => !msg.startsWith("Manual geometry saved:")),
        `Manual geometry saved: ${w} × ${l} × ${h} cm (door: ${r.doors[0].wall}, window: ${r.windows[0].wall}).`,
      ];
    }
    renderRoomPreview(ctx);
    ctx.markStaleCheck();
    ctx.toast(`Saved manual room: ${w} × ${l} × ${h} cm.`, "ok");
  });
}
