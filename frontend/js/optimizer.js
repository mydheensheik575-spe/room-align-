/**
 * Step 4 — Layout Optimization & Step 6 — What-If Analysis.
 */

import { apiPostJson } from "./api.js";

function renderMetricBoxes(container, layout) {
  const m = layout.metrics || {};
  container.innerHTML = `
    <div class="metric-box"><div class="metric-lbl">Score</div><div class="metric-val">${layout.score}/100</div></div>
    <div class="metric-box" style="border-top-color:#3b82f6;"><div class="metric-lbl">Floor Used</div><div class="metric-val">${m.occupancy_pct ?? 0}%</div></div>
    <div class="metric-box" style="border-top-color:#10b981;"><div class="metric-lbl">Door Score</div><div class="metric-val">${m.door_clearance ?? 0}/100</div></div>
    <div class="metric-box" style="border-top-color:#a78bfa;"><div class="metric-lbl">Min Corridor</div><div class="metric-val">${Math.round(m.min_corridor_cm ?? 0)} cm</div></div>
  `;
}

export function renderOptimizeSummary(ctx) {
  const s = ctx.getSettings();
  const r = ctx.state.room;
  document.getElementById("optSummaryText").textContent =
    `Room: ${r.width} × ${r.length} cm · Furniture: ${ctx.state.furniture.length} item(s) · ` +
    `Mode: ${s.mode.replaceAll("_", " ")} · Walkway ≥ ${s.min_walkway_cm} cm · Door ≥ ${s.min_door_clearance_cm} cm · Gap ≥ ${s.min_furniture_clearance_cm} cm`;
}

export function renderLayoutCards(ctx) {
  const grid = document.getElementById("layoutCardsGrid");
  const xaiWrap = document.getElementById("optXaiContainer");
  const layouts = ctx.state.layouts;

  if (!layouts.length) {
    grid.innerHTML = `<div class="card muted-text" style="grid-column:1/-1;">Click <strong>GENERATE LAYOUTS</strong> to compute three distinct furniture arrangements.</div>`;
    xaiWrap.classList.add("hidden");
    return;
  }

  const selIdx = Math.min(ctx.state.selectedLayoutIdx, layouts.length - 1);
  grid.innerHTML = layouts
    .map((lay, i) => `
      <div class="layout-card ${i === selIdx ? "selected" : ""}" data-lidx="${i}">
        <span class="pill ${lay.is_feasible ? "pill-ok" : "pill-err"}">${lay.is_feasible ? "Feasible" : "Has Violations"}</span>
        <div style="font-weight:700; margin-top:8px;">${lay.name}</div>
        <div class="layout-score">${lay.score}<span style="font-size:0.9rem; color:#64748b;">/100</span></div>
        <div class="muted-text">Corridor: ${Math.round(lay.metrics?.min_corridor_cm ?? 0)} cm · Floor: ${lay.metrics?.occupancy_pct ?? 0}%</div>
      </div>
    `)
    .join("");

  grid.querySelectorAll(".layout-card").forEach((card) => {
    card.addEventListener("click", () => {
      ctx.state.selectedLayoutIdx = Number(card.dataset.lidx);
      renderLayoutCards(ctx);
      ctx.syncResultsView();
    });
  });

  // Render XAI
  const active = layouts[selIdx];
  xaiWrap.classList.remove("hidden");
  document.getElementById("xaiChosenTitle").textContent = `Why ${active.name}`;
  const chosenList = document.getElementById("xaiChosenList");
  if (active.reasons_chosen?.length) {
    chosenList.innerHTML = active.reasons_chosen.map((r) => `<li>${r}</li>`).join("");
  } else if (active.violations?.length) {
    chosenList.innerHTML = active.violations.map((v) => `<li>${v}</li>`).join("");
  } else {
    chosenList.innerHTML = `<li>No explanation data available.</li>`;
  }

  const rejList = document.getElementById("xaiRejectedList");
  const rejMsgs = [];
  (ctx.state.rejected || []).slice(0, 3).forEach((rej) => {
    (rej.reasons_rejected || []).slice(0, 2).forEach((msg) => rejMsgs.push(msg));
  });
  rejList.innerHTML = rejMsgs.length
    ? rejMsgs.map((m) => `<li>${m}</li>`).join("")
    : `<li>No candidate layouts were rejected during this run.</li>`;
}

export function renderWhatIfChecklist(ctx) {
  const host = document.getElementById("wiRemoveList");
  if (!ctx.state.furniture.length) {
    host.innerHTML = `<div class="muted-text">No furniture items yet.</div>`;
    return;
  }
  host.innerHTML = ctx.state.furniture
    .map(
      (f) => `
      <label class="check-item">
        <input type="checkbox" class="wi-rem-chk" value="${f.id}" />
        <span>${f.name} (${Math.round(f.width)}×${Math.round(f.depth)} cm)</span>
      </label>`
    )
    .join("");
}

export function initOptimizerModule(ctx) {
  document.getElementById("btnGenerateLayouts").addEventListener("click", async () => {
    if (!ctx.state.furniture.length) {
      ctx.toast("Add at least one furniture item in Step 2 first.", "warn");
      return;
    }
    const s = ctx.getSettings();
    ctx.setLoading(true, "Generating & evaluating 3 distinct layouts...");
    try {
      const res = await apiPostJson(
        "/api/optimize",
        {
          room: ctx.state.room,
          furniture: ctx.state.furniture,
          mode: s.mode,
          min_walkway_cm: s.min_walkway_cm,
          min_door_clearance_cm: s.min_door_clearance_cm,
          min_furniture_clearance_cm: s.min_furniture_clearance_cm,
          seed: 42,
        },
        "optimize"
      );
      ctx.state.layouts = res.layouts || [];
      ctx.state.rejected = res.rejected || [];
      ctx.state.selectedLayoutIdx = 0;
      ctx.state.lastOptSig = ctx.computeInputSig();
      ctx.markStaleCheck();
      renderLayoutCards(ctx);
      await ctx.syncResultsView();
      ctx.toast(res.message, res.success ? "ok" : "warn");
    } catch (err) {
      ctx.toast(err.message, "err");
    } finally {
      ctx.setLoading(false);
    }
  });

  const wiSlider = document.getElementById("wiWalkSlider");
  const wiVal = document.getElementById("wiWalkVal");
  wiSlider.addEventListener("input", () => {
    wiVal.textContent = wiSlider.value;
  });

  document.getElementById("btnRunWhatIf").addEventListener("click", async () => {
    const removeIds = Array.from(document.querySelectorAll(".wi-rem-chk:checked")).map((c) => c.value);
    const addName = document.getElementById("wiAddPreset").value;
    const addItems = [];
    if (addName) {
      const p = ctx.state.presets.find((x) => x.name === addName);
      if (p) {
        addItems.push({
          id: `wi_${Math.random().toString(36).slice(2, 8)}`,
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
      }
    }
    if (!removeIds.length && !addItems.length && !ctx.state.furniture.length) {
      ctx.toast("Add at least one furniture item in Step 2 or select a preset to add.", "warn");
      return;
    }
    const s = ctx.getSettings();
    const wiWalk = Number(wiSlider.value);

    ctx.setLoading(true, "Recalculating What-If scenario...");
    try {
      const res = await apiPostJson(
        "/api/whatif",
        {
          room: ctx.state.room,
          furniture: ctx.state.furniture,
          remove_ids: removeIds,
          add_items: addItems,
          mode: s.mode,
          min_walkway_cm: wiWalk,
          min_door_clearance_cm: s.min_door_clearance_cm,
          min_furniture_clearance_cm: s.min_furniture_clearance_cm,
          seed: 99,
        },
        "whatif"
      );
      if (!res.success || !res.layout) {
        ctx.toast(res.message || "No feasible What-If layout found.", "warn");
        return;
      }
      document.getElementById("wiEmpty").classList.add("hidden");
      document.getElementById("wiResult").classList.remove("hidden");
      ctx.state.whatIfDone = true;
      ctx.refreshNavigation();
      document.getElementById("wiSummary").textContent =
        `${res.summary.total_items} item(s) · Removed ${res.summary.removed_count} · Added ${addName || "None"} · Walkway ≥ ${wiWalk} cm`;
      renderMetricBoxes(document.getElementById("wiMetrics"), res.layout);

      const deltaEl = document.getElementById("wiDelta");
      if (ctx.state.layouts.length) {
        const base = ctx.state.layouts[Math.min(ctx.state.selectedLayoutIdx, ctx.state.layouts.length - 1)];
        const dScore = (res.layout.score - base.score).toFixed(1);
        const dCorr = ((res.layout.metrics?.min_corridor_cm ?? 0) - (base.metrics?.min_corridor_cm ?? 0)).toFixed(1);
        deltaEl.className = "inline-msg msg-ok mt-8";
        deltaEl.classList.remove("hidden");
        deltaEl.textContent = `vs. ${base.name}: Score ${dScore >= 0 ? "+" : ""}${dScore}, Min Corridor ${dCorr >= 0 ? "+" : ""}${dCorr} cm`;
      } else {
        deltaEl.classList.add("hidden");
      }

      document.getElementById("wiReasonsList").innerHTML = (res.layout.reasons_chosen || [])
        .map((r) => `<li>${r}</li>`)
        .join("");

      // Render 2D floor plan via backend Plotly figure
      const figRes = await apiPostJson("/api/optimize/2d", {
        room: ctx.state.room,
        placements: res.layout.placements,
        walking_path: res.layout.walking_path || [],
        door_clearance_cm: s.min_door_clearance_cm,
        layout_name: "What-If Scenario",
        score: res.layout.score,
        is_feasible: res.layout.is_feasible,
      }, "whatif-2d");
      if (window.Plotly && figRes.plotly_figure) {
        window.Plotly.newPlot("wiPlotly2d", figRes.plotly_figure.data, figRes.plotly_figure.layout, { responsive: true });
      }
      ctx.toast(res.message, "ok");
    } catch (err) {
      ctx.toast(err.message, "err");
    } finally {
      ctx.setLoading(false);
    }
  });
}
