/* MRelay Studio v0.4.0 — Interactive 2D Pattern B-Rep & MD Core Canvas
 * Zero external CDN dependencies. High-DPI HTML5 Canvas2D renderer with:
 * - Metric adaptive grid + mm/cm scale bar + pan/zoom/fit
 * - Automatic non-overlapping 2D drafting sheet layout
 * - Sew Line (outer_loop solid), Cut Line (cut_loop dashed coral/red),
 *   Internal Lines (amber darts/stitches & purple fold/pleats), Holes,
 *   Notches (slit / V / T ticks), Grainline arrows (grain_deg), Named Edge labels,
 *   Topstitch polylines, MD Core state tints (frozen cyan / strengthened amber /
 *   deactivated dashed), 2D pins & steam zones, and live >25.4mm red seam alerts
 * - 7 Intuitive Modes:
 *   1. select   (Inspect dimensions, drag vertex handle to scale, drag panel to translate)
 *   2. fit      (Inline popover sliders for Waist / Bust / Hip / Length / Sleeve -> adjust_fit)
 *   3. sew      (Click Edge A -> Click Edge B -> manage_seam add)
 *   4. sa_notch (Set seam allowance mm / click edge to drop notch -> set_seam_allowance / add_notch)
 *   5. walk     (Click Edge A -> Click Edge B -> walk_edges + 1-click True Edge)
 *   6. add      (1-click Chest Patch Pocket, Collar, Dart, Pleats -> add_component)
 *   7. md_core  (Freeze/Strengthen/Solidify/Press/Deactivate, Layer Clone, Auto-Sew, Topstitch, Pin, Steam, Zipper)
 */

(function () {
  "use strict";

  const Studio = (window.MRelayStudio = window.MRelayStudio || {});

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function dist2(ax, ay, bx, by) {
    const dx = ax - bx;
    const dy = ay - by;
    return dx * dx + dy * dy;
  }

  function pointToSeg(px, py, ax, ay, bx, by) {
    const dx = bx - ax;
    const dy = by - ay;
    const len2 = dx * dx + dy * dy;
    if (len2 < 1e-12) {
      return { dist: Math.hypot(px - ax, py - ay), t: 0, x: ax, y: ay };
    }
    const t = clamp(((px - ax) * dx + (py - ay) * dy) / len2, 0, 1);
    const x = ax + t * dx;
    const y = ay + t * dy;
    return { dist: Math.hypot(px - x, py - y), t: t, x: x, y: y };
  }

  function pointInPolygon(px, py, poly) {
    let inside = false;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const xi = poly[i][0],
        yi = poly[i][1];
      const xj = poly[j][0],
        yj = poly[j][1];
      const intersect =
        yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-12) + xi;
      if (intersect) inside = !inside;
    }
    return inside;
  }

  function polylineLength(pts) {
    let total = 0;
    for (let i = 0; i < pts.length - 1; i++) {
      total += Math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]);
    }
    return total;
  }

  function evalPolylineAtU(pts, u) {
    if (!pts || !pts.length) return null;
    if (pts.length === 1) return { x: pts[0][0], y: pts[0][1], tx: 1, ty: 0 };
    const total = polylineLength(pts);
    if (total < 1e-9) return { x: pts[0][0], y: pts[0][1], tx: 1, ty: 0 };
    const target = clamp(u, 0, 1) * total;
    let accum = 0;
    for (let i = 0; i < pts.length - 1; i++) {
      const dx = pts[i + 1][0] - pts[i][0];
      const dy = pts[i + 1][1] - pts[i][1];
      const segLen = Math.hypot(dx, dy);
      if (accum + segLen >= target || i === pts.length - 2) {
        const local = segLen > 1e-9 ? clamp((target - accum) / segLen, 0, 1) : 0;
        const inv = segLen > 1e-9 ? 1 / segLen : 1;
        return {
          x: pts[i][0] + dx * local,
          y: pts[i][1] + dy * local,
          tx: dx * inv,
          ty: dy * inv,
        };
      }
      accum += segLen;
    }
    const last = pts[pts.length - 1];
    return { x: last[0], y: last[1], tx: 1, ty: 0 };
  }

  function projectPointOnPolyline(px, py, pts) {
    let bestDist = Infinity;
    let bestU = 0.5;
    const total = polylineLength(pts);
    let accum = 0;
    for (let i = 0; i < pts.length - 1; i++) {
      const segLen = Math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]);
      const hit = pointToSeg(px, py, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]);
      if (hit.dist < bestDist) {
        bestDist = hit.dist;
        bestU = total > 1e-9 ? (accum + hit.t * segLen) / total : 0.5;
      }
      accum += segLen;
    }
    return { dist: bestDist, u: clamp(bestU, 0.02, 0.98) };
  }

  function getEdgePoints(panel, edgeName, offset) {
    const loop = panel.outer_loop || [];
    const ox = offset ? offset.dx : 0;
    const oy = offset ? offset.dy : 0;

    // 1. Named boundary edges
    const edges = panel.named_edges || [];
    for (let i = 0; i < edges.length; i++) {
      if (edges[i].name === edgeName) {
        const idxs = edges[i].vertex_indices || [];
        const pts = [];
        for (let k = 0; k < idxs.length; k++) {
          const v = loop[idxs[k]];
          if (v) pts.push([v[0] + ox, v[1] + oy]);
        }
        return pts;
      }
    }

    // 2. Internal lines (for patch-pocket & dart seams)
    const ilines = panel.internal_lines || [];
    for (let j = 0; j < ilines.length; j++) {
      if (ilines[j].id === edgeName) {
        return (ilines[j].points_2d || []).map(function (pt) {
          return [pt[0] + ox, pt[1] + oy];
        });
      }
    }
    return [];
  }

  function Canvas2DController() {
    this.canvas = document.getElementById("canvas-2d");
    this.stage = document.getElementById("stage-2d");
    this.ctx = this.canvas ? this.canvas.getContext("2d") : null;

    this.toolbar = document.getElementById("toolbar-2d");
    this.modeBanner = document.getElementById("canvas2d-mode-banner");
    this.modeText = document.getElementById("canvas2d-mode-text");
    this.modeCancel = document.getElementById("canvas2d-mode-cancel");
    this.inspector = document.getElementById("inspector-2d");

    this.walkCard = document.getElementById("walk-result-card");
    this.walkBody = document.getElementById("walk-result-body");
    this.btnWalkTrue = document.getElementById("btn-walk-true");

    this.scaleLine = document.getElementById("canvas2d-scale-line");
    this.scaleLabel = document.getElementById("canvas2d-scale-label");
    this.zoomPct = document.getElementById("canvas2d-zoom-pct");

    this.scene = null;
    this.panelOffsets = {}; // panel.id -> {dx, dy}
    this.layoutKey = "";

    // World camera (meters; Y up)
    this.camX = 0;
    this.camY = 0;
    this.pxPerMeter = 420;
    this.width = 500;
    this.height = 500;

    // Interactive state
    this.tool = "select"; // select | fit | sew | sa_notch | walk | add
    this.selectedPanelId = null;
    this.selectedEdge = null; // {panelId, edgeName}
    this.hoveredPanelId = null;
    this.hoveredEdge = null; // {panelId, edgeName}
    this.hoveredVertex = null; // {panelId, vertexIdx}
    this.hoveredSeamIds = new Set();

    // 2-step picking for Sew / Walk
    this.pendingEdgeA = null;
    this.lastWalkPair = null;

    // Drag states (pan, vertex resize, panel translate)
    this.drag = null;
    this.rafPending = false;

    this._bindEvents();
    this._bindPopovers();
    this._resize();
    this.requestRender();
  }

  Canvas2DController.prototype._bindEvents = function () {
    const self = this;

    window.addEventListener("resize", function () {
      self._resize();
      self.requestRender();
    });

    if (typeof ResizeObserver !== "undefined" && this.stage) {
      const ro = new ResizeObserver(function () {
        self._resize();
        self.requestRender();
      });
      ro.observe(this.stage);
    }

    if (this.toolbar) {
      this.toolbar.addEventListener("click", function (e) {
        const btn = e.target.closest("[data-tool]");
        if (!btn) return;
        self.setTool(btn.getAttribute("data-tool"));
      });
    }

    if (this.modeCancel) {
      this.modeCancel.addEventListener("click", function () {
        self.setTool("select");
      });
    }

    const btnZoomIn = document.getElementById("btn-2d-zoom-in");
    const btnZoomOut = document.getElementById("btn-2d-zoom-out");
    const btnFit = document.getElementById("btn-2d-fit");
    if (btnZoomIn) {
      btnZoomIn.addEventListener("click", function () {
        self._zoomAt(self.width * 0.5, self.height * 0.5, 1.25);
      });
    }
    if (btnZoomOut) {
      btnZoomOut.addEventListener("click", function () {
        self._zoomAt(self.width * 0.5, self.height * 0.5, 0.8);
      });
    }
    if (btnFit) {
      btnFit.addEventListener("click", function () {
        self.fitView();
      });
    }

    if (!this.canvas) return;

    this.canvas.addEventListener("contextmenu", function (e) {
      e.preventDefault();
    });

    this.canvas.addEventListener(
      "wheel",
      function (e) {
        e.preventDefault();
        const rect = self.canvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        const factor = Math.exp(-e.deltaY * 0.0014);
        self._zoomAt(mx, my, factor);
      },
      { passive: false }
    );

    this.canvas.addEventListener("mousedown", function (e) {
      const rect = self.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const world = self.screenToWorld(mx, my);

      // Middle/right click or Space/Shift pan
      if (e.button === 1 || e.button === 2 || e.shiftKey) {
        self.drag = {
          kind: "pan",
          startX: mx,
          startY: my,
          origCamX: self.camX,
          origCamY: self.camY,
        };
        return;
      }

      if (self.tool === "sew") {
        const edgeHit = self._hitTestEdge(mx, my);
        if (edgeHit) self._handleSewClick(edgeHit);
        return;
      }

      if (self.tool === "walk") {
        const edgeHit = self._hitTestEdge(mx, my);
        if (edgeHit) self._handleWalkClick(edgeHit);
        return;
      }

      if (self.tool === "sa_notch") {
        const edgeHit = self._hitTestEdge(mx, my);
        if (edgeHit) {
          self._handleNotchClick(edgeHit, world);
          return;
        }
      }

      // Select mode (or clicking canvas in popover modes)
      if (self.tool === "select") {
        const vHit = self._hitTestVertex(mx, my);
        if (vHit) {
          const panel = self._getPanel(vHit.panelId);
          if (panel) {
            self.selectedPanelId = panel.id;
            self.drag = {
              kind: "vertex",
              panel: panel,
              vertexIdx: vHit.vertexIdx,
              startWorld: world,
              curWorld: world,
              origBBox: panel.bbox,
              scaleU: 1.0,
              scaleV: 1.0,
            };
            self._updateInspector();
            self.requestRender();
            return;
          }
        }
      }

      const edgeHit = self._hitTestEdge(mx, my);
      const panelHit = self._hitTestPanel(world.x, world.y);

      if (edgeHit) {
        self.selectedPanelId = edgeHit.panelId;
        self.selectedEdge = { panelId: edgeHit.panelId, edgeName: edgeHit.edgeName };
        if (Studio.api) Studio.api.setSelection(edgeHit.panelId, self.selectedEdge);
        self._updateInspector();
        self.requestRender();
        return;
      }

      if (panelHit) {
        self.selectedPanelId = panelHit.id;
        self.selectedEdge = null;
        if (Studio.api) Studio.api.setSelection(panelHit.id, null);
        self._updateInspector();
        self.drag = {
          kind: "pan_or_panel",
          panel: panelHit,
          startX: mx,
          startY: my,
          startWorld: world,
          curWorld: world,
          origCamX: self.camX,
          origCamY: self.camY,
          moved: false,
        };
        self.requestRender();
        return;
      }

      // Empty background drag -> pan
      self.selectedEdge = null;
      self.drag = {
        kind: "pan",
        startX: mx,
        startY: my,
        origCamX: self.camX,
        origCamY: self.camY,
      };
      self._updateInspector();
      self.requestRender();
    });

    window.addEventListener("mousemove", function (e) {
      if (!self.canvas) return;
      const rect = self.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;

      if (self.drag) {
        if (self.drag.kind === "pan") {
          const dx = mx - self.drag.startX;
          const dy = my - self.drag.startY;
          self.camX = self.drag.origCamX - dx / self.pxPerMeter;
          self.camY = self.drag.origCamY + dy / self.pxPerMeter;
          self.requestRender();
          return;
        }
        if (self.drag.kind === "pan_or_panel") {
          const dpx = Math.hypot(mx - self.drag.startX, my - self.drag.startY);
          if (dpx > 4) {
            self.drag.moved = true;
            const wPt = self.screenToWorld(mx, my);
            self.drag.curWorld = wPt;
            self.requestRender();
          }
          return;
        }
        if (self.drag.kind === "vertex") {
          const wPt = self.screenToWorld(mx, my);
          self.drag.curWorld = wPt;
          const p = self.drag.panel;
          const off = self.panelOffsets[p.id] || { dx: 0, dy: 0 };
          const origPt = p.outer_loop[self.drag.vertexIdx];
          const bb = p.bbox;
          const cx = 0.5 * (bb.min_x + bb.max_x) + off.dx;
          const yMin = bb.min_y + off.dy;
          const oldDx = Math.abs(origPt[0] + off.dx - cx);
          const newDx = Math.abs(wPt.x - cx);
          const oldDy = Math.abs(origPt[1] + off.dy - yMin);
          const newDy = Math.abs(wPt.y - yMin);
          self.drag.scaleU = oldDx > 0.015 ? clamp(newDx / oldDx, 0.65, 1.45) : 1.0;
          self.drag.scaleV = oldDy > 0.015 ? clamp(newDy / oldDy, 0.65, 1.45) : 1.0;
          self.requestRender();
          return;
        }
      }

      // Hover hit-testing inside canvas bounds
      if (mx >= 0 && my >= 0 && mx <= self.width && my <= self.height) {
        const prevEdgeKey = self.hoveredEdge
          ? self.hoveredEdge.panelId + ":" + self.hoveredEdge.edgeName
          : "";
        const prevVKey = self.hoveredVertex
          ? self.hoveredVertex.panelId + ":" + self.hoveredVertex.vertexIdx
          : "";
        const prevP = self.hoveredPanelId;

        self.hoveredVertex = self.tool === "select" ? self._hitTestVertex(mx, my) : null;
        self.hoveredEdge = self._hitTestEdge(mx, my);
        const wPt = self.screenToWorld(mx, my);
        const pHit = self._hitTestPanel(wPt.x, wPt.y);
        self.hoveredPanelId = pHit ? pHit.id : null;

        // Collect all seams matching hovered edge so BOTH paired edges illuminate
        self.hoveredSeamIds.clear();
        if (self.hoveredEdge && self.scene && Array.isArray(self.scene.seams)) {
          self.scene.seams.forEach(function (seam) {
            if (self._seamTouchesEdge(seam, self.hoveredEdge.panelId, self.hoveredEdge.edgeName)) {
              self.hoveredSeamIds.add(seam.id);
            }
          });
        }

        // Update cursor affordance
        if (self.hoveredVertex) {
          self.canvas.style.cursor = "move";
        } else if (self.hoveredEdge) {
          self.canvas.style.cursor =
            self.tool === "sew" || self.tool === "walk" || self.tool === "sa_notch"
              ? "crosshair"
              : "pointer";
        } else if (self.hoveredPanelId) {
          self.canvas.style.cursor = "pointer";
        } else {
          self.canvas.style.cursor = "default";
        }

        const nextEdgeKey = self.hoveredEdge
          ? self.hoveredEdge.panelId + ":" + self.hoveredEdge.edgeName
          : "";
        const nextVKey = self.hoveredVertex
          ? self.hoveredVertex.panelId + ":" + self.hoveredVertex.vertexIdx
          : "";
        if (
          nextEdgeKey !== prevEdgeKey ||
          nextVKey !== prevVKey ||
          self.hoveredPanelId !== prevP
        ) {
          self.requestRender();
        }
      }
    });

    window.addEventListener("mouseup", async function () {
      if (!self.drag) return;
      const d = self.drag;
      self.drag = null;

      if (d.kind === "vertex") {
        const su = Number(d.scaleU.toFixed(4));
        const sv = Number(d.scaleV.toFixed(4));
        if (Math.abs(su - 1.0) > 0.008 || Math.abs(sv - 1.0) > 0.008) {
          try {
            await Studio.api.runCommand({
              type: "adjust_fit",
              panel_ids: [d.panel.id],
              scale_u: su,
              scale_v: sv,
            });
            Studio.api.toast(
              "已调整 " + d.panel.id + " 比例 (U×" + su.toFixed(2) + ", V×" + sv.toFixed(2) + ")",
              "ok"
            );
          } catch (err) {
            Studio.api.toast("顶点微调失败: " + err.message, "err");
          }
        }
        self.requestRender();
      } else if (d.kind === "pan_or_panel" && d.moved) {
        // Local 2D drafting sheet reposition (instant visual arrange on canvas)
        const off = self.panelOffsets[d.panel.id] || { dx: 0, dy: 0 };
        off.dx += d.curWorld.x - d.startWorld.x;
        off.dy += d.curWorld.y - d.startWorld.y;
        self.panelOffsets[d.panel.id] = off;
        self.requestRender();
      }
    });
  };

  Canvas2DController.prototype._bindPopovers = function () {
    const self = this;

    document.querySelectorAll("[data-close-popover]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        self.setTool("select");
      });
    });

    // --- Mode 2: Fit Adjustment sliders ---
    const fitSliders = [
      ["fit-waist", "fit-waist-val"],
      ["fit-bust", "fit-bust-val"],
      ["fit-hip", "fit-hip-val"],
      ["fit-length", "fit-length-val"],
      ["fit-sleeve", "fit-sleeve-val"],
    ];
    fitSliders.forEach(function (pair) {
      const inp = document.getElementById(pair[0]);
      const out = document.getElementById(pair[1]);
      if (inp && out) {
        inp.addEventListener("input", function () {
          const v = Number(inp.value);
          out.textContent = (v > 0 ? "+" : "") + v.toFixed(1) + " cm";
        });
      }
    });

    const btnFitReset = document.getElementById("btn-fit-reset");
    if (btnFitReset) {
      btnFitReset.addEventListener("click", function () {
        fitSliders.forEach(function (pair) {
          const inp = document.getElementById(pair[0]);
          const out = document.getElementById(pair[1]);
          if (inp) inp.value = "0";
          if (out) out.textContent = "0.0 cm";
        });
      });
    }

    const btnFitApply = document.getElementById("btn-fit-apply");
    if (btnFitApply) {
      btnFitApply.addEventListener("click", async function () {
        const targetEl = document.getElementById("fit-target");
        const target = targetEl ? targetEl.value : "*";
        const cmd = {
          type: "adjust_fit",
          waist_delta_cm: Number((document.getElementById("fit-waist") || {}).value || 0),
          bust_delta_cm: Number((document.getElementById("fit-bust") || {}).value || 0),
          hip_delta_cm: Number((document.getElementById("fit-hip") || {}).value || 0),
          length_delta_cm: Number((document.getElementById("fit-length") || {}).value || 0),
          sleeve_delta_cm: Number((document.getElementById("fit-sleeve") || {}).value || 0),
        };
        if (target && target !== "*") {
          cmd.panel_ids = [target];
        }
        if (
          cmd.waist_delta_cm === 0 &&
          cmd.bust_delta_cm === 0 &&
          cmd.hip_delta_cm === 0 &&
          cmd.length_delta_cm === 0 &&
          cmd.sleeve_delta_cm === 0
        ) {
          Studio.api.toast("请先拖动至少一个合体微调滑块", "warn");
          return;
        }
        try {
          await Studio.api.runCommand(cmd);
          Studio.api.toast("已完成 2D 合体微调", "ok");
          if (btnFitReset) btnFitReset.click();
        } catch (err) {
          Studio.api.toast("合体微调失败: " + err.message, "err");
        }
      });
    }

    // --- Mode 4: Seam Allowance & Notch ---
    document.querySelectorAll("[data-sa-preset]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const inp = document.getElementById("sa-mm-input");
        if (inp) inp.value = btn.getAttribute("data-sa-preset");
      });
    });

    async function applySA(scope) {
      const mm = Number((document.getElementById("sa-mm-input") || {}).value || 0);
      const cmd = { type: "set_seam_allowance", default_mm: mm };
      if (scope === "selected") {
        if (!self.selectedPanelId) {
          Studio.api.toast("请先点击选择一个裁片", "warn");
          return;
        }
        cmd.panel_ids = [self.selectedPanelId];
      } else {
        cmd.panel_ids = "*";
      }
      try {
        await Studio.api.runCommand(cmd);
        Studio.api.toast("已设置缝份 " + mm + " mm", "ok");
      } catch (err) {
        Studio.api.toast("设置缝份失败: " + err.message, "err");
      }
    }

    const btnSaSel = document.getElementById("btn-sa-apply-selected");
    const btnSaAll = document.getElementById("btn-sa-apply-all");
    if (btnSaSel) btnSaSel.addEventListener("click", function () { applySA("selected"); });
    if (btnSaAll) btnSaAll.addEventListener("click", function () { applySA("all"); });

    // --- Mode 5: Walk Result Card ---
    const btnWalkClose = document.getElementById("btn-walk-close");
    if (btnWalkClose) {
      btnWalkClose.addEventListener("click", function () {
        if (self.walkCard) self.walkCard.hidden = true;
      });
    }
    if (this.btnWalkTrue) {
      this.btnWalkTrue.addEventListener("click", async function () {
        if (!self.lastWalkPair) return;
        try {
          await Studio.api.runCommand({
            type: "walk_edges",
            panel_a: self.lastWalkPair.panel_a,
            edge_a: self.lastWalkPair.edge_a,
            panel_b: self.lastWalkPair.panel_b,
            edge_b: self.lastWalkPair.edge_b,
            true_mobile: true,
          });
          Studio.api.toast("已将目标边长度修顺对齐", "ok");
          if (self.walkCard) self.walkCard.hidden = true;
        } catch (err) {
          Studio.api.toast("修顺长度失败: " + err.message, "err");
        }
      });
    }

    // --- Mode 6: Add Component ---
    function targetPanelForAdd() {
      const sel = document.getElementById("add-target-panel");
      return (sel && sel.value) || self.selectedPanelId || undefined;
    }

    async function runAddComponent(payload, okMsg) {
      try {
        await Studio.api.runCommand(Object.assign({ type: "add_component" }, payload));
        Studio.api.toast(okMsg, "ok");
      } catch (err) {
        Studio.api.toast("添加部件失败: " + err.message, "err");
      }
    }

    const bindClick = function (id, fn) {
      const el = document.getElementById(id);
      if (el) el.addEventListener("click", fn);
    };

    bindClick("btn-add-pocket", function () {
      runAddComponent(
        {
          component: "patch_pocket",
          target_panel: targetPanelForAdd(),
          width_m: 0.11,
          height_m: 0.13,
        },
        "已添加 11×13cm 胸前贴袋并自动缝合"
      );
    });
    bindClick("btn-add-dart", function () {
      runAddComponent(
        {
          component: "dart",
          kind: "internal",
          target_panel: targetPanelForAdd(),
          length_m: 0.11,
          width_m: 0.022,
        },
        "已添加内部腰部省道"
      );
    });
    bindClick("btn-add-collar-lapel", function () {
      runAddComponent(
        { component: "collar", style: "lapel", target_panel: targetPanelForAdd() },
        "已添加西装翻领 (Lapel)"
      );
    });
    bindClick("btn-add-collar-sailor", function () {
      runAddComponent(
        { component: "collar", style: "sailor", target_panel: targetPanelForAdd() },
        "已添加海军领 (Sailor)"
      );
    });
    bindClick("btn-add-collar-hood", function () {
      runAddComponent(
        { component: "collar", style: "hood", target_panel: targetPanelForAdd() },
        "已添加连帽结构 (Hood)"
      );
    });
    bindClick("btn-add-pleats", function () {
      runAddComponent(
        {
          component: "pleats",
          pleat_type: "knife",
          pleat_count: 6,
          add_to_existing: true,
          target_panel: targetPanelForAdd(),
        },
        "已添加 6 褶刀褶线"
      );
    });

    // --- Mode 7: MD Core Simulation & Finishing ---
    function targetPanelForMd() {
      const sel = document.getElementById("md-target-panel");
      if (sel && sel.value) return sel.value;
      if (self.selectedPanelId) return self.selectedPanelId;
      const panels = (self.scene && self.scene.panels) || [];
      return panels.length ? panels[0].id : null;
    }

    async function runMdCmd(cmd, okMsg) {
      try {
        const res = await Studio.api.runCommand(cmd);
        Studio.api.toast(okMsg, "ok");
        return res;
      } catch (err) {
        Studio.api.toast("MD 指令失败: " + err.message, "err");
        return null;
      }
    }

    bindClick("btn-md-freeze", function () {
      const pid = targetPanelForMd();
      if (!pid) return;
      const p = self._getPanel(pid);
      const nextAction = p && p.frozen ? "unfreeze" : "freeze";
      runMdCmd(
        { type: "set_panel_sim_state", panel_ids: [pid], action: nextAction },
        (nextAction === "freeze" ? "已冻结裁片 " : "已解冻裁片 ") + pid
      );
    });

    bindClick("btn-md-strengthen", function () {
      const pid = targetPanelForMd();
      if (!pid) return;
      const p = self._getPanel(pid);
      const nextAction = p && p.strengthened ? "unstrengthen" : "strengthen";
      runMdCmd(
        { type: "set_panel_sim_state", panel_ids: [pid], action: nextAction, strengthen_scale: 10.0 },
        (nextAction === "strengthen" ? "已硬化裁片 " : "已取消硬化 ") + pid
      );
    });

    bindClick("btn-md-solidify", function () {
      const pid = targetPanelForMd();
      if (!pid) return;
      runMdCmd(
        { type: "set_panel_sim_state", panel_ids: [pid], action: "solidify", solidify_strength: 0.6 },
        "已对 " + pid + " 应用固化 (0.6)"
      );
    });

    bindClick("btn-md-press", function () {
      const pid = targetPanelForMd();
      if (!pid) return;
      runMdCmd(
        { type: "set_panel_sim_state", panel_ids: [pid], action: "press" },
        "已熨烫 " + pid + " 相关缝线为 180° 折缝"
      );
    });

    bindClick("btn-md-deactivate", function () {
      const pid = targetPanelForMd();
      if (!pid) return;
      const p = self._getPanel(pid);
      const nextAction = p && p.deactivated ? "activate" : "deactivate";
      runMdCmd(
        { type: "set_panel_sim_state", panel_ids: [pid], action: nextAction },
        (nextAction === "deactivate" ? "已停用裁片 " : "已重新启用裁片 ") + pid
      );
    });

    bindClick("btn-md-layer-clone", function () {
      const pid = targetPanelForMd();
      if (!pid) return;
      runMdCmd(
        { type: "layer_clone", panel_id: pid, direction: "over", sew_perimeter: true },
        "已向上层克隆裁片 " + pid + " 并缝合外周"
      );
    });

    bindClick("btn-md-auto-sew", function () {
      runMdCmd(
        { type: "auto_sew", length_tol_pct: 15.0, replace_existing: false },
        "已完成自动几何缝合推演"
      );
    });

    bindClick("btn-md-add-topstitch", function () {
      const pid = targetPanelForMd();
      const p = self._getPanel(pid);
      if (!p) return;
      let edgeName = null;
      if (self.selectedEdge && self.selectedEdge.panelId === pid) {
        edgeName = self.selectedEdge.edgeName;
      } else if (Array.isArray(p.named_edges) && p.named_edges.length) {
        edgeName = p.named_edges[0].name;
      }
      if (!edgeName) {
        Studio.api.toast("该裁片暂无可用命名边", "warn");
        return;
      }
      runMdCmd(
        {
          type: "manage_topstitch",
          op: "add",
          panel_id: pid,
          edge_name: edgeName,
          offset_mm: 5.0,
          stitch_length_mm: 4.0,
          rows: 1,
          color_hex: "#D97706",
        },
        "已在 " + pid + "." + edgeName + " 添加装饰明线"
      );
    });

    bindClick("btn-md-add-pin", function () {
      const pid = targetPanelForMd();
      if (!pid) return;
      runMdCmd(
        { type: "manage_pin", op: "add", panel_id: pid, uv: [0.5, 0.5], group: "studio" },
        "已在 " + pid + " 中心添加固定大头针"
      );
    });

    bindClick("btn-md-add-steam", function () {
      const pid = targetPanelForMd();
      if (!pid) return;
      runMdCmd(
        {
          type: "manage_steam_zone",
          op: "add",
          panel_id: pid,
          center_uv: [0.5, 0.5],
          radius_mm: 40.0,
          shrinkage: 0.92,
          hardness: 0.6,
        },
        "已在 " + pid + " 添加局部蒸汽缩皱区"
      );
    });

    bindClick("btn-md-thickness", function () {
      const pid = targetPanelForMd();
      if (!pid) return;
      const thk = Number((document.getElementById("md-thickness-input") || {}).value || 1.5);
      runMdCmd(
        { type: "set_panel_sim_state", panel_ids: [pid], action: "thickness", thickness_mm: thk },
        "已设置 " + pid + " 厚度为 " + thk.toFixed(1) + " mm"
      );
    });

    bindClick("btn-md-shrinkage", function () {
      const pid = targetPanelForMd();
      if (!pid) return;
      const pct = Number((document.getElementById("md-shrinkage-input") || {}).value || 100);
      const scale = clamp(pct / 100.0, 0.5, 1.5);
      runMdCmd(
        {
          type: "set_panel_sim_state",
          panel_ids: [pid],
          action: "shrinkage",
          shrinkage_warp: scale,
          shrinkage_weft: scale,
        },
        "已设置 " + pid + " 经纬缩水率 " + pct.toFixed(0) + "%"
      );
    });

    const zipSlider = document.getElementById("md-zipper-slider");
    const zipVal = document.getElementById("md-zipper-val");
    if (zipSlider && zipVal) {
      zipSlider.addEventListener("input", function () {
        zipVal.textContent = zipSlider.value + "%";
      });
    }

    bindClick("btn-md-add-zipper", function () {
      const ratio = clamp(Number((zipSlider && zipSlider.value) || 0) / 100.0, 0, 1);
      const existing = (self.scene && Array.isArray(self.scene.zippers) && self.scene.zippers) || [];
      if (existing.length) {
        const z = existing[0];
        runMdCmd(
          { type: "manage_zipper", op: "set_open", zipper_id: z.id, open_ratio: ratio },
          "已调整拉链 " + z.id + " 开合度至 " + Math.round(ratio * 100) + "%"
        );
        return;
      }
      const seams = (self.scene && self.scene.seams) || [];
      if (seams.length && seams[0].side_m && seams[0].side_m.length && seams[0].side_n && seams[0].side_n.length) {
        const a = seams[0].side_m[0];
        const b = seams[0].side_n[0];
        runMdCmd(
          {
            type: "manage_zipper",
            op: "add",
            panel_a: a.panel,
            edge_a: a.edge,
            panel_b: b.panel,
            edge_b: b.edge,
            open_ratio: ratio,
          },
          "已创建拉链 (" + a.panel + "." + a.edge + " ↔ " + b.panel + "." + b.edge + ")"
        );
      } else {
        Studio.api.toast("请先建立至少一条配对缝线后再添加拉链", "warn");
      }
    });
  };

  Canvas2DController.prototype.setTool = function (tool) {
    this.tool = tool || "select";
    this.pendingEdgeA = null;

    if (this.toolbar) {
      this.toolbar.querySelectorAll("[data-tool]").forEach(function (b) {
        b.classList.toggle("is-active", b.getAttribute("data-tool") === tool);
      });
    }

    // Toggle popovers
    const popMap = {
      fit: "popover-fit",
      sa_notch: "popover-sa-notch",
      add: "popover-add",
      md_core: "popover-md-core",
    };
    ["popover-fit", "popover-sa-notch", "popover-add", "popover-md-core"].forEach(function (id) {
      const el = document.getElementById(id);
      if (el) el.hidden = popMap[tool] !== id;
    });

    if (tool === "sew") {
      this._showBanner("缝合配对：1. 请在 2D 画布点击第一条边 (Edge A)");
    } else if (tool === "walk") {
      this._showBanner("滚边验长：1. 请点击基准边 (Edge A)");
    } else if (tool === "sa_notch") {
      this._showBanner("缝份/剪口：可在右侧设置缝份，或直接点击任意裁片边落点剪口");
    } else if (tool === "md_core") {
      this._showBanner("MD 仿真：可冻结/硬化/固化/熨烫裁片、层克隆、添加明线/大头针/蒸汽或控制拉链");
    } else {
      this._hideBanner();
    }

    this.requestRender();
  };

  Canvas2DController.prototype._showBanner = function (msg) {
    if (this.modeText) this.modeText.textContent = msg;
    if (this.modeBanner) this.modeBanner.hidden = false;
  };

  Canvas2DController.prototype._hideBanner = function () {
    if (this.modeBanner) this.modeBanner.hidden = true;
  };

  Canvas2DController.prototype._handleSewClick = async function (edgeHit) {
    if (!this.pendingEdgeA) {
      this.pendingEdgeA = edgeHit;
      this._showBanner(
        "缝合配对：已选 " +
          edgeHit.panelId +
          "." +
          edgeHit.edgeName +
          " → 2. 请点击配对边 (Edge B)"
      );
      this.requestRender();
      return;
    }

    const a = this.pendingEdgeA;
    const b = edgeHit;
    if (a.panelId === b.panelId && a.edgeName === b.edgeName) {
      Studio.api.toast("请选择另一条不同的边进行缝合", "warn");
      return;
    }
    this.pendingEdgeA = null;
    try {
      await Studio.api.runCommand({
        type: "manage_seam",
        op: "add",
        panel_a: a.panelId,
        edge_a: a.edgeName,
        panel_b: b.panelId,
        edge_b: b.edgeName,
      });
      Studio.api.toast(
        "已创建缝线：" + a.panelId + "." + a.edgeName + " ↔ " + b.panelId + "." + b.edgeName,
        "ok"
      );
      this._showBanner("缝合配对：完成！可继续点击下一组 Edge A");
    } catch (err) {
      Studio.api.toast("创建缝线失败: " + err.message, "err");
    }
  };

  Canvas2DController.prototype._handleWalkClick = async function (edgeHit) {
    if (!this.pendingEdgeA) {
      this.pendingEdgeA = edgeHit;
      this._showBanner(
        "滚边验长：已选基准边 " +
          edgeHit.panelId +
          "." +
          edgeHit.edgeName +
          " → 2. 请点击待验边 (Edge B)"
      );
      this.requestRender();
      return;
    }

    const a = this.pendingEdgeA;
    const b = edgeHit;
    this.pendingEdgeA = null;
    try {
      const resp = await Studio.api.runCommand({
        type: "walk_edges",
        panel_a: a.panelId,
        edge_a: a.edgeName,
        panel_b: b.panelId,
        edge_b: b.edgeName,
      });
      const data = (resp && resp.result && resp.result.data) || (resp && resp.data) || {};
      const rep = data.walk_report || {};
      const frame = data.walk_frame || {};
      const lenA =
        rep.length_a_m !== undefined
          ? Number(rep.length_a_m) * 1000
          : this._edgeLengthMm(a.panelId, a.edgeName);
      const lenB =
        rep.length_b_m !== undefined
          ? Number(rep.length_b_m) * 1000
          : this._edgeLengthMm(b.panelId, b.edgeName);
      const diffMm =
        frame.arc_length_diff_mm !== undefined
          ? Number(frame.arc_length_diff_mm)
          : Math.abs(lenB - lenA);
      const easePct = lenA > 1e-3 ? ((lenB - lenA) / lenA) * 100 : 0;

      this.lastWalkPair = {
        panel_a: a.panelId,
        edge_a: a.edgeName,
        panel_b: b.panelId,
        edge_b: b.edgeName,
      };

      if (this.walkBody && this.walkCard) {
        this.walkBody.innerHTML =
          '<div class="walk-metric"><span>Edge A (' +
          this._esc(a.panelId + "." + a.edgeName) +
          ")</span><strong>" +
          lenA.toFixed(1) +
          " mm</strong></div>" +
          '<div class="walk-metric"><span>Edge B (' +
          this._esc(b.panelId + "." + b.edgeName) +
          ")</span><strong>" +
          lenB.toFixed(1) +
          " mm</strong></div>" +
          '<div class="walk-metric"><span>弧长差 ΔLength</span><strong>' +
          diffMm.toFixed(2) +
          " mm</strong></div>" +
          '<div class="walk-metric"><span>吃势比例 Ease Ratio</span><strong>' +
          (easePct >= 0 ? "+" : "") +
          easePct.toFixed(2) +
          "%</strong></div>";
        this.walkCard.hidden = false;
      }
      this._showBanner("滚边验长完成：Δ" + diffMm.toFixed(2) + " mm");
    } catch (err) {
      Studio.api.toast("滚边验长失败: " + err.message, "err");
    }
  };

  Canvas2DController.prototype._handleNotchClick = async function (edgeHit, world) {
    const panel = this._getPanel(edgeHit.panelId);
    if (!panel) return;
    const pts = getEdgePoints(panel, edgeHit.edgeName, this.panelOffsets[panel.id]);
    const proj = projectPointOnPolyline(world.x, world.y, pts);
    const shape = (document.getElementById("notch-shape-select") || {}).value || "slit";
    const depth = Number((document.getElementById("notch-depth-input") || {}).value || 4);
    try {
      await Studio.api.runCommand({
        type: "add_notch",
        panel_id: edgeHit.panelId,
        edge_name: edgeHit.edgeName,
        t: Number(proj.u.toFixed(3)),
        shape: shape,
        depth_mm: depth,
      });
      Studio.api.toast(
        "已在 " + edgeHit.panelId + "." + edgeHit.edgeName + " (t=" + proj.u.toFixed(2) + ") 添加剪口",
        "ok"
      );
    } catch (err) {
      Studio.api.toast("添加剪口失败: " + err.message, "err");
    }
  };

  Canvas2DController.prototype._esc = function (str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  };

  Canvas2DController.prototype._edgeLengthMm = function (panelId, edgeName) {
    const p = this._getPanel(panelId);
    if (!p) return 0;
    const pts = getEdgePoints(p, edgeName, this.panelOffsets[panelId]);
    return polylineLength(pts) * 1000;
  };

  Canvas2DController.prototype._resize = function () {
    if (!this.canvas || !this.stage) return;
    const rect = this.stage.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(100, Math.floor(rect.width));
    const h = Math.max(100, Math.floor(rect.height));
    if (this.canvas.width !== Math.floor(w * dpr) || this.canvas.height !== Math.floor(h * dpr)) {
      this.canvas.width = Math.floor(w * dpr);
      this.canvas.height = Math.floor(h * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    this.width = w;
    this.height = h;
  };

  Canvas2DController.prototype.worldToScreen = function (wx, wy) {
    return {
      x: this.width * 0.5 + (wx - this.camX) * this.pxPerMeter,
      y: this.height * 0.5 - (wy - this.camY) * this.pxPerMeter,
    };
  };

  Canvas2DController.prototype.screenToWorld = function (sx, sy) {
    return {
      x: this.camX + (sx - this.width * 0.5) / this.pxPerMeter,
      y: this.camY - (sy - this.height * 0.5) / this.pxPerMeter,
    };
  };

  Canvas2DController.prototype._zoomAt = function (sx, sy, factor) {
    const before = this.screenToWorld(sx, sy);
    this.pxPerMeter = clamp(this.pxPerMeter * factor, 90, 3200);
    const after = this.screenToWorld(sx, sy);
    this.camX += before.x - after.x;
    this.camY += before.y - after.y;
    this._updateScaleBar();
    this.requestRender();
  };

  Canvas2DController.prototype._computeSheetLayout = function (panels) {
    const gap = 0.095; // 9.5 cm drafting sheet gutter
    const cols = panels.length <= 2 ? panels.length : Math.min(3, Math.ceil(Math.sqrt(panels.length)));
    const rows = [];
    for (let i = 0; i < panels.length; i += cols) {
      rows.push(panels.slice(i, i + cols));
    }

    const offsets = {};
    let curY = 0;
    for (let r = 0; r < rows.length; r++) {
      const row = rows[r];
      let rowH = 0;
      let totalW = 0;
      for (let c = 0; c < row.length; c++) {
        const bb = row[c].bbox || { width: 0.3, height: 0.4, min_x: 0, min_y: 0 };
        rowH = Math.max(rowH, bb.height || 0.3);
        totalW += (bb.width || 0.3) + (c > 0 ? gap : 0);
      }
      let curX = -totalW * 0.5;
      for (let c = 0; c < row.length; c++) {
        const p = row[c];
        const bb = p.bbox || { width: 0.3, height: 0.4, min_x: 0, min_y: 0 };
        offsets[p.id] = {
          dx: curX - bb.min_x,
          dy: curY - bb.max_y,
        };
        curX += (bb.width || 0.3) + gap;
      }
      curY -= rowH + gap;
    }
    this.panelOffsets = offsets;
  };

  Canvas2DController.prototype.fitView = function () {
    if (!this.scene || !this.scene.panels || !this.scene.panels.length) return;
    let minX = Infinity,
      minY = Infinity,
      maxX = -Infinity,
      maxY = -Infinity;
    const self = this;
    this.scene.panels.forEach(function (p) {
      const off = self.panelOffsets[p.id] || { dx: 0, dy: 0 };
      const bb = p.bbox;
      if (!bb) return;
      minX = Math.min(minX, bb.min_x + off.dx);
      maxX = Math.max(maxX, bb.max_x + off.dx);
      minY = Math.min(minY, bb.min_y + off.dy);
      maxY = Math.max(maxY, bb.max_y + off.dy);
    });
    if (!Number.isFinite(minX)) return;

    const spanX = Math.max(maxX - minX, 0.25);
    const spanY = Math.max(maxY - minY, 0.25);
    const padX = Math.max(this.width - 90, 140);
    const padY = Math.max(this.height - 120, 140);
    this.pxPerMeter = clamp(Math.min(padX / spanX, padY / spanY), 110, 1800);
    this.camX = 0.5 * (minX + maxX);
    this.camY = 0.5 * (minY + maxY);
    this._updateScaleBar();
    this.requestRender();
  };

  Canvas2DController.prototype.updateFromState = function (state) {
    this.scene = state.scene2d;
    const panels = (this.scene && this.scene.panels) || [];

    // Populate panel dropdowns in Fit, Add & MD Core popovers
    const fitSel = document.getElementById("fit-target");
    const addSel = document.getElementById("add-target-panel");
    const mdSel = document.getElementById("md-target-panel");
    if (fitSel) {
      const prev = fitSel.value;
      fitSel.innerHTML = '<option value="*">全部相关裁片 (All)</option>';
      panels.forEach(function (p) {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = p.id;
        fitSel.appendChild(opt);
      });
      if (prev && fitSel.querySelector('option[value="' + prev + '"]')) fitSel.value = prev;
    }
    const syncPanelSelect = function (sel, selectedId) {
      if (!sel) return;
      const prevVal = sel.value;
      sel.innerHTML = "";
      panels.forEach(function (p) {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = p.id;
        sel.appendChild(opt);
      });
      if (prevVal && sel.querySelector('option[value="' + prevVal + '"]')) {
        sel.value = prevVal;
      } else if (selectedId && sel.querySelector('option[value="' + selectedId + '"]')) {
        sel.value = selectedId;
      }
    };
    syncPanelSelect(addSel, this.selectedPanelId);
    syncPanelSelect(mdSel, this.selectedPanelId);

    // Sync zipper slider if zippers exist
    const zips = (this.scene && Array.isArray(this.scene.zippers) && this.scene.zippers) || [];
    const zipSlider = document.getElementById("md-zipper-slider");
    const zipVal = document.getElementById("md-zipper-val");
    if (zips.length && zipSlider && zipVal) {
      const pct = Math.round(clamp(Number(zips[0].open_ratio || 0), 0, 1) * 100);
      zipSlider.value = String(pct);
      zipVal.textContent = pct + "%";
    }

    const newKey = panels
      .map(function (p) {
        return p.id;
      })
      .join("|");
    if (newKey !== this.layoutKey) {
      this.layoutKey = newKey;
      this._computeSheetLayout(panels);
      this.fitView();
    } else {
      // Ensure any missing offset exists
      const self = this;
      panels.forEach(function (p) {
        if (!self.panelOffsets[p.id]) self._computeSheetLayout(panels);
      });
    }

    if (panels.length && !this._getPanel(this.selectedPanelId)) {
      this.selectedPanelId = panels[0].id;
    }

    this._updateInspector();
    this._updateScaleBar();
    this.requestRender();
  };

  Canvas2DController.prototype._getPanel = function (id) {
    if (!this.scene || !this.scene.panels || !id) return null;
    for (let i = 0; i < this.scene.panels.length; i++) {
      if (this.scene.panels[i].id === id) return this.scene.panels[i];
    }
    return null;
  };

  Canvas2DController.prototype._seamTouchesEdge = function (seam, panelId, edgeName) {
    const check = function (list) {
      for (let i = 0; i < list.length; i++) {
        if (list[i].panel === panelId && list[i].edge === edgeName) return true;
      }
      return false;
    };
    return check(seam.side_m || []) || check(seam.side_n || []);
  };

  Canvas2DController.prototype._hitTestVertex = function (mx, my) {
    if (!this.scene || !this.scene.panels) return null;
    const thresh = 9;
    for (let i = 0; i < this.scene.panels.length; i++) {
      const p = this.scene.panels[i];
      if (p.id !== this.selectedPanelId) continue;
      const off = this.panelOffsets[p.id] || { dx: 0, dy: 0 };
      const loop = p.outer_loop || [];
      for (let k = 0; k < loop.length; k++) {
        const sc = this.worldToScreen(loop[k][0] + off.dx, loop[k][1] + off.dy);
        if (dist2(mx, my, sc.x, sc.y) <= thresh * thresh) {
          return { panelId: p.id, vertexIdx: k };
        }
      }
    }
    return null;
  };

  Canvas2DController.prototype._hitTestEdge = function (mx, my) {
    if (!this.scene || !this.scene.panels) return null;
    let best = null;
    let bestDist = 9;
    for (let i = 0; i < this.scene.panels.length; i++) {
      const p = this.scene.panels[i];
      const off = this.panelOffsets[p.id] || { dx: 0, dy: 0 };
      const named = p.named_edges || [];
      for (let eIdx = 0; eIdx < named.length; eIdx++) {
        const edge = named[eIdx];
        const pts = getEdgePoints(p, edge.name, off);
        for (let k = 0; k < pts.length - 1; k++) {
          const a = this.worldToScreen(pts[k][0], pts[k][1]);
          const b = this.worldToScreen(pts[k + 1][0], pts[k + 1][1]);
          const hit = pointToSeg(mx, my, a.x, a.y, b.x, b.y);
          if (hit.dist < bestDist) {
            bestDist = hit.dist;
            best = { panelId: p.id, edgeName: edge.name };
          }
        }
      }
    }
    return best;
  };

  Canvas2DController.prototype._hitTestPanel = function (wx, wy) {
    if (!this.scene || !this.scene.panels) return null;
    for (let i = this.scene.panels.length - 1; i >= 0; i--) {
      const p = this.scene.panels[i];
      const off = this.panelOffsets[p.id] || { dx: 0, dy: 0 };
      const poly = (p.outer_loop || []).map(function (pt) {
        return [pt[0] + off.dx, pt[1] + off.dy];
      });
      if (poly.length >= 3 && pointInPolygon(wx, wy, poly)) {
        return p;
      }
    }
    return null;
  };

  Canvas2DController.prototype._updateScaleBar = function () {
    if (this.zoomPct) {
      this.zoomPct.textContent = Math.round((this.pxPerMeter / 420) * 100) + "%";
    }
    if (!this.scaleLine || !this.scaleLabel) return;
    const candidatesM = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5];
    let chosen = 0.1;
    for (let i = 0; i < candidatesM.length; i++) {
      const px = candidatesM[i] * this.pxPerMeter;
      if (px >= 42 && px <= 110) {
        chosen = candidatesM[i];
        break;
      }
    }
    const barPx = Math.round(chosen * this.pxPerMeter);
    this.scaleLine.style.width = clamp(barPx, 30, 120) + "px";
    this.scaleLabel.textContent =
      chosen < 0.05 ? Math.round(chosen * 1000) + " mm" : Math.round(chosen * 100) + " cm";
  };

  Canvas2DController.prototype._updateInspector = function () {
    if (!this.inspector) return;
    const p = this._getPanel(this.selectedPanelId);
    if (!p) {
      this.inspector.hidden = true;
      return;
    }
    const bb = p.bbox || { width: 0, height: 0 };
    const wCm = (bb.width * 100).toFixed(1);
    const hCm = (bb.height * 100).toFixed(1);
    const mdTags = [];
    if (p.frozen) mdTags.push("冻结");
    if (p.strengthened) mdTags.push("硬化");
    if (p.deactivated) mdTags.push("停用");
    if (Number(p.solidify_strength || 0) > 0) {
      mdTags.push("固化 " + Number(p.solidify_strength).toFixed(1));
    }
    const alerts = (this.scene && Array.isArray(this.scene.seam_length_alerts) && this.scene.seam_length_alerts) || [];
    const activeAlerts = alerts.filter(function (a) {
      return Boolean(a.alert || a.exceeds_threshold || Number(a.diff_mm || 0) > 25.4);
    });

    let html =
      "<div><strong>" +
      this._esc(p.id) +
      "</strong> · " +
      this._esc(p.fabric || "cotton_poplin") +
      "</div>" +
      '<div class="insp-row"><span>尺寸 W×H</span><span>' +
      wCm +
      " × " +
      hCm +
      " cm</span></div>" +
      '<div class="insp-row"><span>缝份 SA / 纱向</span><span>' +
      Number(p.seam_allowance_default_mm || 0).toFixed(0) +
      " mm · " +
      Number(p.grain_deg || 0).toFixed(0) +
      "°</span></div>" +
      '<div class="insp-row"><span>厚度 / 缩水</span><span>' +
      Number(p.thickness_mm || 1.0).toFixed(1) +
      " mm · " +
      Math.round(Number(p.shrinkage_warp || 1.0) * 100) +
      "%</span></div>" +
      '<div class="insp-row"><span>顶点 / 剪口 / 内部线</span><span>' +
      (p.outer_loop ? p.outer_loop.length : 0) +
      " / " +
      (p.notches ? p.notches.length : 0) +
      " / " +
      (p.internal_lines ? p.internal_lines.length : 0) +
      "</span></div>";

    if (mdTags.length) {
      html +=
        '<div class="insp-row"><span>MD 状态</span><strong>' +
        this._esc(mdTags.join(" · ")) +
        "</strong></div>";
    }
    if (activeAlerts.length) {
      html +=
        '<div class="insp-row"><span>缝长告警 (&gt;25.4mm)</span><strong style="color:#dc2626">' +
        activeAlerts.length +
        " 条</strong></div>";
    }

    if (this.selectedEdge && this.selectedEdge.panelId === p.id) {
      const lenMm = this._edgeLengthMm(p.id, this.selectedEdge.edgeName);
      html +=
        '<div class="insp-row"><span>选中边</span><strong>' +
        this._esc(this.selectedEdge.edgeName) +
        " (" +
        lenMm.toFixed(1) +
        " mm)</strong></div>";
    }

    this.inspector.innerHTML = html;
    this.inspector.hidden = false;
  };

  Canvas2DController.prototype.requestRender = function () {
    if (this.rafPending) return;
    this.rafPending = true;
    const self = this;
    window.requestAnimationFrame(function () {
      self.rafPending = false;
      self.render();
    });
  };

  Canvas2DController.prototype._drawGrid = function (ctx) {
    const w = this.width;
    const h = this.height;
    const stepM = this.pxPerMeter > 700 ? 0.01 : this.pxPerMeter > 250 ? 0.05 : 0.1;
    const majorEvery = stepM === 0.01 ? 5 : 2;

    const tl = this.screenToWorld(0, 0);
    const br = this.screenToWorld(w, h);
    const startX = Math.floor(tl.x / stepM) * stepM;
    const endX = Math.ceil(br.x / stepM) * stepM;
    const startY = Math.floor(br.y / stepM) * stepM;
    const endY = Math.ceil(tl.y / stepM) * stepM;

    ctx.save();
    ctx.lineWidth = 1;
    for (let x = startX; x <= endX + 1e-6; x += stepM) {
      const sx = Math.round(this.worldToScreen(x, 0).x) + 0.5;
      const isMajor = Math.round(x / stepM) % majorEvery === 0;
      ctx.strokeStyle = isMajor ? "#e2e8f0" : "#f1f5f9";
      ctx.beginPath();
      ctx.moveTo(sx, 0);
      ctx.lineTo(sx, h);
      ctx.stroke();
    }
    for (let y = startY; y <= endY + 1e-6; y += stepM) {
      const sy = Math.round(this.worldToScreen(0, y).y) + 0.5;
      const isMajor = Math.round(y / stepM) % majorEvery === 0;
      ctx.strokeStyle = isMajor ? "#e2e8f0" : "#f1f5f9";
      ctx.beginPath();
      ctx.moveTo(0, sy);
      ctx.lineTo(w, sy);
      ctx.stroke();
    }
    ctx.restore();
  };

  Canvas2DController.prototype._drawGrainline = function (ctx, panel, off) {
    const bb = panel.bbox;
    if (!bb) return;
    const cx = 0.5 * (bb.min_x + bb.max_x) + off.dx;
    const cy = 0.5 * (bb.min_y + bb.max_y) + off.dy;
    const halfLen = Math.min(bb.height * 0.24, 0.085);
    if (halfLen < 0.012) return;

    const rad = ((Number(panel.grain_deg) || 0) * Math.PI) / 180;
    const dx = Math.sin(rad) * halfLen;
    const dy = Math.cos(rad) * halfLen;
    const p1 = this.worldToScreen(cx - dx, cy - dy);
    const p2 = this.worldToScreen(cx + dx, cy + dy);

    ctx.save();
    ctx.strokeStyle = "rgba(100, 116, 139, 0.65)";
    ctx.fillStyle = "rgba(100, 116, 139, 0.65)";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(p2.x, p2.y);
    ctx.stroke();

    const drawHead = function (tip, tail) {
      const ang = Math.atan2(tip.y - tail.y, tip.x - tail.x);
      const sz = 5;
      ctx.beginPath();
      ctx.moveTo(tip.x, tip.y);
      ctx.lineTo(tip.x - sz * Math.cos(ang - 0.45), tip.y - sz * Math.sin(ang - 0.45));
      ctx.lineTo(tip.x - sz * Math.cos(ang + 0.45), tip.y - sz * Math.sin(ang + 0.45));
      ctx.closePath();
      ctx.fill();
    };
    drawHead(p2, p1);
    drawHead(p1, p2);
    ctx.restore();
  };

  Canvas2DController.prototype._drawNotches = function (ctx, panel, off) {
    const notches = panel.notches || [];
    if (!notches.length) return;
    const bb = panel.bbox || { min_x: 0, max_x: 0, min_y: 0, max_y: 0 };
    const pcx = 0.5 * (bb.min_x + bb.max_x) + off.dx;
    const pcy = 0.5 * (bb.min_y + bb.max_y) + off.dy;

    ctx.save();
    ctx.strokeStyle = "#dc2626";
    ctx.fillStyle = "#dc2626";
    ctx.lineWidth = 1.6;

    for (let i = 0; i < notches.length; i++) {
      const n = notches[i];
      const pts = getEdgePoints(panel, n.edge, off);
      const ev = evalPolylineAtU(pts, Number(n.u !== undefined ? n.u : 0.5));
      if (!ev) continue;

      // Inward normal toward panel center
      let nx = -ev.ty;
      let ny = ev.tx;
      if (nx * (pcx - ev.x) + ny * (pcy - ev.y) < 0) {
        nx = -nx;
        ny = -ny;
      }

      const depthM = Math.max(0.006, (Number(n.depth_mm) || 4) / 1000);
      const halfWM = Math.max(0.003, ((Number(n.width_mm) || 3) / 1000) * 0.65);
      const base = this.worldToScreen(ev.x, ev.y);
      const tip = this.worldToScreen(ev.x + nx * depthM, ev.y + ny * depthM);

      const shape = String(n.shape || "slit").toLowerCase();
      if (shape.indexOf("v") === 0) {
        const lPt = this.worldToScreen(ev.x - ev.tx * halfWM, ev.y - ev.ty * halfWM);
        const rPt = this.worldToScreen(ev.x + ev.tx * halfWM, ev.y + ev.ty * halfWM);
        ctx.beginPath();
        ctx.moveTo(lPt.x, lPt.y);
        ctx.lineTo(tip.x, tip.y);
        ctx.lineTo(rPt.x, rPt.y);
        ctx.stroke();
      } else if (shape.indexOf("t") === 0) {
        const barL = this.worldToScreen(
          ev.x + nx * depthM - ev.tx * halfWM,
          ev.y + ny * depthM - ev.ty * halfWM
        );
        const barR = this.worldToScreen(
          ev.x + nx * depthM + ev.tx * halfWM,
          ev.y + ny * depthM + ev.ty * halfWM
        );
        ctx.beginPath();
        ctx.moveTo(base.x, base.y);
        ctx.lineTo(tip.x, tip.y);
        ctx.moveTo(barL.x, barL.y);
        ctx.lineTo(barR.x, barR.y);
        ctx.stroke();
      } else {
        ctx.beginPath();
        ctx.moveTo(base.x, base.y);
        ctx.lineTo(tip.x, tip.y);
        ctx.stroke();
      }
    }
    ctx.restore();
  };

  Canvas2DController.prototype.render = function () {
    if (!this.ctx) return;
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.width, this.height);
    this._drawGrid(ctx);

    if (!this.scene || !Array.isArray(this.scene.panels) || !this.scene.panels.length) {
      ctx.save();
      ctx.fillStyle = "#64748b";
      ctx.font = "13px -apple-system, BlinkMacSystemFont, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("暂无 2D 纸样，请选择模板生成或使用右侧 Copilot 指令", this.width * 0.5, this.height * 0.5);
      ctx.restore();
      return;
    }

    const self = this;
    const panels = this.scene.panels;
    const seams = this.scene.seams || [];

    // Build seam length alert lookup (> 25.4mm highlighted in red)
    const alertBySeamId = {};
    (this.scene.seam_length_alerts || []).forEach(function (al) {
      if (al && (al.alert || al.exceeds_threshold || Number(al.diff_mm || 0) > 25.4)) {
        alertBySeamId[al.seam_id || al.id] = al;
      }
    });

    // 1. Draw each panel (Cut Line, Fill, Sew Line, Holes, Internal Lines, Grainline, Notches, Label)
    panels.forEach(function (panel) {
      const baseOff = self.panelOffsets[panel.id] || { dx: 0, dy: 0 };
      const off = { dx: baseOff.dx, dy: baseOff.dy };
      if (self.drag && self.drag.kind === "pan_or_panel" && self.drag.moved && self.drag.panel.id === panel.id) {
        off.dx += self.drag.curWorld.x - self.drag.startWorld.x;
        off.dy += self.drag.curWorld.y - self.drag.startWorld.y;
      }

      const isSelected = panel.id === self.selectedPanelId;
      const isHovered = panel.id === self.hoveredPanelId;

      // Cut Line (outer seam-allowance outline, dashed coral/red)
      if (Array.isArray(panel.cut_loop) && panel.cut_loop.length >= 3) {
        ctx.save();
        ctx.beginPath();
        panel.cut_loop.forEach(function (pt, idx) {
          const sc = self.worldToScreen(pt[0] + off.dx, pt[1] + off.dy);
          if (idx === 0) ctx.moveTo(sc.x, sc.y);
          else ctx.lineTo(sc.x, sc.y);
        });
        ctx.closePath();
        ctx.fillStyle = "rgba(239, 68, 68, 0.045)";
        ctx.fill();
        ctx.strokeStyle = "#ef4444";
        ctx.lineWidth = 1.3;
        ctx.setLineDash([6, 4]);
        ctx.stroke();
        ctx.restore();
      }

      // Sew Line (outer_loop solid crisp stroke, tinted for MD Core states)
      const loop = panel.outer_loop || [];
      if (loop.length >= 3) {
        const fabMeta =
          (Studio.api && Studio.api.FABRIC_META && Studio.api.FABRIC_META[panel.fabric]) || null;
        let tintFill = fabMeta
          ? "rgba(" +
            fabMeta.color[0] +
            "," +
            fabMeta.color[1] +
            "," +
            fabMeta.color[2] +
            "," +
            (isSelected ? "0.18" : "0.10") + ")"
          : isSelected
          ? "rgba(37, 99, 235, 0.11)"
          : "rgba(255, 255, 255, 0.88)";
        let strokeCol = isSelected ? "#2563eb" : isHovered ? "#334155" : "#1e293b";
        if (panel.frozen) {
          tintFill = "rgba(56, 189, 248, 0.24)";
          strokeCol = "#0284c7";
        } else if (panel.strengthened) {
          tintFill = "rgba(245, 158, 11, 0.24)";
          strokeCol = "#d97706";
        }

        ctx.save();
        if (panel.deactivated) {
          ctx.globalAlpha = 0.45;
          ctx.setLineDash([6, 4]);
        }
        ctx.beginPath();
        loop.forEach(function (pt, idx) {
          const sc = self.worldToScreen(pt[0] + off.dx, pt[1] + off.dy);
          if (idx === 0) ctx.moveTo(sc.x, sc.y);
          else ctx.lineTo(sc.x, sc.y);
        });
        ctx.closePath();
        ctx.fillStyle = "#ffffff";
        ctx.fill();
        ctx.fillStyle = tintFill;
        ctx.fill();
        ctx.strokeStyle = strokeCol;
        ctx.lineWidth = isSelected ? 2.1 : 1.65;
        ctx.stroke();
        ctx.restore();
      }

      // Holes
      (panel.holes || []).forEach(function (hole) {
        if (!Array.isArray(hole) || hole.length < 3) return;
        ctx.save();
        ctx.beginPath();
        hole.forEach(function (pt, idx) {
          const sc = self.worldToScreen(pt[0] + off.dx, pt[1] + off.dy);
          if (idx === 0) ctx.moveTo(sc.x, sc.y);
          else ctx.lineTo(sc.x, sc.y);
        });
        ctx.closePath();
        ctx.fillStyle = "#f8fafc";
        ctx.fill();
        ctx.strokeStyle = "#64748b";
        ctx.lineWidth = 1.25;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.restore();
      });

      // Internal Lines (amber for darts/stitch, purple for folds/pleats)
      (panel.internal_lines || []).forEach(function (ln) {
        const pts = ln.points_2d || [];
        if (pts.length < 2) return;
        const isFold =
          (ln.fold_angle_deg !== null && ln.fold_angle_deg !== undefined && Number(ln.fold_strength || 0) > 0) ||
          String(ln.id || "").toLowerCase().indexOf("pleat") !== -1;
        ctx.save();
        ctx.beginPath();
        pts.forEach(function (pt, idx) {
          const sc = self.worldToScreen(pt[0] + off.dx, pt[1] + off.dy);
          if (idx === 0) ctx.moveTo(sc.x, sc.y);
          else ctx.lineTo(sc.x, sc.y);
        });
        ctx.strokeStyle = isFold ? "#7c3aed" : "#d97706";
        ctx.lineWidth = 1.5;
        ctx.setLineDash(isFold ? [5, 3] : [3, 2]);
        ctx.stroke();
        ctx.restore();
      });

      // Grainline & Notches
      self._drawGrainline(ctx, panel, off);
      self._drawNotches(ctx, panel, off);

      // Panel title label at centroid
      const bb = panel.bbox;
      if (bb) {
        const center = self.worldToScreen(
          0.5 * (bb.min_x + bb.max_x) + off.dx,
          bb.max_y + off.dy + 0.016
        );
        ctx.save();
        ctx.font = "600 11.5px -apple-system, BlinkMacSystemFont, sans-serif";
        ctx.textAlign = "center";
        ctx.fillStyle = panel.frozen ? "#0369a1" : panel.strengthened ? "#b45309" : isSelected ? "#1d4ed8" : "#334155";
        const saTag =
          Number(panel.seam_allowance_default_mm || 0) > 0
            ? " · SA " + Number(panel.seam_allowance_default_mm).toFixed(0) + "mm"
            : "";
        const mdTag =
          (panel.frozen ? " [冻结]" : "") +
          (panel.strengthened ? " [硬化]" : "") +
          (panel.deactivated ? " [停用]" : "");
        ctx.fillText(panel.id + saTag + mdTag, center.x, center.y);
        ctx.restore();
      }
    });

    // 1b. Decorative Topstitch Polylines
    (this.scene.topstitch_polylines || []).forEach(function (ts) {
      const off = self.panelOffsets[ts.panel_id] || { dx: 0, dy: 0 };
      const rows = Array.isArray(ts.polylines) ? ts.polylines : Array.isArray(ts.points_2d) ? [ts.points_2d] : [];
      const col = ts.color_hex || "#d97706";
      rows.forEach(function (pts) {
        if (!Array.isArray(pts) || pts.length < 2) return;
        ctx.save();
        ctx.beginPath();
        pts.forEach(function (pt, idx) {
          const sc = self.worldToScreen(pt[0] + off.dx, pt[1] + off.dy);
          if (idx === 0) ctx.moveTo(sc.x, sc.y);
          else ctx.lineTo(sc.x, sc.y);
        });
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.4;
        ctx.setLineDash([4, 3]);
        ctx.stroke();
        ctx.restore();
      });
    });

    // 1c. MD Steam Zones & 2D Pins
    (this.scene.steam_zones || []).forEach(function (sz) {
      const p = self._getPanel(sz.panel_id);
      if (!p || !p.bbox) return;
      const off = self.panelOffsets[p.id] || { dx: 0, dy: 0 };
      const uv = Array.isArray(sz.center_uv) ? sz.center_uv : [0.5, 0.5];
      const wx = p.bbox.min_x + clamp(Number(uv[0]), 0, 1) * p.bbox.width + off.dx;
      const wy = p.bbox.min_y + clamp(Number(uv[1]), 0, 1) * p.bbox.height + off.dy;
      const sc = self.worldToScreen(wx, wy);
      const rPx = Math.max(8, ((Number(sz.radius_mm) || 40) / 1000) * self.pxPerMeter);
      ctx.save();
      ctx.beginPath();
      ctx.arc(sc.x, sc.y, rPx, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(124, 58, 237, 0.12)";
      ctx.fill();
      ctx.strokeStyle = "#7c3aed";
      ctx.lineWidth = 1.25;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.restore();
    });

    (this.scene.pins || []).forEach(function (pin) {
      const p = self._getPanel(pin.panel_id);
      if (!p || !p.bbox) return;
      const off = self.panelOffsets[p.id] || { dx: 0, dy: 0 };
      const uv = Array.isArray(pin.uv) ? pin.uv : [0.5, 0.5];
      const wx = p.bbox.min_x + clamp(Number(uv[0]), 0, 1) * p.bbox.width + off.dx;
      const wy = p.bbox.min_y + clamp(Number(uv[1]), 0, 1) * p.bbox.height + off.dy;
      const sc = self.worldToScreen(wx, wy);
      ctx.save();
      ctx.beginPath();
      ctx.arc(sc.x, sc.y, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = "#ef4444";
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.restore();
    });

    // 2. Color-coded matched seam overlays + >25.4mm alert red highlights + hover pair Bezier link
    seams.forEach(function (seam) {
      const isHighlighted = self.hoveredSeamIds.has(seam.id);
      const alertInfo = alertBySeamId[seam.id] || null;
      const color = alertInfo ? "#dc2626" : seam.color_hex || "#2563EB";
      const midsM = [];
      const midsN = [];

      const drawSide = function (refs, midOut) {
        (refs || []).forEach(function (ref) {
          const panel = self._getPanel(ref.panel);
          if (!panel) return;
          const off = self.panelOffsets[panel.id] || { dx: 0, dy: 0 };
          const pts = getEdgePoints(panel, ref.edge, off);
          if (pts.length < 2) return;

          ctx.save();
          ctx.beginPath();
          pts.forEach(function (pt, idx) {
            const sc = self.worldToScreen(pt[0], pt[1]);
            if (idx === 0) ctx.moveTo(sc.x, sc.y);
            else ctx.lineTo(sc.x, sc.y);
          });
          ctx.strokeStyle = color;
          ctx.lineWidth = isHighlighted ? 4.4 : alertInfo ? 3.6 : 2.6;
          ctx.globalAlpha = isHighlighted || alertInfo ? 1.0 : 0.72;
          ctx.lineCap = "round";
          ctx.stroke();
          ctx.restore();

          const mid = evalPolylineAtU(pts, 0.5);
          if (mid) midOut.push(self.worldToScreen(mid.x, mid.y));
        });
      };

      drawSide(seam.side_m, midsM);
      drawSide(seam.side_n, midsN);

      if (alertInfo && midsM.length) {
        const pt = midsM[0];
        const txt = "Δ" + Number(alertInfo.diff_mm || 0).toFixed(1) + "mm";
        ctx.save();
        ctx.font = "700 10px ui-monospace, Menlo, monospace";
        const tw = ctx.measureText(txt).width + 8;
        ctx.fillStyle = "#dc2626";
        ctx.fillRect(pt.x - tw * 0.5, pt.y - 16, tw, 15);
        ctx.fillStyle = "#ffffff";
        ctx.textAlign = "center";
        ctx.fillText(txt, pt.x, pt.y - 5);
        ctx.restore();
      }

      if (isHighlighted && midsM.length && midsN.length) {
        const a = midsM[0];
        const b = midsN[0];
        const ctrlX = (a.x + b.x) * 0.5;
        const ctrlY = Math.min(a.y, b.y) - 34;
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.quadraticCurveTo(ctrlX, ctrlY, b.x, b.y);
        ctx.stroke();
        ctx.restore();
      }
    });

    // 3. Pending Edge A highlight (Sew / Walk mode) & Hovered/Selected Named Edge pill
    const highlightEdges = [];
    if (this.pendingEdgeA) highlightEdges.push({ ref: this.pendingEdgeA, color: "#2563eb", tag: "A" });
    if (this.hoveredEdge) highlightEdges.push({ ref: this.hoveredEdge, color: "#0f172a", tag: "" });

    highlightEdges.forEach(function (item) {
      const p = self._getPanel(item.ref.panelId);
      if (!p) return;
      const off = self.panelOffsets[p.id] || { dx: 0, dy: 0 };
      const pts = getEdgePoints(p, item.ref.edgeName, off);
      if (pts.length < 2) return;
      ctx.save();
      ctx.beginPath();
      pts.forEach(function (pt, idx) {
        const sc = self.worldToScreen(pt[0], pt[1]);
        if (idx === 0) ctx.moveTo(sc.x, sc.y);
        else ctx.lineTo(sc.x, sc.y);
      });
      ctx.strokeStyle = item.tag === "A" ? "#2563eb" : "#0ea5e9";
      ctx.lineWidth = 4;
      ctx.stroke();

      const mid = evalPolylineAtU(pts, 0.5);
      if (mid) {
        const sc = self.worldToScreen(mid.x, mid.y);
        const lenMm = (polylineLength(pts) * 1000).toFixed(0);
        const label =
          (item.tag ? "[" + item.tag + "] " : "") + item.ref.edgeName + " · " + lenMm + "mm";
        ctx.font = "600 10.5px ui-monospace, Menlo, monospace";
        const tw = ctx.measureText(label).width + 10;
        ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
        ctx.fillRect(sc.x - tw * 0.5, sc.y - 20, tw, 17);
        ctx.fillStyle = "#ffffff";
        ctx.textAlign = "center";
        ctx.fillText(label, sc.x, sc.y - 8);
      }
      ctx.restore();
    });

    // 4. Vertex handles on selected panel in Select mode + live drag ghost preview
    const selPanel = this._getPanel(this.selectedPanelId);
    if (selPanel && this.tool === "select") {
      const off = this.panelOffsets[selPanel.id] || { dx: 0, dy: 0 };
      const loop = selPanel.outer_loop || [];

      // Ghost preview when dragging vertex
      if (this.drag && this.drag.kind === "vertex" && this.drag.panel.id === selPanel.id) {
        const bb = selPanel.bbox;
        const cx = 0.5 * (bb.min_x + bb.max_x);
        const yMin = bb.min_y;
        const su = this.drag.scaleU;
        const sv = this.drag.scaleV;

        ctx.save();
        ctx.beginPath();
        loop.forEach(function (pt, idx) {
          const nx = cx + (pt[0] - cx) * su + off.dx;
          const ny = yMin + (pt[1] - yMin) * sv + off.dy;
          const sc = self.worldToScreen(nx, ny);
          if (idx === 0) ctx.moveTo(sc.x, sc.y);
          else ctx.lineTo(sc.x, sc.y);
        });
        ctx.closePath();
        ctx.strokeStyle = "#2563eb";
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 3]);
        ctx.stroke();
        ctx.restore();
      }

      // Draw crisp vertex handles
      loop.forEach(function (pt, idx) {
        const sc = self.worldToScreen(pt[0] + off.dx, pt[1] + off.dy);
        const isVH =
          self.hoveredVertex &&
          self.hoveredVertex.panelId === selPanel.id &&
          self.hoveredVertex.vertexIdx === idx;
        ctx.save();
        ctx.beginPath();
        ctx.arc(sc.x, sc.y, isVH ? 5 : 3.5, 0, Math.PI * 2);
        ctx.fillStyle = isVH ? "#2563eb" : "#ffffff";
        ctx.fill();
        ctx.strokeStyle = "#2563eb";
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.restore();
      });

      // Subtle named edge labels on selected panel when zoomed in
      if (this.pxPerMeter >= 300) {
        (selPanel.named_edges || []).forEach(function (edge) {
          const pts = getEdgePoints(selPanel, edge.name, off);
          const mid = evalPolylineAtU(pts, 0.5);
          if (!mid) return;
          const sc = self.worldToScreen(mid.x, mid.y);
          ctx.save();
          ctx.font = "500 10px -apple-system, BlinkMacSystemFont, sans-serif";
          ctx.textAlign = "center";
          ctx.fillStyle = "rgba(71, 85, 105, 0.85)";
          ctx.fillText(edge.name, sc.x, sc.y - 4);
          ctx.restore();
        });
      }
    }
  };

  Studio.Canvas2DController = Canvas2DController;
})();
