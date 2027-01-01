/* MRelay Studio v0.4.0 — Native HTML5 Canvas 3D Live Drape Viewport
 * Zero external CDN dependencies. 60 FPS perspective projection, smooth Orbit/Pan/Zoom,
 * depth-sorted lit triangle rasterizer (directional + rim + ambient + Phong specular),
 * fabric swatch shading, MD Core state tinting (frozen cyan, strengthened amber,
 * deactivated ghost), 3D pin/tack overlays, Strain/Fit Heatmap, wireframe overlay,
 * translucent/custom OBJ avatar mesh, and live bottom health telemetry pills.
 */

(function () {
  "use strict";

  const Studio = (window.MRelayStudio = window.MRelayStudio || {});

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function blendRGB(base, target, ratio) {
    return [
      Math.round(lerp(base[0], target[0], ratio)),
      Math.round(lerp(base[1], target[1], ratio)),
      Math.round(lerp(base[2], target[2], ratio)),
    ];
  }

  // Smooth Strain (%) -> RGB color ramp:
  // <= -5% deep blue -> 0% emerald -> +4% amber -> >= +10% crimson
  function strainToRGB(strainPct) {
    const s = clamp(Number(strainPct) || 0, -6, 12);
    if (s <= 0) {
      const t = (s + 6) / 6; // 0..1 from -6% to 0%
      return [
        Math.round(lerp(37, 16, t)),
        Math.round(lerp(99, 185, t)),
        Math.round(lerp(235, 129, t)),
      ];
    }
    if (s <= 4) {
      const t = s / 4; // 0..1 from 0% to 4%
      return [
        Math.round(lerp(16, 245, t)),
        Math.round(lerp(185, 158, t)),
        Math.round(lerp(129, 11, t)),
      ];
    }
    const t = clamp((s - 4) / 8, 0, 1); // 0..1 from 4% to 12%
    return [
      Math.round(lerp(245, 239, t)),
      Math.round(lerp(158, 68, t)),
      Math.round(lerp(11, 68, t)),
    ];
  }

  function getFabricStyle(fabricName) {
    const meta = Studio.api && Studio.api.FABRIC_META ? Studio.api.FABRIC_META : {};
    return (
      meta[fabricName] || {
        color: [148, 168, 198],
        shininess: 18,
        spec: 0.14,
      }
    );
  }

  // Subtle procedural fallback mannequin torso when undraped and backend has not sent avatar_mesh yet
  function buildFallbackMannequin() {
    const rings = [
      { y: 0.08, rx: 0.125, rz: 0.095 },
      { y: 0.45, rx: 0.135, rz: 0.105 },
      { y: 0.80, rx: 0.165, rz: 0.115 }, // hip
      { y: 1.02, rx: 0.118, rz: 0.088 }, // waist
      { y: 1.24, rx: 0.152, rz: 0.112 }, // bust
      { y: 1.38, rx: 0.172, rz: 0.092 }, // shoulder
      { y: 1.44, rx: 0.062, rz: 0.058 }, // neck base
      { y: 1.50, rx: 0.056, rz: 0.054 }, // neck top
    ];
    const segs = 18;
    const verts = [];
    const tris = [];
    for (let r = 0; r < rings.length; r++) {
      const ring = rings[r];
      for (let s = 0; s < segs; s++) {
        const a = (s / segs) * Math.PI * 2;
        verts.push([Math.cos(a) * ring.rx, ring.y, Math.sin(a) * ring.rz]);
      }
    }
    for (let r = 0; r < rings.length - 1; r++) {
      const row0 = r * segs;
      const row1 = (r + 1) * segs;
      for (let s = 0; s < segs; s++) {
        const ns = (s + 1) % segs;
        tris.push([row0 + s, row0 + ns, row1 + ns]);
        tris.push([row0 + s, row1 + ns, row1 + s]);
      }
    }
    return { vertices: verts, triangles: tris };
  }

  function Viewport3DController() {
    this.canvas = document.getElementById("canvas-3d");
    this.stage = document.getElementById("stage-3d");
    this.ctx = this.canvas ? this.canvas.getContext("2d") : null;

    this.fabricSelect = document.getElementById("fabric-select");
    this.viewModeGroup = document.getElementById("view-mode-group");
    this.toggleAvatar = document.getElementById("toggle-avatar");
    this.btnReset = document.getElementById("btn-3d-reset");
    this.strainLegend = document.getElementById("strain-legend");
    this.emptyOverlay = document.getElementById("viewport3d-empty");
    this.mdStatusEl = document.getElementById("viewport3d-md-status");

    this.viewMode = "shaded"; // shaded | strain | wireframe
    this.showAvatar = true;

    // Camera spherical orbit state (meters, Y-up)
    this.cam = {
      yaw: 0.32,
      pitch: 0.16,
      distance: 1.95,
      target: [0, 1.05, 0],
      fovRad: (40 * Math.PI) / 180,
    };
    this.defaultCam = {
      yaw: 0.32,
      pitch: 0.16,
      distance: 1.95,
      target: [0, 1.05, 0],
    };

    this.dragState = null;
    this.rafPending = false;
    this.fallbackAvatar = buildFallbackMannequin();

    // Cached processed geometry
    this.garmentData = null;
    this.avatarData = null;
    this.panelColorByVert = null;
    this.panelSpecByVert = null;
    this.panelAlphaByVert = null;
    this.mdPins = [];
    this.mdTacks = [];

    this._bindEvents();
    this._resize();
    this.requestRender();
  }

  Viewport3DController.prototype._bindEvents = function () {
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

    if (this.canvas) {
      this.canvas.addEventListener("contextmenu", function (e) {
        e.preventDefault();
      });

      this.canvas.addEventListener("mousedown", function (e) {
        const isPan = e.shiftKey || e.button === 1 || e.button === 2;
        self.dragState = {
          mode: isPan ? "pan" : "orbit",
          lastX: e.clientX,
          lastY: e.clientY,
        };
      });

      window.addEventListener("mousemove", function (e) {
        if (!self.dragState) return;
        const dx = e.clientX - self.dragState.lastX;
        const dy = e.clientY - self.dragState.lastY;
        self.dragState.lastX = e.clientX;
        self.dragState.lastY = e.clientY;

        if (self.dragState.mode === "orbit") {
          self.cam.yaw -= dx * 0.008;
          self.cam.pitch = clamp(self.cam.pitch + dy * 0.007, -1.35, 1.35);
        } else {
          const basis = self._cameraBasis();
          const panScale = self.cam.distance * 0.0014;
          self.cam.target[0] -= basis.right[0] * dx * panScale - basis.up[0] * dy * panScale;
          self.cam.target[1] -= basis.right[1] * dx * panScale - basis.up[1] * dy * panScale;
          self.cam.target[2] -= basis.right[2] * dx * panScale - basis.up[2] * dy * panScale;
        }
        self.requestRender();
      });

      window.addEventListener("mouseup", function () {
        self.dragState = null;
      });

      this.canvas.addEventListener(
        "wheel",
        function (e) {
          e.preventDefault();
          const factor = Math.exp(e.deltaY * 0.0011);
          self.cam.distance = clamp(self.cam.distance * factor, 0.45, 7.5);
          self.requestRender();
        },
        { passive: false }
      );
    }

    if (this.viewModeGroup) {
      this.viewModeGroup.addEventListener("click", function (e) {
        const btn = e.target.closest("[data-view-mode]");
        if (!btn) return;
        self.setViewMode(btn.getAttribute("data-view-mode"));
      });
    }

    if (this.toggleAvatar) {
      this.toggleAvatar.addEventListener("change", function () {
        self.showAvatar = Boolean(self.toggleAvatar.checked);
        self.requestRender();
      });
    }

    if (this.btnReset) {
      this.btnReset.addEventListener("click", function () {
        self.resetCamera();
      });
    }

    document.querySelectorAll("[data-cam-view]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const preset = btn.getAttribute("data-cam-view");
        if (preset === "front") {
          self.cam.yaw = 0.0;
          self.cam.pitch = 0.06;
        } else if (preset === "side") {
          self.cam.yaw = Math.PI * 0.5;
          self.cam.pitch = 0.06;
        } else if (preset === "back") {
          self.cam.yaw = Math.PI;
          self.cam.pitch = 0.06;
        } else {
          self.cam.yaw = 0.42;
          self.cam.pitch = 0.2;
        }
        self.requestRender();
      });
    });

    if (this.fabricSelect) {
      this.fabricSelect.addEventListener("change", async function () {
        const fab = self.fabricSelect.value;
        if (!fab || !Studio.api) return;
        try {
          Studio.api.toast("正在切换面料为 " + fab + " ...", "ok");
          await Studio.api.runCommand({
            type: "assign_fabric",
            fabric: fab,
            panel_ids: "*",
          });
          const autoDrapeEl = document.getElementById("copilot-auto-drape");
          if (autoDrapeEl && autoDrapeEl.checked && self.garmentData) {
            await Studio.api.drape();
          }
        } catch (err) {
          Studio.api.toast("切换面料失败: " + err.message, "err");
        }
      });
    }
  };

  Viewport3DController.prototype._resize = function () {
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

  Viewport3DController.prototype.setViewMode = function (mode) {
    this.viewMode = mode || "shaded";
    if (this.viewModeGroup) {
      this.viewModeGroup.querySelectorAll("[data-view-mode]").forEach(function (b) {
        b.classList.toggle("is-active", b.getAttribute("data-view-mode") === mode);
      });
    }
    if (this.strainLegend) {
      this.strainLegend.hidden = this.viewMode !== "strain";
    }
    this.requestRender();
  };

  Viewport3DController.prototype.resetCamera = function () {
    this.cam.yaw = this.defaultCam.yaw;
    this.cam.pitch = this.defaultCam.pitch;
    this.cam.distance = this.defaultCam.distance;
    this.cam.target = this.defaultCam.target.slice();
    this.requestRender();
  };

  Viewport3DController.prototype._fitCameraToBounds = function (verts) {
    if (!verts || !verts.length) return;
    let minX = Infinity,
      minY = Infinity,
      minZ = Infinity;
    let maxX = -Infinity,
      maxY = -Infinity,
      maxZ = -Infinity;
    for (let i = 0; i < verts.length; i++) {
      const v = verts[i];
      if (!v || v.length < 3) continue;
      const x = v[0],
        y = v[1],
        z = v[2];
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) continue;
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
    }
    if (!Number.isFinite(minX)) return;
    const cx = 0.5 * (minX + maxX);
    const cy = 0.5 * (minY + maxY);
    const cz = 0.5 * (minZ + maxZ);
    const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 0.35);
    this.defaultCam.target = [cx, cy, cz];
    this.defaultCam.distance = clamp(span * 1.9, 0.8, 3.8);
    if (!this._hasAutoFramed) {
      this._hasAutoFramed = true;
      this.resetCamera();
    }
  };

  Viewport3DController.prototype.updateFromState = function (state) {
    const scene3d = state.scene3d;
    const scene2d = state.scene2d;
    const summary = state.summary;

    // Sync fabric dropdown to active primary fabric
    if (this.fabricSelect && summary && Array.isArray(summary.fabrics) && summary.fabrics.length) {
      const firstFab = summary.fabrics[0];
      if (this.fabricSelect.querySelector('option[value="' + firstFab + '"]')) {
        this.fabricSelect.value = firstFab;
      }
    }

    // Build panel->fabric & MD state lookup from 2D & 3D scenes
    const panelFabricMap = {};
    const panelStateMap = {};
    if (scene2d && Array.isArray(scene2d.panels)) {
      scene2d.panels.forEach(function (p) {
        panelFabricMap[p.id] = p.fabric || "cotton_poplin";
        panelStateMap[p.id] = {
          frozen: Boolean(p.frozen),
          strengthened: Boolean(p.strengthened),
          deactivated: Boolean(p.deactivated),
          solidify_strength: Number(p.solidify_strength || 0),
          thickness_mm: Number(p.thickness_mm || 0),
        };
      });
    }
    if (scene3d && scene3d.panel_states && typeof scene3d.panel_states === "object") {
      Object.keys(scene3d.panel_states).forEach(function (pid) {
        panelStateMap[pid] = Object.assign({}, panelStateMap[pid] || {}, scene3d.panel_states[pid]);
      });
    }

    this.mdPins = (scene3d && Array.isArray(scene3d.pins) ? scene3d.pins : scene2d && scene2d.pins) || [];
    this.mdTacks = (scene3d && Array.isArray(scene3d.tacks) ? scene3d.tacks : scene2d && scene2d.tacks) || [];

    if (scene3d && Array.isArray(scene3d.vertices) && scene3d.vertices.length > 0) {
      this.garmentData = scene3d;
      this.avatarData = scene3d.avatar_mesh || state.avatarMesh || this.fallbackAvatar;
      if (this.emptyOverlay) this.emptyOverlay.hidden = true;

      // Build per-vertex fabric color, specular & alpha lookup from panel_vertex_offsets
      const nV = scene3d.vertices.length;
      const colors = new Array(nV);
      const specs = new Float32Array(nV);
      const alphas = new Float32Array(nV);
      const fallbackFab =
        (summary && summary.fabrics && summary.fabrics[0]) || "cotton_poplin";
      const defaultStyle = getFabricStyle(fallbackFab);
      for (let i = 0; i < nV; i++) {
        colors[i] = defaultStyle.color;
        specs[i] = defaultStyle.spec;
        alphas[i] = 1.0;
      }

      const offsets = scene3d.panel_vertex_offsets || {};
      const entries = Object.keys(offsets)
        .map(function (pid) {
          return { id: pid, start: Number(offsets[pid]) || 0 };
        })
        .sort(function (a, b) {
          return a.start - b.start;
        });

      for (let eIdx = 0; eIdx < entries.length; eIdx++) {
        const pid = entries[eIdx].id;
        const start = entries[eIdx].start;
        const end = eIdx + 1 < entries.length ? entries[eIdx + 1].start : nV;
        const fab = panelFabricMap[pid] || fallbackFab;
        const st = getFabricStyle(fab);
        const pState = panelStateMap[pid] || {};
        // Subtle per-panel shade variation so multi-panel garments read cleanly
        const tint = (eIdx % 3 - 1) * 6;
        let col = [
          clamp(st.color[0] + tint, 20, 245),
          clamp(st.color[1] + tint, 20, 245),
          clamp(st.color[2] + tint, 20, 245),
        ];
        let specVal = st.spec;
        let alphaVal = 1.0;
        if (pState.frozen) {
          // Cool cyan tint for frozen panels (matching MD Freeze visualization)
          col = blendRGB(col, [56, 189, 248], 0.58);
          specVal = Math.max(specVal, 0.24);
        } else if (pState.strengthened) {
          // Warm amber tint for strengthened panels (matching MD Strengthen visualization)
          col = blendRGB(col, [245, 158, 11], 0.55);
        }
        if (pState.deactivated) {
          alphaVal = 0.22;
        }
        for (let vi = start; vi < Math.min(end, nV); vi++) {
          colors[vi] = col;
          specs[vi] = specVal;
          alphas[vi] = alphaVal;
        }
      }
      this.panelColorByVert = colors;
      this.panelSpecByVert = specs;
      this.panelAlphaByVert = alphas;

      this._fitCameraToBounds(scene3d.vertices);
    } else {
      this.garmentData = null;
      this.panelAlphaByVert = null;
      this.avatarData = state.avatarMesh || this.fallbackAvatar;
      if (this.emptyOverlay) this.emptyOverlay.hidden = false;
      if (this.avatarData && this.avatarData.vertices) {
        this._fitCameraToBounds(this.avatarData.vertices);
      }
    }

    this._updateMdStatus(scene3d, scene2d, summary, panelStateMap);
    this._updateTelemetry(scene3d, summary);
    this.requestRender();
  };

  Viewport3DController.prototype._updateMdStatus = function (scene3d, scene2d, summary, panelStateMap) {
    if (!this.mdStatusEl) return;
    const badges = [];
    const customAvatar = Boolean(
      (scene3d && scene3d.avatar_obj_loaded) || (summary && summary.avatar_obj_loaded)
    );
    if (customAvatar) {
      badges.push({ cls: "md-badge-3d", text: "OBJ 人台" });
    }

    let frozenN = 0;
    let strengthN = 0;
    let deactN = 0;
    Object.keys(panelStateMap || {}).forEach(function (pid) {
      const s = panelStateMap[pid] || {};
      if (s.frozen) frozenN++;
      if (s.strengthened) strengthN++;
      if (s.deactivated) deactN++;
    });
    if (frozenN > 0) badges.push({ cls: "md-badge-3d md-badge-frozen", text: "冻结 " + frozenN });
    if (strengthN > 0) badges.push({ cls: "md-badge-3d md-badge-strength", text: "硬化 " + strengthN });
    if (deactN > 0) badges.push({ cls: "md-badge-3d", text: "停用 " + deactN });

    const zips = (scene3d && Array.isArray(scene3d.zippers) ? scene3d.zippers : scene2d && scene2d.zippers) || [];
    zips.forEach(function (z) {
      const pct = Math.round(clamp(Number(z.open_ratio || 0), 0, 1) * 100);
      badges.push({ cls: "md-badge-3d", text: "拉链 " + (z.id || "zip") + " " + pct + "%" });
    });

    if (this.mdPins.length > 0) {
      badges.push({ cls: "md-badge-3d", text: "大头针 " + this.mdPins.length });
    }
    if (this.mdTacks.length > 0) {
      badges.push({ cls: "md-badge-3d", text: "假缝 " + this.mdTacks.length });
    }

    if (!badges.length) {
      this.mdStatusEl.innerHTML = "";
      this.mdStatusEl.hidden = true;
      return;
    }
    this.mdStatusEl.innerHTML = "";
    const self = this;
    badges.forEach(function (b) {
      const sp = document.createElement("span");
      sp.className = b.cls;
      sp.textContent = b.text;
      self.mdStatusEl.appendChild(sp);
    });
    this.mdStatusEl.hidden = false;
  };

  Viewport3DController.prototype._setPill = function (pillId, valId, text, level) {
    const pill = document.getElementById(pillId);
    const val = document.getElementById(valId);
    if (val) val.textContent = text;
    if (pill) {
      pill.classList.remove("tele-ok", "tele-warn", "tele-err");
      if (level) pill.classList.add("tele-" + level);
    }
  };

  Viewport3DController.prototype._updateTelemetry = function (scene3d, summary) {
    const diag =
      (scene3d && scene3d.diagnostics) ||
      (summary && summary.last_drape_diagnostics) ||
      null;

    if (!scene3d && !diag) {
      this._setPill("pill-mesh", "tele-mesh-val", "--", null);
      this._setPill("pill-pen", "tele-pen-val", "-- mm", null);
      this._setPill("pill-strain", "tele-strain-val", "-- %", null);
      this._setPill("pill-gap", "tele-gap-val", "-- mm", null);
      this._setPill("pill-inv", "tele-inv-val", "--", null);
      return;
    }

    const nV = scene3d && scene3d.vertices ? scene3d.vertices.length : 0;
    const nT = scene3d && scene3d.triangles ? scene3d.triangles.length : 0;
    this._setPill("pill-mesh", "tele-mesh-val", nV + "V / " + nT + "T", nV > 0 ? "ok" : null);

    if (diag) {
      const pen = Number(diag.max_penetration_mm || 0);
      const strain = Number(diag.max_strain_pct || 0);
      const gap = Number(diag.max_seam_gap_mm || 0);
      const inv = Number(diag.layer_inversions || 0);

      this._setPill(
        "pill-pen",
        "tele-pen-val",
        pen.toFixed(2) + " mm",
        pen <= 0.5 ? "ok" : pen <= 2.0 ? "warn" : "err"
      );
      this._setPill(
        "pill-strain",
        "tele-strain-val",
        strain.toFixed(1) + " %",
        strain <= 5.0 ? "ok" : strain <= 12.0 ? "warn" : "err"
      );
      this._setPill(
        "pill-gap",
        "tele-gap-val",
        gap.toFixed(2) + " mm",
        gap <= 1.0 ? "ok" : gap <= 3.0 ? "warn" : "err"
      );
      this._setPill(
        "pill-inv",
        "tele-inv-val",
        String(inv),
        inv === 0 ? "ok" : "err"
      );
    }
  };

  Viewport3DController.prototype._cameraBasis = function () {
    const yaw = this.cam.yaw;
    const pitch = this.cam.pitch;
    const dist = this.cam.distance;
    const cp = Math.cos(pitch);
    const sp = Math.sin(pitch);
    const sy = Math.sin(yaw);
    const cy = Math.cos(yaw);

    const pos = [
      this.cam.target[0] + dist * cp * sy,
      this.cam.target[1] + dist * sp,
      this.cam.target[2] + dist * cp * cy,
    ];

    // Forward vector from camera toward target
    let fx = this.cam.target[0] - pos[0];
    let fy = this.cam.target[1] - pos[1];
    let fz = this.cam.target[2] - pos[2];
    const flen = Math.hypot(fx, fy, fz) || 1;
    fx /= flen;
    fy /= flen;
    fz /= flen;

    // Right = normalize(forward x worldUp(0,1,0))
    let rx = -fz;
    let ry = 0;
    let rz = fx;
    const rlen = Math.hypot(rx, rz) || 1;
    rx /= rlen;
    rz /= rlen;

    // Up = right x forward
    const ux = ry * fz - rz * fy;
    const uy = rz * fx - rx * fz;
    const uz = rx * fy - ry * fx;

    return {
      pos: pos,
      forward: [fx, fy, fz],
      right: [rx, ry, rz],
      up: [ux, uy, uz],
    };
  };

  Viewport3DController.prototype.requestRender = function () {
    if (this.rafPending) return;
    this.rafPending = true;
    const self = this;
    window.requestAnimationFrame(function () {
      self.rafPending = false;
      self.render();
    });
  };

  Viewport3DController.prototype._projectVertices = function (verts, basis, focal, cx, cy) {
    const n = verts.length;
    const sx = new Float32Array(n);
    const sy = new Float32Array(n);
    const cz = new Float32Array(n);
    const px = basis.pos[0],
      py = basis.pos[1],
      pz = basis.pos[2];
    const rx = basis.right[0],
      ry = basis.right[1],
      rz = basis.right[2];
    const ux = basis.up[0],
      uy = basis.up[1],
      uz = basis.up[2];
    const fx = basis.forward[0],
      fy = basis.forward[1],
      fz = basis.forward[2];

    for (let i = 0; i < n; i++) {
      const v = verts[i];
      const dx = v[0] - px;
      const dy = v[1] - py;
      const dz = v[2] - pz;
      const z = dx * fx + dy * fy + dz * fz;
      cz[i] = z;
      if (z > 0.05) {
        const inv = focal / z;
        sx[i] = cx + (dx * rx + dy * ry + dz * rz) * inv;
        sy[i] = cy - (dx * ux + dy * uy + dz * uz) * inv;
      } else {
        sx[i] = NaN;
        sy[i] = NaN;
      }
    }
    return { sx: sx, sy: sy, cz: cz };
  };

  Viewport3DController.prototype._drawFloorGrid = function (ctx, basis, focal, cx, cy) {
    const floorY = 0.0;
    const half = 0.9;
    const step = 0.15;
    ctx.save();
    ctx.lineWidth = 1;

    const proj = function (x, y, z) {
      const dx = x - basis.pos[0];
      const dy = y - basis.pos[1];
      const dz = z - basis.pos[2];
      const camZ = dx * basis.forward[0] + dy * basis.forward[1] + dz * basis.forward[2];
      if (camZ <= 0.1) return null;
      const inv = focal / camZ;
      return [
        cx + (dx * basis.right[0] + dy * basis.right[1] + dz * basis.right[2]) * inv,
        cy - (dx * basis.up[0] + dy * basis.up[1] + dz * basis.up[2]) * inv,
      ];
    };

    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    for (let v = -half; v <= half + 1e-4; v += step) {
      const p1 = proj(v, floorY, -half);
      const p2 = proj(v, floorY, half);
      if (p1 && p2) {
        ctx.beginPath();
        ctx.moveTo(p1[0], p1[1]);
        ctx.lineTo(p2[0], p2[1]);
        ctx.stroke();
      }
      const q1 = proj(-half, floorY, v);
      const q2 = proj(half, floorY, v);
      if (q1 && q2) {
        ctx.beginPath();
        ctx.moveTo(q1[0], q1[1]);
        ctx.lineTo(q2[0], q2[1]);
        ctx.stroke();
      }
    }
    ctx.restore();
  };

  Viewport3DController.prototype.render = function () {
    if (!this.ctx) return;
    const ctx = this.ctx;
    const w = this.width || 400;
    const h = this.height || 400;
    ctx.clearRect(0, 0, w, h);

    const basis = this._cameraBasis();
    const focal = (0.5 * h) / Math.tan(this.cam.fovRad * 0.5);
    const cx = w * 0.5;
    const cy = h * 0.52;

    this._drawFloorGrid(ctx, basis, focal, cx, cy);

    // Key light (upper front-right), fill light (left), rim light (rear)
    const keyL = [0.46, 0.72, 0.52];
    const fillL = [-0.62, 0.35, 0.70];
    const rimL = [-0.30, 0.45, -0.84];

    // Collect draw triangles from both avatar (if visible) and garment for proper depth sorting
    const drawList = [];

    const pushMesh = function (verts, tris, kind, strainArr, vertColors, vertSpecs, vertAlphas) {
      if (!verts || !tris || !verts.length || !tris.length) return;
      const proj = this._projectVertices(verts, basis, focal, cx, cy);
      const sx = proj.sx,
        sy = proj.sy,
        cz = proj.cz;

      for (let t = 0; t < tris.length; t++) {
        const tri = tris[t];
        const i0 = tri[0],
          i1 = tri[1],
          i2 = tri[2];
        const z0 = cz[i0],
          z1 = cz[i1],
          z2 = cz[i2];
        if (z0 <= 0.08 || z1 <= 0.08 || z2 <= 0.08) continue;

        const x0 = sx[i0],
          y0 = sy[i0];
        const x1 = sx[i1],
          y1 = sy[i1];
        const x2 = sx[i2],
          y2 = sy[i2];
        if (Number.isNaN(x0) || Number.isNaN(x1) || Number.isNaN(x2)) continue;

        // World normal
        const v0 = verts[i0],
          v1 = verts[i1],
          v2 = verts[i2];
        const ax = v1[0] - v0[0],
          ay = v1[1] - v0[1],
          az = v1[2] - v0[2];
        const bx = v2[0] - v0[0],
          by = v2[1] - v0[1],
          bz = v2[2] - v0[2];
        let nx = ay * bz - az * by;
        let ny = az * bx - ax * bz;
        let nz = ax * by - ay * bx;
        const nlen = Math.hypot(nx, ny, nz);
        if (nlen < 1e-8) continue;
        nx /= nlen;
        ny /= nlen;
        nz /= nlen;

        // View vector from triangle center to camera
        const tcx = (v0[0] + v1[0] + v2[0]) / 3;
        const tcy = (v0[1] + v1[1] + v2[1]) / 3;
        const tcz = (v0[2] + v1[2] + v2[2]) / 3;
        let vx = basis.pos[0] - tcx;
        let vy = basis.pos[1] - tcy;
        let vz = basis.pos[2] - tcz;
        const vlen = Math.hypot(vx, vy, vz) || 1;
        vx /= vlen;
        vy /= vlen;
        vz /= vlen;

        const ndotv = nx * vx + ny * vy + nz * vz;
        // Backface cull opaque avatar; keep garment double-sided with flipped normal
        if (kind === "avatar" && ndotv < -0.05) continue;
        if (ndotv < 0) {
          nx = -nx;
          ny = -ny;
          nz = -nz;
        }

        const keyDiff = Math.max(0, nx * keyL[0] + ny * keyL[1] + nz * keyL[2]);
        const fillDiff = Math.max(0, nx * fillL[0] + ny * fillL[1] + nz * fillL[2]);
        const rimDiff = Math.max(0, nx * rimL[0] + ny * rimL[1] + nz * rimL[2]);

        // Blinn-Phong specular on key light
        let hx = keyL[0] + vx;
        let hy = keyL[1] + vy;
        let hz = keyL[2] + vz;
        const hlen = Math.hypot(hx, hy, hz) || 1;
        hx /= hlen;
        hy /= hlen;
        hz /= hlen;
        const ndoth = Math.max(0, nx * hx + ny * hy + nz * hz);

        let baseR, baseG, baseB, specStrength, alpha;
        const alphaMult = vertAlphas ? vertAlphas[i0] : 1.0;
        if (kind === "avatar") {
          baseR = 132;
          baseG = 142;
          baseB = 158;
          specStrength = 0.06;
          alpha = this.garmentData ? 0.78 : 0.92;
        } else if (this.viewMode === "strain" && strainArr && strainArr.length) {
          const avgStrain =
            ((strainArr[i0] || 0) + (strainArr[i1] || 0) + (strainArr[i2] || 0)) / 3;
          const rgb = strainToRGB(avgStrain);
          baseR = rgb[0];
          baseG = rgb[1];
          baseB = rgb[2];
          specStrength = 0.08;
          alpha = 0.98 * alphaMult;
        } else {
          const c = (vertColors && vertColors[i0]) || [170, 185, 206];
          baseR = c[0];
          baseG = c[1];
          baseB = c[2];
          specStrength = vertSpecs ? vertSpecs[i0] : 0.14;
          alpha = (this.viewMode === "wireframe" ? 0.55 : 0.98) * alphaMult;
        }

        const light = 0.28 + 0.62 * keyDiff + 0.20 * fillDiff + 0.14 * rimDiff;
        const spec = Math.pow(ndoth, 20) * specStrength * 255;

        const r = clamp(Math.round(baseR * light + spec), 0, 255);
        const g = clamp(Math.round(baseG * light + spec), 0, 255);
        const b = clamp(Math.round(baseB * light + spec), 0, 255);

        // Slight depth bias so garment never z-fights avatar skin at 1-2mm offset
        const depth = (z0 + z1 + z2) / 3 + (kind === "avatar" ? 0.008 : 0.0);

        drawList.push({
          depth: depth,
          x0: x0,
          y0: y0,
          x1: x1,
          y1: y1,
          x2: x2,
          y2: y2,
          fill: "rgba(" + r + "," + g + "," + b + "," + alpha.toFixed(3) + ")",
          kind: kind,
        });
      }
    }.bind(this);

    if (this.showAvatar && this.avatarData) {
      pushMesh(this.avatarData.vertices, this.avatarData.triangles, "avatar", null, null, null, null);
    }
    if (this.garmentData) {
      pushMesh(
        this.garmentData.vertices,
        this.garmentData.triangles,
        "garment",
        this.garmentData.strain_per_vertex,
        this.panelColorByVert,
        this.panelSpecByVert,
        this.panelAlphaByVert
      );
    }

    // Painter's algorithm: far-to-near sort
    drawList.sort(function (a, b) {
      return b.depth - a.depth;
    });

    const showWire = this.viewMode === "wireframe";
    ctx.lineJoin = "round";

    for (let i = 0; i < drawList.length; i++) {
      const tri = drawList[i];
      ctx.beginPath();
      ctx.moveTo(tri.x0, tri.y0);
      ctx.lineTo(tri.x1, tri.y1);
      ctx.lineTo(tri.x2, tri.y2);
      ctx.closePath();

      ctx.fillStyle = tri.fill;
      ctx.fill();

      if (showWire && tri.kind === "garment") {
        ctx.strokeStyle = "rgba(147, 197, 253, 0.55)";
        ctx.lineWidth = 0.65;
        ctx.stroke();
      } else {
        // Hairline same-color stroke prevents subpixel canvas seam gaps
        ctx.strokeStyle = tri.fill;
        ctx.lineWidth = 0.4;
        ctx.stroke();
      }
    }

    // 3D MD Pin & Avatar Tack markers
    const projectPoint = function (pt) {
      if (!Array.isArray(pt) || pt.length < 3) return null;
      const dx = pt[0] - basis.pos[0];
      const dy = pt[1] - basis.pos[1];
      const dz = pt[2] - basis.pos[2];
      const camZ = dx * basis.forward[0] + dy * basis.forward[1] + dz * basis.forward[2];
      if (camZ <= 0.08) return null;
      const inv = focal / camZ;
      return {
        x: cx + (dx * basis.right[0] + dy * basis.right[1] + dz * basis.right[2]) * inv,
        y: cy - (dx * basis.up[0] + dy * basis.up[1] + dz * basis.up[2]) * inv,
      };
    };

    if (this.mdPins.length) {
      ctx.save();
      this.mdPins.forEach(function (pin) {
        const sc = projectPoint(pin.target_xyz);
        if (!sc) return;
        ctx.beginPath();
        ctx.arc(sc.x, sc.y, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = "#ef4444";
        ctx.fill();
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.5;
        ctx.stroke();
      });
      ctx.restore();
    }

    if (this.mdTacks.length) {
      ctx.save();
      this.mdTacks.forEach(function (tack) {
        const sc = projectPoint(tack.avatar_xyz);
        if (!sc) return;
        ctx.beginPath();
        ctx.rect(sc.x - 4, sc.y - 4, 8, 8);
        ctx.fillStyle = "#38bdf8";
        ctx.fill();
        ctx.strokeStyle = "#0f172a";
        ctx.lineWidth = 1.2;
        ctx.stroke();
      });
      ctx.restore();
    }
  };

  Studio.Viewport3DController = Viewport3DController;
})();
