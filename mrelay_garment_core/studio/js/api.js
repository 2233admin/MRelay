/* MRelay Studio v0.4.0 — Frozen REST API Client & Shared State Store
 * Zero external CDN dependencies. Exact contract matching v0.4.0 REST bridge:
 *   GET  /api/health
 *   GET  /api/catalog
 *   GET  /api/project
 *   GET  /api/uv-pack
 *   POST /api/command          {command: {type, ...}}
 *   POST /api/copilot          {prompt, auto_drape}
 *   POST /api/image-to-pattern {image, prompt, mode, size, profile, auto_drape}
 *   POST /api/ingest-raw       {content|source, format, auto_sew, auto_drape, unit_override, fabric}
 *   POST /api/avatar-obj       {obj_text, auto_fit_bv}
 *   POST /api/undo
 *   POST /api/redo
 *   POST /api/drape            {solver_paradigm, steps, substeps}
 *   POST /api/import           {format, content, panel_id}
 *   GET  /api/export/<fmt>     (dxf|rul|obj|obj_thick|usda|uv_svg|mrproj|spec_json)
 */

(function () {
  "use strict";

  const STAGE_LABELS = {
    1: "人台尺码",
    2: "基础纸样",
    3: "2D 改板",
    4: "缝合排片",
    5: "面料试穿",
    6: "合体诊断",
    7: "推码导出",
  };

  const FABRIC_META = {
    wool_melton: { label: "羊毛呢 / wool_melton", color: [52, 68, 96], shininess: 14, spec: 0.12, gsm: 480 },
    cotton_poplin: { label: "纯棉府绸 / cotton_poplin", color: [224, 232, 242], shininess: 18, spec: 0.14, gsm: 130 },
    cotton_twill: { label: "斜纹棉 / cotton_twill", color: [194, 178, 150], shininess: 16, spec: 0.12, gsm: 245 },
    silk_satin: { label: "真丝缎面 / silk_satin", color: [228, 206, 188], shininess: 54, spec: 0.42, gsm: 95 },
    silk_chiffon: { label: "真丝雪纺 / silk_chiffon", color: [232, 184, 194], shininess: 26, spec: 0.22, gsm: 38 },
    denim_12oz: { label: "12oz 牛仔 / denim_12oz", color: [58, 86, 134], shininess: 12, spec: 0.10, gsm: 407 },
    jersey_knit: { label: "针织汗布 / jersey_knit", color: [110, 124, 146], shininess: 10, spec: 0.08, gsm: 175 },
    rib_knit: { label: "罗纹针织 / rib_knit", color: [118, 142, 128], shininess: 10, spec: 0.08, gsm: 230 },
    organza: { label: "欧根纱 / organza", color: [212, 208, 234], shininess: 40, spec: 0.34, gsm: 32 },
    interlining_canvas: { label: "粘合衬 / interlining_canvas", color: [210, 204, 192], shininess: 10, spec: 0.08, gsm: 210 },
  };

  const DEFAULT_QUICK_PROMPTS = [
    "按 165/84A 女装做一件收腰西装外套，腰围收紧 2cm，左胸加贴袋，换羊毛呢并试穿",
    "做一条 6 褶百褶裙，换真丝缎面并导出 DXF",
    "放 10mm 缝份并做合体诊断",
    "Tailored jacket size 165/88A, tighten waist 2cm, add lapel collar and drape",
  ];

  const EXPORT_EXTENSIONS = {
    dxf: ".dxf",
    rul: ".rul",
    obj: ".obj",
    obj_thick: "_thick.obj",
    usda: ".usda",
    uv_svg: "_uv_atlas.svg",
    mrproj: ".mrproj",
    spec_json: "_spec.json",
  };

  function showToast(message, kind) {
    const container = document.getElementById("toast-container");
    if (!container) return;
    const el = document.createElement("div");
    el.className = "toast" + (kind ? " toast-" + kind : "");
    el.textContent = String(message || "");
    container.appendChild(el);
    window.setTimeout(function () {
      if (el.parentNode) el.parentNode.removeChild(el);
    }, 3600);
  }

  async function requestJSON(path, options) {
    const opts = Object.assign({ headers: {} }, options || {});
    if (opts.body && typeof opts.body !== "string") {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(opts.body);
    }
    const resp = await fetch(path, opts);
    const contentType = (resp.headers.get("content-type") || "").toLowerCase();
    let payload = null;
    if (contentType.includes("application/json")) {
      payload = await resp.json();
    } else {
      const txt = await resp.text();
      try {
        payload = JSON.parse(txt);
      } catch (_err) {
        payload = { ok: resp.ok, raw: txt };
      }
    }
    if (!resp.ok || (payload && payload.ok === false && payload.error)) {
      const msg =
        (payload && (payload.error || payload.detail || payload.message)) ||
        "HTTP " + resp.status + " " + resp.statusText;
      throw new Error(String(msg));
    }
    return payload;
  }

  function normalizeHistory(raw) {
    if (!raw) return [];
    if (Array.isArray(raw)) return raw;
    if (Array.isArray(raw.entries)) return raw.entries;
    return [];
  }

  function extractProjectBundle(payload) {
    if (!payload || typeof payload !== "object") return null;
    const root =
      payload.project && typeof payload.project === "object"
        ? payload.project
        : payload.state && typeof payload.state === "object"
        ? payload.state
        : payload;

    const summary = root.summary || (root.panel_ids ? root : null);
    const scene2d = root.scene_2d || root.scene2d || null;
    const scene3d =
      root.scene_3d !== undefined
        ? root.scene_3d
        : root.scene3d !== undefined
        ? root.scene3d
        : undefined;
    const history =
      root.history !== undefined
        ? normalizeHistory(root.history)
        : payload.history !== undefined
        ? normalizeHistory(payload.history)
        : undefined;
    const avatarMesh = root.avatar_mesh || payload.avatar_mesh || null;

    if (!summary && !scene2d && scene3d === undefined && history === undefined) {
      return null;
    }
    return {
      summary: summary,
      scene_2d: scene2d,
      scene_3d: scene3d,
      history: history,
      avatar_mesh: avatarMesh,
    };
  }

  const state = {
    connected: false,
    busy: false,
    catalog: null,
    summary: null,
    scene2d: null,
    scene3d: null,
    avatarMesh: null,
    history: [],
    selectedPanelId: null,
    selectedEdge: null,
  };

  const listeners = new Set();

  function emit(reason) {
    listeners.forEach(function (fn) {
      try {
        fn(state, reason || "update");
      } catch (err) {
        console.error("[MRelayStudio] listener error:", err);
      }
    });
  }

  function applyBundle(bundle, reason) {
    if (!bundle) return false;
    if (bundle.summary) state.summary = bundle.summary;
    if (bundle.scene_2d) state.scene2d = bundle.scene_2d;
    if (bundle.scene_3d !== undefined) state.scene3d = bundle.scene_3d;
    if (bundle.avatar_mesh) state.avatarMesh = bundle.avatar_mesh;
    if (bundle.scene_3d && bundle.scene_3d.avatar_mesh) {
      state.avatarMesh = bundle.scene_3d.avatar_mesh;
    }
    if (bundle.history !== undefined) state.history = bundle.history;

    if (state.scene2d && Array.isArray(state.scene2d.panels)) {
      const ids = state.scene2d.panels.map(function (p) {
        return p.id;
      });
      if (state.selectedPanelId && ids.indexOf(state.selectedPanelId) === -1) {
        state.selectedPanelId = ids.length ? ids[0] : null;
      }
    }
    emit(reason || "project");
    return true;
  }

  const api = {
    STAGE_LABELS: STAGE_LABELS,
    FABRIC_META: FABRIC_META,
    DEFAULT_QUICK_PROMPTS: DEFAULT_QUICK_PROMPTS,

    getState: function () {
      return state;
    },

    subscribe: function (fn) {
      listeners.add(fn);
      return function () {
        listeners.delete(fn);
      };
    },

    setSelection: function (panelId, edgeInfo) {
      state.selectedPanelId = panelId || null;
      state.selectedEdge = edgeInfo || null;
      emit("selection");
    },

    toast: showToast,

    health: async function () {
      const data = await requestJSON("/api/health", { method: "GET" });
      state.connected = true;
      emit("health");
      return data;
    },

    loadCatalog: async function () {
      const data = await requestJSON("/api/catalog", { method: "GET" });
      state.catalog = data;
      emit("catalog");
      return data;
    },

    loadProject: async function () {
      const data = await requestJSON("/api/project", { method: "GET" });
      applyBundle(extractProjectBundle(data), "project");
      return data;
    },

    runCommand: async function (command) {
      const data = await requestJSON("/api/command", {
        method: "POST",
        body: { command: command },
      });
      const bundle = extractProjectBundle(data);
      if (bundle && (bundle.scene_2d || bundle.summary)) {
        applyBundle(bundle, "command");
      } else {
        await api.loadProject();
      }
      return data;
    },

    runCopilot: async function (prompt, autoDrape) {
      const data = await requestJSON("/api/copilot", {
        method: "POST",
        body: { prompt: String(prompt || ""), auto_drape: Boolean(autoDrape) },
      });
      const bundle = extractProjectBundle(data);
      if (bundle && (bundle.scene_2d || bundle.summary)) {
        applyBundle(bundle, "copilot");
      } else {
        await api.loadProject();
      }
      return data;
    },

    undo: async function () {
      const data = await requestJSON("/api/undo", { method: "POST", body: {} });
      const bundle = extractProjectBundle(data);
      if (bundle && (bundle.scene_2d || bundle.summary)) {
        applyBundle(bundle, "undo");
      } else {
        await api.loadProject();
      }
      return data;
    },

    redo: async function () {
      const data = await requestJSON("/api/redo", { method: "POST", body: {} });
      const bundle = extractProjectBundle(data);
      if (bundle && (bundle.scene_2d || bundle.summary)) {
        applyBundle(bundle, "redo");
      } else {
        await api.loadProject();
      }
      return data;
    },

    drape: async function (opts) {
      const body = Object.assign(
        { solver_paradigm: "avbd_schur_paa", steps: 10, substeps: 4 },
        opts || {}
      );
      const data = await requestJSON("/api/drape", {
        method: "POST",
        body: body,
      });
      const bundle = extractProjectBundle(data);
      if (bundle && (bundle.scene_3d !== undefined || bundle.summary)) {
        applyBundle(bundle, "drape");
      } else {
        await api.loadProject();
      }
      return data;
    },

    importFile: async function (format, content, panelId) {
      const data = await requestJSON("/api/import", {
        method: "POST",
        body: {
          format: String(format || "").toLowerCase().replace(/^\./, ""),
          content: String(content || ""),
          panel_id: panelId || "*",
        },
      });
      const bundle = extractProjectBundle(data);
      if (bundle && (bundle.scene_2d || bundle.summary)) {
        applyBundle(bundle, "import");
      } else {
        await api.loadProject();
      }
      return data;
    },

    ingestRaw: async function (opts) {
      const payload = Object.assign(
        {
          format: "auto",
          auto_sew: true,
          auto_drape: false,
          fabric: "cotton_poplin",
        },
        opts || {}
      );
      const data = await requestJSON("/api/ingest-raw", {
        method: "POST",
        body: payload,
      });
      const bundle = extractProjectBundle(data);
      if (bundle && (bundle.scene_2d || bundle.summary)) {
        applyBundle(bundle, "ingest_raw");
      } else {
        await api.loadProject();
      }
      return data;
    },

    imageToPattern: async function (opts) {
      const payload = Object.assign(
        {
          image: "",
          prompt: "",
          mode: "auto",
          auto_drape: true,
        },
        opts || {}
      );
      const data = await requestJSON("/api/image-to-pattern", {
        method: "POST",
        body: payload,
      });
      const bundle = extractProjectBundle(data);
      if (bundle && (bundle.scene_2d || bundle.summary)) {
        applyBundle(bundle, "image_to_pattern");
      } else {
        await api.loadProject();
      }
      return data;
    },

    importAvatarObj: async function (objText, autoFitBv) {
      const data = await requestJSON("/api/avatar-obj", {
        method: "POST",
        body: {
          obj_text: String(objText || ""),
          auto_fit_bv: autoFitBv !== false,
        },
      });
      const bundle = extractProjectBundle(data);
      if (bundle && (bundle.scene_2d || bundle.summary)) {
        applyBundle(bundle, "avatar_obj");
      } else {
        await api.loadProject();
      }
      return data;
    },

    getUvPack: async function (margin) {
      const q =
        margin !== undefined && margin !== null
          ? "?margin=" + encodeURIComponent(String(margin))
          : "";
      return requestJSON("/api/uv-pack" + q, { method: "GET" });
    },

    getUvSvg: async function (margin) {
      const q =
        margin !== undefined && margin !== null
          ? "?margin=" + encodeURIComponent(String(margin))
          : "";
      const resp = await fetch("/api/export/uv_svg" + q, { method: "GET" });
      if (!resp.ok) {
        let msg = "UV SVG 导出失败: HTTP " + resp.status;
        try {
          const j = await resp.json();
          if (j && j.error) msg = j.error;
        } catch (_e) {
          /* ignore */
        }
        throw new Error(msg);
      }
      return resp.text();
    },

    exportFormat: async function (fmt, queryParams) {
      const cleanFmt = String(fmt || "dxf").toLowerCase().replace(/^\./, "");
      let url = "/api/export/" + encodeURIComponent(cleanFmt);
      if (queryParams && typeof queryParams === "object") {
        const qs = Object.keys(queryParams)
          .filter(function (k) {
            return queryParams[k] !== undefined && queryParams[k] !== null && queryParams[k] !== "";
          })
          .map(function (k) {
            return encodeURIComponent(k) + "=" + encodeURIComponent(String(queryParams[k]));
          })
          .join("&");
        if (qs) url += "?" + qs;
      }
      const resp = await fetch(url, { method: "GET" });
      if (!resp.ok) {
        let msg = "导出失败: HTTP " + resp.status;
        try {
          const j = await resp.json();
          if (j && j.error) msg = j.error;
        } catch (_e) {
          /* ignore */
        }
        throw new Error(msg);
      }

      const disp = resp.headers.get("content-disposition") || "";
      let filename = "";
      const match = /filename="?([^";]+)"?/i.exec(disp);
      if (match && match[1]) {
        filename = match[1];
      } else {
        const base =
          (state.summary && state.summary.name ? state.summary.name : "mrelay_garment").replace(
            /[^a-zA-Z0-9_-]+/g,
            "_"
          );
        filename = base + (EXPORT_EXTENSIONS[cleanFmt] || "." + cleanFmt);
      }

      const blob = await resp.blob();
      const objUrl = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = objUrl;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      window.setTimeout(function () {
        URL.revokeObjectURL(objUrl);
      }, 1500);
      return { format: cleanFmt, filename: filename, bytes: blob.size };
    },
  };

  window.MRelayStudio = window.MRelayStudio || {};
  window.MRelayStudio.api = api;
})();
