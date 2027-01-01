/* MRelay Studio v0.3.5 — Agent-First NL Pattern Drafting Copilot & Studio App Bootstrap
 * Handles:
 * - Quick-Start Prompt Chips (loaded from GET /api/catalog quick_prompts)
 * - Natural-Language Chat Composer + auto_drape toggle -> POST /api/copilot
 * - Step-by-Step Action Trace Cards with MD/CLO stage badge, executed CAD command log,
 *   clickable next-step suggestion chips, and "撤销本轮 / Undo Turn" rollback
 * - Collapsible SHA-256 History Timeline with 1-click rollback
 * - Top Action Bar, 7-Stage MD/CLO Workflow Stepper, File Import (.dxf/.mrproj/.rul/.obj),
 *   Undo/Redo, Drape CTA, Export Menu, and Stage 1 Avatar Modal
 */

(function () {
  "use strict";

  const Studio = (window.MRelayStudio = window.MRelayStudio || {});

  function escHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function CopilotController() {
    this.feed = document.getElementById("copilot-feed");
    this.form = document.getElementById("copilot-form");
    this.input = document.getElementById("copilot-input");
    this.autoDrape = document.getElementById("copilot-auto-drape");
    this.btnSend = document.getElementById("btn-copilot-send");
    this.btnClear = document.getElementById("btn-clear-chat");
    this.quickList = document.getElementById("quick-prompts-list");
    this.historyList = document.getElementById("history-list");
    this.historyCount = document.getElementById("history-count-badge");

    this.sending = false;
    this._bindEvents();
    this.renderQuickPrompts(Studio.api.DEFAULT_QUICK_PROMPTS);
    this._appendWelcome();
  }

  CopilotController.prototype._bindEvents = function () {
    const self = this;

    if (this.form) {
      this.form.addEventListener("submit", function (e) {
        e.preventDefault();
        const text = (self.input && self.input.value ? self.input.value : "").trim();
        if (!text) return;
        self.sendPrompt(text);
      });
    }

    if (this.input) {
      this.input.addEventListener("keydown", function (e) {
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          const text = self.input.value.trim();
          if (text) self.sendPrompt(text);
        }
      });
    }

    if (this.btnClear) {
      this.btnClear.addEventListener("click", function () {
        if (self.feed) self.feed.innerHTML = "";
        self._appendWelcome();
      });
    }
  };

  CopilotController.prototype._appendWelcome = function () {
    if (!this.feed) return;
    const card = document.createElement("div");
    card.className = "chat-msg msg-assistant";
    card.innerHTML =
      '<div class="msg-head">' +
      '<span>MRelay Copilot</span><span class="stage-pill">MD/CLO 7-Stage</span>' +
      "</div>" +
      '<div class="msg-body">直接用中文或英文描述制版需求，我会将其编译为可追踪的 Rust B-Rep 改板指令、自动重映射缝线并可选触发 3D 试穿解算。每一轮均可一键撤销回滚。</div>';
    this.feed.appendChild(card);
  };

  CopilotController.prototype.renderQuickPrompts = function (prompts) {
    if (!this.quickList) return;
    const list = Array.isArray(prompts) && prompts.length ? prompts : Studio.api.DEFAULT_QUICK_PROMPTS;
    const self = this;
    this.quickList.innerHTML = "";
    list.forEach(function (item) {
      const text = typeof item === "string" ? item : item.prompt || item.text || item.label || "";
      const label = typeof item === "string" ? item : item.label || item.title || text;
      if (!text) return;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "prompt-chip";
      btn.title = text;
      btn.textContent = label;
      btn.addEventListener("click", function () {
        self.sendPrompt(text);
      });
      self.quickList.appendChild(btn);
    });
  };

  CopilotController.prototype._normalizeCopilotResponse = function (resp) {
    const turn = resp && typeof resp.turn === "object" && resp.turn ? resp.turn : resp || {};
    const stage = Number(
      turn.stage ||
        turn.active_stage ||
        (resp && resp.summary && resp.summary.active_stage) ||
        (Studio.api.getState().summary && Studio.api.getState().summary.active_stage) ||
        3
    );
    const reply =
      turn.reply ||
      turn.assistant_message ||
      turn.summary ||
      turn.message ||
      resp.summary_text ||
      "已完成指令执行。";

    const rawSteps =
      turn.steps ||
      turn.results ||
      turn.command_results ||
      turn.executed_commands ||
      turn.actions ||
      [];

    const steps = Array.isArray(rawSteps)
      ? rawSteps.map(function (st) {
          if (typeof st === "string") {
            return { command: "step", summary: st, ok: true };
          }
          return {
            command: st.command || st.type || st.op || "command",
            summary: st.summary || st.message || st.detail || JSON.stringify(st.data || {}),
            ok: st.ok !== false,
            remap: st.remap_report || null,
          };
        })
      : [];

    const suggestions =
      turn.suggestions ||
      turn.next_suggestions ||
      turn.next_steps ||
      resp.suggestions ||
      [];

    return {
      stage: stage,
      reply: String(reply),
      steps: steps,
      suggestions: Array.isArray(suggestions) ? suggestions : [],
    };
  };

  CopilotController.prototype.sendPrompt = async function (promptText) {
    if (this.sending) return;
    this.sending = true;
    if (this.btnSend) this.btnSend.disabled = true;
    if (this.input) this.input.value = "";

    const preState = Studio.api.getState();
    const preHistoryCursor =
      preState.summary && typeof preState.summary.history_cursor === "number"
        ? preState.summary.history_cursor
        : Math.max(0, (preState.history || []).length - 1);

    // Append User bubble
    const userEl = document.createElement("div");
    userEl.className = "chat-msg msg-user";
    userEl.innerHTML =
      '<div class="msg-head"><span>你 / Designer</span></div>' +
      '<div class="msg-body">' +
      escHtml(promptText) +
      "</div>";
    this.feed.appendChild(userEl);

    // Pending indicator
    const pendingEl = document.createElement("div");
    pendingEl.className = "chat-msg msg-assistant";
    pendingEl.innerHTML =
      '<div class="msg-head"><span>MRelay Copilot</span><span class="stage-pill">执行中...</span></div>' +
      '<div class="msg-body">正在解析自然语言意图并调用 Rust CAD 引擎...</div>';
    this.feed.appendChild(pendingEl);
    this.feed.scrollTop = this.feed.scrollHeight;

    try {
      const autoDrapeVal = this.autoDrape ? Boolean(this.autoDrape.checked) : true;
      const resp = await Studio.api.runCopilot(promptText, autoDrapeVal);
      const parsed = this._normalizeCopilotResponse(resp);
      const stageName = Studio.api.STAGE_LABELS[parsed.stage] || "";

      pendingEl.innerHTML = "";
      const head = document.createElement("div");
      head.className = "msg-head";
      head.innerHTML =
        "<span>MRelay Copilot</span>" +
        '<span class="stage-pill">Stage ' +
        parsed.stage +
        (stageName ? " · " + escHtml(stageName) : "") +
        "</span>";
      pendingEl.appendChild(head);

      const body = document.createElement("div");
      body.className = "msg-body";
      body.textContent = parsed.reply;
      pendingEl.appendChild(body);

      if (parsed.steps.length) {
        const traceList = document.createElement("div");
        traceList.className = "trace-list";
        parsed.steps.forEach(function (st) {
          const row = document.createElement("div");
          row.className = "trace-item";
          const remapNote =
            st.remap && typeof st.remap.seams_updated === "number"
              ? " [缝线重映射: " + st.remap.seams_updated + "]"
              : "";
          row.innerHTML =
            '<span class="trace-dot' +
            (st.ok ? "" : " is-fail") +
            '"></span>' +
            '<div class="trace-content">' +
            '<div class="trace-cmd">' +
            escHtml(st.command) +
            "</div>" +
            '<div class="trace-sum">' +
            escHtml(st.summary + remapNote) +
            "</div>" +
            "</div>";
          traceList.appendChild(row);
        });
        pendingEl.appendChild(traceList);
      }

      if (parsed.suggestions.length) {
        const self = this;
        const sugRow = document.createElement("div");
        sugRow.className = "suggestion-row";
        parsed.suggestions.forEach(function (sug) {
          const sText = typeof sug === "string" ? sug : sug.prompt || sug.label || "";
          if (!sText) return;
          const chip = document.createElement("button");
          chip.type = "button";
          chip.className = "prompt-chip";
          chip.textContent = sText;
          chip.addEventListener("click", function () {
            self.sendPrompt(sText);
          });
          sugRow.appendChild(chip);
        });
        pendingEl.appendChild(sugRow);
      }

      // Undo Turn button
      const actions = document.createElement("div");
      actions.className = "msg-actions";
      const undoTurnBtn = document.createElement("button");
      undoTurnBtn.type = "button";
      undoTurnBtn.className = "btn btn-ghost btn-xs";
      undoTurnBtn.textContent = "撤销本轮 / Undo Turn";
      undoTurnBtn.addEventListener("click", async function () {
        try {
          await Studio.api.runCommand({ type: "rollback", index: preHistoryCursor });
          Studio.api.toast("已撤销本轮并回滚至步骤 #" + (preHistoryCursor + 1), "ok");
        } catch (_err) {
          try {
            await Studio.api.undo();
            Studio.api.toast("已撤销上一步操作", "ok");
          } catch (err2) {
            Studio.api.toast("撤销失败: " + err2.message, "err");
          }
        }
      });
      actions.appendChild(undoTurnBtn);
      pendingEl.appendChild(actions);
    } catch (err) {
      pendingEl.className = "chat-msg msg-error";
      pendingEl.innerHTML =
        '<div class="msg-head"><span>执行失败</span></div>' +
        '<div class="msg-body">' +
        escHtml(err.message || String(err)) +
        "</div>";
      Studio.api.toast("Copilot 执行失败: " + err.message, "err");
    } finally {
      this.sending = false;
      if (this.btnSend) this.btnSend.disabled = false;
      this.feed.scrollTop = this.feed.scrollHeight;
    }
  };

  CopilotController.prototype.renderHistory = function (historyEntries) {
    if (!this.historyList) return;
    const entries = Array.isArray(historyEntries) ? historyEntries : [];
    if (this.historyCount) this.historyCount.textContent = String(entries.length);

    this.historyList.innerHTML = "";
    if (!entries.length) {
      this.historyList.innerHTML = '<div class="hist-hash">暂无历史记录</div>';
      return;
    }

    // Newest on top
    for (let i = entries.length - 1; i >= 0; i--) {
      const e = entries[i];
      const idx = typeof e.index === "number" ? e.index : i;
      const isCur = Boolean(e.is_current);
      const shortHash = String(e.state_hash || "").slice(0, 8) || "--------";

      const row = document.createElement("div");
      row.className = "hist-row" + (isCur ? " is-current" : "");

      const info = document.createElement("div");
      info.className = "hist-info";
      info.innerHTML =
        '<div class="hist-label" title="' +
        escHtml(e.label || e.command_kind) +
        '">#' +
        (idx + 1) +
        " " +
        escHtml(e.label || e.command_kind || "checkpoint") +
        "</div>" +
        '<div class="hist-hash">' +
        escHtml(e.command_kind || "state") +
        " · #" +
        escHtml(shortHash) +
        "</div>";
      row.appendChild(info);

      if (!isCur) {
        const rbBtn = document.createElement("button");
        rbBtn.type = "button";
        rbBtn.className = "mini-btn";
        rbBtn.textContent = "回滚";
        rbBtn.addEventListener("click", async function () {
          try {
            await Studio.api.runCommand({ type: "rollback", index: idx });
            Studio.api.toast("已回滚至快照 #" + (idx + 1), "ok");
          } catch (err) {
            Studio.api.toast("回滚失败: " + err.message, "err");
          }
        });
        row.appendChild(rbBtn);
      } else {
        const tag = document.createElement("span");
        tag.className = "stage-pill";
        tag.textContent = "当前";
        row.appendChild(tag);
      }

      this.historyList.appendChild(row);
    }
  };

  /* ==================== STUDIO APPLICATION BOOTSTRAP ==================== */
  function initStudioApp() {
    const api = Studio.api;
    const canvas2d = new Studio.Canvas2DController();
    const viewport3d = new Studio.Viewport3DController();
    const copilot = new CopilotController();

    Studio.canvas2d = canvas2d;
    Studio.viewport3d = viewport3d;
    Studio.copilot = copilot;

    const templateSelect = document.getElementById("template-select");
    const sizeSelect = document.getElementById("size-select");
    const btnNew = document.getElementById("btn-new-template");
    const btnImport = document.getElementById("btn-import");
    const fileInput = document.getElementById("file-import-input");
    const btnUndo = document.getElementById("btn-undo");
    const btnRedo = document.getElementById("btn-redo");
    const historyCounter = document.getElementById("history-counter");
    const btnDrape = document.getElementById("btn-drape");
    const btnEmptyDrape = document.getElementById("btn-empty-drape");
    const drapeSpinner = document.getElementById("drape-spinner");
    const btnDrapeLabel = document.getElementById("btn-drape-label");
    const btnInspectFit = document.getElementById("btn-inspect-fit");

    const exportDropdown = document.getElementById("export-dropdown");
    const btnExportMenu = document.getElementById("btn-export-menu");
    const exportMenu = document.getElementById("export-menu");

    const connPill = document.getElementById("connection-pill");
    const connLabel = document.getElementById("connection-label");
    const metaBadge = document.getElementById("project-meta-badge");
    const hashBadge = document.getElementById("state-hash-badge");

    // Stage 1 Avatar Modal elements
    const modalAvatar = document.getElementById("modal-avatar");
    const avatarProfileSel = document.getElementById("avatar-profile-select");
    const avatarSizeSel = document.getElementById("avatar-size-select");
    const avatarBust = document.getElementById("avatar-bust");
    const avatarWaist = document.getElementById("avatar-waist");
    const avatarHip = document.getElementById("avatar-hip");
    const avatarHeight = document.getElementById("avatar-height");

    function openAvatarModal() {
      const sum = api.getState().summary;
      if (sum) {
        if (avatarProfileSel && sum.profile) avatarProfileSel.value = sum.profile;
        if (avatarSizeSel && sum.size && avatarSizeSel.querySelector('option[value="' + sum.size + '"]')) {
          avatarSizeSel.value = sum.size;
        }
        const b = sum.body || {};
        if (avatarBust && b.bust) avatarBust.value = (Number(b.bust) * 100).toFixed(1);
        if (avatarWaist && b.waist) avatarWaist.value = (Number(b.waist) * 100).toFixed(1);
        if (avatarHip && b.hip) avatarHip.value = (Number(b.hip) * 100).toFixed(1);
        if (avatarHeight && b.height) avatarHeight.value = (Number(b.height) * 100).toFixed(0);
      }
      if (modalAvatar) modalAvatar.hidden = false;
    }

    function closeAvatarModal() {
      if (modalAvatar) modalAvatar.hidden = true;
    }

    const btnAvClose = document.getElementById("btn-avatar-close");
    const btnAvCancel = document.getElementById("btn-avatar-cancel");
    const btnAvApply = document.getElementById("btn-avatar-apply");
    if (btnAvClose) btnAvClose.addEventListener("click", closeAvatarModal);
    if (btnAvCancel) btnAvCancel.addEventListener("click", closeAvatarModal);
    if (btnAvApply) {
      btnAvApply.addEventListener("click", async function () {
        const measurements = {};
        if (avatarBust && avatarBust.value) measurements.bust_cm = Number(avatarBust.value);
        if (avatarWaist && avatarWaist.value) measurements.waist_cm = Number(avatarWaist.value);
        if (avatarHip && avatarHip.value) measurements.hip_cm = Number(avatarHip.value);
        if (avatarHeight && avatarHeight.value) measurements.height_cm = Number(avatarHeight.value);
        try {
          await api.runCommand({
            type: "set_avatar",
            profile: avatarProfileSel ? avatarProfileSel.value : "womens_bunka",
            size: avatarSizeSel ? avatarSizeSel.value : "165/88A",
            measurements: measurements,
          });
          api.toast("已更新人台尺码参数", "ok");
          closeAvatarModal();
        } catch (err) {
          api.toast("更新人台失败: " + err.message, "err");
        }
      });
    }

    // Drape action
    async function triggerDrape() {
      if (btnDrape) btnDrape.disabled = true;
      if (drapeSpinner) drapeSpinner.hidden = false;
      if (btnDrapeLabel) btnDrapeLabel.textContent = "解算中 / Solving...";
      try {
        await api.drape({ solver_paradigm: "avbd_schur_paa", steps: 10, substeps: 4 });
        api.toast("3D 物理试穿解算完成", "ok");
      } catch (err) {
        api.toast("3D 试穿解算失败: " + err.message, "err");
      } finally {
        if (btnDrape) btnDrape.disabled = false;
        if (drapeSpinner) drapeSpinner.hidden = true;
        if (btnDrapeLabel) btnDrapeLabel.textContent = "3D 试穿解算 / Drape";
      }
    }

    async function triggerInspectFit() {
      try {
        const resp = await api.runCommand({
          type: "inspect_diagnostics",
          include_mesh_quality: true,
          include_wearability: true,
        });
        const data = (resp && resp.result && resp.result.data) || (resp && resp.data) || {};
        const passed = Boolean(data.passed);
        const mq = data.mesh_quality || {};
        const w = data.wearability || {};
        api.toast(
          (passed ? "合体诊断通过" : "合体诊断存在告警") +
            " · 最小角 " +
            Number(mq.min_angle_deg || 0).toFixed(1) +
            "° · 穿着性 " +
            (w.passed === false ? "需检查" : "正常"),
          passed ? "ok" : "warn"
        );
      } catch (err) {
        api.toast("合体诊断失败: " + err.message, "err");
      }
    }

    // New Template button
    if (btnNew) {
      btnNew.addEventListener("click", async function () {
        const template = templateSelect ? templateSelect.value : "bodice_shirt";
        const size = sizeSelect ? sizeSelect.value : "165/88A";
        const profile = size === "170/88A" || size === "175/92A" ? "mens" : "womens_bunka";
        btnNew.disabled = true;
        try {
          await api.runCommand({
            type: "create_garment",
            template: template,
            size: size,
            profile: profile,
          });
          api.toast("已生成母版: " + template + " (" + size + ")", "ok");
        } catch (err) {
          api.toast("生成母版失败: " + err.message, "err");
        } finally {
          btnNew.disabled = false;
        }
      });
    }

    // Import button -> FileReader -> POST /api/import
    if (btnImport && fileInput) {
      btnImport.addEventListener("click", function () {
        fileInput.value = "";
        fileInput.click();
      });
      fileInput.addEventListener("change", function () {
        const file = fileInput.files && fileInput.files[0];
        if (!file) return;
        const ext = (file.name.split(".").pop() || "dxf").toLowerCase();
        const fmt = ext === "json" ? "mrproj" : ext;
        const reader = new FileReader();
        reader.onload = async function () {
          try {
            await api.importFile(fmt, String(reader.result || ""), "*");
            api.toast("已导入 " + file.name, "ok");
          } catch (err) {
            api.toast("导入失败: " + err.message, "err");
          }
        };
        reader.readAsText(file, "utf-8");
      });
    }

    // Undo / Redo buttons + keyboard shortcuts
    if (btnUndo) {
      btnUndo.addEventListener("click", async function () {
        try {
          await api.undo();
          api.toast("已撤销上一步", "ok");
        } catch (err) {
          api.toast("撤销失败: " + err.message, "err");
        }
      });
    }
    if (btnRedo) {
      btnRedo.addEventListener("click", async function () {
        try {
          await api.redo();
          api.toast("已重做下一步", "ok");
        } catch (err) {
          api.toast("重做失败: " + err.message, "err");
        }
      });
    }

    if (btnDrape) btnDrape.addEventListener("click", triggerDrape);
    if (btnEmptyDrape) btnEmptyDrape.addEventListener("click", triggerDrape);
    if (btnInspectFit) btnInspectFit.addEventListener("click", triggerInspectFit);

    // Export dropdown
    if (btnExportMenu && exportMenu) {
      btnExportMenu.addEventListener("click", function (e) {
        e.stopPropagation();
        const nextOpen = exportMenu.hidden;
        exportMenu.hidden = !nextOpen;
        btnExportMenu.setAttribute("aria-expanded", String(nextOpen));
      });

      document.addEventListener("click", function (e) {
        if (exportDropdown && !exportDropdown.contains(e.target)) {
          exportMenu.hidden = true;
          btnExportMenu.setAttribute("aria-expanded", "false");
        }
      });

      exportMenu.querySelectorAll("[data-export-fmt]").forEach(function (item) {
        item.addEventListener("click", async function () {
          const fmt = item.getAttribute("data-export-fmt");
          exportMenu.hidden = true;
          btnExportMenu.setAttribute("aria-expanded", "false");
          try {
            const res = await api.exportFormat(fmt);
            api.toast("已导出 " + res.filename + " (" + res.bytes + " B)", "ok");
          } catch (err) {
            api.toast(err.message, "err");
          }
        });
      });
    }

    // 7-Stage Stepper interactive shortcuts
    document.querySelectorAll("#workflow-stepper .step-btn").forEach(function (btn) {
      btn.addEventListener("click", function () {
        const st = Number(btn.getAttribute("data-stage"));
        if (st === 1) openAvatarModal();
        else if (st === 2 && templateSelect) templateSelect.focus();
        else if (st === 3) canvas2d.setTool("fit");
        else if (st === 4) canvas2d.setTool("sew");
        else if (st === 5) triggerDrape();
        else if (st === 6) triggerInspectFit();
        else if (st === 7 && btnExportMenu) btnExportMenu.click();
      });
    });

    // Global keyboard shortcuts (Ctrl+Z, Ctrl+Y, Esc)
    window.addEventListener("keydown", function (e) {
      const tag = (e.target && e.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
        if (e.key === "Escape") closeAvatarModal();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) {
          if (btnRedo && !btnRedo.disabled) btnRedo.click();
        } else {
          if (btnUndo && !btnUndo.disabled) btnUndo.click();
        }
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        if (btnRedo && !btnRedo.disabled) btnRedo.click();
      } else if (e.key === "Escape") {
        closeAvatarModal();
        canvas2d.setTool("select");
      }
    });

    // Sync UI on state updates
    api.subscribe(function (st, reason) {
      if (reason === "catalog" && st.catalog) {
        if (Array.isArray(st.catalog.quick_prompts) && st.catalog.quick_prompts.length) {
          copilot.renderQuickPrompts(st.catalog.quick_prompts);
        }
      }

      if (connPill && connLabel) {
        connPill.classList.remove("status-connecting", "status-ok", "status-error");
        connPill.classList.add(st.connected ? "status-ok" : "status-error");
        connLabel.textContent = st.connected ? "引擎就绪" : "未连接";
      }

      const sum = st.summary;
      if (sum) {
        // Highlight 7-stage workflow stepper
        const activeStage = Math.max(1, Math.min(7, Number(sum.active_stage || 2)));
        document.querySelectorAll("#workflow-stepper .step-item").forEach(function (li) {
          const s = Number(li.getAttribute("data-stage"));
          li.classList.toggle("is-active", s === activeStage);
          li.classList.toggle("is-done", s < activeStage);
        });

        if (metaBadge) {
          metaBadge.textContent =
            (sum.panel_count || 0) + " 片 · " + (sum.seam_count || 0) + " 缝线";
        }
        if (hashBadge && sum.state_hash) {
          hashBadge.textContent = "#" + String(sum.state_hash).slice(0, 8);
        }

        const cursor = typeof sum.history_cursor === "number" ? sum.history_cursor : 0;
        const len = typeof sum.history_length === "number" ? sum.history_length : 1;
        if (historyCounter) historyCounter.textContent = cursor + 1 + " / " + Math.max(1, len);
        if (btnUndo) btnUndo.disabled = !sum.can_undo;
        if (btnRedo) btnRedo.disabled = !sum.can_redo;

        if (sizeSelect && sum.size && sizeSelect.querySelector('option[value="' + sum.size + '"]')) {
          sizeSelect.value = sum.size;
        }
      }

      if (reason !== "selection" && reason !== "health" && reason !== "catalog") {
        canvas2d.updateFromState(st);
        viewport3d.updateFromState(st);
        copilot.renderHistory(st.history);
      }
    });

    // Initial boot handshake
    (async function boot() {
      try {
        await api.health();
      } catch (err) {
        if (connPill && connLabel) {
          connPill.classList.remove("status-connecting", "status-ok");
          connPill.classList.add("status-error");
          connLabel.textContent = "离线";
        }
        api.toast("无法连接本地引擎 (/api/health): " + err.message, "err");
        return;
      }

      try {
        await Promise.all([api.loadCatalog(), api.loadProject()]);
      } catch (err) {
        api.toast("初始化工程数据失败: " + err.message, "err");
      }
    })();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initStudioApp);
  } else {
    initStudioApp();
  }
})();
