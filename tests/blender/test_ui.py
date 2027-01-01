"""Draws every panel headless with a recording layout that checks operators, properties and icons."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

bpy = pytest.importorskip("bpy")

REPO = Path(__file__).resolve().parents[2]
ICONS = set(bpy.types.UILayout.bl_rna.functions["label"].parameters["icon"].enum_items.keys())
CONTAINERS = ("row", "column", "box", "split", "grid_flow", "column_flow")


class Props:
    def __init__(self, idname):
        self.idname = idname
        self.values = {}
        mod, name = idname.split(".")
        rna = getattr(getattr(bpy.ops, mod), name).get_rna_type()
        self._names = {p.identifier for p in rna.properties} - {"rna_type"}

    def __setattr__(self, key, value):
        if key in ("idname", "values", "_names"):
            return object.__setattr__(self, key, value)
        assert key in self._names, f"{self.idname} has no property {key}"
        self.values[key] = value


class Layout:
    def __init__(self, log, open_panels=True):
        self.log = log
        self.open_panels = open_panels
        self.enabled = self.active = self.alert = True
        self.use_property_split = self.use_property_decorate = False
        self.scale_x = self.scale_y = 1.0
        self.operator_context = "INVOKE_DEFAULT"

    def _child(self, *args, **kw):
        return Layout(self.log, self.open_panels)

    def __getattr__(self, name):
        if name in CONTAINERS:
            return self._child
        raise AttributeError(name)

    def _icon(self, icon):
        assert icon in ICONS, f"unknown icon {icon}"

    def panel(self, idname, default_closed=False):
        self.log["subpanels"].append(idname)
        return self._child(), (self._child() if self.open_panels else None)

    def operator(self, idname, text="", icon="NONE", **kw):
        self._icon(icon)
        assert idname.count(".") == 1
        mod, name = idname.split(".")
        assert getattr(bpy.types, f"{mod.upper()}_OT_{name}", None) or mod in ("wm", "preferences"), idname
        props = Props(idname)
        self.log["ops"].append((idname, text, props))
        return props

    def label(self, text="", icon="NONE", **kw):
        self._icon(icon)
        self.log["labels"].append(text)

    def label_multiline(self, text="", icon="NONE", max_lines=0, **kw):
        self.label(text=text, icon=icon)

    def prop(self, data, prop, text="", icon="NONE", **kw):
        self._icon(icon)
        assert prop in data.bl_rna.properties, f"{data} has no {prop}"

    def template_ID(self, data, prop, **kw):
        assert prop in data.bl_rna.properties

    def template_list(self, listtype, list_id, data, prop, active_data, active_prop, **kw):
        assert getattr(bpy.types, listtype, None) is not None
        assert prop in data.bl_rna.properties and active_prop in active_data.bl_rna.properties
        self.log["lists"].append((listtype, prop))

    def popover(self, panel, text="", icon="NONE", **kw):
        self._icon(icon)
        assert getattr(bpy.types, panel, None) is not None
        self.log["popovers"].append(panel)

    def menu(self, menu, text="", icon="NONE", **kw):
        self._icon(icon)
        assert getattr(bpy.types, menu, None) is not None, menu
        self.log["popovers"].append(menu)

    def progress(self, factor=0.0, text="", **kw):
        assert 0.0 <= factor <= 1.0
        self.log["labels"].append(text)

    def template_icon(self, icon_value, scale=1.0):
        assert icon_value

    def separator(self, **kw):
        pass


def new_log():
    return {"ops": [], "labels": [], "lists": [], "popovers": [], "subpanels": []}


def draw_all(open_panels=True):
    from mrelay import ui

    log = new_log()
    for cls in ui.panels():
        fake = SimpleNamespace(layout=Layout(log, open_panels))
        if hasattr(cls, "draw_header"):
            cls.draw_header(fake, bpy.context)
        cls.draw(fake, bpy.context)
    return log


BOOLS = {"separate", "selection", "apply_world", "enabled"}


def fake_params(ident):
    from mrelay.core.ops import Param
    from mrelay.ui import catalog

    names = set(catalog.PASSED.get(ident, ()))
    for e in catalog.ENTRIES.values():
        if e.id == ident:
            names.update(e.props)
    return tuple(Param(n, "bool" if n in BOOLS else "str", n) for n in sorted(names))


@pytest.fixture
def all_ops(enabled):
    from mrelay.blender import operators
    from mrelay.core.ops import REGISTRY, Operation, Result
    from mrelay.ui import catalog

    added, classes = [], []
    for ident in sorted(catalog.EXPECTED):
        try:
            REGISTRY.get(ident)
            continue
        except KeyError:
            pass
        op = REGISTRY.add(
            Operation(ident, ident, ident, lambda c, v: Result(True), params=fake_params(ident))
        )
        cls = operators._make(op)
        bpy.utils.register_class(cls)
        added.append(ident)
        classes.append(cls)
    yield added
    for cls in classes:
        bpy.utils.unregister_class(cls)
    for ident in added:
        REGISTRY._ops.pop(ident)


def fake_derive(state):
    status, paused, owner, cursor = {
        "review": ("proposed", False, "agent", 0),
        "running": ("approved", False, "agent", 1),
        "paused": ("approved", True, "agent", 1),
        "human": ("approved", True, "human", 1),
        "done": ("done", False, "agent", 3),
        "failed": ("failed", False, "agent", 1),
    }[state]
    steps = [{"op": "geometry.add_primitive"}, {"op": "shots.still"}, {"op": "unknown.op"}]

    def derive(records):
        plan = SimpleNamespace(
            id="p1",
            title="做一个立方体",
            steps=steps,
            status=status,
            paused=paused,
            owner=owner,
            cursor=cursor,
        )
        return {"p1": plan}

    return derive


@pytest.fixture
def plan_state(monkeypatch):
    from mrelay.ui import logic

    def use(state):
        monkeypatch.setattr(logic, "_derive", lambda: fake_derive(state))

    return use


def write_runs(prefs, records):
    from mrelay.core import audit

    log = Path(prefs.project_root) / ".mrelay" / "runs.jsonl"
    log.unlink(missing_ok=True)
    for r in records:
        audit.append(log, r)


def referenced(log):
    return {idname for idname, _, _ in log["ops"]}


def test_every_panel_registered(enabled):
    from mrelay import ui

    ids = {cls.__name__ for cls in ui.panels()}
    for cls in ui.panels():
        assert getattr(bpy.types, cls.__name__, None) is not None
        if cls.bl_region_type == "UI":
            assert cls.bl_category == "MRelay"
        parent = getattr(cls, "bl_parent_id", "")
        assert not parent or parent in ids
    assert not hasattr(bpy.types, "MRELAY_PT_main")


@pytest.mark.parametrize("open_panels", [True, False])
def test_draw_without_operations(enabled, open_panels):
    from mrelay.ui import catalog

    write_runs(enabled, [])
    log = draw_all(open_panels)
    holds = [p.values["op_id"] for i, _, p in log["ops"] if i == "mrelay.unavailable"]
    assert all(h in catalog.EXPECTED for h in holds)
    assert "project.set_root" not in holds
    assert "MRELAY_PT_services_settings" in log["popovers"]


def test_partial_section_greys_out_missing_buttons(enabled):
    from mrelay.blender import operators
    from mrelay.core.ops import REGISTRY, Operation, Result
    from mrelay.ui import catalog, common

    section = next(
        (k for k, v in catalog.SECTIONS.items() if not any(common.available(e.id) for e in v)), None
    )
    if section is None:
        pytest.skip("every section has registered operations")
    ids = list(dict.fromkeys(e.id for e in catalog.SECTIONS[section]))
    op = REGISTRY.add(Operation(ids[0], "x", "x", lambda c, v: Result(True), params=()))
    cls = operators._make(op)
    bpy.utils.register_class(cls)
    try:
        write_runs(enabled, [])
        log = draw_all()
    finally:
        bpy.utils.unregister_class(cls)
        REGISTRY._ops.pop(ids[0])
    holds = {p.values["op_id"] for i, _, p in log["ops"] if i == "mrelay.unavailable"}
    assert common.idname(ids[0]) in referenced(log)
    assert set(ids[1:]) - set(catalog.PASSED) <= holds


@pytest.mark.parametrize("open_panels", [True, False])
def test_draw_with_all_operations(enabled, all_ops, open_panels):
    write_runs(enabled, [])
    log = draw_all(open_panels)
    assert "mrelay.unavailable" not in referenced(log)
    assert "此功能尚未接入" not in log["labels"]
    assert "mrelay.plan_draft" in referenced(log)


def test_referenced_ids_are_expected(enabled, all_ops, plan_state):
    from mrelay.ui import catalog, common, groom

    allowed = {common.idname(i) for i in catalog.EXPECTED | groom.OWN} | catalog.UI_LOCAL | catalog.NATIVE
    by_idname = {common.idname(i): i for i in catalog.EXPECTED}
    seen = []
    write_runs(enabled, [preview_record(True)])
    for state in ("review", "running", "paused", "human", "done", "failed"):
        plan_state(state)
        seen += draw_all(True)["ops"] + draw_all(False)["ops"]
    assert {i for i, _, _ in seen} <= allowed
    for idname, _, props in seen:
        if idname in by_idname:
            ident = by_idname[idname]
            declared = set(catalog.PASSED.get(ident, ()))
            declared |= {n for e in catalog.ENTRIES.values() if e.id == ident for n in e.props}
            assert set(props.values) <= declared, (ident, props.values)


def test_source_keys_are_in_catalog():
    import ast

    from mrelay.ui import catalog

    for path in (REPO / "src" / "mrelay" / "ui").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "op":
                key = node.args[1]
                if isinstance(key, ast.Constant):
                    assert key.value in catalog.ENTRIES, (path.name, key.value)


def preview_record(allowed):
    return {
        "op": "generation.cloud_preview",
        "ok": True,
        "params": {"kind": "image3d", "region": "global", "prompt": "", "source": "/p/a.png"},
        "outputs": {
            "host": "api.tripo3d.ai",
            "path": "/v3/task",
            "sha256": "ab" * 32,
            "method": "POST",
            "files": [{"name": "a.png", "bytes": 10}],
            "text": "",
            "allowed": allowed,
        },
    }


def test_plan_states(enabled, all_ops, plan_state):
    write_runs(enabled, [])
    plan_state("review")
    log = draw_all()
    ops = referenced(log)
    assert {"mrelay.plan_approve", "mrelay.plan_revise", "mrelay.plan_reject"} <= ops
    approve = next(p for i, _, p in log["ops"] if i == "mrelay.plan_approve")
    assert approve.values == {"plan_id": "p1"}
    assert any(t.startswith("1. 添加基础几何") for t in log["labels"])
    assert any("unknown.op" in t for t in log["labels"])
    assert "mrelay.plan_draft" not in ops

    plan_state("running")
    ops = referenced(draw_all())
    assert {"mrelay.plan_run_next", "mrelay.plan_pause", "mrelay.plan_takeover"} <= ops
    assert "mrelay.plan_approve" not in ops

    plan_state("paused")
    ops = referenced(draw_all())
    assert "mrelay.plan_resume" in ops and "mrelay.plan_pause" not in ops

    plan_state("done")
    ops = referenced(draw_all())
    assert {"mrelay.plan_draft", "mrelay.plan_replay"} <= ops


def test_no_agent_module_means_no_plan(enabled, all_ops):
    from mrelay.ui import logic

    write_runs(enabled, [])
    assert logic.latest_plan([]) is None
    assert "mrelay.plan_draft" in referenced(draw_all())


def test_cloud_send_repeats_the_previewed_request(enabled, all_ops):
    write_runs(enabled, [preview_record(True)])
    log = draw_all()
    send = next(p for i, _, p in log["ops"] if i == "mrelay.generation_cloud_send")
    assert send.values["host"] == "api.tripo3d.ai" and send.values["sha256"] == "ab" * 32
    assert send.values["source"] == "/p/a.png"
    write_runs(enabled, [preview_record(False)])
    log = draw_all()
    assert "mrelay.generation_cloud_send" not in referenced(log)
    assert "联网未开启或主机不在白名单" in log["labels"]


def test_job_history_and_import(enabled, all_ops, monkeypatch):
    from mrelay.ui import logic

    jobs = [
        {"id": "a" * 16, "created": "2026-12-15T08:00:00+00:00", "status": "done", "name": "cube.glb"},
        {"id": "b" * 16, "created": "2026-12-15T07:00:00+00:00", "status": "failed", "error": "x"},
    ]
    monkeypatch.setattr(logic, "jobs", lambda root: jobs)
    assert bpy.ops.mrelay.logs_refresh(which="JOBS") == {"FINISHED"}
    state = bpy.context.window_manager.mrelay_ui
    assert [r.key for r in state.jobs] == ["a" * 16, "b" * 16]
    log = draw_all()
    imports = [p.values for i, _, p in log["ops"] if i == "mrelay.project_import_result"]
    assert imports == [{"job": "a" * 16}, {"job": "a" * 16, "separate": True}]
    state.jobs_index = 1
    assert "mrelay.project_import_result" not in referenced(draw_all())


def test_operator_run_refreshes_lists(enabled, tmp_path):
    state = bpy.context.window_manager.mrelay_ui
    state.runs.clear()
    assert bpy.ops.mrelay.project_set_root(root=enabled.project_root) == {"FINISHED"}
    assert state.runs and state.runs[0].title == "设置项目目录"


def test_chat_reply_and_failed_result(enabled, all_ops):
    write_runs(
        enabled,
        [
            {"op": "conversation.send", "ok": True, "outputs": {"reply": "收到，开始整理"}},
            {"op": "shots.still", "ok": False, "message": "没有活动相机"},
        ],
    )
    labels = draw_all()["labels"]
    assert "收到，开始整理" in labels
    assert "相机出图：没有活动相机" in labels


def test_dialog_rule(enabled):
    from mrelay.blender.operators import needs_dialog
    from mrelay.core.ops import Operation, Param, Result

    run = lambda c, v: Result(True)  # noqa: E731
    required = Param("root", "path", "目录", required=True)
    optional = Param("size", "float", "尺寸", default=1.0)
    assert needs_dialog(Operation("a.b", "x", "x", run, (required,)))
    assert not needs_dialog(Operation("a.b", "x", "x", run, (required,)), {"root"})
    assert not needs_dialog(Operation("a.b", "x", "x", run, (optional,)))
    assert needs_dialog(Operation("a.b", "x", "x", run, (optional,), undo=False))
    assert not needs_dialog(Operation("a.b", "x", "x", run))
    assert needs_dialog(Operation("a.b", "x", "x", run, (optional,), ask=True))


def test_egress_list_shows_rows(enabled):
    from mrelay.blender import prefs
    from mrelay.core import egress

    log = prefs.log_dir() / "egress.jsonl"
    log.unlink(missing_ok=True)
    enabled.remote_hosts = ""
    with pytest.raises(egress.EgressDenied):
        egress.request(prefs.egress_policy(), "GET", "https://api.example.com/v1?q=secret", feature="test")
    with pytest.raises(egress.EgressDenied):
        egress.request(prefs.egress_policy(), "GET", "http://127.0.0.1:9/", feature="local")
    assert bpy.ops.mrelay.logs_refresh(which="EGRESS") == {"FINISHED"}
    rows = bpy.context.window_manager.mrelay_ui.egress
    assert [r.title for r in rows] == ["local", "test"]
    assert rows[1].target == "api.example.com:443"
    assert rows[1].state == "已拒绝" and not rows[1].ok
    assert all("secret" not in r.detail for r in rows)

    from mrelay.ui import common, services

    out = new_log()
    services.MRELAY_PT_services_egress.draw(SimpleNamespace(layout=Layout(out)), bpy.context)
    assert ("MRELAY_UL_log", "egress") in out["lists"]
    for row in rows:
        common.MRELAY_UL_log.draw_item(
            SimpleNamespace(layout_type="DEFAULT"), bpy.context, Layout(out), None, row, 0, None, "", 0
        )
    assert "api.example.com:443" in out["labels"] and "127.0.0.1:9" in out["labels"]


def test_process_and_run_logs(enabled):
    from mrelay.blender import prefs
    from mrelay.core import audit

    folder = prefs.log_dir()
    (folder / "procs.jsonl").unlink(missing_ok=True)
    audit.append(folder / "procs.jsonl", {"feature": "mcp", "program": "/x/y/server", "decision": "denied"})
    write_runs(enabled, [{"op": "project.set_root", "actor": "human", "ok": True, "message": "项目目录：/p"}])
    assert bpy.ops.mrelay.logs_refresh(which="ALL") == {"FINISHED"}
    state = bpy.context.window_manager.mrelay_ui
    assert state.procs[0].target == "server" and state.procs[0].state == "已拒绝"
    assert state.runs[0].title == "设置项目目录" and state.runs[0].ok


def test_empty_logs_show_empty_state(enabled, tmp_path):
    from mrelay.ui import common

    state = bpy.context.window_manager.mrelay_ui
    common.load_logs(state, "ALL", tmp_path)
    out = new_log()
    common.draw_log(Layout(out), bpy.context, "egress", "EGRESS", "还没有出网记录")
    assert "还没有出网记录" in out["labels"] and not out["lists"]
    assert json.dumps(out["labels"], ensure_ascii=False)


def test_copy_client_config_points_at_packaged_proxy(enabled, monkeypatch):
    from mrelay.blender import prefs
    from mrelay.ui import common

    monkeypatch.setattr(common.rust_host, "available", lambda: False)  # the fallback for other platforms
    # the config must name the proxy shipped inside the extension, and that file must exist
    assert common.SCRIPT.is_file()
    assert common.SCRIPT.parts[-2:] == ("agent", "mcp_proxy.py")
    copied = []
    real = common.logic.client_config

    def capture(python, script, project):
        text = real(python, script, project)
        copied.append((python, script, text))
        return text

    monkeypatch.setattr(common.logic, "client_config", capture)
    # background Blender has no clipboard backend, so the text is captured before it is copied
    assert bpy.ops.mrelay.copy_client_config() == {"FINISHED"}
    assert len(copied) == 1
    python, script, text = copied[0]
    assert script == str(common.SCRIPT)
    entry = json.loads(text)["mcpServers"]["mrelay"]
    assert entry["args"][0] == str(common.SCRIPT)
    assert Path(entry["args"][0]).is_file()
    assert entry["command"] == python
    assert entry["args"][1:] == ["--project", str(prefs.project_root())]
