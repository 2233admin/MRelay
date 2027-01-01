"""End-to-end HTTP integration tests for the MRelay Garment Core v0.3.5 Studio Server Bridge and UI assets."""

from __future__ import annotations

import http.client
import io
import json
import math
import threading
import zipfile
from pathlib import Path
from typing import Any

import pytest

from mrelay_garment.server.app import SERVER_VERSION, STUDIO_DIR, create_server


def _agent_available() -> bool:
    try:
        from mrelay_garment.agent.copilot import GarmentCopilot  # noqa: F401
        return True
    except Exception:
        return False


def _studio_ui_available() -> bool:
    expected = [
        STUDIO_DIR / "index.html",
        STUDIO_DIR / "css" / "studio.css",
        STUDIO_DIR / "js" / "api.js",
        STUDIO_DIR / "js" / "canvas2d.js",
        STUDIO_DIR / "js" / "viewport3d.js",
        STUDIO_DIR / "js" / "copilot.js",
    ]
    return all(p.is_file() for p in expected)


class _HttpClient:
    """Thin raw-wire HTTP client over `http.client` (never normalizes `..` paths client-side)."""

    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port

    def request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=60)
        try:
            req_headers: dict[str, str] = {}
            payload: bytes | None = None
            if isinstance(body, dict):
                payload = json.dumps(body).encode("utf-8")
                req_headers["Content-Type"] = "application/json"
            elif isinstance(body, bytes):
                payload = body
            if headers:
                req_headers.update(headers)
            conn.request(method, path, body=payload, headers=req_headers)
            resp = conn.getresponse()
            raw = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, raw
        finally:
            conn.close()

    def get_json(self, path: str) -> tuple[int, dict[str, str], dict[str, Any]]:
        status, headers, raw = self.request("GET", path)
        return status, headers, json.loads(raw.decode("utf-8"))

    def post_json(
        self,
        path: str,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, str], dict[str, Any]]:
        status, headers, raw = self.request("POST", path, body=body)
        return status, headers, json.loads(raw.decode("utf-8"))


@pytest.fixture()
def studio_client():
    """Boot a live StudioHTTPServer on an ephemeral localhost port in a background thread."""
    server = create_server("127.0.0.1", 0, initial_template="bodice_shirt", quiet=True)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield _HttpClient(host, port), server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 1. Health, Catalog, Project, CORS & Error Handling
# ---------------------------------------------------------------------------
def test_health_catalog_and_initial_project(studio_client) -> None:
    client, _server = studio_client

    # OPTIONS CORS preflight
    status, headers, _ = client.request("OPTIONS", "/api/project")
    assert status == 204
    assert headers.get("access-control-allow-origin") == "*"

    # GET /api/health
    status, headers, health = client.get_json("/api/health")
    assert status == 200
    assert headers.get("access-control-allow-origin") == "*"
    assert health["ok"] is True
    assert health["version"] == SERVER_VERSION
    assert isinstance(health["ffi_version"], str) and len(health["ffi_version"]) > 0
    assert len(health["stages"]) == 7
    for idx, stage in enumerate(health["stages"], start=1):
        assert stage["stage"] == idx
        assert stage["en"] and stage["zh"]

    # GET /api/catalog
    status, _, catalog = client.get_json("/api/catalog")
    assert status == 200
    assert catalog["ok"] is True
    template_ids = {t["id"] for t in catalog["templates"]}
    assert {"bodice_shirt", "tailored_jacket", "trousers", "pleated_skirt", "a_line_dress", "jacket_and_shirt"} <= template_ids
    for tpl in catalog["templates"]:
        assert tpl["label"] and tpl["description"]
    assert len(catalog["profiles"]) >= 4
    assert len(catalog["cn_sizes"]) >= 9
    assert [s["code"] for s in catalog["std_sizes"]] == ["XS", "S", "M", "L", "XL"]
    assert len(catalog["fabrics"]) >= 10
    assert len(catalog["quick_prompts"]) >= 1
    assert len(catalog["workflow_stages"]) == 7
    if _agent_available():
        assert len(catalog["tools"]) >= 12

    # GET /api/project
    status, _, proj = client.get_json("/api/project")
    assert status == 200
    assert proj["ok"] is True
    assert proj["summary"]["panel_count"] == 2
    assert proj["summary"]["seam_count"] >= 4
    assert len(proj["scene_2d"]["panels"]) == 2
    assert proj["scene_3d"] is None
    assert len(proj["history"]) == 1
    assert proj["active_stage"] == 2
    assert len(proj["workflow_stages"]) == 7


def test_clean_json_error_responses(studio_client) -> None:
    client, _ = studio_client

    # Unknown API GET route -> 404 JSON
    status, _, body = client.get_json("/api/does_not_exist")
    assert status == 404
    assert body["ok"] is False and "error" in body

    # Unknown API POST route -> 404 JSON
    status, _, body = client.post_json("/api/does_not_exist", {})
    assert status == 404
    assert body["ok"] is False

    # Malformed JSON body -> 400 JSON
    status, _, raw = client.request(
        "POST",
        "/api/command",
        body=b"{not-valid-json",
        headers={"Content-Type": "application/json"},
    )
    assert status == 400
    err = json.loads(raw.decode("utf-8"))
    assert err["ok"] is False and "error" in err

    # Unsupported command type -> 400 JSON
    status, _, body = client.post_json("/api/command", {"type": "nonexistent_cmd"})
    assert status == 400
    assert body["ok"] is False and "error" in body

    # Undo at initial state -> 400 JSON (no traceback)
    status, _, body = client.post_json("/api/undo", {})
    assert status == 400
    assert body["ok"] is False and "undo" in body["error"].lower()

    # Invalid export format -> 400 JSON
    status, _, body = client.get_json("/api/export/invalid_fmt")
    assert status == 400
    assert body["ok"] is False


# ---------------------------------------------------------------------------
# 2. Commands, Drape Physics, Undo / Redo
# ---------------------------------------------------------------------------
def test_commands_drape_and_undo_redo(studio_client) -> None:
    client, _ = studio_client

    # 1. Create garment (wrapped {"command": {...}} envelope)
    status, _, res = client.post_json(
        "/api/command",
        {
            "command": {
                "type": "create_garment",
                "template": "bodice_shirt",
                "profile": "womens_bunka",
                "size": "165/88A",
                "particle_distance_mm": 44.0,
            }
        },
    )
    assert status == 200 and res["ok"] is True
    assert res["result"]["command"] == "create_garment"
    assert res["active_stage"] == 2
    assert set(res["summary"]["panel_ids"]) == {"bodice_front", "bodice_back"}

    # 2. Adjust fit (top-level command dict)
    hash_before_fit = res["summary"]["state_hash"]
    status, _, res = client.post_json(
        "/api/command",
        {"type": "adjust_fit", "waist_delta_cm": -2.0, "bust_delta_cm": 1.5},
    )
    assert status == 200 and res["ok"] is True
    assert res["result"]["data"]["modified_count"] >= 2
    assert res["summary"]["state_hash"] != hash_before_fit
    assert res["active_stage"] == 3

    # 3. Add component: patch_pocket on bodice_front
    status, _, res = client.post_json(
        "/api/command",
        {
            "command": {
                "type": "add_component",
                "component": "patch_pocket",
                "target_panel": "bodice_front",
                "width_m": 0.11,
                "height_m": 0.13,
                "panel_id": "chest_pocket",
            }
        },
    )
    assert status == 200 and res["ok"] is True
    assert "chest_pocket" in res["summary"]["panel_ids"]
    hash_with_pocket = res["summary"]["state_hash"]

    # 4. Set seam allowance (verifying cut_loop generated in 2D scene)
    status, _, res = client.post_json(
        "/api/command",
        {
            "type": "set_seam_allowance",
            "panel_ids": ["bodice_front", "bodice_back"],
            "default_mm": 10.0,
        },
    )
    assert status == 200 and res["ok"] is True
    front_2d = next(p for p in res["scene_2d"]["panels"] if p["id"] == "bodice_front")
    assert front_2d["seam_allowance_default_mm"] == pytest.approx(10.0)
    assert front_2d["cut_loop"] is not None and len(front_2d["cut_loop"]) >= 4

    # 5. Walk edges
    status, _, res = client.post_json(
        "/api/command",
        {
            "type": "walk_edges",
            "panel_a": "bodice_front",
            "edge_a": "side_right",
            "panel_b": "bodice_back",
            "edge_b": "side_right",
        },
    )
    assert status == 200 and res["ok"] is True
    assert "walk_frame" in res["result"]["data"]
    assert math.isfinite(res["result"]["data"]["walk_frame"]["arc_length_diff_mm"])

    # 6. Drape simulation via POST /api/drape
    status, _, drape_res = client.post_json(
        "/api/drape",
        {
            "solver_paradigm": "avbd_schur_paa",
            "steps": 4,
            "substeps": 3,
            "particle_distance_mm": 44.0,
        },
    )
    assert status == 200 and drape_res["ok"] is True
    assert drape_res["active_stage"] == 5
    scene_3d = drape_res["scene_3d"]
    assert scene_3d is not None
    assert len(scene_3d["vertices"]) > 20
    assert len(scene_3d["triangles"]) > 20
    assert len(scene_3d["strain_per_vertex"]) == len(scene_3d["vertices"])
    assert scene_3d["diagnostics"] is not None
    assert math.isfinite(scene_3d["diagnostics"]["max_penetration_mm"])
    assert math.isfinite(scene_3d["diagnostics"]["max_seam_gap_mm"])
    assert all(math.isfinite(c) for v in scene_3d["vertices"] for c in v)

    # 7. Undo and Redo via POST /api/undo & POST /api/redo
    # Undo once reverts simulate_drape (particle_distance_mm mutation) or seam_allowance
    status, _, undo1 = client.post_json("/api/undo", {})
    assert status == 200 and undo1["ok"] is True
    assert undo1["summary"]["can_redo"] is True

    # Keep undoing until we step back before seam allowance -> equals hash_with_pocket
    # (simulate_drape pushed because particle_distance_mm was passed)
    if undo1["summary"]["state_hash"] != hash_with_pocket:
        status, _, undo2 = client.post_json("/api/undo", {})
        assert status == 200 and undo2["ok"] is True
        assert undo2["summary"]["state_hash"] == hash_with_pocket

    # Redo restores forward state
    status, _, redo1 = client.post_json("/api/redo", {})
    assert status == 200 and redo1["ok"] is True
    assert redo1["summary"]["state_hash"] != hash_with_pocket


# ---------------------------------------------------------------------------
# 3. Export (DXF, RUL, OBJ, MRPROJ, SPEC_JSON) & Import Roundtrip
# ---------------------------------------------------------------------------
def test_exports_and_import_roundtrip(studio_client) -> None:
    client, _ = studio_client

    # Add seam allowance and run short drape so OBJ & DXF Cut/Sew layers are populated
    client.post_json(
        "/api/command",
        {"type": "set_seam_allowance", "panel_ids": "*", "default_mm": 10.0},
    )
    client.post_json(
        "/api/drape",
        {"solver_paradigm": "avbd_schur_paa", "steps": 3, "substeps": 2, "particle_distance_mm": 44.0},
    )

    # GET /api/export/dxf (single current size -> raw DXF)
    status, headers, dxf_bytes = client.request("GET", "/api/export/dxf")
    assert status == 200
    assert "attachment;" in headers.get("content-disposition", "")
    assert ".dxf" in headers.get("content-disposition", "")
    dxf_text = dxf_bytes.decode("utf-8")
    assert "SECTION" in dxf_text and "EOF" in dxf_text

    # GET /api/export/dxf?sizes=S,M,L (multi-size -> ZIP) & ?json=1 manifest
    status, headers, dxf_zip = client.request("GET", "/api/export/dxf?sizes=S,M,L")
    assert status == 200
    assert headers.get("content-type") == "application/zip"
    with zipfile.ZipFile(io.BytesIO(dxf_zip)) as zf:
        names = zf.namelist()
        assert len(names) == 3

    status, _, dxf_manifest = client.get_json("/api/export/dxf?sizes=S,M,L&json=1")
    assert status == 200 and dxf_manifest["ok"] is True
    assert dxf_manifest["total_files"] == 3
    assert all("SECTION" in f["content"] for f in dxf_manifest["files"])

    # GET /api/export/rul (multi-panel -> ZIP; single panel via ?panel_id -> raw .rul; ?json=1 -> manifest)
    status, headers, rul_zip = client.request("GET", "/api/export/rul")
    assert status == 200
    assert "attachment;" in headers.get("content-disposition", "")
    with zipfile.ZipFile(io.BytesIO(rul_zip)) as zf:
        assert len(zf.namelist()) >= 2

    status, headers, rul_single = client.request("GET", "/api/export/rul?panel_id=bodice_front")
    assert status == 200
    assert ".rul" in headers.get("content-disposition", "")
    assert len(rul_single) > 20

    status, _, rul_manifest = client.get_json("/api/export/rul?sizes=S,M,L&json=1")
    assert status == 200 and rul_manifest["ok"] is True
    assert rul_manifest["total_files"] >= 2

    # GET /api/export/obj
    status, headers, obj_bytes = client.request("GET", "/api/export/obj")
    assert status == 200
    assert ".obj" in headers.get("content-disposition", "")
    obj_text = obj_bytes.decode("utf-8")
    assert "\nv " in obj_text and "\nvt " in obj_text and "\nf " in obj_text

    # GET /api/export/spec_json
    status, headers, spec_bytes = client.request("GET", "/api/export/spec_json")
    assert status == 200
    spec_data = json.loads(spec_bytes.decode("utf-8"))
    assert "panels" in spec_data and len(spec_data["panels"]) == 2

    # GET /api/export/mrproj
    status, headers, mrproj_bytes = client.request("GET", "/api/export/mrproj")
    assert status == 200
    assert ".mrproj" in headers.get("content-disposition", "")
    mrproj_text = mrproj_bytes.decode("utf-8")
    mrproj_obj = json.loads(mrproj_text)
    saved_hash = mrproj_obj["state_hash"]
    assert mrproj_obj["format"] == "mrelay_garment_project"

    # Mutate project to a completely different garment, then POST /api/import (.mrproj) roundtrip
    status, _, switched = client.post_json(
        "/api/command",
        {"type": "create_garment", "template": "trousers", "particle_distance_mm": 44.0},
    )
    assert status == 200
    assert switched["summary"]["panel_count"] == 4
    assert switched["summary"]["state_hash"] != saved_hash

    status, _, restored = client.post_json(
        "/api/import",
        {"format": "mrproj", "content": mrproj_text},
    )
    assert status == 200 and restored["ok"] is True
    assert restored["summary"]["state_hash"] == saved_hash
    assert restored["summary"]["panel_count"] == 2

    # POST /api/import (.dxf) roundtrip adds imported DXF panels
    before_count = restored["summary"]["panel_count"]
    status, _, imp_dxf = client.post_json(
        "/api/import",
        {"format": "dxf", "content": dxf_text},
    )
    assert status == 200 and imp_dxf["ok"] is True
    assert imp_dxf["summary"]["panel_count"] >= before_count + 2


# ---------------------------------------------------------------------------
# 4. Copilot Endpoint (Real NL Drafting When `agent/` Is Present, Clean 503 Otherwise)
# ---------------------------------------------------------------------------
def test_copilot_endpoint_behavior(studio_client) -> None:
    client, _ = studio_client

    # Empty prompt is rejected with HTTP 400
    status, _, err = client.post_json("/api/copilot", {"prompt": "   "})
    assert status == 400 and err["ok"] is False

    if not _agent_available():
        status, _, body = client.post_json(
            "/api/copilot",
            {"prompt": "Create a tailored jacket for 165/84A", "auto_drape": False},
        )
        assert status == 503
        assert body["ok"] is False
        assert "copilot" in body["error"].lower()
        pytest.skip("mrelay_garment.agent.copilot not present yet; verified clean 503 fallback.")

    status, _, body = client.post_json(
        "/api/copilot",
        {
            "prompt": "按 165/84A 女装做一件收腰西装外套，腰围收紧 2cm，左胸加一个 11x13cm 贴袋",
            "auto_drape": False,
        },
    )
    assert status == 200
    assert body["ok"] is True
    assert "turn" in body and isinstance(body["turn"], dict)
    assert body["summary"]["panel_count"] >= 3
    assert len(body["history"]) >= 2


def test_copilot_delegation_with_stub(studio_client, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify lazy GarmentCopilot marshaling works for both bound and project-arg signatures."""
    client, server = studio_client

    class _StubTurn:
        def __init__(self, prompt: str, auto_drape: bool) -> None:
            self.ok = True
            self._prompt = prompt
            self._auto_drape = auto_drape

        def to_dict(self) -> dict[str, Any]:
            return {
                "ok": True,
                "prompt": self._prompt,
                "auto_drape": self._auto_drape,
                "steps": [{"command": "adjust_fit", "ok": True}],
            }

    class _StubCopilot:
        def __init__(self, project, command_bus) -> None:
            self.project = project
            self.command_bus = command_bus

        @staticmethod
        def quick_prompts() -> list[dict[str, str]]:
            return [{"label": "Stub Prompt", "prompt": "Tighten waist 2cm"}]

        def run_prompt(self, prompt: str, auto_drape: bool = False) -> _StubTurn:
            self.command_bus.execute(self.project, {"type": "adjust_fit", "waist_delta_cm": -1.5})
            return _StubTurn(prompt, auto_drape)

    monkeypatch.setattr(server.session, "_load_copilot_class", lambda: _StubCopilot)
    server.session._copilot = None

    # /api/catalog should pick up GarmentCopilot.quick_prompts()
    status, _, catalog = client.get_json("/api/catalog")
    assert status == 200
    assert catalog["quick_prompts"] == [{"label": "Stub Prompt", "prompt": "Tighten waist 2cm"}]

    # /api/copilot delegates cleanly and returns refreshed state + turn dict
    before_hash = server.session.project.state_hash()
    status, _, resp = client.post_json(
        "/api/copilot",
        {"prompt": "Tighten waist 1.5cm", "auto_drape": False},
    )
    assert status == 200
    assert resp["ok"] is True
    assert resp["turn"]["prompt"] == "Tighten waist 1.5cm"
    assert resp["turn"]["auto_drape"] is False
    assert resp["summary"]["state_hash"] != before_hash
    assert resp["active_stage"] == 3


# ---------------------------------------------------------------------------
# 5. Static File Serving & Strict Path Traversal Protection
# ---------------------------------------------------------------------------
def test_path_traversal_rejection_and_static_mime_types(tmp_path: Path) -> None:
    # Always verify MIME types & path-traversal rejection using an isolated studio fixture
    (tmp_path / "css").mkdir()
    (tmp_path / "js").mkdir()
    (tmp_path / "index.html").write_text("<!doctype html><html><body>Studio</body></html>", encoding="utf-8")
    (tmp_path / "css" / "studio.css").write_text("body { margin: 0; }", encoding="utf-8")
    (tmp_path / "js" / "api.js").write_text("export const VERSION = '0.3.5';", encoding="utf-8")

    server = create_server("127.0.0.1", 0, studio_dir=tmp_path, quiet=True)
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = _HttpClient(host, port)
    try:
        # Valid static files & MIME types
        status, headers, raw = client.request("GET", "/")
        assert status == 200
        assert headers["content-type"].startswith("text/html")
        assert b"Studio" in raw

        status, headers, raw = client.request("GET", "/index.html")
        assert status == 200
        assert headers["content-type"].startswith("text/html")

        status, headers, raw = client.request("GET", "/css/studio.css")
        assert status == 200
        assert headers["content-type"].startswith("text/css")

        status, headers, raw = client.request("GET", "/js/api.js")
        assert status == 200
        assert headers["content-type"].startswith("application/javascript")

        # Missing static file -> 404 JSON
        status, _, raw = client.request("GET", "/js/missing.js")
        assert status == 404
        assert json.loads(raw.decode("utf-8"))["ok"] is False

        # Path traversal attacks -> 403/404 (never 200 and never leak host files)
        for bad_path in (
            "/../etc/passwd",
            "/../../etc/passwd",
            "/%2e%2e/etc/passwd",
            "/css/../../etc/passwd",
            "/js/%2e%2e/%2e%2e/etc/passwd",
            "/css/..\\..\\etc\\passwd",
        ):
            status, _, raw = client.request("GET", bad_path)
            assert status in (403, 404), f"Expected 403/404 for {bad_path}, got {status}"
            assert b"root:" not in raw
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_real_studio_ui_assets_served(studio_client) -> None:
    client, _ = studio_client

    # Always assert path traversal rejection on the default server too
    status, _, raw = client.request("GET", "/../etc/passwd")
    assert status in (403, 404)
    assert b"root:" not in raw

    if not _studio_ui_available():
        pytest.skip("mrelay_garment_core/studio/ UI assets not present yet (owned by Worker 4).")

    checks = [
        ("/", "text/html"),
        ("/index.html", "text/html"),
        ("/css/studio.css", "text/css"),
        ("/js/api.js", "application/javascript"),
        ("/js/canvas2d.js", "application/javascript"),
        ("/js/viewport3d.js", "application/javascript"),
        ("/js/copilot.js", "application/javascript"),
    ]
    for path, expected_mime in checks:
        status, headers, raw = client.request("GET", path)
        assert status == 200, f"GET {path} returned {status}"
        assert headers.get("content-type", "").startswith(expected_mime), (
            f"Unexpected MIME for {path}: {headers.get('content-type')}"
        )
        assert len(raw) > 20, f"Empty asset returned for {path}"
