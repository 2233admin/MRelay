"""Zero-dependency local HTTP Studio Server Bridge for MRelay Garment Core (`v0.4.0`).

Strict DAG Layer L4 (`server`):
- Wraps `GarmentProject` + `CommandBus` inside a thread-safe `StudioSessionManager`.
- Lazy-loads `mrelay_garment.agent.copilot.GarmentCopilot` and
  `mrelay_garment.agent.tools.get_tool_definitions` on demand so the server
  starts cleanly both standalone and when the full Agent stack is installed.
- Serves static Studio assets from `mrelay_garment_core/studio/` with strict
  path-traversal protection and implements the complete frozen Studio REST API.
"""

from __future__ import annotations

import argparse
import inspect
import io
import json
import logging
import mimetypes
import signal
import sys
import tempfile
import threading
import urllib.parse
import zipfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .. import native
from ..catalog.garments import OUTFIT_TEMPLATES
from ..catalog.measurements import (
    CN_STANDARD_SIZES,
    CN_STANDARD_SIZE_PROFILES,
    DRAFTING_PROFILES,
    SIZE_GRADE_SCALE,
)
from ..document.commands import CommandBus
from ..document.export_3d import (
    export_obj_thick,
    export_openusd_usda,
    export_uv_svg,
    pack_project_uvs,
)
from ..document.project import GarmentProject
from ..fabrics import FabricLibrary

logger = logging.getLogger("mrelay_garment.server")

SERVER_VERSION: str = "0.4.0"
REPO_ROOT: Path = Path(__file__).resolve().parents[3]
STUDIO_DIR: Path = REPO_ROOT / "studio"
MAX_REQUEST_BODY_BYTES: int = 50 * 1024 * 1024  # 50 MiB

# Canonical 7-stage MD / CLO 3D garment lifecycle (bilingual EN/ZH)
WORKFLOW_STAGES: tuple[dict[str, Any], ...] = (
    {
        "stage": 1,
        "id": "avatar_size",
        "en": "Avatar & Size",
        "zh": "人台与尺码",
        "description_en": "Select ergonomic profile, CN/ISO size, or custom anthropometric measurements.",
        "description_zh": "选择人台体型、国标/国际尺码或自定义人体围度与长度。",
    },
    {
        "stage": 2,
        "id": "block_import",
        "en": "2D Block / Import",
        "zh": "基础纸样与导入",
        "description_en": "Draft from parametric outfit templates or import AAMA DXF, RUL, OBJ UV, or .mrproj.",
        "description_zh": "从参数化服装模板起步，或导入 AAMA DXF、RUL、OBJ UV 与 .mrproj 工程。",
    },
    {
        "stage": 3,
        "id": "pattern_styling",
        "en": "2D Pattern Styling",
        "zh": "改板与款式设计",
        "description_en": "Adjust fit/ease, edit B-Rep curves, cut & sew, add pockets/collars/darts, seam allowance, notches, and walk edges.",
        "description_zh": "收腰放胸改长、编辑 B-Rep 曲线、分割缝合、加贴袋/领/省、设缝份/刀口与拼缝走边校验。",
    },
    {
        "stage": 4,
        "id": "sewing_arrange",
        "en": "Sewing & Arrange",
        "zh": "缝合与 3D 排片",
        "description_en": "Wire M:N or internal-line seams, sync notch anchors, wrap panels on 7-BV mannequin, and attach trims.",
        "description_zh": "配置 M:N 与内部线缝合、刀口锚点同步、7 分区包围体排片及辅料配件。",
    },
    {
        "stage": 5,
        "id": "fabric_drape",
        "en": "Fabric & Drape",
        "zh": "面料与物理试穿",
        "description_en": "Assign calibrated fabric presets, interfacing zones, mesh density, and run 3D physics drape.",
        "description_zh": "分配标定物理面料、粘衬区域、网格密度并运行 3D 物理垂坠试穿。",
    },
    {
        "stage": 6,
        "id": "fit_inspection",
        "en": "Fit Inspection",
        "zh": "合体诊断与精修",
        "description_en": "Inspect strain/fit heatmaps, penetration, seam gap, wearability gate, and undo/redo history.",
        "description_zh": "查看应变/合体热力图、穿透量、缝隙、可穿性检查与撤销/重做历史。",
    },
    {
        "stage": 7,
        "id": "grade_export",
        "en": "Grade & Export",
        "zh": "推码与生产交付",
        "description_en": "Grade multi-size specs and export ASTM AAMA DXF, RUL, 3D OBJ, .mrproj, and Spec JSON.",
        "description_zh": "多码推码并导出生产级 AAMA DXF、RUL 推码表、3D OBJ、.mrproj 与规格 JSON。",
    },
)

_TEMPLATE_METADATA: dict[str, dict[str, str]] = {
    "bodice_shirt": {
        "label": "Bodice Shirt",
        "label_en": "Bodice Shirt",
        "label_zh": "基础女装衬衫原型",
        "description": "Fitted front/back bodice shirt block with waist fish-eye darts and side/shoulder seams.",
        "description_zh": "含前后片、腰部鱼眼省及侧缝/肩缝的基础合体衬衫原型。",
        "default_fabric": "cotton_poplin",
    },
    "tailored_jacket": {
        "label": "Tailored Jacket",
        "label_en": "Tailored Jacket",
        "label_zh": "收腰西装外套",
        "description": "Structured jacket with fused front interfacing, lapel collar, and two-piece tailored sleeves.",
        "description_zh": "含前片粘衬、翻领与两片式西装袖的结构化西装外套。",
        "default_fabric": "wool_melton",
    },
    "trousers": {
        "label": "Tailored Trousers",
        "label_en": "Tailored Trousers",
        "label_zh": "高腰西裤",
        "description": "Quad-aligned 4-panel tailored trousers with crotch refinement, waist darts, and leg seams.",
        "description_zh": "四片式结构化西裤，含裆部网格加密、腰省与内外侧缝。",
        "default_fabric": "wool_melton",
    },
    "pleated_skirt": {
        "label": "Pleated Skirt",
        "label_en": "Pleated Skirt",
        "label_zh": "箱型百褶裙",
        "description": "Box-pleated front/back skirt panels with fold crease internal lines and elastic waistband.",
        "description_zh": "含箱型褶折痕内部线与弹性腰头的百褶半身裙。",
        "default_fabric": "wool_melton",
    },
    "a_line_dress": {
        "label": "A-Line Dress",
        "label_en": "A-Line Dress",
        "label_zh": "A 字连衣裙",
        "description": "Fitted bodice joined at waist to a flared A-line skirt in draping silk satin.",
        "description_zh": "合体上衣拼接微摆 A 字裙身的连衣裙原型，默认真丝缎面料。",
        "default_fabric": "silk_satin",
    },
    "jacket_and_shirt": {
        "label": "Jacket & Shirt Ensemble",
        "label_en": "Jacket & Shirt Ensemble",
        "label_zh": "双层西装+衬衫套装",
        "description": "Multi-layer tailored wool jacket layered over an inner cotton bodice shirt.",
        "description_zh": "多层碰撞测试套装：内搭纯棉衬衫与外穿羊毛呢西装外套。",
        "default_fabric": "wool_melton",
    },
}

_PROFILE_METADATA: dict[str, dict[str, str]] = {
    "womens_bunka": {
        "label": "Women's Bunka",
        "label_en": "Women's Bunka",
        "label_zh": "女装文化原型",
    },
    "mens": {
        "label": "Men's Standard",
        "label_en": "Men's Standard",
        "label_zh": "男装标准原型",
    },
    "knit_negative_ease": {
        "label": "Knit (Negative Ease)",
        "label_en": "Knit (Negative Ease)",
        "label_zh": "针织负松量原型",
    },
    "stylized_anime": {
        "label": "Stylized / Anime",
        "label_en": "Stylized / Anime",
        "label_zh": "风格化/二次元人台",
    },
}

DEFAULT_QUICK_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "label": "165/84A 收腰西装外套",
        "prompt": "按 165/84A 女装做一件收腰西装外套，腰围收紧 2cm，左胸加一个 11x13cm 贴袋，换羊毛呢面料",
    },
    {
        "label": "Fitted Silk A-Line Dress",
        "prompt": "Create a size M A-line dress in silk satin, lengthen hem by 4cm, and add 10mm seam allowance",
    },
    {
        "label": "收腰放胸衬衫改板",
        "prompt": "腰围收紧 2cm，胸围放松 1.5cm，给所有裁片加上 10mm 缝份并检查侧缝长度",
    },
    {
        "label": "Tailored Trousers + Drape",
        "prompt": "Create tailored trousers for 170/92A in wool melton, add 10mm seam allowance, and run 3D drape",
    },
)

_STATIC_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
}

_EXPORT_FORMATS: frozenset[str] = frozenset(
    {"dxf", "rul", "obj", "obj_thick", "usda", "uv_svg", "mrproj", "spec_json"}
)


class CopilotUnavailableError(RuntimeError):
    """Raised when `mrelay_garment.agent.copilot` is not yet installed/available."""


class StudioSessionManager:
    """Thread-safe container holding active `GarmentProject`, `CommandBus`, and lazy `GarmentCopilot`."""

    def __init__(
        self,
        initial_template: str = "bodice_shirt",
        initial_profile: str = "womens_bunka",
        initial_size: str = "M",
        particle_distance_mm: float = 35.0,
    ) -> None:
        self._lock = threading.RLock()
        self._bus = CommandBus()
        self._project = GarmentProject.from_template(
            template=initial_template,
            profile=initial_profile,
            size=initial_size,
            particle_distance_mm=particle_distance_mm,
        )
        self._copilot: Any | None = None
        self._fabrics: FabricLibrary | None = None

    @property
    def project(self) -> GarmentProject:
        with self._lock:
            return self._project

    @property
    def bus(self) -> CommandBus:
        return self._bus

    def _get_fabrics(self) -> FabricLibrary:
        if self._fabrics is None:
            self._fabrics = FabricLibrary()
        return self._fabrics

    def _load_copilot_class(self) -> Any | None:
        try:
            from ..agent.copilot import GarmentCopilot  # type: ignore[import-not-found]
        except Exception:
            return None
        return GarmentCopilot

    def _get_or_create_copilot(self) -> Any:
        copilot_cls = self._load_copilot_class()
        if copilot_cls is None:
            raise CopilotUnavailableError(
                "GarmentCopilot module (mrelay_garment.agent.copilot) is not available."
            )
        if self._copilot is not None:
            # Ensure copilot tracks current project if it holds a project attribute
            if hasattr(self._copilot, "project") and getattr(self._copilot, "project") is not self._project:
                try:
                    setattr(self._copilot, "project", self._project)
                except Exception:
                    self._copilot = None
        if self._copilot is None:
            sig = inspect.signature(copilot_cls.__init__)
            params = sig.parameters
            kwargs: dict[str, Any] = {}
            if "project" in params:
                kwargs["project"] = self._project
            if "command_bus" in params:
                kwargs["command_bus"] = self._bus
            elif "bus" in params:
                kwargs["bus"] = self._bus
            self._copilot = copilot_cls(**kwargs)
        return self._copilot

    def copilot_available(self) -> bool:
        return self._load_copilot_class() is not None

    def _state_fields(self) -> dict[str, Any]:
        return {
            "summary": self._project.summary(),
            "scene_2d": self._project.get_2d_scene(),
            "scene_3d": self._project.get_3d_scene(),
            "history": self._project.history.entries(),
            "active_stage": self._project.active_stage,
        }

    def get_health(self, studio_dir: Path = STUDIO_DIR) -> dict[str, Any]:
        ffi_ver = native.get_bridge().version()
        return {
            "ok": True,
            "version": SERVER_VERSION,
            "ffi_version": ffi_ver,
            "copilot_available": self.copilot_available(),
            "studio_available": (studio_dir / "index.html").is_file(),
            "stages": [dict(s) for s in WORKFLOW_STAGES],
        }

    def get_catalog(self) -> dict[str, Any]:
        with self._lock:
            templates: list[dict[str, Any]] = []
            for tid in OUTFIT_TEMPLATES:
                meta = _TEMPLATE_METADATA.get(tid, {})
                templates.append(
                    {
                        "id": tid,
                        "label": meta.get("label", tid.replace("_", " ").title()),
                        "label_en": meta.get("label_en", tid.replace("_", " ").title()),
                        "label_zh": meta.get("label_zh", tid),
                        "description": meta.get("description", ""),
                        "description_zh": meta.get("description_zh", ""),
                        "default_fabric": meta.get("default_fabric", "cotton_poplin"),
                    }
                )

            profiles: list[dict[str, Any]] = []
            for pid, pcfg in DRAFTING_PROFILES.items():
                meta = _PROFILE_METADATA.get(pid, {})
                profiles.append(
                    {
                        "id": pid,
                        "label": meta.get("label", pid.replace("_", " ").title()),
                        "label_en": meta.get("label_en", pid.replace("_", " ").title()),
                        "label_zh": meta.get("label_zh", pid),
                        "bust_ease": pcfg["bust_ease"],
                        "waist_ease": pcfg["waist_ease"],
                        "hip_ease": pcfg["hip_ease"],
                        "sleeve_ease": pcfg["sleeve_ease"],
                        "armhole_depth_ratio": pcfg["armhole_depth_ratio"],
                        "crotch_ease": pcfg["crotch_ease"],
                        "default_body": pcfg["default_body"].to_dict(),
                    }
                )

            cn_sizes: list[dict[str, Any]] = [
                {
                    "code": code,
                    "profile": CN_STANDARD_SIZE_PROFILES.get(code, "womens_bunka"),
                    "measurements": bm.to_dict(),
                }
                for code, bm in CN_STANDARD_SIZES.items()
            ]

            std_sizes: list[dict[str, Any]] = [
                {
                    "code": code,
                    "circumference": scales["circumference"],
                    "length": scales["length"],
                }
                for code, scales in SIZE_GRADE_SCALE.items()
            ]

            fab_lib = self._get_fabrics()
            fabrics: list[dict[str, Any]] = [
                {"id": name, **fab_lib.get(name)} for name in fab_lib.names()
            ]

            quick_prompts: list[Any] = [dict(p) for p in DEFAULT_QUICK_PROMPTS]
            copilot_cls = self._load_copilot_class()
            if copilot_cls is not None and hasattr(copilot_cls, "quick_prompts"):
                try:
                    qp = copilot_cls.quick_prompts()
                    if isinstance(qp, (list, tuple)) and qp:
                        quick_prompts = list(qp)
                except TypeError:
                    try:
                        qp = self._get_or_create_copilot().quick_prompts()
                        if isinstance(qp, (list, tuple)) and qp:
                            quick_prompts = list(qp)
                    except Exception:
                        pass
                except Exception:
                    pass

            tools: list[Any] = []
            try:
                from ..agent import tools as agent_tools  # type: ignore[import-not-found]

                if hasattr(agent_tools, "get_tool_definitions"):
                    raw_tools = agent_tools.get_tool_definitions()
                    if isinstance(raw_tools, (list, tuple)):
                        tools = list(raw_tools)
            except Exception:
                tools = []

            return {
                "ok": True,
                "templates": templates,
                "profiles": profiles,
                "cn_sizes": cn_sizes,
                "std_sizes": std_sizes,
                "fabrics": fabrics,
                "quick_prompts": quick_prompts,
                "tools": tools,
                "workflow_stages": [dict(s) for s in WORKFLOW_STAGES],
            }

    def get_project_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ok": True,
                **self._state_fields(),
                "workflow_stages": [dict(s) for s in WORKFLOW_STAGES],
            }

    def execute_command(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("Request payload must be a JSON object.")
        if isinstance(payload.get("command"), dict):
            cmd = dict(payload["command"])
        else:
            cmd = dict(payload)
        if not cmd.get("type") and not cmd.get("command"):
            raise ValueError("Command requires a non-empty 'type' field.")

        with self._lock:
            result = self._bus.execute(self._project, cmd)
            return {
                "ok": bool(result.ok),
                "result": result.to_dict(),
                **self._state_fields(),
            }

    def run_copilot(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("Request payload must be a JSON object.")
        prompt = str(payload.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("'prompt' must be a non-empty string.")
        auto_drape = bool(payload.get("auto_drape", False))

        with self._lock:
            copilot = self._get_or_create_copilot()
            fn = copilot.run_prompt
            sig = inspect.signature(fn)
            params = sig.parameters
            call_kwargs: dict[str, Any] = {}
            if "auto_drape" in params:
                call_kwargs["auto_drape"] = auto_drape

            # Support both `run_prompt(prompt, auto_drape=...)` and `run_prompt(project, prompt, auto_drape=...)`
            pos_names = [
                name
                for name, p in params.items()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            if pos_names and pos_names[0] == "project":
                turn = fn(self._project, prompt, **call_kwargs)
            else:
                turn = fn(prompt, **call_kwargs)

            turn_ok = bool(getattr(turn, "ok", True)) if not isinstance(turn, dict) else bool(turn.get("ok", True))
            turn_dict = turn.to_dict() if hasattr(turn, "to_dict") else turn
            return {
                "ok": turn_ok,
                "turn": turn_dict,
                **self._state_fields(),
            }

    def undo(self) -> dict[str, Any]:
        with self._lock:
            result = self._bus.execute(self._project, {"type": "undo"})
            return {
                "ok": bool(result.ok),
                "result": result.to_dict(),
                **self._state_fields(),
            }

    def redo(self) -> dict[str, Any]:
        with self._lock:
            result = self._bus.execute(self._project, {"type": "redo"})
            return {
                "ok": bool(result.ok),
                "result": result.to_dict(),
                **self._state_fields(),
            }

    def drape(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload if isinstance(payload, dict) else {}
        cmd: dict[str, Any] = {"type": "simulate_drape"}
        for key in (
            "solver_paradigm",
            "paradigm",
            "contact_mode",
            "strain_model",
            "steps",
            "frames",
            "substeps",
            "particle_distance_mm",
            "two_stage_weld",
            "pinned_vertices",
            "solver_v3",
        ):
            if key in body and body[key] is not None:
                cmd[key] = body[key]

        with self._lock:
            result = self._bus.execute(self._project, cmd)
            return {
                "ok": bool(result.ok),
                "result": result.to_dict(),
                **self._state_fields(),
            }

    def import_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("Import payload must be a JSON object.")
        fmt = str(payload.get("format") or "").strip().lower().lstrip(".")
        if fmt not in {"dxf", "rul", "obj", "mrproj"}:
            raise ValueError("Import 'format' must be one of: dxf, rul, obj, mrproj.")

        content = payload.get("content")
        if content is None:
            content = payload.get("content_or_path")
        if content is None:
            raise ValueError("Import requires 'content'.")

        with self._lock:
            if fmt == "mrproj":
                if isinstance(content, dict):
                    raw_dict = content
                    raw_text = json.dumps(content, ensure_ascii=False)
                else:
                    raw_text = str(content)
                    raw_dict = json.loads(raw_text)

                if hasattr(GarmentProject, "from_mrproj_dict"):
                    loaded = GarmentProject.from_mrproj_dict(raw_dict)  # type: ignore[attr-defined]
                else:
                    with tempfile.TemporaryDirectory(prefix="mrelay_mrproj_import_") as tmpdir:
                        tmp_path = Path(tmpdir) / "imported.mrproj"
                        tmp_path.write_text(raw_text, encoding="utf-8")
                        loaded = GarmentProject.load_mrproj(tmp_path)

                self._project = loaded
                self._copilot = None  # re-bind lazily to the loaded GarmentProject
                return {
                    "ok": True,
                    "result": {
                        "ok": True,
                        "command": "import_mrproj",
                        "stage": self._project.active_stage,
                        "summary": f"Loaded .mrproj '{self._project.spec.get('name', 'unnamed')}' ({len(self._project.panel_ids())} panels)",
                        "data": {
                            "format": "mrproj",
                            "panel_ids": self._project.panel_ids(),
                            "state_hash": self._project.state_hash(),
                        },
                        "state_hash": self._project.state_hash(),
                        "remap_report": None,
                    },
                    **self._state_fields(),
                }

            cmd: dict[str, Any] = {
                "type": "import_pattern",
                "format": fmt,
                "content": str(content),
            }
            for key in ("panel_id", "fabric", "pd_mm", "uv_scale_m"):
                if key in payload and payload[key] is not None:
                    cmd[key] = payload[key]

            result = self._bus.execute(self._project, cmd)
            return {
                "ok": bool(result.ok),
                "result": result.to_dict(),
                **self._state_fields(),
            }

    def ingest_raw(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("Ingest payload must be a JSON object.")
        source = payload.get("source")
        if source is None:
            source = payload.get("content")
        if source is None or (isinstance(source, str) and not source.strip()):
            raise ValueError("Ingest requires non-empty 'content' or 'source'.")

        cmd: dict[str, Any] = {
            "type": "ingest_raw_pattern",
            "source": source,
            "format": str(payload.get("format") or "auto"),
            "auto_sew": bool(payload.get("auto_sew", True)),
            "fabric": str(payload.get("fabric") or "cotton_poplin"),
        }
        for key in ("unit_override", "rdp_eps_mm", "px_per_mm", "calibration_square_cm", "name"):
            if key in payload and payload[key] is not None:
                cmd[key] = payload[key]

        auto_drape = bool(payload.get("auto_drape", False))
        with self._lock:
            ingest_res = self._bus.execute(self._project, cmd)
            drape_res_dict: dict[str, Any] | None = None
            if auto_drape:
                drape_cmd: dict[str, Any] = {"type": "simulate_drape"}
                if "frames" in payload and payload["frames"] is not None:
                    drape_cmd["frames"] = payload["frames"]
                drape_res = self._bus.execute(self._project, drape_cmd)
                drape_res_dict = drape_res.to_dict()
            out: dict[str, Any] = {
                "ok": bool(ingest_res.ok),
                "ingest_result": ingest_res.to_dict(),
                "heal_report": ingest_res.data.get("heal_report"),
                "auto_seam_report": ingest_res.data.get("auto_seam_report"),
                **self._state_fields(),
            }
            if drape_res_dict is not None:
                out["drape_result"] = drape_res_dict
            return out

    def run_image_to_pattern(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("Image-to-pattern payload must be a JSON object.")
        image = payload.get("image")
        if not isinstance(image, str) or not image.strip():
            raise ValueError("'image' must be a non-empty base64 or data-URI string.")
        prompt = str(payload.get("prompt") or "")
        mode = str(payload.get("mode") or "auto").strip().lower()
        if mode not in {"auto", "garment_photo", "pattern_sheet"}:
            raise ValueError("mode must be one of: auto, garment_photo, pattern_sheet.")
        size = payload.get("size")
        profile = payload.get("profile")
        auto_drape = bool(payload.get("auto_drape", True))

        with self._lock:
            copilot = self._get_or_create_copilot()
            fn = getattr(copilot, "run_image_to_pattern", None)
            if fn is None or not callable(fn):
                raise CopilotUnavailableError(
                    "GarmentCopilot.run_image_to_pattern is not available yet."
                )
            sig = inspect.signature(fn)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            candidate_kwargs: dict[str, Any] = {
                "prompt": prompt,
                "mode": mode,
                "size": size,
                "profile": profile,
                "auto_drape": auto_drape,
            }
            call_kwargs = (
                dict(candidate_kwargs)
                if has_var_kw
                else {k: v for k, v in candidate_kwargs.items() if k in params}
            )
            pos_names = [
                name
                for name, p in params.items()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            if pos_names and pos_names[0] == "project":
                turn = fn(self._project, image, **call_kwargs)
            elif pos_names:
                turn = fn(image, **call_kwargs)
            else:
                turn = fn(image=image, **call_kwargs)
            turn_ok = (
                bool(getattr(turn, "ok", True))
                if not isinstance(turn, dict)
                else bool(turn.get("ok", True))
            )
            turn_dict = turn.to_dict() if hasattr(turn, "to_dict") else turn
            return {
                "ok": turn_ok,
                "turn": turn_dict,
                **self._state_fields(),
            }

    def import_avatar_obj(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("Avatar OBJ payload must be a JSON object.")
        obj_text = payload.get("obj_text")
        if obj_text is None:
            obj_text = payload.get("content")
        if not isinstance(obj_text, str) or not obj_text.strip():
            raise ValueError("'obj_text' must be a non-empty OBJ string.")
        cmd: dict[str, Any] = {
            "type": "import_avatar_obj",
            "obj_text": obj_text,
            "auto_fit_bv": bool(payload.get("auto_fit_bv", True)),
        }
        with self._lock:
            result = self._bus.execute(self._project, cmd)
            return {
                "ok": bool(result.ok),
                "result": result.to_dict(),
                **self._state_fields(),
            }

    def get_uv_pack(self, margin: float = 0.015) -> dict[str, Any]:
        with self._lock:
            pack = pack_project_uvs(self._project, margin=float(margin))
            return {
                "ok": True,
                **pack,
                "state_hash": self._project.state_hash(),
            }

    def export_deliverable(
        self,
        fmt: str,
        sizes: list[str] | None = None,
        as_json: bool = False,
        panel_id: str | None = None,
        include_strain_colors: bool = True,
        thickness_mm: float | None = None,
        thick: bool = False,
        margin: float = 0.015,
    ) -> tuple[bytes, str, str]:
        """Generate export payload and return `(body_bytes, content_type, filename)`.

        When `as_json=True`, returns a JSON manifest containing each generated file's
        metadata and UTF-8 content.
        """
        norm_fmt = str(fmt).strip().lower().lstrip(".")
        if norm_fmt not in _EXPORT_FORMATS:
            raise ValueError(
                f"Unsupported export format '{fmt}'. Expected one of: {sorted(_EXPORT_FORMATS)}."
            )

        with self._lock:
            base_name = str(self._project.spec.get("name") or "garment").replace(" ", "_")

            if norm_fmt in {"usda", "obj_thick", "uv_svg"}:
                if norm_fmt == "usda":
                    text = export_openusd_usda(
                        self._project,
                        thick=bool(thick),
                        thickness_mm=thickness_mm,
                        include_strain_colors=bool(include_strain_colors),
                        margin=float(margin),
                    )
                    filename = f"{base_name}.usda"
                    ctype = "model/vnd.usda; charset=utf-8"
                elif norm_fmt == "obj_thick":
                    text = export_obj_thick(
                        self._project,
                        thickness_mm=thickness_mm,
                        include_packed_uvs=True,
                        margin=float(margin),
                    )
                    filename = f"{base_name}_thick.obj"
                    ctype = "text/plain; charset=utf-8"
                else:
                    text = export_uv_svg(self._project, margin=float(margin))
                    filename = f"{base_name}_uv_atlas.svg"
                    ctype = "image/svg+xml; charset=utf-8"

                self._project.active_stage = 7
                raw_bytes = text.encode("utf-8")
                cur_hash = self._project.state_hash()
                if as_json:
                    manifest = {
                        "ok": True,
                        "format": norm_fmt,
                        "sizes": [str(self._project.spec.get("size", "M"))],
                        "files": [
                            {
                                "filename": filename,
                                "bytes": len(raw_bytes),
                                "content": text,
                            }
                        ],
                        "total_files": 1,
                        "state_hash": cur_hash,
                    }
                    return (
                        json.dumps(manifest, ensure_ascii=False).encode("utf-8"),
                        "application/json; charset=utf-8",
                        f"{base_name}_{norm_fmt}_manifest.json",
                    )
                return raw_bytes, ctype, filename

            if norm_fmt == "mrproj":
                payload_dict = self._project.to_mrproj_dict()
                self._project.active_stage = 7
                raw_text = json.dumps(payload_dict, indent=2, ensure_ascii=False)
                raw_bytes = raw_text.encode("utf-8")
                filename = f"{base_name}.mrproj"
                if as_json:
                    manifest = {
                        "ok": True,
                        "format": "mrproj",
                        "sizes": [str(self._project.spec.get("size", "M"))],
                        "files": [
                            {
                                "filename": filename,
                                "bytes": len(raw_bytes),
                                "state_hash": payload_dict["state_hash"],
                                "content": raw_text,
                            }
                        ],
                        "total_files": 1,
                        "state_hash": payload_dict["state_hash"],
                    }
                    return (
                        json.dumps(manifest, ensure_ascii=False).encode("utf-8"),
                        "application/json; charset=utf-8",
                        f"{base_name}_mrproj_manifest.json",
                    )
                return raw_bytes, "application/json; charset=utf-8", filename

            with tempfile.TemporaryDirectory(prefix="mrelay_export_") as tmpdir:
                cmd: dict[str, Any] = {
                    "type": "grade_and_export",
                    "formats": [norm_fmt],
                    "output_dir": tmpdir,
                }
                if sizes:
                    cmd["sizes"] = sizes
                result = self._bus.execute(self._project, cmd)
                raw_entries = list(result.data.get("files", {}).get(norm_fmt, []))

                if panel_id and norm_fmt == "rul":
                    filtered = [e for e in raw_entries if e.get("panel_id") == panel_id]
                    if not filtered:
                        raise KeyError(f"Panel '{panel_id}' not found in exported RUL files.")
                    raw_entries = filtered

                loaded_files: list[dict[str, Any]] = []
                for entry in raw_entries:
                    fpath = Path(entry["path"])
                    text = fpath.read_text(encoding="utf-8")
                    item = {k: v for k, v in entry.items() if k != "path"}
                    item["filename"] = fpath.name
                    item["bytes"] = len(text.encode("utf-8"))
                    item["content"] = text
                    loaded_files.append(item)

                if as_json:
                    manifest = {
                        "ok": True,
                        "format": norm_fmt,
                        "sizes": result.data.get("sizes", []),
                        "files": loaded_files,
                        "total_files": len(loaded_files),
                        "state_hash": result.state_hash,
                    }
                    return (
                        json.dumps(manifest, ensure_ascii=False).encode("utf-8"),
                        "application/json; charset=utf-8",
                        f"{base_name}_{norm_fmt}_manifest.json",
                    )

                if not loaded_files:
                    raise RuntimeError(f"No files generated for export format '{norm_fmt}'.")

                if len(loaded_files) == 1:
                    f0 = loaded_files[0]
                    content_bytes = f0["content"].encode("utf-8")
                    if norm_fmt == "dxf":
                        ctype = "application/dxf; charset=utf-8"
                    elif norm_fmt == "spec_json":
                        ctype = "application/json; charset=utf-8"
                    else:
                        ctype = "text/plain; charset=utf-8"
                    return content_bytes, ctype, f0["filename"]

                # Multiple files: spec_json -> combined JSON; dxf/rul -> ZIP bundle
                if norm_fmt == "spec_json":
                    combined = {
                        "ok": True,
                        "format": "spec_json",
                        "sizes": result.data.get("sizes", []),
                        "specs": {
                            str(f.get("size", f["filename"])): json.loads(f["content"])
                            for f in loaded_files
                        },
                        "state_hash": result.state_hash,
                    }
                    return (
                        json.dumps(combined, indent=2, ensure_ascii=False).encode("utf-8"),
                        "application/json; charset=utf-8",
                        f"{base_name}_graded_specs.json",
                    )

                buf = io.BytesIO()
                with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for item in loaded_files:
                        zf.writestr(item["filename"], item["content"].encode("utf-8"))
                return (
                    buf.getvalue(),
                    "application/zip",
                    f"{base_name}_{norm_fmt}.zip",
                )


def _has_traversal_attempt(raw_path: str) -> bool:
    """Detect raw or percent-encoded path traversal sequences (`..`, backslashes, null bytes)."""
    path_only = urllib.parse.urlsplit(raw_path).path
    decoded = urllib.parse.unquote(path_only)
    for candidate in (path_only, decoded):
        if "\x00" in candidate or "\\" in candidate:
            return True
        segments = candidate.split("/")
        if any(seg == ".." for seg in segments):
            return True
    return False


def _resolve_static_file(raw_path: str, studio_dir: Path) -> tuple[int, Path | None, str]:
    """Resolve an HTTP path strictly inside `studio_dir`.

    Returns `(status_code, resolved_path_or_none, error_message)`.
    """
    if _has_traversal_attempt(raw_path):
        return HTTPStatus.FORBIDDEN, None, "Forbidden: path traversal rejected."

    clean_path = urllib.parse.unquote(urllib.parse.urlsplit(raw_path).path)
    if clean_path in ("/", "", "/index.html"):
        rel = Path("index.html")
    elif clean_path.startswith("/css/") or clean_path.startswith("/js/") or clean_path.startswith("/assets/"):
        rel = Path(clean_path.lstrip("/"))
    elif clean_path == "/favicon.ico":
        rel = Path("favicon.ico")
    else:
        return HTTPStatus.NOT_FOUND, None, f"Not found: {clean_path}"

    studio_root = studio_dir.resolve()
    try:
        candidate = (studio_root / rel).resolve()
    except Exception:
        return HTTPStatus.FORBIDDEN, None, "Forbidden path."

    if not candidate.is_relative_to(studio_root):
        return HTTPStatus.FORBIDDEN, None, "Forbidden: path escapes studio root."

    if not candidate.is_file():
        return HTTPStatus.NOT_FOUND, None, f"Static file not found: {clean_path}"

    return HTTPStatus.OK, candidate, ""


class StudioHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying the `StudioSessionManager` and `studio_dir`."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        session: StudioSessionManager,
        studio_dir: Path = STUDIO_DIR,
        quiet: bool = False,
    ) -> None:
        self.session: StudioSessionManager = session
        self.studio_dir: Path = Path(studio_dir)
        self.quiet: bool = quiet
        super().__init__(server_address, handler_cls)


class StudioRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler implementing static Studio asset serving and the REST API."""

    protocol_version = "HTTP/1.1"

    @property
    def studio_server(self) -> StudioHTTPServer:
        return self.server  # type: ignore[return-value]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if not getattr(self.server, "quiet", False):
            logger.info("%s - %s", self.address_string(), format % args)

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Requested-With")

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(int(status))
        self._send_cors_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(
            status,
            raw,
            "application/json; charset=utf-8",
            extra_headers={"Cache-Control": "no-store"},
        )

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json(status, {"ok": False, "error": str(message)})

    def _read_json_body(self, allow_empty: bool = False) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None or raw_len.strip() == "":
            if allow_empty:
                return {}
            return {}
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError(f"Invalid Content-Length header: {raw_len}") from exc
        if length < 0:
            raise ValueError("Negative Content-Length.")
        if length > MAX_REQUEST_BODY_BYTES:
            raise ValueError(f"Request body exceeds maximum allowed size ({MAX_REQUEST_BODY_BYTES} bytes).")
        if length == 0:
            return {}
        raw_bytes = self.rfile.read(length)
        if not raw_bytes.strip():
            return {}
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object.")
        return parsed

    def _handle_exception(self, exc: Exception) -> None:
        if isinstance(exc, CopilotUnavailableError):
            self._send_error_json(HTTPStatus.SERVICE_UNAVAILABLE, str(exc))
        elif isinstance(exc, (ValueError, KeyError, IndexError, TypeError)):
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        elif isinstance(exc, PermissionError):
            self._send_error_json(HTTPStatus.FORBIDDEN, str(exc))
        elif isinstance(exc, FileNotFoundError):
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
        elif isinstance(exc, native.GarmentFfiError):
            status = HTTPStatus.INTERNAL_SERVER_ERROR if exc.code == 99 else HTTPStatus.BAD_REQUEST
            self._send_error_json(status, str(exc))
        else:
            logger.exception("Unhandled server error on %s %s", self.command, self.path)
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"Internal server error: {exc}")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:  # noqa: N802
        try:
            if _has_traversal_attempt(self.path):
                self._send_error_json(HTTPStatus.FORBIDDEN, "Forbidden: path traversal rejected.")
                return

            parsed = urllib.parse.urlsplit(self.path)
            route = parsed.path
            query = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)

            if route == "/api/health":
                self._send_json(
                    HTTPStatus.OK,
                    self.studio_server.session.get_health(self.studio_server.studio_dir),
                )
                return

            if route == "/api/catalog":
                self._send_json(HTTPStatus.OK, self.studio_server.session.get_catalog())
                return

            if route == "/api/project":
                self._send_json(HTTPStatus.OK, self.studio_server.session.get_project_state())
                return

            if route == "/api/uv-pack":
                margin = 0.015
                if "margin" in query and query["margin"][0].strip():
                    margin = float(query["margin"][0].strip())
                self._send_json(HTTPStatus.OK, self.studio_server.session.get_uv_pack(margin=margin))
                return

            if route.startswith("/api/export/"):
                fmt = route[len("/api/export/") :].strip("/")
                if not fmt or "/" in fmt:
                    self._send_error_json(HTTPStatus.NOT_FOUND, f"Invalid export route: {route}")
                    return
                sizes: list[str] | None = None
                if "sizes" in query:
                    raw_sizes: list[str] = []
                    for val in query["sizes"]:
                        raw_sizes.extend(s.strip() for s in val.split(",") if s.strip())
                    if raw_sizes:
                        sizes = raw_sizes
                json_flag = False
                if "json" in query:
                    json_flag = query["json"][0].strip().lower() in ("1", "true", "yes")
                panel_id = query["panel_id"][0].strip() if "panel_id" in query and query["panel_id"][0].strip() else None
                strain_flag = True
                if "strain" in query and query["strain"][0].strip():
                    strain_flag = query["strain"][0].strip().lower() in ("1", "true", "yes")
                thick_flag = False
                if "thick" in query and query["thick"][0].strip():
                    thick_flag = query["thick"][0].strip().lower() in ("1", "true", "yes")
                thickness_mm: float | None = None
                if "thickness_mm" in query and query["thickness_mm"][0].strip():
                    thickness_mm = float(query["thickness_mm"][0].strip())
                margin = 0.015
                if "margin" in query and query["margin"][0].strip():
                    margin = float(query["margin"][0].strip())

                body_bytes, content_type, filename = self.studio_server.session.export_deliverable(
                    fmt=fmt,
                    sizes=sizes,
                    as_json=json_flag,
                    panel_id=panel_id,
                    include_strain_colors=strain_flag,
                    thickness_mm=thickness_mm,
                    thick=thick_flag,
                    margin=margin,
                )
                extra: dict[str, str] = {"Cache-Control": "no-store"}
                if not json_flag:
                    extra["Content-Disposition"] = f'attachment; filename="{filename}"'
                self._send_bytes(HTTPStatus.OK, body_bytes, content_type, extra_headers=extra)
                return

            if route.startswith("/api/"):
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown API endpoint: {route}")
                return

            # Static Studio file serving
            status, file_path, err = _resolve_static_file(self.path, self.studio_server.studio_dir)
            if status != HTTPStatus.OK or file_path is None:
                self._send_error_json(status, err)
                return

            ext = file_path.suffix.lower()
            ctype = _STATIC_MIME_TYPES.get(ext) or mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
            data = file_path.read_bytes()
            self._send_bytes(
                HTTPStatus.OK,
                data,
                ctype,
                extra_headers={"Cache-Control": "no-cache"},
            )
        except Exception as exc:
            self._handle_exception(exc)

    def do_POST(self) -> None:  # noqa: N802
        try:
            if _has_traversal_attempt(self.path):
                self._send_error_json(HTTPStatus.FORBIDDEN, "Forbidden: path traversal rejected.")
                return

            route = urllib.parse.urlsplit(self.path).path

            if route == "/api/command":
                payload = self._read_json_body(allow_empty=False)
                resp = self.studio_server.session.execute_command(payload)
                self._send_json(HTTPStatus.OK, resp)
                return

            if route == "/api/copilot":
                payload = self._read_json_body(allow_empty=False)
                resp = self.studio_server.session.run_copilot(payload)
                self._send_json(HTTPStatus.OK, resp)
                return

            if route == "/api/undo":
                _ = self._read_json_body(allow_empty=True)
                resp = self.studio_server.session.undo()
                self._send_json(HTTPStatus.OK, resp)
                return

            if route == "/api/redo":
                _ = self._read_json_body(allow_empty=True)
                resp = self.studio_server.session.redo()
                self._send_json(HTTPStatus.OK, resp)
                return

            if route == "/api/drape":
                payload = self._read_json_body(allow_empty=True)
                resp = self.studio_server.session.drape(payload)
                self._send_json(HTTPStatus.OK, resp)
                return

            if route == "/api/import":
                payload = self._read_json_body(allow_empty=False)
                resp = self.studio_server.session.import_payload(payload)
                self._send_json(HTTPStatus.OK, resp)
                return

            if route == "/api/ingest-raw":
                payload = self._read_json_body(allow_empty=False)
                resp = self.studio_server.session.ingest_raw(payload)
                self._send_json(HTTPStatus.OK, resp)
                return

            if route == "/api/image-to-pattern":
                payload = self._read_json_body(allow_empty=False)
                resp = self.studio_server.session.run_image_to_pattern(payload)
                self._send_json(HTTPStatus.OK, resp)
                return

            if route == "/api/avatar-obj":
                payload = self._read_json_body(allow_empty=False)
                resp = self.studio_server.session.import_avatar_obj(payload)
                self._send_json(HTTPStatus.OK, resp)
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown API endpoint: {route}")
        except Exception as exc:
            self._handle_exception(exc)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    initial_template: str = "bodice_shirt",
    *,
    initial_profile: str = "womens_bunka",
    initial_size: str = "M",
    studio_dir: str | Path | None = None,
    session: StudioSessionManager | None = None,
    quiet: bool = False,
) -> StudioHTTPServer:
    """Create a configured `ThreadingHTTPServer` ready to call `.serve_forever()`."""
    sess = session or StudioSessionManager(
        initial_template=initial_template,
        initial_profile=initial_profile,
        initial_size=initial_size,
    )
    sdir = Path(studio_dir) if studio_dir is not None else STUDIO_DIR
    return StudioHTTPServer(
        (host, int(port)),
        StudioRequestHandler,
        session=sess,
        studio_dir=sdir,
        quiet=quiet,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="mrelay-garment-studio",
        description="MRelay Garment Core v0.4.0 Local HTTP Studio Server Bridge",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument(
        "--template",
        default="bodice_shirt",
        choices=list(OUTFIT_TEMPLATES),
        help="Initial garment template (default: bodice_shirt)",
    )
    parser.add_argument(
        "--profile",
        default="womens_bunka",
        choices=sorted(DRAFTING_PROFILES.keys()),
        help="Initial drafting profile (default: womens_bunka)",
    )
    parser.add_argument("--size", default="M", help="Initial size code (default: M)")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-request access logs")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    server = create_server(
        host=args.host,
        port=args.port,
        initial_template=args.template,
        initial_profile=args.profile,
        initial_size=args.size,
        quiet=args.quiet,
    )
    bind_host, bind_port = server.server_address[:2]
    url = f"http://{bind_host}:{bind_port}"
    print(
        f"MRelay Garment Core Studio Server v{SERVER_VERSION} listening on {url} "
        f"(template={args.template}, profile={args.profile}, size={args.size})",
        flush=True,
    )

    def _shutdown_handler(signum: int, _frame: Any) -> None:
        logger.info("Received signal %s, shutting down Studio server...", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown_handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
