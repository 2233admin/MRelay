"""Resumable `tailor.pipeline` state machine with disk JSON checkpointing & SHA-256 integrity."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from ..adapters.newton_adapter import export_to_newton_dict
from ..adapters.zozo_adapter import export_to_zozo_ppf_config
from ..blocks import build_procedural_avatar
from ..native import create_solver_session
from .env import TailorCraftEnv
from .verifier import verify_garment_state

PIPELINE_STAGES: tuple[str, ...] = (
    "draft",
    "edit",
    "arrange",
    "stitch_stage1",
    "weld_stage2",
    "verify",
    "export",
)


def _sha256_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class TailorPipelineStateMachine:
    """Resumable 7-stage garment production pipeline (`draft -> edit -> arrange -> stitch_stage1 -> weld_stage2 -> verify -> export`)."""

    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_path = self.checkpoint_dir / "tailor_pipeline_checkpoint.json"
        self.env = TailorCraftEnv(work_dir=self.checkpoint_dir)
        self.current_stage: str | None = None
        self.completed_stages: list[str] = []
        self.stage_metrics: dict[str, dict[str, Any]] = {}
        self.exported_artifacts: dict[str, Any] = {}

    def _require_prior_stage(self, required: str) -> None:
        if required not in self.completed_stages:
            raise RuntimeError(
                f"Stage precondition violated: '{required}' must complete first "
                f"(completed={self.completed_stages})."
            )

    def _record_stage(self, stage: str, metrics: dict[str, Any]) -> dict[str, Any]:
        self.current_stage = stage
        if stage not in self.completed_stages:
            self.completed_stages.append(stage)
        self.stage_metrics[stage] = {
            **metrics,
            "timestamp_s": round(time.time(), 3),
            "state_hash": self.env.state_hash()[:16],
        }
        self.save_checkpoint()
        return self.stage_metrics[stage]

    def save_checkpoint(self) -> Path:
        payload = {
            "schema": "tailor_pipeline_checkpoint_v1",
            "current_stage": self.current_stage,
            "completed_stages": list(self.completed_stages),
            "spec": self.env.spec,
            "last_verification": self.env.last_verification,
            "stage_metrics": self.stage_metrics,
            "exported_artifacts": self.exported_artifacts,
        }
        digest = _sha256_canonical(payload)
        envelope = {"sha256": digest, "payload": payload}
        self.checkpoint_path.write_text(json.dumps(envelope, indent=2), encoding="utf-8")
        return self.checkpoint_path

    @classmethod
    def resume(cls, checkpoint_dir: str | Path) -> TailorPipelineStateMachine:
        sm = cls(checkpoint_dir)
        if not sm.checkpoint_path.exists():
            raise FileNotFoundError(f"No checkpoint found at {sm.checkpoint_path}")
        envelope = json.loads(sm.checkpoint_path.read_text(encoding="utf-8"))
        payload = envelope["payload"]
        expected = envelope["sha256"]
        actual = _sha256_canonical(payload)
        if actual != expected:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch at {sm.checkpoint_path}: expected {expected}, got {actual}"
            )
        sm.current_stage = payload["current_stage"]
        sm.completed_stages = list(payload["completed_stages"])
        sm.env.spec = copy.deepcopy(payload["spec"])
        sm.env.last_verification = copy.deepcopy(payload["last_verification"])
        sm.stage_metrics = copy.deepcopy(payload["stage_metrics"])
        sm.exported_artifacts = copy.deepcopy(payload["exported_artifacts"])
        if sm.env.spec is not None:
            profile = sm.env.spec.get("profile", "womens_bunka")
            sm.env.avatar_verts, sm.env.avatar_tris = build_procedural_avatar(profile=profile)
        return sm

    def run_draft(
        self,
        template: str = "tailored_jacket_shirt",
        profile: str = "womens_bunka",
        size: str = "M",
        particle_distance_mm: float = 35.0,
    ) -> dict[str, Any]:
        res = self.env.step(
            {
                "action": "draft_garment",
                "params": {
                    "template": template,
                    "profile": profile,
                    "size": size,
                    "overrides": {"particle_distance_mm": particle_distance_mm},
                },
            }
        )
        return self._record_stage("draft", {"observation": res["observation"]})

    def run_edit(self, edits: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        self._require_prior_stage("draft")
        obs_list = []
        for edit_params in edits or []:
            obs_list.append(self.env.step({"action": "edit_panel", "params": edit_params})["observation"])
        return self._record_stage("edit", {"applied_edits": len(obs_list), "observations": obs_list})

    def run_arrange(self, overrides: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        self._require_prior_stage("edit")
        obs_list = []
        for arr_params in overrides or []:
            obs_list.append(self.env.step({"action": "arrange", "params": arr_params})["observation"])
        return self._record_stage("arrange", {"arranged_overrides": len(obs_list)})

    def run_stitch_stage1(self, frames: int = 3) -> dict[str, Any]:
        self._require_prior_stage("arrange")
        spec = self.env._require_spec()
        req = {
            "fabrics": spec.get("fabrics") or {},
            "panels": spec["panels"],
            "seams": spec.get("seams") or [],
            "elastics": spec.get("elastics") or [],
            "trims": spec.get("trims") or [],
            "pressure_zones": spec.get("pressure_zones") or [],
            "avatar_verts": self.env.avatar_verts or [],
            "avatar_tris": self.env.avatar_tris or [],
            "pinned_vertices": [],
            "frames": frames,
            "two_stage_weld": False,
        }
        with create_solver_session(req) as sess:
            diag = sess.step(frames=frames, weld_stage=0, inflate_progress=0.5)
            pos_mean_y = float(sess.positions_view()[:, 1].mean()) if sess.num_verts > 0 else 0.0
            n_verts = sess.num_verts
        return self._record_stage(
            "stitch_stage1",
            {
                "frames": frames,
                "num_verts": n_verts,
                "mean_y_m": round(pos_mean_y, 5),
                "max_seam_gap_mm": diag["max_seam_gap_mm"],
            },
        )

    def run_weld_stage2(self, frames: int = 8, layer_shock: float = 4.0) -> dict[str, Any]:
        self._require_prior_stage("stitch_stage1")
        res = self.env.step(
            {
                "action": "simulate_and_verify",
                "params": {"frames": frames, "two_stage_weld": True, "layer_shock": layer_shock},
            }
        )
        return self._record_stage("weld_stage2", {"verification": res["observation"]})

    def run_verify(self, mode: str = "fit") -> dict[str, Any]:
        self._require_prior_stage("weld_stage2")
        if self.env.last_pipeline_out is None:
            # Resumed from disk after weld_stage2: re-run lightweight simulation to materialize buffers
            self.env.step({"action": "simulate_and_verify", "params": {"frames": 6, "two_stage_weld": True}})
        som = self.env.step({"action": "inspect_diagnostic", "params": {"mode": mode}})["observation"]
        verif = verify_garment_state(
            self.env.last_pipeline_out["wearability"],  # type: ignore[index]
            self.env.last_pipeline_out["result"],  # type: ignore[index]
        )
        return self._record_stage("verify", {"passed": verif["passed"], "som": som})

    def run_export(self) -> dict[str, Any]:
        self._require_prior_stage("verify")
        spec = self.env._require_spec()
        if self.env.last_pipeline_out is None:
            self.env.step({"action": "simulate_and_verify", "params": {"frames": 6, "two_stage_weld": True}})
        rust_res = self.env.last_pipeline_out["result"]  # type: ignore[index]
        newton = export_to_newton_dict(spec, rust_res)
        zozo = export_to_zozo_ppf_config(spec, rust_res, output_dir=self.checkpoint_dir / "zozo_ppf")
        self.exported_artifacts = {
            "newton_schema": newton["schema"],
            "newton_vertex_count": int(newton["positions"].shape[0]),
            "contact_overflow_passed": newton["contact_overflow_audit"]["passed"],
            "zozo_schema": zozo["schema"],
            "zozo_config": zozo.get("exported_config"),
            "zozo_obj": zozo.get("exported_obj"),
        }
        return self._record_stage("export", self.exported_artifacts)
