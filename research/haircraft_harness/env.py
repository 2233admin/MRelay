# SPDX-License-Identifier: GPL-3.0-or-later
"""Thin Pluggable RLVR Environment (`HairCraftEnv`) & Model-Agnostic Policy Adapter.

Provides:
  - `HairCraftEnv`: Gym/Agent-style `reset / step / rollback / export_blender_script / export_obj`
    with deterministic transactional snapshots, SoM diagnostic panel rendering, and
    standard JSONL step logging (ready to drop into any off-the-shelf RLVR / RSI loop).
  - `BaseHairPolicy`: minimal 1-method interface (`select_action(obs) -> ToolAction`).
  - `OpenAICompatVLMPolicy`: zero-SDK-dependency multimodal client for any OpenAI-compatible
    local (vLLM, Ollama, SGLang) or external VLM endpoint with schema validation & retry.
"""

from __future__ import annotations

import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .blender_compiler import compile_to_blender_py
from .geometry_engine import CompiledHairModel, compile_program_to_mesh, export_compiled_obj
from .schema import (
    HairCraftProgram,
    SkullFrame,
    ToolAction,
    action_schema_prompt_spec,
    apply_action,
    validate_action,
)
from .som_renderer import encode_rgb_to_png_b64, render_som_diagnostic_panel
from .verifier import DiagnosticReport, verify_program_stage


class HairCraftEnv:
    """Minimal transactional 3D hair authoring & verification environment (ZERO 3D GT leakage)."""

    def __init__(
        self,
        max_steps: int = 80,
        render_som_every_step: bool = True,
        work_dir: Optional[Path] = None,
        log_jsonl_path: Optional[Path] = None,
    ) -> None:
        self.max_steps = int(max_steps)
        self.render_som_every_step = bool(render_som_every_step)
        self.work_dir = Path(work_dir) if work_dir is not None else None
        self.log_jsonl_path = Path(log_jsonl_path) if log_jsonl_path is not None else None

        self.task_id: str = "uninitialized"
        self.views_obs: Dict[str, Dict[str, Any]] = {}
        self.program: Optional[HairCraftProgram] = None
        self.compiled: Optional[CompiledHairModel] = None
        self.last_report: Optional[DiagnosticReport] = None
        self.last_som_rgb: Optional[np.ndarray] = None
        self.last_som_path: Optional[Path] = None

        self._history_stack: List[HairCraftProgram] = []
        self._episode_log: List[Dict[str, Any]] = []
        self._step_idx: int = 0
        self._done: bool = False

    def reset(
        self,
        character_id: str,
        skull: SkullFrame,
        views_obs: Dict[str, Dict[str, Any]],
        initial_program: Optional[HairCraftProgram] = None,
    ) -> Dict[str, Any]:
        """Reset environment for a new 2D-reference hair authoring episode (zero 3D GT inputs)."""
        self.task_id = str(character_id)
        # Strictly retain only 2D masks, optional 2D RGBs, and cameras
        self.views_obs = {
            vname: {
                "camera": dict(v["camera"]),
                "hair_mask": np.asarray(v["hair_mask"], dtype=bool),
                "rgb": None if v.get("rgb") is None else np.asarray(v["rgb"], dtype=np.uint8),
                "occluder_mask": None if v.get("occluder_mask") is None else np.asarray(v["occluder_mask"], dtype=bool),
                "occlude_with_skull": bool(v.get("occlude_with_skull", True)),
            }
            for vname, v in views_obs.items()
        }
        if initial_program is not None:
            self.program = initial_program.clone()
        else:
            self.program = HairCraftProgram(character_id=self.task_id, stage="blueprint", skull=skull)

        self._history_stack = [self.program.clone()]
        self._episode_log = []
        self._step_idx = 0
        self._done = False
        return self._evaluate_and_pack_obs(render_som=self.render_som_every_step, message="reset")

    def _evaluate_and_pack_obs(
        self,
        render_som: bool = True,
        message: str = "",
        action_valid: bool = True,
    ) -> Dict[str, Any]:
        assert self.program is not None
        self.compiled = compile_program_to_mesh(self.program)
        cached_renders = None
        som_path = None
        if render_som:
            if self.work_dir is not None:
                som_path = self.work_dir / f"{self.task_id}_step{self._step_idx:03d}_{self.program.stage}.png"
            self.last_som_rgb, cached_renders = render_som_diagnostic_panel(
                self.compiled,
                self.views_obs,
                save_path=som_path,
            )
            self.last_som_path = som_path
        self.last_report = verify_program_stage(self.compiled, self.views_obs, cached_renders=cached_renders)
        return {
            "character_id": self.task_id,
            "step": self._step_idx,
            "stage": self.program.stage,
            "state_hash": self.program.state_hash(),
            "action_valid": action_valid,
            "message": message,
            "program": self.program.to_dict(),
            "diagnostic": self.last_report.to_dict(),
            "som_image_path": str(som_path) if som_path is not None else None,
            "som_rgb": self.last_som_rgb,
            "action_schema": action_schema_prompt_spec(),
        }

    def rollback(self, steps: int = 1) -> Dict[str, Any]:
        """Deterministically restore program state from `steps` transitions ago."""
        assert self.program is not None
        k = max(1, int(steps))
        while k > 0 and len(self._history_stack) > 1:
            self._history_stack.pop()
            k -= 1
        self.program = self._history_stack[-1].clone()
        return self._evaluate_and_pack_obs(render_som=self.render_som_every_step, message=f"rolled_back_to_{self.program.state_hash()}")

    def step(
        self,
        action: Union[ToolAction, Dict[str, Any]],
        render_som: Optional[bool] = None,
    ) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """Apply one semantic modeling action, verify 3D+2D gates, and return (obs, reward, done, info)."""
        assert self.program is not None
        if isinstance(action, dict):
            action = ToolAction.from_dict(action)

        do_render = self.render_som_every_step if render_som is None else bool(render_som)
        self._step_idx += 1

        # Handle explicit rollback transactionally
        if action.verb == "rollback":
            obs = self.rollback(steps=int(action.params.get("steps", 1)))
            reward = float(obs["diagnostic"]["reward"])
            info = {"action_applied": True, "rolled_back": True, "error": None}
            self._record_jsonl(action, obs, reward, info)
            return obs, reward, self._done, info

        ok, val_msg = validate_action(self.program, action)
        if not ok:
            obs = self._evaluate_and_pack_obs(render_som=False, message=f"INVALID_ACTION: {val_msg}", action_valid=False)
            reward = max(0.0, float(obs["diagnostic"]["reward"]) - 0.05)
            info = {"action_applied": False, "rolled_back": False, "error": val_msg}
            self._record_jsonl(action, obs, reward, info)
            return obs, reward, self._done, info

        # Stage-gate check on advance_stage: block advancing if current stage has blocking defects
        if action.verb == "advance_stage" and self.program.stage != "blueprint":
            if self.last_report is not None and not self.last_report.stage_ready_to_advance:
                blockers = [f"{i.code}({i.object})" for i in self.last_report.issues if i.severity == "blocking"]
                err = f"Stage '{self.program.stage}' has {len(blockers)} blocking issue(s): {blockers[:4]}"
                obs = self._evaluate_and_pack_obs(render_som=do_render, message=f"GATE_BLOCKED: {err}", action_valid=False)
                reward = float(obs["diagnostic"]["reward"])
                info = {"action_applied": False, "rolled_back": False, "error": err}
                self._record_jsonl(action, obs, reward, info)
                return obs, reward, self._done, info

        nxt_prog, summary = apply_action(self.program, action)
        self.program = nxt_prog
        self._history_stack.append(self.program.clone())

        if self.program.stage == "done" or self._step_idx >= self.max_steps:
            self._done = True

        obs = self._evaluate_and_pack_obs(render_som=do_render, message=summary, action_valid=True)
        reward = float(obs["diagnostic"]["reward"])
        info = {"action_applied": True, "rolled_back": False, "error": None}
        self._record_jsonl(action, obs, reward, info)
        return obs, reward, self._done, info

    def _record_jsonl(self, action: ToolAction, obs: Dict[str, Any], reward: float, info: Dict[str, Any]) -> None:
        rec = {
            "timestamp_ms": round(time.time() * 1000.0, 1),
            "character_id": self.task_id,
            "step": self._step_idx,
            "stage": obs["stage"],
            "state_hash": obs["state_hash"],
            "action": action.to_dict(),
            "action_applied": info["action_applied"],
            "error": info["error"],
            "reward": reward,
            "passed": obs["diagnostic"]["passed"],
            "blocking_count": obs["diagnostic"]["blocking_count"],
            "metrics": obs["diagnostic"]["metrics"],
            "som_image_path": obs["som_image_path"],
        }
        self._episode_log.append(rec)
        if self.log_jsonl_path is not None:
            self.log_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def export_blender_script(self, output_path: Path, convert_to_mesh_for_normals: bool = False) -> Path:
        assert self.program is not None
        compile_to_blender_py(self.program, output_path=output_path, convert_to_mesh_for_normals=convert_to_mesh_for_normals)
        return output_path

    def export_obj(self, output_path: Path) -> Path:
        assert self.compiled is not None
        return export_compiled_obj(self.compiled, output_path)


# ---------------------------------------------------------------------------
# Pluggable Model-Agnostic Policy Interface
# ---------------------------------------------------------------------------
class BaseHairPolicy(ABC):
    """Minimal plug-in policy interface for any VLM, RL agent, or scripted baseline."""

    name: str = "base_policy"

    def on_reset(self, obs: Dict[str, Any], views_obs: Dict[str, Dict[str, Any]]) -> None:
        """Optional hook called once after env.reset()."""

    @abstractmethod
    def select_action(self, obs: Dict[str, Any]) -> ToolAction:
        """Choose the next semantic HairCraftDSL ToolAction given current obs & diagnostics."""


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Robustly parse a JSON action object from raw LLM/VLM text or fenced code blocks."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    obj = json.loads(cleaned)
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON object for ToolAction")
    return obj


class OpenAICompatVLMPolicy(BaseHairPolicy):
    """Thin model-agnostic OpenAI-Compatible multimodal client (vLLM, Ollama, SGLang, or cloud APIs).

    Usage:
        policy = OpenAICompatVLMPolicy(
            base_url="http://localhost:8000/v1",
            model="Qwen/Qwen2.5-VL-7B-Instruct",
        )
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.2,
        max_tokens: int = 768,
        timeout_s: float = 60.0,
        max_parse_retries: int = 2,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key if api_key is not None else os.environ.get(api_key_env, "EMPTY")
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout_s = float(timeout_s)
        self.max_parse_retries = int(max_parse_retries)
        self.name = f"openai_compat:{model}"

    def _build_messages(self, obs: Dict[str, Any], retry_error: Optional[str] = None) -> List[Dict[str, Any]]:
        sys_prompt = (
            "You are an expert Japanese anime 3D hair sculptor operating inside HairCraft-Harness v3. "
            "Build hair top-down like a Blender artist: Stage 0 blueprint -> Stage 1 Macro (4..18 bold sculpted clumps) "
            "-> Stage 2 Primary (split & layer 12..45 clumps, align bangs & silhouette) -> Stage 3 Detail (add_wisp + set_normal_proxy). "
            "Respond ONLY with a single JSON object: {\"verb\": ..., \"params\": {...}, \"rationale\": ...}."
        )
        diag = obs["diagnostic"]
        prog = obs["program"]
        compact_state = {
            "stage": prog["stage"],
            "n_clumps": len(prog["clumps"]),
            "clump_ids": [c["id"] for c in prog["clumps"]],
            "metrics": diag["metrics"],
            "gates": diag["gates"],
            "issues": diag["issues"][:6],
            "recommended_actions": diag["recommended_actions"][:4],
            "last_message": obs.get("message", ""),
        }
        user_text = (
            f"Current State & 3D+2D Diagnostics:\n{json.dumps(compact_state, ensure_ascii=False)}\n\n"
            f"Available DSL Verbs & Enums:\n{json.dumps(obs['action_schema'], ensure_ascii=False)}\n"
            "Inspect the attached 4-view Set-of-Marks (SoM) image (Top=Ref, Middle=SoM Named Clumps, Bottom=Red Miss / Blue Over) "
            "and emit the next single JSON ToolAction."
        )
        if retry_error:
            user_text += f"\n\nPrevious action failed validation: {retry_error}. Fix the JSON verb/params and try again."

        content: List[Dict[str, Any]] = [{"type": "text", "text": user_text}]
        if obs.get("som_rgb") is not None:
            b64 = encode_rgb_to_png_b64(obs["som_rgb"])
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})

        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": content},
        ]

    def _post_chat(self, messages: List[Dict[str, Any]]) -> str:
        socket.setdefaulttimeout(self.timeout_s)
        url = f"{self.base_url}/chat/completions"
        body = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return str(payload["choices"][0]["message"]["content"])

    def select_action(self, obs: Dict[str, Any]) -> ToolAction:
        prog = HairCraftProgram.from_dict(obs["program"])
        last_err: Optional[str] = None
        for _ in range(self.max_parse_retries + 1):
            msgs = self._build_messages(obs, retry_error=last_err)
            raw = self._post_chat(msgs)
            try:
                obj = _extract_json_object(raw)
                act = ToolAction.from_dict(obj)
                ok, err = validate_action(prog, act)
                if ok:
                    return act
                last_err = err
            except Exception as exc:
                last_err = str(exc)
        raise RuntimeError(f"OpenAICompatVLMPolicy failed after retries; last_error={last_err}")
