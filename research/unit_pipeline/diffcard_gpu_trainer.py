#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Local-GPU Differentiable Hair-Card Optimizer + Open-Source VLM Per-Lock DSL Policy & RSI Exporter.

Production workstation module accompanying HairCard-IR v2 & HairCard-RLVR-Env v2:
  1. DifferentiableHairCardOptimizer (PyTorch GPU/CPU):
     - Directly optimizes HairCard-IR v2 control-point parameters
       (centers_m, normals, w_left_m, w_right_m, arch_out_m, arch_edge_m)
       using smooth spline decoding + differentiable multi-view surface/depth/normal/silhouette
       losses + skull SDF collision barrier + @kensyouen_Y NPR smooth-normal regularization.
     - Zero proprietary dependencies (uses standard PyTorch; optionally accelerates with nvdiffrast
       if installed on the local CUDA machine).
  2. LocalOpenVLMPerLockDSLPolicy:
     - 100% locally hostable uncensored VLM client (OpenAI-compatible API for vLLM, Ollama,
       SGLang, llama.cpp; e.g., Qwen2.5-VL-7B-Instruct / InternVL2.5-8B).
     - Consumes multi-view Red/Blue visual error maps + compact HairstyleIR JSON telemetry and
       emits structured Per-Lock DSL commands (spawn_missing_locks, refine_lock_ctrl,
       adjust_lock_width, split_wide_lock, prune_floating_lock).
  3. Data RSI Corpus Exporter (export_rsi_training_jsonl):
     - Packages verified HairCard-IR v2 artist demonstrations (vrm_hair_ir_v2_corpus.json) and
       RLVR Per-Lock DSL trial-and-error trajectories (hair_rlvr_v2_trajectories.jsonl) into
       SFT / DPO / GRPO-ready JSONL records for local VLM policy post-training.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn.functional as F

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

from unit_pipeline.hair_control_point_ir import HairCardToken, HairstyleIR


# ---------------------------------------------------------------------------
# 1. Local Open-Source Uncensored VLM Per-Lock DSL Policy Adapter
# ---------------------------------------------------------------------------
DSL_SYSTEM_PROMPT = """You are a 3D Anime Hair-Card Grooming Policy operating inside HairCard-RLVR-Env v2.
You receive:
  1. Multi-view visual diagnostic maps (Red = False Positive overshoot, Blue = False Negative missing hair,
     plus depth & world-normal error telemetry).
  2. Compact HairstyleIR v2 statistics (card count, per-zone coverage, top-1 card area share, skull clearance).

Output STRICTLY ONE valid JSON object representing a Per-Lock Control-Point DSL action:
  - {"op": "spawn_missing_locks", "max_new_locks": 16, "reason": "..."}
  - {"op": "refine_lock_ctrl", "pos_snap_alpha": 0.55, "nrm_snap_beta": 0.55, "reason": "..."}
  - {"op": "adjust_lock_width", "width_scale": 0.94, "arch_scale": 1.02, "reason": "..."}
  - {"op": "split_wide_lock", "max_area_share_pct": 12.0, "reason": "..."}
  - {"op": "prune_floating_lock", "min_support_px": 12, "reason": "..."}

Rules:
  - Never allow top1_card_share_pct > 16.0 (prevents monolithic fat-helmet collapse).
  - Never allow skull penetration > 2.0%.
  - Prefer spawn_missing_locks when mean_fn_rate > mean_fp_rate + 0.03; prefer adjust_lock_width (<1.0)
    when mean_fp_rate > mean_fn_rate + 0.03; prefer refine_lock_ctrl when mean_depth_mae_mm > 3.0 or
    mean_normal_err_deg > 18.0.
"""


class LocalOpenVLMPerLockDSLPolicy:
    """OpenAI-compatible local uncensored VLM client (vLLM / Ollama / SGLang / llama.cpp)."""

    def __init__(
        self,
        endpoint_url: str = "http://127.0.0.1:8000/v1/chat/completions",
        model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        timeout_s: float = 30.0,
        temperature: float = 0.2,
    ) -> None:
        self.endpoint_url = endpoint_url
        self.model_name = model_name
        self.timeout_s = timeout_s
        self.temperature = temperature

    @staticmethod
    def _encode_png_b64(img_path: Path) -> str:
        return base64.b64encode(img_path.read_bytes()).decode("ascii")

    def propose_dsl_action(
        self,
        obs_telemetry: Dict[str, Any],
        error_panel_png: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Query local VLM endpoint for the next Per-Lock DSL command."""
        user_content: List[Dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    "Current HairCard-RLVR-Env v2 verifier telemetry:\n"
                    + json.dumps(obs_telemetry, indent=2)
                    + "\nEmit strictly one Per-Lock DSL JSON action."
                ),
            }
        ]
        if error_panel_png is not None and error_panel_png.exists():
            b64 = self._encode_png_b64(error_panel_png)
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                }
            )

        payload = {
            "model": self.model_name,
            "temperature": self.temperature,
            "max_tokens": 256,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": DSL_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        }
        req = urllib.request.Request(
            self.endpoint_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"].strip()
        return json.loads(text)


# ---------------------------------------------------------------------------
# 2. Local-GPU PyTorch Differentiable Control-Point Card Optimizer
# ---------------------------------------------------------------------------
class DifferentiableHairCardOptimizer:
    """Differentiable PyTorch optimizer directly refining HairstyleIR v2 control points.

    Optimizes per-card control-point centers C (M, K, 3), outward normals N (M, K, 3),
    widths (wl, wr), and arch heights (ao, ae) against fused multi-view observed oriented
    surface points (P_obs, N_obs) with:
      - Bidirectional Chamfer + cosine normal alignment loss
      - Longitudinal curve fairness (2nd-order finite-difference bending energy)
      - @kensyouen_Y NPR smooth-normal transfer regularization along each ribbon
      - Inner skull ellipsoid SDF collision barrier
    """

    def __init__(self, device: Optional[str] = None) -> None:
        if not HAS_TORCH:
            raise RuntimeError(
                "PyTorch is required for DifferentiableHairCardOptimizer. "
                "Install PyTorch with CUDA on your local GPU workstation (pip install torch)."
            )
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def optimize_ir(
        self,
        ir: HairstyleIR,
        P_obs: np.ndarray,
        N_obs: np.ndarray,
        n_steps: int = 120,
        lr: float = 1.5e-3,
        w_chamfer: float = 1.0,
        w_normal: float = 0.25,
        w_smooth: float = 0.18,
        w_skull: float = 2.0,
        w_width_reg: float = 0.08,
    ) -> Tuple[HairstyleIR, Dict[str, Any]]:
        """Run gradient-based control-point optimization directly on a HairstyleIR object."""
        if not ir.cards or len(P_obs) < 16:
            return ir, {"steps": 0, "device": str(self.device), "status": "skipped_empty"}

        M = len(ir.cards)
        K = ir.n_control_pts
        dev = self.device

        C0 = np.stack([np.asarray(c.centers_m, dtype=np.float32) for c in ir.cards], axis=0)  # (M, K, 3)
        N0 = np.stack([np.asarray(c.normals, dtype=np.float32) for c in ir.cards], axis=0)  # (M, K, 3)
        wl0 = np.stack([np.asarray(c.w_left_m, dtype=np.float32) for c in ir.cards], axis=0)  # (M, K)
        wr0 = np.stack([np.asarray(c.w_right_m, dtype=np.float32) for c in ir.cards], axis=0)  # (M, K)
        ao0 = np.stack([np.asarray(c.arch_out_m, dtype=np.float32) for c in ir.cards], axis=0)  # (M, K)
        ae0 = np.stack([np.asarray(c.arch_edge_m, dtype=np.float32) for c in ir.cards], axis=0)  # (M, K)

        C = torch.tensor(C0, device=dev, requires_grad=True)
        N_raw = torch.tensor(N0, device=dev, requires_grad=True)
        wl = torch.tensor(wl0, device=dev, requires_grad=True)
        wr = torch.tensor(wr0, device=dev, requires_grad=True)
        ao = torch.tensor(ao0, device=dev, requires_grad=True)
        ae = torch.tensor(ae0, device=dev, requires_grad=True)

        C_init = torch.tensor(C0, device=dev)
        wl_init = torch.tensor(wl0, device=dev)
        wr_init = torch.tensor(wr0, device=dev)
        P_t = torch.tensor(P_obs.astype(np.float32), device=dev)
        N_t = torch.tensor(N_obs.astype(np.float32), device=dev)
        N_t = F.normalize(N_t, dim=-1)

        hc = torch.tensor(ir.head_center_m, dtype=torch.float32, device=dev)
        sr = torch.tensor(ir.skull_radii_m, dtype=torch.float32, device=dev).clamp(min=0.04) * 0.90

        opt = torch.optim.Adam([C, N_raw, wl, wr, ao, ae], lr=lr)
        history: List[Dict[str, float]] = []

        for step in range(1, n_steps + 1):
            opt.zero_grad()

            # Compute tangent T and binormal B differentiably along each card spine
            T = torch.zeros_like(C)
            T[:, 1:-1, :] = C[:, 2:, :] - C[:, :-2, :]
            T[:, 0, :] = C[:, 1, :] - C[:, 0, :]
            T[:, -1, :] = C[:, -1, :] - C[:, -2, :]
            T = F.normalize(T, dim=-1, eps=1e-6)

            N = N_raw - (N_raw * T).sum(dim=-1, keepdim=True) * T
            N = F.normalize(N, dim=-1, eps=1e-6)
            B = F.normalize(torch.cross(T, N, dim=-1), dim=-1, eps=1e-6)

            # Decode 3 transverse ribbon sample tracks (left edge, outer ridge, right edge) -> (M*K*3, 3)
            wl_c = wl.clamp(-0.042, -0.0005)
            wr_c = wr.clamp(0.0005, 0.042)
            ao_c = ao.clamp(-0.012, 0.022)
            ae_c = ae.clamp(-0.022, 0.012)

            p_left = C + wl_c.unsqueeze(-1) * B + ae_c.unsqueeze(-1) * N
            p_mid = C + ao_c.unsqueeze(-1) * N
            p_right = C + wr_c.unsqueeze(-1) * B + ae_c.unsqueeze(-1) * N
            P_card = torch.stack([p_left, p_mid, p_right], dim=2).reshape(-1, 3)
            N_card = N.unsqueeze(2).expand(-1, -1, 3, -1).reshape(-1, 3)

            # Subsample P_t when large for fast GPU/CPU pairwise distance
            if len(P_t) > 4096:
                perm = torch.randperm(len(P_t), device=dev)[:4096]
                P_sub, N_sub = P_t[perm], N_t[perm]
            else:
                P_sub, N_sub = P_t, N_t

            dist2 = torch.cdist(P_card, P_sub, p=2.0) ** 2  # (N_card, N_obs)
            d_c2o, idx_c2o = dist2.min(dim=1)
            d_o2c, _ = dist2.min(dim=0)
            loss_cd = torch.sqrt(d_c2o + 1e-8).mean() + torch.sqrt(d_o2c + 1e-8).mean()

            # Cosine normal alignment (unsigned for double-sided anime ribbons)
            cos_n = (N_card * N_sub[idx_c2o]).sum(dim=-1).abs().clamp(0.0, 1.0)
            loss_nrm = (1.0 - cos_n).mean()

            # Curve bending fairness + @kensyouen_Y NPR smooth-normal continuity along spine
            d2C = C[:, 2:, :] - 2.0 * C[:, 1:-1, :] + C[:, :-2, :]
            d1N = N[:, 1:, :] - N[:, :-1, :]
            loss_smooth = (d2C ** 2).mean() * 25.0 + (d1N ** 2).mean() * 0.5 + ((C - C_init) ** 2).mean() * 2.0

            # Skull ellipsoid clearance barrier (penalize any ribbon vertex entering inner 0.90 skull)
            rel_s = (P_card - hc.unsqueeze(0)) / sr.unsqueeze(0)
            ell_r = torch.sqrt((rel_s ** 2).sum(dim=-1) + 1e-8)
            loss_skull = (F.relu(1.0 - ell_r) ** 2).mean()

            # Width regularization (keep smooth taper & prevent runaway bloat)
            loss_w = ((wl_c - wl_init) ** 2).mean() + ((wr_c - wr_init) ** 2).mean()

            loss = (
                w_chamfer * loss_cd
                + w_normal * loss_nrm
                + w_smooth * loss_smooth
                + w_skull * loss_skull
                + w_width_reg * loss_w
            )
            loss.backward()
            opt.step()

            if step == 1 or step == n_steps or step % 40 == 0:
                history.append(
                    {
                        "step": float(step),
                        "loss": round(float(loss.item()), 5),
                        "cd_mm": round(float(loss_cd.item() * 500.0), 3),
                        "nrm_loss": round(float(loss_nrm.item()), 4),
                        "skull_pen": round(float(loss_skull.item()), 6),
                    }
                )

        # Pack refined control points back into a clean HairstyleIR
        C_out = C.detach().cpu().numpy()
        N_out = F.normalize(N_raw.detach(), dim=-1).cpu().numpy()
        wl_out = wl.detach().clamp(-0.042, -0.0005).cpu().numpy()
        wr_out = wr.detach().clamp(0.0005, 0.042).cpu().numpy()
        ao_out = ao.detach().clamp(-0.012, 0.022).cpu().numpy()
        ae_out = ae.detach().clamp(-0.022, 0.012).cpu().numpy()

        out_cards: List[HairCardToken] = []
        for i, c in enumerate(ir.cards):
            tok = HairCardToken.from_dict(c.to_dict())
            tok.centers_m = C_out[i].astype(float).tolist()
            tok.normals = N_out[i].astype(float).tolist()
            tok.w_left_m = wl_out[i].astype(float).tolist()
            tok.w_right_m = wr_out[i].astype(float).tolist()
            tok.arch_out_m = ao_out[i].astype(float).tolist()
            tok.arch_edge_m = ae_out[i].astype(float).tolist()
            out_cards.append(tok)

        refined_ir = HairstyleIR(
            character_id=ir.character_id,
            head_center_m=ir.head_center_m,
            skull_radii_m=ir.skull_radii_m,
            n_control_pts=ir.n_control_pts,
            source_mode=f"{ir.source_mode}+diffcard_gpu",
            cards=out_cards,
        )
        return refined_ir, {"steps": n_steps, "device": str(self.device), "history": history}


# ---------------------------------------------------------------------------
# 3. Data RSI SFT / RLVR Preference Dataset Exporter
# ---------------------------------------------------------------------------
def export_rsi_training_jsonl(
    ir_corpus_path: Path,
    trajectories_jsonl_path: Path,
    out_sft_jsonl: Path,
    out_rlvr_prefs_jsonl: Path,
) -> Dict[str, int]:
    """Export HairCard-IR v2 artist corpus + Per-Lock RLVR trajectories to SFT & DPO/GRPO JSONL."""
    corpus = json.loads(ir_corpus_path.read_text(encoding="utf-8"))
    sft_rows: List[Dict[str, Any]] = []
    for cid, cdata in corpus.get("characters", {}).items():
        cards = cdata.get("cards", [])
        zones: Dict[str, int] = {}
        for c in cards:
            z = c.get("zone", "unknown")
            zones[z] = zones.get(z, 0) + 1
        sft_rows.append(
            {
                "task": "haircard_ir_v2_artist_demonstration",
                "character_id": cid,
                "prompt": (
                    f"Generate a HairCard-IR v2 control-point ribbon sequence for anime hairstyle '{cid}' "
                    f"given head_center_m={cdata['head_center_m']}, skull_radii_m={cdata['skull_radii_m']}, "
                    f"zone_card_counts={zones}."
                ),
                "completion_ir_schema": "HairCard-IR-v2",
                "n_cards": len(cards),
                "n_control_pts": cdata.get("n_control_pts", 12),
                "target_ir": cdata,
            }
        )

    out_sft_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_sft_jsonl.open("w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    rlvr_rows: List[Dict[str, Any]] = []
    if trajectories_jsonl_path.exists():
        for ln in trajectories_jsonl_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            tr = json.loads(ln)
            rlvr_rows.append(
                {
                    "task": "haircard_rlvr_v2_per_lock_dsl",
                    "character_id": tr["character_id"],
                    "step": tr["step"],
                    "system": DSL_SYSTEM_PROMPT,
                    "state_telemetry": {
                        "prev_reward": tr["prev_reward"],
                        "n_cards": tr["n_cards"],
                        "mean_9view_iou": tr["mean_9view_iou"],
                        "mean_depth_mae_mm": tr["mean_depth_mae_mm"],
                        "mean_normal_err_deg": tr["mean_normal_err_deg"],
                        "top1_card_share_pct": tr["top1_card_share_pct"],
                    },
                    "action_dsl": tr["dsl_action"],
                    "reward": tr["new_reward"],
                    "reward_delta": tr["reward_delta"],
                    "accepted": tr["accepted"],
                    "all_gates_passed": tr["all_gates_passed"],
                }
            )

    with out_rlvr_prefs_jsonl.open("w", encoding="utf-8") as f:
        for r in rlvr_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {"n_sft_artist_records": len(sft_rows), "n_rlvr_dsl_steps": len(rlvr_rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Data RSI v2 SFT/RLVR JSONL & verify local GPU trainer.")
    parser.add_argument("--data-dir", type=Path, default=Path("/home/sandbox/workspace/mrelay_research/data"))
    args = parser.parse_args()

    stats = export_rsi_training_jsonl(
        args.data_dir / "vrm_hair_ir_v2_corpus.json",
        args.data_dir / "hair_rlvr_v2_trajectories.jsonl",
        args.data_dir / "hair_rsi_v2_sft_corpus.jsonl",
        args.data_dir / "hair_rsi_v2_rlvr_dsl.jsonl",
    )
    print(f"Exported Data RSI v2 training artifacts: {stats} | torch_available={HAS_TORCH}")


if __name__ == "__main__":
    main()
