# SPDX-License-Identifier: GPL-3.0-or-later
"""HairCraftDSL Schema & Transactional Action Reducer (haircraft.v3).

Defines the artist-native, human/VLM-readable semantic representation for 3D anime hair
construction:
  Stage 0: blueprint  (parting line, archetype, functional zones, excluded hard-surface props)
  Stage 1: macro      (base volume + 4..18 bold primary clumps establishing silhouette)
  Stage 2: primary    (12..45 sculpted & split clumps, bangs rhythm, explicit z-layering)
  Stage 3: detail     (<=65 clumps including silhouette-breaking fine wisps + normal proxy)

All coordinates are defined in a normalized Blender Z-up scalp frame:
  - azimuth_deg: 0 = front forehead (-Y), +90 = character left (+X), -90 = right (-X), +/-180 = back (+Y)
  - elevation_deg: +90 = crown apex (+Z), 0 = eye/ear equator, -30 = nape/jaw
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

StageName = Literal["blueprint", "macro", "primary", "detail", "done"]

ALLOWED_STAGES: Tuple[str, ...] = ("blueprint", "macro", "primary", "detail", "done")
ALLOWED_PARTING_TYPES: Tuple[str, ...] = ("center", "side_L", "side_R", "whorl", "slick")
ALLOWED_ARCHETYPES: Tuple[str, ...] = (
    "short_bob",
    "medium_layered",
    "long_straight",
    "long_wavy",
    "twintails",
    "ponytail",
    "spiky_short",
    "hime_cut",
    "custom",
)
ALLOWED_ZONES: Tuple[str, ...] = (
    "bangs",
    "side_L",
    "side_R",
    "crown",
    "back",
    "tail_L",
    "tail_R",
    "tail_C",
    "ahoge",
    "wisp",
)
ALLOWED_PROFILES: Tuple[str, ...] = (
    "diamond_ridge",
    "m_ridge",
    "crescent_arch",
    "thick_prism",
    "flat_wisp",
)
ALLOWED_LAYERS: Tuple[str, ...] = ("inner", "mid", "outer")
ALLOWED_PROXY_MODES: Tuple[str, ...] = ("spherical_head", "macro_hull", "none")

ALLOWED_VERBS: Tuple[str, ...] = (
    "set_blueprint",
    "set_base_volume",
    "add_clump",
    "mirror_clump",
    "split_clump",
    "edit_clump",
    "remove_clump",
    "add_wisp",
    "set_normal_proxy",
    "advance_stage",
    "rollback",
)


def _wrap_deg(a: float) -> float:
    return ((float(a) + 180.0) % 360.0) - 180.0


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


@dataclass
class SkullFrame:
    """Canonical head ellipsoid in Blender Z-up world coordinates (meters)."""

    center_m: Tuple[float, float, float] = (0.0, 0.0, 1.48)
    radii_m: Tuple[float, float, float] = (0.085, 0.095, 0.105)

    def to_dict(self) -> Dict[str, Any]:
        return {"center_m": list(self.center_m), "radii_m": list(self.radii_m)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SkullFrame":
        c = d.get("center_m", [0.0, 0.0, 1.48])
        r = d.get("radii_m", [0.085, 0.095, 0.105])
        return cls(
            center_m=(float(c[0]), float(c[1]), float(c[2])),
            radii_m=(max(0.03, float(r[0])), max(0.03, float(r[1])), max(0.03, float(r[2]))),
        )


@dataclass
class HairBlueprint:
    """Stage 0 high-level hairstyle architectural blueprint."""

    archetype: str = "medium_layered"
    parting_type: str = "center"
    parting_az_deg: float = 0.0
    parting_el_deg: float = 78.0
    target_zones: List[str] = field(default_factory=lambda: ["bangs", "side_L", "side_R", "back"])
    excluded_props: List[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "HairBlueprint":
        return cls(
            archetype=str(d.get("archetype", "medium_layered")),
            parting_type=str(d.get("parting_type", "center")),
            parting_az_deg=_wrap_deg(float(d.get("parting_az_deg", 0.0))),
            parting_el_deg=_clamp(float(d.get("parting_el_deg", 78.0)), 35.0, 89.5),
            target_zones=[str(z) for z in d.get("target_zones", ["bangs", "side_L", "side_R", "back"])],
            excluded_props=[str(p) for p in d.get("excluded_props", [])],
            notes=str(d.get("notes", "")),
        )


@dataclass
class BaseVolumeSpec:
    """Inner scalp backing cap preventing bald gaps between bangs/crown clumps."""

    enabled: bool = True
    puff_mm: float = 7.0
    hem_el_front_deg: float = 42.0
    hem_el_side_deg: float = 16.0
    hem_el_back_deg: float = -12.0
    crown_lift_mm: float = 10.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "BaseVolumeSpec":
        return cls(
            enabled=bool(d.get("enabled", True)),
            puff_mm=_clamp(float(d.get("puff_mm", 7.0)), 2.5, 24.0),
            hem_el_front_deg=_clamp(float(d.get("hem_el_front_deg", 42.0)), 10.0, 75.0),
            hem_el_side_deg=_clamp(float(d.get("hem_el_side_deg", 16.0)), -20.0, 65.0),
            hem_el_back_deg=_clamp(float(d.get("hem_el_back_deg", -12.0)), -40.0, 50.0),
            crown_lift_mm=_clamp(float(d.get("crown_lift_mm", 10.0)), 2.5, 32.0),
        )


@dataclass
class NormalProxySpec:
    """Custom normal transfer specification (reproduces artist cel-shading normal proxy)."""

    proxy_mode: str = "spherical_head"
    blend_weight: float = 0.65
    center_offset_z_mm: float = -10.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "NormalProxySpec":
        return cls(
            proxy_mode=str(d.get("proxy_mode", "spherical_head")),
            blend_weight=_clamp(float(d.get("blend_weight", 0.65)), 0.0, 1.0),
            center_offset_z_mm=_clamp(float(d.get("center_offset_z_mm", -10.0)), -60.0, 60.0),
        )


@dataclass
class ClumpSpec:
    """Single artist-authored volumetric hair clump in canonical scalp coordinates."""

    id: str
    zone: str = "bangs"
    root_az_deg: float = 0.0
    root_el_deg: float = 70.0
    length_mm: float = 120.0
    sweep_deg: float = 0.0
    mid_bow_deg: float = 0.0
    loft_mm: float = 14.0
    flare_mm: float = 6.0
    curl_end: float = 0.0  # -1 inward tuck, +1 outward flip
    wave_amp_mm: float = 0.0
    wave_freq: float = 1.0
    gravity_drop: float = 0.85  # 0 free-arc (ahoge/tail), 1 gravity-draped
    profile: str = "diamond_ridge"
    width_mm: float = 26.0
    thickness_mm: float = 11.0
    root_taper: float = 0.48
    tip_taper: float = 0.02
    tip_sharpness: float = 2.6
    layer_rank: str = "mid"
    z_bias_mm: float = 0.0
    tilt_deg: float = 0.0
    is_wisp: bool = False
    parent_id: Optional[str] = None
    created_stage: str = "macro"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ClumpSpec":
        return cls(
            id=str(d["id"]),
            zone=str(d.get("zone", "bangs")),
            root_az_deg=_wrap_deg(float(d.get("root_az_deg", 0.0))),
            root_el_deg=_clamp(float(d.get("root_el_deg", 70.0)), -25.0, 89.5),
            length_mm=_clamp(float(d.get("length_mm", 120.0)), 25.0, 850.0),
            sweep_deg=_clamp(float(d.get("sweep_deg", 0.0)), -120.0, 120.0),
            mid_bow_deg=_clamp(float(d.get("mid_bow_deg", 0.0)), -60.0, 60.0),
            loft_mm=_clamp(float(d.get("loft_mm", 14.0)), 2.5, 95.0),
            flare_mm=_clamp(float(d.get("flare_mm", 6.0)), -45.0, 240.0),
            curl_end=_clamp(float(d.get("curl_end", 0.0)), -1.5, 1.5),
            wave_amp_mm=_clamp(float(d.get("wave_amp_mm", 0.0)), 0.0, 35.0),
            wave_freq=_clamp(float(d.get("wave_freq", 1.0)), 0.5, 4.0),
            gravity_drop=_clamp(float(d.get("gravity_drop", 0.85)), 0.0, 1.0),
            profile=str(d.get("profile", "diamond_ridge")),
            width_mm=_clamp(float(d.get("width_mm", 26.0)), 3.0, 120.0),
            thickness_mm=_clamp(float(d.get("thickness_mm", 11.0)), 1.5, 65.0),
            root_taper=_clamp(float(d.get("root_taper", 0.48)), 0.15, 1.0),
            tip_taper=_clamp(float(d.get("tip_taper", 0.02)), 0.0, 0.35),
            tip_sharpness=_clamp(float(d.get("tip_sharpness", 2.6)), 1.1, 5.0),
            layer_rank=str(d.get("layer_rank", "mid")),
            z_bias_mm=_clamp(float(d.get("z_bias_mm", 0.0)), -12.0, 35.0),
            tilt_deg=_clamp(float(d.get("tilt_deg", 0.0)), -60.0, 60.0),
            is_wisp=bool(d.get("is_wisp", False)),
            parent_id=None if d.get("parent_id") is None else str(d["parent_id"]),
            created_stage=str(d.get("created_stage", "macro")),
        )


@dataclass
class HairCraftProgram:
    """Complete serializable state of an agent-authored 3D anime hairstyle."""

    schema: str = "haircraft.v3"
    character_id: str = "untitled"
    stage: str = "blueprint"
    skull: SkullFrame = field(default_factory=SkullFrame)
    blueprint: HairBlueprint = field(default_factory=HairBlueprint)
    base_volume: BaseVolumeSpec = field(default_factory=BaseVolumeSpec)
    normal_proxy: NormalProxySpec = field(default_factory=NormalProxySpec)
    clumps: List[ClumpSpec] = field(default_factory=list)
    step_count: int = 0

    def clone(self) -> "HairCraftProgram":
        return copy.deepcopy(self)

    def get_clump(self, cid: str) -> Optional[ClumpSpec]:
        for c in self.clumps:
            if c.id == cid:
                return c
        return None

    def clump_ids(self) -> List[str]:
        return [c.id for c in self.clumps]

    def state_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "character_id": self.character_id,
            "stage": self.stage,
            "skull": self.skull.to_dict(),
            "blueprint": self.blueprint.to_dict(),
            "base_volume": self.base_volume.to_dict(),
            "normal_proxy": self.normal_proxy.to_dict(),
            "clumps": [c.to_dict() for c in self.clumps],
            "step_count": int(self.step_count),
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "HairCraftProgram":
        return cls(
            schema=str(d.get("schema", "haircraft.v3")),
            character_id=str(d.get("character_id", "untitled")),
            stage=str(d.get("stage", "blueprint")),
            skull=SkullFrame.from_dict(d.get("skull", {})),
            blueprint=HairBlueprint.from_dict(d.get("blueprint", {})),
            base_volume=BaseVolumeSpec.from_dict(d.get("base_volume", {})),
            normal_proxy=NormalProxySpec.from_dict(d.get("normal_proxy", {})),
            clumps=[ClumpSpec.from_dict(c) for c in d.get("clumps", [])],
            step_count=int(d.get("step_count", 0)),
        )


@dataclass
class ToolAction:
    """Single semantic modeling command issued by a VLM, RL policy, or human."""

    verb: str
    params: Dict[str, Any] = field(default_factory=dict)
    rationale: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"verb": self.verb, "params": self.params, "rationale": self.rationale}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ToolAction":
        return cls(
            verb=str(d.get("verb", "")),
            params=dict(d.get("params", {}) or {}),
            rationale=str(d.get("rationale", "")),
        )


def action_schema_prompt_spec() -> Dict[str, Any]:
    """Compact JSON tool specification injected into VLM system prompts."""
    return {
        "schema": "haircraft.v3",
        "coordinate_frame": {
            "axes": "Blender Z-up: +Z up, -Y front face, +X character left (viewer right)",
            "azimuth_deg": "0=front center, +90=char left ear, -90=char right ear, +/-180=back center",
            "elevation_deg": "+90=crown top, 0=eye/ear equator, -25=nape",
        },
        "verbs": {
            "set_blueprint": ["archetype", "parting_type", "parting_az_deg", "parting_el_deg", "target_zones", "excluded_props", "notes"],
            "set_base_volume": ["enabled", "puff_mm", "hem_el_front_deg", "hem_el_side_deg", "hem_el_back_deg", "crown_lift_mm"],
            "add_clump": [
                "id", "zone", "root_az_deg", "root_el_deg", "length_mm", "sweep_deg", "mid_bow_deg",
                "loft_mm", "flare_mm", "curl_end", "wave_amp_mm", "wave_freq", "gravity_drop",
                "profile", "width_mm", "thickness_mm", "root_taper", "tip_taper", "tip_sharpness",
                "layer_rank", "z_bias_mm", "tilt_deg",
            ],
            "mirror_clump": ["source_id", "target_id", "asym_length_delta_mm", "asym_sweep_delta_deg"],
            "split_clump": ["source_id", "n_splits", "gap_ratio", "width_ratios", "z_stagger_mm"],
            "edit_clump": [
                "id", "delta_root_az_deg", "delta_root_el_deg", "delta_length_mm", "delta_sweep_deg",
                "delta_mid_bow_deg", "delta_loft_mm", "delta_flare_mm", "delta_curl_end",
                "delta_width_mm", "delta_thickness_mm", "delta_z_bias_mm", "delta_tilt_deg",
                "profile", "layer_rank",
            ],
            "remove_clump": ["id"],
            "add_wisp": ["id", "parent_id", "side", "length_ratio", "flare_deg", "width_mm", "loft_delta_mm"],
            "set_normal_proxy": ["proxy_mode", "blend_weight", "center_offset_z_mm"],
            "advance_stage": ["target_stage"],
            "rollback": ["steps"],
        },
        "enums": {
            "archetype": list(ALLOWED_ARCHETYPES),
            "parting_type": list(ALLOWED_PARTING_TYPES),
            "zone": list(ALLOWED_ZONES),
            "profile": list(ALLOWED_PROFILES),
            "layer_rank": list(ALLOWED_LAYERS),
            "proxy_mode": list(ALLOWED_PROXY_MODES),
            "stage": list(ALLOWED_STAGES),
        },
    }


def validate_action(program: HairCraftProgram, action: ToolAction) -> Tuple[bool, str]:
    """Validate action syntax, enums, references, and stage constraints."""
    if action.verb not in ALLOWED_VERBS:
        return False, f"Unknown verb '{action.verb}'. Allowed: {ALLOWED_VERBS}"
    p = action.params

    if action.verb == "set_blueprint":
        arch = str(p.get("archetype", "medium_layered"))
        pt = str(p.get("parting_type", "center"))
        if arch not in ALLOWED_ARCHETYPES:
            return False, f"Invalid archetype '{arch}'"
        if pt not in ALLOWED_PARTING_TYPES:
            return False, f"Invalid parting_type '{pt}'"
        return True, "ok"

    if action.verb == "set_base_volume":
        return True, "ok"

    if action.verb == "add_clump":
        cid = str(p.get("id", "")).strip()
        if not cid:
            return False, "add_clump requires non-empty 'id'"
        if program.get_clump(cid) is not None:
            return False, f"Clump id '{cid}' already exists"
        zone = str(p.get("zone", "bangs"))
        prof = str(p.get("profile", "diamond_ridge"))
        layer = str(p.get("layer_rank", "mid"))
        if zone not in ALLOWED_ZONES:
            return False, f"Invalid zone '{zone}'"
        if prof not in ALLOWED_PROFILES:
            return False, f"Invalid profile '{prof}'"
        if layer not in ALLOWED_LAYERS:
            return False, f"Invalid layer_rank '{layer}'"
        if program.stage == "macro" and prof == "flat_wisp":
            return False, "Stage 'macro' forbids fine 'flat_wisp' clumps; lock primary volume first"
        if len(program.clumps) >= 65:
            return False, "Hard clump ceiling (65) reached; refine existing clumps instead of strip-patching"
        return True, "ok"

    if action.verb == "mirror_clump":
        src = str(p.get("source_id", "")).strip()
        tgt = str(p.get("target_id", "")).strip()
        if program.get_clump(src) is None:
            return False, f"mirror_clump source_id '{src}' not found"
        if not tgt or program.get_clump(tgt) is not None:
            return False, f"mirror_clump target_id '{tgt}' invalid or already exists"
        if len(program.clumps) >= 65:
            return False, "Hard clump ceiling (65) reached"
        return True, "ok"

    if action.verb == "split_clump":
        src = str(p.get("source_id", "")).strip()
        if program.get_clump(src) is None:
            return False, f"split_clump source_id '{src}' not found"
        n_splits = int(p.get("n_splits", 2))
        if n_splits < 2 or n_splits > 4:
            return False, f"split_clump n_splits must be 2..4, got {n_splits}"
        if len(program.clumps) - 1 + n_splits > 65:
            return False, "split_clump would exceed hard clump ceiling (65)"
        return True, "ok"

    if action.verb == "edit_clump":
        cid = str(p.get("id", "")).strip()
        if program.get_clump(cid) is None:
            return False, f"edit_clump id '{cid}' not found"
        if "profile" in p and str(p["profile"]) not in ALLOWED_PROFILES:
            return False, f"Invalid profile '{p['profile']}'"
        if "layer_rank" in p and str(p["layer_rank"]) not in ALLOWED_LAYERS:
            return False, f"Invalid layer_rank '{p['layer_rank']}'"
        return True, "ok"

    if action.verb == "remove_clump":
        cid = str(p.get("id", "")).strip()
        if program.get_clump(cid) is None:
            return False, f"remove_clump id '{cid}' not found"
        return True, "ok"

    if action.verb == "add_wisp":
        if program.stage in ("blueprint", "macro"):
            return False, "add_wisp is locked until stage 'primary' or 'detail' (finish Macro silhouette first)"
        cid = str(p.get("id", "")).strip()
        pid = str(p.get("parent_id", "")).strip()
        if not cid or program.get_clump(cid) is not None:
            return False, f"add_wisp id '{cid}' invalid or duplicate"
        if pid and program.get_clump(pid) is None:
            return False, f"add_wisp parent_id '{pid}' not found"
        if len(program.clumps) >= 65:
            return False, "Hard clump ceiling (65) reached"
        return True, "ok"

    if action.verb == "set_normal_proxy":
        pm = str(p.get("proxy_mode", "spherical_head"))
        if pm not in ALLOWED_PROXY_MODES:
            return False, f"Invalid proxy_mode '{pm}'"
        return True, "ok"

    if action.verb == "advance_stage":
        tgt = str(p.get("target_stage", "")).strip()
        if tgt not in ALLOWED_STAGES:
            return False, f"Invalid target_stage '{tgt}'"
        order = {s: i for i, s in enumerate(ALLOWED_STAGES)}
        if order[tgt] <= order.get(program.stage, 0):
            return False, f"Cannot advance from '{program.stage}' to '{tgt}'"
        return True, "ok"

    if action.verb == "rollback":
        steps = int(p.get("steps", 1))
        if steps < 1:
            return False, "rollback steps must be >= 1"
        return True, "ok"

    return False, f"Unhandled verb '{action.verb}'"


def apply_action(program: HairCraftProgram, action: ToolAction) -> Tuple[HairCraftProgram, str]:
    """Pure functional state transition returning (new_program, summary_message)."""
    ok, msg = validate_action(program, action)
    if not ok:
        raise ValueError(msg)

    nxt = program.clone()
    p = action.params
    nxt.step_count += 1

    if action.verb == "set_blueprint":
        merged = nxt.blueprint.to_dict()
        merged.update(p)
        nxt.blueprint = HairBlueprint.from_dict(merged)
        if nxt.stage == "blueprint":
            nxt.stage = "macro"
        return nxt, f"Blueprint set ({nxt.blueprint.archetype}, parting={nxt.blueprint.parting_type}); stage={nxt.stage}"

    if action.verb == "set_base_volume":
        merged = nxt.base_volume.to_dict()
        merged.update(p)
        nxt.base_volume = BaseVolumeSpec.from_dict(merged)
        return nxt, f"BaseVolume updated (enabled={nxt.base_volume.enabled}, puff={nxt.base_volume.puff_mm:.1f}mm)"

    if action.verb == "add_clump":
        spec_d = dict(p)
        spec_d.setdefault("created_stage", nxt.stage)
        clump = ClumpSpec.from_dict(spec_d)
        nxt.clumps.append(clump)
        return nxt, f"Added clump '{clump.id}' ({clump.zone}, {clump.profile}, len={clump.length_mm:.0f}mm)"

    if action.verb == "mirror_clump":
        src = nxt.get_clump(str(p["source_id"]))
        assert src is not None
        md = src.to_dict()
        md["id"] = str(p["target_id"])
        md["root_az_deg"] = _wrap_deg(-src.root_az_deg)
        md["sweep_deg"] = -src.sweep_deg + float(p.get("asym_sweep_delta_deg", 0.0))
        md["mid_bow_deg"] = -src.mid_bow_deg
        md["tilt_deg"] = -src.tilt_deg
        md["length_mm"] = src.length_mm + float(p.get("asym_length_delta_mm", 0.0))
        if src.zone == "side_L":
            md["zone"] = "side_R"
        elif src.zone == "side_R":
            md["zone"] = "side_L"
        elif src.zone == "tail_L":
            md["zone"] = "tail_R"
        elif src.zone == "tail_R":
            md["zone"] = "tail_L"
        md["created_stage"] = nxt.stage
        mir = ClumpSpec.from_dict(md)
        nxt.clumps.append(mir)
        return nxt, f"Mirrored '{src.id}' -> '{mir.id}' (az={mir.root_az_deg:+.1f}deg)"

    if action.verb == "split_clump":
        src_id = str(p["source_id"])
        idx = next(i for i, c in enumerate(nxt.clumps) if c.id == src_id)
        src = nxt.clumps[idx]
        n_splits = int(p.get("n_splits", 2))
        gap_ratio = _clamp(float(p.get("gap_ratio", 0.14)), 0.02, 0.45)
        z_stagger = _clamp(float(p.get("z_stagger_mm", 2.5)), 0.0, 10.0)
        ratios = p.get("width_ratios")
        if not ratios or len(ratios) != n_splits:
            ratios = [1.0 / n_splits] * n_splits
        else:
            s_r = sum(max(0.1, float(x)) for x in ratios)
            ratios = [max(0.1, float(x)) / s_r for x in ratios]

        # Angular span corresponding to source width at head equator
        r_eq_mm = 0.5 * (nxt.skull.radii_m[0] + nxt.skull.radii_m[1]) * 1000.0 + src.loft_mm
        span_deg = max(6.0, min(42.0, (src.width_mm / max(r_eq_mm, 40.0)) * (180.0 / 3.14159265)))
        offsets = [((k + 0.5) / n_splits - 0.5) * span_deg for k in range(n_splits)]

        children: List[ClumpSpec] = []
        eff_total_w = src.width_mm * (1.0 - gap_ratio * (n_splits - 1) * 0.35)
        for k in range(n_splits):
            cd = src.to_dict()
            suffix = chr(ord("a") + k)
            new_id = f"{src.id}_{suffix}"
            while nxt.get_clump(new_id) is not None or any(c.id == new_id for c in children):
                new_id = f"{new_id}x"
            cd["id"] = new_id
            cd["root_az_deg"] = _wrap_deg(src.root_az_deg + offsets[k] * 0.72)
            cd["sweep_deg"] = src.sweep_deg + offsets[k] * 0.55
            cd["width_mm"] = max(5.5, eff_total_w * ratios[k] * 1.12)
            cd["thickness_mm"] = max(3.5, src.thickness_mm * (0.78 if n_splits >= 3 else 0.88))
            cd["z_bias_mm"] = src.z_bias_mm + ((k % 2) * 2 - 1) * 0.5 * z_stagger
            cd["length_mm"] = src.length_mm * (1.0 + 0.04 * (0.5 - abs(k / max(1, n_splits - 1) - 0.5)))
            cd["parent_id"] = src.id
            cd["created_stage"] = nxt.stage
            children.append(ClumpSpec.from_dict(cd))

        nxt.clumps[idx : idx + 1] = children
        return nxt, f"Split '{src.id}' into {[c.id for c in children]}"

    if action.verb == "edit_clump":
        cid = str(p["id"])
        idx = next(i for i, c in enumerate(nxt.clumps) if c.id == cid)
        cd = nxt.clumps[idx].to_dict()
        delta_map = {
            "delta_root_az_deg": "root_az_deg",
            "delta_root_el_deg": "root_el_deg",
            "delta_length_mm": "length_mm",
            "delta_sweep_deg": "sweep_deg",
            "delta_mid_bow_deg": "mid_bow_deg",
            "delta_loft_mm": "loft_mm",
            "delta_flare_mm": "flare_mm",
            "delta_curl_end": "curl_end",
            "delta_width_mm": "width_mm",
            "delta_thickness_mm": "thickness_mm",
            "delta_z_bias_mm": "z_bias_mm",
            "delta_tilt_deg": "tilt_deg",
        }
        for dk, target_k in delta_map.items():
            if dk in p:
                cd[target_k] = float(cd[target_k]) + float(p[dk])
        for direct_k in (
            "root_az_deg", "root_el_deg", "length_mm", "sweep_deg", "mid_bow_deg",
            "loft_mm", "flare_mm", "curl_end", "wave_amp_mm", "wave_freq",
            "gravity_drop", "profile", "width_mm", "thickness_mm", "root_taper",
            "tip_taper", "tip_sharpness", "layer_rank", "z_bias_mm", "tilt_deg",
        ):
            if direct_k in p:
                cd[direct_k] = p[direct_k]
        nxt.clumps[idx] = ClumpSpec.from_dict(cd)
        return nxt, f"Edited clump '{cid}'"

    if action.verb == "remove_clump":
        cid = str(p["id"])
        nxt.clumps = [c for c in nxt.clumps if c.id != cid]
        return nxt, f"Removed clump '{cid}'"

    if action.verb == "add_wisp":
        cid = str(p["id"])
        pid = str(p.get("parent_id", "")).strip()
        side = str(p.get("side", "L")).upper()
        sign = 1.0 if side == "L" else (-1.0 if side == "R" else 0.0)
        if pid:
            parent = nxt.get_clump(pid)
            assert parent is not None
            wd = parent.to_dict()
            wd["id"] = cid
            wd["zone"] = "ahoge" if side == "TOP" else "wisp"
            wd["parent_id"] = pid
            wd["root_az_deg"] = _wrap_deg(parent.root_az_deg + sign * 4.5)
            wd["root_el_deg"] = parent.root_el_deg + (6.0 if side == "TOP" else -2.0)
            wd["length_mm"] = parent.length_mm * _clamp(float(p.get("length_ratio", 0.78)), 0.25, 1.35)
            wd["sweep_deg"] = parent.sweep_deg + float(p.get("flare_deg", sign * 10.0))
            wd["loft_mm"] = parent.loft_mm + float(p.get("loft_delta_mm", 4.5))
            wd["flare_mm"] = parent.flare_mm + 9.0
            wd["curl_end"] = float(p.get("curl_end", 0.45 if side != "TOP" else 0.85))
            wd["gravity_drop"] = 0.25 if side == "TOP" else max(0.45, parent.gravity_drop - 0.15)
            wd["profile"] = "flat_wisp"
            wd["width_mm"] = _clamp(float(p.get("width_mm", 7.5)), 3.0, 14.0)
            wd["thickness_mm"] = _clamp(float(p.get("thickness_mm", 3.2)), 1.5, 7.0)
            wd["layer_rank"] = "outer"
            wd["z_bias_mm"] = parent.z_bias_mm + 3.0
            wd["is_wisp"] = True
            wd["created_stage"] = nxt.stage
            wisp = ClumpSpec.from_dict(wd)
        else:
            wd = dict(p)
            wd.setdefault("zone", "ahoge" if side == "TOP" else "wisp")
            wd["profile"] = "flat_wisp"
            wd.setdefault("width_mm", 7.5)
            wd.setdefault("thickness_mm", 3.2)
            wd["is_wisp"] = True
            wd["layer_rank"] = "outer"
            wd["created_stage"] = nxt.stage
            wisp = ClumpSpec.from_dict(wd)
        nxt.clumps.append(wisp)
        return nxt, f"Added wisp '{wisp.id}' (parent={pid or 'free'})"

    if action.verb == "set_normal_proxy":
        merged = nxt.normal_proxy.to_dict()
        merged.update(p)
        nxt.normal_proxy = NormalProxySpec.from_dict(merged)
        return nxt, f"NormalProxy set ({nxt.normal_proxy.proxy_mode}, blend={nxt.normal_proxy.blend_weight:.2f})"

    if action.verb == "advance_stage":
        nxt.stage = str(p["target_stage"])
        return nxt, f"Advanced stage -> '{nxt.stage}'"

    # rollback is handled transactionally by HairCraftEnv
    return nxt, "rollback_requested"
