"""Anthropometric body measurements, drafting profiles, CN/ISO size tables, and procedural avatar builder.

Strict DAG Layer L2 (`catalog`): zero imports from `document/`, `harness/`, `agent/`, `server/`, or `studio/`.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass(frozen=True)
class BodyMeasurements:
    """Standard anthropometric measurements in meters."""

    bust: float = 0.88
    waist: float = 0.68
    hip: float = 0.94
    shoulder_width: float = 0.40
    back_length: float = 0.40
    front_length: float = 0.42
    waist_height: float = 1.03
    hip_depth: float = 0.20
    crotch_depth: float = 0.27
    inseam: float = 0.76
    arm_length: float = 0.56
    upper_arm: float = 0.28
    elbow: float = 0.25
    wrist: float = 0.16
    neck: float = 0.36
    head: float = 0.55
    height: float = 1.68

    def to_dict(self) -> dict[str, float]:
        """Return a JSON-serializable dictionary of all 17 anthropometric metrics in meters."""
        return {k: round(float(v), 5) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BodyMeasurements:
        """Construct BodyMeasurements from a dict (ignoring unknown keys, auto-converting cm > 3.0)."""
        valid = {f.name for f in fields(cls)}
        unit = str(data.get("unit", "")).strip().lower()
        parsed: dict[str, float] = {}
        for k, raw_v in data.items():
            if k == "unit" or raw_v is None:
                continue
            key = _FIELD_ALIASES.get(k, k)
            is_cm_key = False
            if key.endswith("_cm"):
                key = key[:-3]
                key = _FIELD_ALIASES.get(key, key)
                is_cm_key = True
            if key not in valid:
                continue
            val = float(raw_v)
            if is_cm_key or unit == "cm" or (unit != "m" and val > 3.0):
                val /= 100.0
            parsed[key] = round(val, 5)
        return cls(**parsed)


_FIELD_ALIASES: dict[str, str] = {
    "chest": "bust",
    "bust_girth": "bust",
    "waist_girth": "waist",
    "hips": "hip",
    "hip_girth": "hip",
    "shoulder": "shoulder_width",
    "stature": "height",
    "neck_girth": "neck",
    "head_girth": "head",
    "wrist_girth": "wrist",
    "bicep": "upper_arm",
    "sleeve_length": "arm_length",
}

_CIRCUMFERENCE_FIELDS: frozenset[str] = frozenset(
    {"bust", "waist", "hip", "shoulder_width", "upper_arm", "elbow", "wrist", "neck", "head"}
)
_LENGTH_FIELDS: frozenset[str] = frozenset(
    {"back_length", "front_length", "waist_height", "hip_depth", "crotch_depth", "inseam", "arm_length", "height"}
)


DRAFTING_PROFILES: dict[str, dict[str, Any]] = {
    "womens_bunka": {
        "bust_ease": 0.08,
        "waist_ease": 0.04,
        "hip_ease": 0.06,
        "sleeve_ease": 0.05,
        "armhole_depth_ratio": 0.25,
        "crotch_ease": 0.025,
        "default_body": BodyMeasurements(),
    },
    "mens": {
        "bust_ease": 0.12,
        "waist_ease": 0.06,
        "hip_ease": 0.08,
        "sleeve_ease": 0.07,
        "armhole_depth_ratio": 0.27,
        "crotch_ease": 0.035,
        "default_body": BodyMeasurements(
            bust=1.00,
            waist=0.84,
            hip=0.98,
            shoulder_width=0.46,
            back_length=0.44,
            front_length=0.45,
            waist_height=1.08,
            hip_depth=0.21,
            crotch_depth=0.29,
            inseam=0.81,
            arm_length=0.62,
            upper_arm=0.33,
            elbow=0.28,
            wrist=0.18,
            neck=0.40,
            head=0.58,
            height=1.78,
        ),
    },
    "knit_negative_ease": {
        "bust_ease": -0.04,
        "waist_ease": -0.03,
        "hip_ease": -0.04,
        "sleeve_ease": -0.02,
        "armhole_depth_ratio": 0.23,
        "crotch_ease": 0.005,
        "default_body": BodyMeasurements(),
    },
    "stylized_anime": {
        "bust_ease": 0.07,
        "waist_ease": 0.025,
        "hip_ease": 0.07,
        "sleeve_ease": 0.06,
        "armhole_depth_ratio": 0.24,
        "crotch_ease": 0.02,
        "default_body": BodyMeasurements(
            bust=0.90,
            waist=0.59,
            hip=0.94,
            shoulder_width=0.37,
            back_length=0.36,
            front_length=0.40,
            waist_height=1.07,
            hip_depth=0.21,
            crotch_depth=0.26,
            inseam=0.80,
            arm_length=0.50,
            upper_arm=0.26,
            elbow=0.22,
            wrist=0.145,
            neck=0.33,
            head=0.54,
            height=1.66,
        ),
    },
}

SIZE_GRADE_SCALE: dict[str, dict[str, float]] = {
    "XS": {"circumference": 0.88, "length": 0.94},
    "S": {"circumference": 0.94, "length": 0.97},
    "M": {"circumference": 1.00, "length": 1.00},
    "L": {"circumference": 1.07, "length": 1.03},
    "XL": {"circumference": 1.15, "length": 1.06},
}

# GB/T 1335 Chinese National Standard Garment Size Tables (Women & Men, Type A)
CN_STANDARD_SIZES: dict[str, BodyMeasurements] = {
    # Women's standard Type A (bust-waist drop ~16–20 cm)
    "155/80A": BodyMeasurements(
        bust=0.80,
        waist=0.64,
        hip=0.86,
        shoulder_width=0.375,
        back_length=0.375,
        front_length=0.395,
        waist_height=0.955,
        hip_depth=0.185,
        crotch_depth=0.25,
        inseam=0.70,
        arm_length=0.52,
        upper_arm=0.255,
        elbow=0.23,
        wrist=0.15,
        neck=0.34,
        head=0.535,
        height=1.55,
    ),
    "160/84A": BodyMeasurements(
        bust=0.84,
        waist=0.66,
        hip=0.90,
        shoulder_width=0.388,
        back_length=0.388,
        front_length=0.408,
        waist_height=0.99,
        hip_depth=0.193,
        crotch_depth=0.26,
        inseam=0.73,
        arm_length=0.54,
        upper_arm=0.268,
        elbow=0.24,
        wrist=0.155,
        neck=0.35,
        head=0.545,
        height=1.60,
    ),
    "165/88A": BodyMeasurements(
        bust=0.88,
        waist=0.68,
        hip=0.94,
        shoulder_width=0.40,
        back_length=0.40,
        front_length=0.42,
        waist_height=1.02,
        hip_depth=0.20,
        crotch_depth=0.27,
        inseam=0.75,
        arm_length=0.56,
        upper_arm=0.28,
        elbow=0.25,
        wrist=0.16,
        neck=0.36,
        head=0.55,
        height=1.65,
    ),
    "170/92A": BodyMeasurements(
        bust=0.92,
        waist=0.72,
        hip=0.98,
        shoulder_width=0.412,
        back_length=0.412,
        front_length=0.432,
        waist_height=1.05,
        hip_depth=0.206,
        crotch_depth=0.278,
        inseam=0.775,
        arm_length=0.58,
        upper_arm=0.292,
        elbow=0.26,
        wrist=0.165,
        neck=0.37,
        head=0.555,
        height=1.70,
    ),
    "175/96A": BodyMeasurements(
        bust=0.96,
        waist=0.76,
        hip=1.02,
        shoulder_width=0.424,
        back_length=0.424,
        front_length=0.445,
        waist_height=1.08,
        hip_depth=0.212,
        crotch_depth=0.286,
        inseam=0.80,
        arm_length=0.60,
        upper_arm=0.305,
        elbow=0.27,
        wrist=0.17,
        neck=0.38,
        head=0.56,
        height=1.75,
    ),
    # Men's standard Type A (chest-waist drop ~12–16 cm)
    "170/88A": BodyMeasurements(
        bust=0.88,
        waist=0.74,
        hip=0.90,
        shoulder_width=0.43,
        back_length=0.42,
        front_length=0.43,
        waist_height=1.03,
        hip_depth=0.20,
        crotch_depth=0.275,
        inseam=0.77,
        arm_length=0.59,
        upper_arm=0.295,
        elbow=0.26,
        wrist=0.168,
        neck=0.375,
        head=0.565,
        height=1.70,
    ),
    "175/92A": BodyMeasurements(
        bust=0.92,
        waist=0.78,
        hip=0.94,
        shoulder_width=0.445,
        back_length=0.432,
        front_length=0.442,
        waist_height=1.06,
        hip_depth=0.205,
        crotch_depth=0.283,
        inseam=0.795,
        arm_length=0.605,
        upper_arm=0.31,
        elbow=0.27,
        wrist=0.174,
        neck=0.388,
        head=0.573,
        height=1.75,
    ),
    "180/96A": BodyMeasurements(
        bust=0.96,
        waist=0.82,
        hip=0.98,
        shoulder_width=0.46,
        back_length=0.445,
        front_length=0.455,
        waist_height=1.09,
        hip_depth=0.212,
        crotch_depth=0.292,
        inseam=0.82,
        arm_length=0.625,
        upper_arm=0.325,
        elbow=0.28,
        wrist=0.18,
        neck=0.40,
        head=0.58,
        height=1.80,
    ),
    "185/100A": BodyMeasurements(
        bust=1.00,
        waist=0.86,
        hip=1.02,
        shoulder_width=0.475,
        back_length=0.458,
        front_length=0.468,
        waist_height=1.12,
        hip_depth=0.218,
        crotch_depth=0.30,
        inseam=0.845,
        arm_length=0.645,
        upper_arm=0.34,
        elbow=0.29,
        wrist=0.186,
        neck=0.412,
        head=0.588,
        height=1.85,
    ),
}

CN_STANDARD_SIZE_PROFILES: dict[str, str] = {
    "155/80A": "womens_bunka",
    "160/84A": "womens_bunka",
    "165/88A": "womens_bunka",
    "170/92A": "womens_bunka",
    "175/96A": "womens_bunka",
    "170/88A": "mens",
    "175/92A": "mens",
    "180/96A": "mens",
    "185/100A": "mens",
}

_CN_CODE_RE = re.compile(r"^(\d{3})[/\-](\d{2,3})([YABC])$")
_CN_BODY_TYPE_DROP_OFFSET_M: dict[str, float] = {
    "Y": 0.04,
    "A": 0.00,
    "B": -0.04,
    "C": -0.08,
}


def get_profile(profile: str = "womens_bunka") -> dict[str, Any]:
    if profile not in DRAFTING_PROFILES:
        raise ValueError(
            f"Unknown drafting profile '{profile}'. Available: {sorted(DRAFTING_PROFILES)}"
        )
    return DRAFTING_PROFILES[profile]


def _scale_body(base: BodyMeasurements, circ_scale: float, len_scale: float) -> BodyMeasurements:
    raw = asdict(base)
    scaled: dict[str, float] = {}
    for k, v in raw.items():
        if k in _CIRCUMFERENCE_FIELDS:
            scaled[k] = round(float(v) * circ_scale, 5)
        elif k in _LENGTH_FIELDS:
            scaled[k] = round(float(v) * len_scale, 5)
        else:
            scaled[k] = round(float(v), 5)
    return BodyMeasurements(**scaled)


def resolve_measurements(
    size_code: str | None = None,
    profile: str = "womens_bunka",
    overrides: dict[str, Any] | None = None,
) -> BodyMeasurements:
    """Resolve BodyMeasurements from a CN GB/T 1335 size code, XS-XL alpha size, drafting profile, and optional overrides.

    Supports:
    - Exact CN standard sizes (`155/80A`..`175/96A`, `170/88A`..`185/100A`) and hyphenated form (`160-84A`).
    - Arbitrary GB/T 1335 codes such as `165/84A` or `170/92B` via anthropometric proportion scaling.
    - Alpha sizes (`XS`, `S`, `M`, `L`, `XL`) scaled from the selected profile's default body.
    - Optional `overrides` in meters or centimeters (auto-detects cm when value > 3.0, or honors `*_cm` suffixes / `unit="cm"`).
    """
    prof = get_profile(profile)
    base_body: BodyMeasurements = prof["default_body"]

    if size_code is None or str(size_code).strip() == "":
        body = base_body
    else:
        norm = str(size_code).strip().upper().replace("-", "/")
        if norm in CN_STANDARD_SIZES:
            body = CN_STANDARD_SIZES[norm]
        elif norm in SIZE_GRADE_SCALE:
            scales = SIZE_GRADE_SCALE[norm]
            body = _scale_body(base_body, scales["circumference"], scales["length"])
        else:
            match = _CN_CODE_RE.match(norm)
            if not match:
                raise ValueError(
                    f"Unknown size_code '{size_code}'. Expected CN code (e.g. '165/88A', '165/84A') "
                    f"or alpha size {list(SIZE_GRADE_SCALE)}."
                )
            height_m = int(match.group(1)) / 100.0
            bust_m = int(match.group(2)) / 100.0
            body_type = match.group(3)
            if not (1.30 <= height_m <= 2.20) or not (0.60 <= bust_m <= 1.50):
                raise ValueError(f"Out-of-range CN size_code '{size_code}'.")

            len_ratio = height_m / base_body.height
            circ_ratio = bust_m / base_body.bust
            scaled = _scale_body(base_body, circ_ratio, len_ratio)
            base_drop = 0.14 if profile == "mens" else 0.18
            drop = base_drop + _CN_BODY_TYPE_DROP_OFFSET_M[body_type]
            waist_m = max(0.45, round(bust_m - drop, 5))
            hip_m = max(waist_m + 0.08, round(scaled.hip, 5))
            vals = asdict(scaled)
            vals["height"] = round(height_m, 5)
            vals["bust"] = round(bust_m, 5)
            vals["waist"] = waist_m
            vals["hip"] = hip_m
            body = BodyMeasurements(**vals)

    if overrides:
        valid_fields = {f.name for f in fields(BodyMeasurements)}
        unit = str(overrides.get("unit", "")).strip().lower()
        merged = asdict(body)
        for raw_k, raw_v in overrides.items():
            if raw_k == "unit" or raw_v is None:
                continue
            key = _FIELD_ALIASES.get(raw_k, raw_k)
            is_cm_key = False
            if key.endswith("_cm"):
                key = key[:-3]
                key = _FIELD_ALIASES.get(key, key)
                is_cm_key = True
            if key not in valid_fields:
                raise ValueError(
                    f"Unknown measurement override '{raw_k}'. Valid fields: {sorted(valid_fields)}"
                )
            val = float(raw_v)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"Measurement '{raw_k}' must be finite and positive, got {raw_v}.")
            if is_cm_key or unit == "cm" or (unit != "m" and val > 3.0):
                val /= 100.0
            merged[key] = round(val, 5)
        body = BodyMeasurements(**merged)

    return body


def build_procedural_avatar(
    profile: str = "womens_bunka",
    body: BodyMeasurements | None = None,
) -> tuple[list[list[float]], list[list[int]]]:
    """Build a watertight-outward-normal procedural humanoid avatar with torso, neck/head,
    separate left/right leg cylinders, and left/right arm cylinders so all 7 anatomical
    Bounding Volumes (`torso`, `neck`, `pelvis`, `arm_l`, `arm_r`, `leg_l`, `leg_r`) fit accurately."""
    prof = get_profile(profile)
    b = body or prof["default_body"]

    r_bust = b.bust / (2.0 * math.pi)
    r_waist = b.waist / (2.0 * math.pi)
    r_hip = b.hip / (2.0 * math.pi)
    r_neck = b.neck / (2.0 * math.pi)
    r_arm = max(0.038, b.upper_arm / (2.0 * math.pi))
    r_leg = max(0.055, r_hip * 0.44)

    verts: list[list[float]] = []
    tris: list[list[int]] = []

    def add_tube(rings: list[tuple[float, float, float, float, float]], n_seg: int = 16) -> None:
        base = len(verts)
        for cx, y, cz, rx, rz in rings:
            for k in range(n_seg):
                ang = 2.0 * math.pi * k / n_seg
                verts.append(
                    [
                        round(cx + rx * math.sin(ang), 5),
                        round(y, 5),
                        round(cz + rz * math.cos(ang), 5),
                    ]
                )
        for ri in range(len(rings) - 1):
            b0 = base + ri * n_seg
            b1 = base + (ri + 1) * n_seg
            for k in range(n_seg):
                kn = (k + 1) % n_seg
                a, b_i = b0 + k, b0 + kn
                c, d = b1 + kn, b1 + k
                tris.append([a, b_i, c])
                tris.append([a, c, d])

    # Central pelvis + torso + neck + head tube
    add_tube(
        [
            (0.0, b.inseam, 0.0, r_hip * 1.02, r_hip * 0.82),
            (0.0, b.waist_height, 0.0, r_waist * 1.02, r_waist * 0.80),
            (0.0, b.waist_height + b.back_length * 0.65, 0.0, r_bust * 1.05, r_bust * 0.85),
            (0.0, b.waist_height + b.back_length, 0.0, r_bust * 0.96, r_bust * 0.76),
            (0.0, b.waist_height + b.back_length + 0.08, 0.0, r_neck, r_neck),
            (0.0, b.height, 0.0, r_neck * 1.25, r_neck * 1.25),
        ],
        n_seg=16,
    )

    # Left (+X) and Right (-X) anatomical legs
    leg_x = r_hip * 0.52
    for sx in (1.0, -1.0):
        add_tube(
            [
                (sx * leg_x, 0.04, 0.0, r_leg * 0.72, r_leg * 0.72),
                (sx * leg_x, b.inseam * 0.52, 0.0, r_leg * 0.85, r_leg * 0.85),
                (sx * leg_x, b.inseam - 0.01, 0.0, r_leg, r_leg * 0.95),
            ],
            n_seg=12,
        )

    # Left (+X) and Right (-X) anatomical arms (outside torso |x| > 0.22 m)
    sh_y = b.waist_height + b.back_length - 0.03
    wrist_y = max(b.inseam * 0.95, sh_y - b.arm_length)
    arm_x = max(0.24, b.shoulder_width * 0.5 + r_arm + 0.03)
    for sx in (1.0, -1.0):
        add_tube(
            [
                (sx * arm_x, wrist_y, 0.0, r_arm * 0.72, r_arm * 0.72),
                (sx * arm_x, 0.5 * (wrist_y + sh_y), 0.0, r_arm * 0.88, r_arm * 0.88),
                (sx * arm_x, sh_y, 0.0, r_arm, r_arm),
            ],
            n_seg=12,
        )

    return verts, tris


__all__ = [
    "BodyMeasurements",
    "DRAFTING_PROFILES",
    "SIZE_GRADE_SCALE",
    "CN_STANDARD_SIZES",
    "CN_STANDARD_SIZE_PROFILES",
    "get_profile",
    "resolve_measurements",
    "build_procedural_avatar",
]
