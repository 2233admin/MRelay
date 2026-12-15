# SPDX-License-Identifier: GPL-3.0-only
"""Three-point rig geometry and colour. Pure Python, no bpy.

Lengths are scene units; angles are degrees at the API and radians inside.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

LIGHT_TYPES = ("POINT", "SUN", "SPOT", "AREA")
LUMEN_PER_WATT = 683.0
KEY_LUX = 300.0
SUN_STRENGTH = 3.0
KELVIN_RANGE = (2000.0, 10000.0)
_HEX = re.compile(r"#[0-9a-fA-F]{6}")

Vec = tuple[float, float, float]


@dataclass(frozen=True)
class RigParams:
    key_angle: float = 45.0
    key_elevation: float = 35.0
    key_to_fill_ratio: float = 2.0
    rim_angle: float = 160.0
    rim_elevation: float = 30.0
    distance_factor: float = 2.5
    key_power: float | None = None


@dataclass(frozen=True)
class Light:
    role: str
    location: Vec
    direction: Vec
    power: float


def _sub(a: Vec, b: Vec) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a: Vec, b: Vec) -> Vec:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(v: Vec, k: float) -> Vec:
    return (v[0] * k, v[1] * k, v[2] * k)


def _norm(v: Vec) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _unit(v: Vec) -> Vec:
    return _scale(v, 1.0 / _norm(v))


def auto_power(distance: float) -> float:
    """Point-light watts that give KEY_LUX on a surface at this distance (inverse-square)."""
    return 4 * math.pi * distance * distance * KEY_LUX / LUMEN_PER_WATT


def _unit_from_centre(azimuth: float, elevation: float) -> Vec:
    return (
        math.cos(elevation) * math.cos(azimuth),
        math.cos(elevation) * math.sin(azimuth),
        math.sin(elevation),
    )


def rig(center: Vec, radius: float, camera: Vec, params: RigParams | None = None) -> tuple[Light, ...]:
    """Key, fill and rim around the subject centre, placed in the camera's frame.

    Key sits key_angle to one side of the camera axis (horizontal) and key_elevation above the subject.
    Fill mirrors it to the other side at the same height with power key / ratio. Rim sits rim_angle
    round from the camera azimuth and is lifted to rim_elevation, lowered as needed to stay behind the
    subject. Every light is distance_factor * radius from the centre and aims at it.
    """
    params = params or RigParams()
    if not (math.isfinite(radius) and radius > 0):
        raise ValueError("subject radius must be a positive number")
    if params.distance_factor <= 0 or params.key_to_fill_ratio <= 0:
        raise ValueError("distance_factor and key_to_fill_ratio must be positive")
    if not 90 < params.rim_angle <= 180:
        raise ValueError("rim_angle must be above 90 and at most 180 degrees")
    if not 0 <= params.rim_elevation <= 80:
        raise ValueError("rim_elevation must be between 0 and 80 degrees")
    to_camera = _sub(camera, center)
    if math.hypot(to_camera[0], to_camera[1]) < 1e-9 * max(_norm(to_camera), 1e-12):
        raise ValueError("camera must not sit on the subject's vertical axis")
    camera_azimuth = math.atan2(to_camera[1], to_camera[0])
    distance = params.distance_factor * radius
    key_power = auto_power(distance) if params.key_power is None else params.key_power
    if not key_power > 0:
        raise ValueError("key_power must be positive")
    key_angle = math.radians(params.key_angle)
    specs = (
        ("key", camera_azimuth + key_angle, math.radians(params.key_elevation), key_power),
        (
            "fill",
            camera_azimuth - key_angle,
            math.radians(params.key_elevation),
            key_power / params.key_to_fill_ratio,
        ),
    )
    lights = []
    for role, azimuth, elevation, power in specs:
        outward = _unit_from_centre(azimuth, elevation)
        lights.append(_light(role, center, outward, distance, power))
    lights.append(
        _light(
            "rim",
            center,
            _rim_direction(to_camera, params.rim_angle, params.rim_elevation),
            distance,
            key_power,
        )
    )
    return tuple(lights)


def _light(role: str, center: Vec, outward: Vec, distance: float, power: float) -> Light:
    return Light(
        role=role,
        location=_add(center, _scale(outward, distance)),
        direction=_scale(outward, -1.0),
        power=power,
    )


def rim_elevation_used(camera_elevation: float, rim_angle: float, rim_elevation: float) -> float:
    """Rim elevation in radians: rim_elevation, lowered just enough to keep the rim behind the subject.

    Behind means cos e_c cos e_r cos d + sin e_c sin e_r < 0, which for e_c > 0 caps e_r below
    atan(-cos d / tan e_c). The cap keeps a 5 degree margin and the result is floored at 0.
    """
    margin = math.radians(5)
    if camera_elevation > 0:
        cap = math.atan(-math.cos(math.radians(rim_angle)) / math.tan(camera_elevation))
    else:
        cap = math.pi / 2
    return max(0.0, min(math.radians(rim_elevation), cap - margin))


def _rim_direction(to_camera: Vec, rim_angle: float, rim_elevation: float) -> Vec:
    """Unit vector from the subject to the rim: azimuth offset rim_angle from the camera, elevation capped."""
    c = _unit(to_camera)
    camera_elevation = math.asin(max(-1.0, min(1.0, c[2])))
    azimuth = math.atan2(c[1], c[0]) + math.radians(rim_angle)
    elevation = rim_elevation_used(camera_elevation, rim_angle, rim_elevation)
    return (
        math.cos(elevation) * math.cos(azimuth),
        math.cos(elevation) * math.sin(azimuth),
        math.sin(elevation),
    )


def kelvin_to_rgb(kelvin: float) -> tuple[float, float, float]:
    """Blackbody colour as sRGB in [0, 1] (Tanner Helland's fit)."""
    if not (KELVIN_RANGE[0] <= kelvin <= KELVIN_RANGE[1]):
        raise ValueError(f"colour temperature must be between {KELVIN_RANGE[0]:g} and {KELVIN_RANGE[1]:g} K")
    t = kelvin / 100.0
    if t <= 66:
        red = 255.0
        green = 99.4708025861 * math.log(t) - 161.1195681661
        blue = 0.0 if t <= 19 else 138.5177312231 * math.log(t - 10) - 305.0447927307
    else:
        red = 329.698727446 * (t - 60) ** -0.1332047592
        green = 288.1221695283 * (t - 60) ** -0.0755148492
        blue = 255.0
    return tuple(min(255.0, max(0.0, c)) / 255.0 for c in (red, green, blue))


def parse_hex(text: str) -> tuple[float, float, float]:
    if not _HEX.fullmatch(text):
        raise ValueError("颜色需为 #RRGGBB")
    return tuple(int(text[i : i + 2], 16) / 255.0 for i in (1, 3, 5))


def hex_of(rgb: tuple[float, float, float]) -> str:
    return "#" + "".join(f"{round(min(1.0, max(0.0, c)) * 255):02x}" for c in rgb)


def linear(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    """sRGB to scene-linear, which is what Blender stores for light colour."""

    def one(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return tuple(one(c) for c in rgb)


def gamma(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    def one(c: float) -> float:
        return 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055

    return tuple(one(c) for c in rgb)
