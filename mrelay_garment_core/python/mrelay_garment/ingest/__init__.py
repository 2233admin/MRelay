"""Layer L2 raw 2D pattern ingestion & auto-healing package for `mrelay_garment_core`.

Transforms messy real-world 2D pattern sources (dirty DXF, SVG vector patterns,
GarmentCode / SewFactory JSON, and 2D paper-pattern raster photos) into clean,
healed, B-Rep promoted, sewable, Rust-meshed `GarmentSpecV2` documents.

Strict DAG Layer L2 (`ingest`): imports only from `mrelay_garment.native`,
`mrelay_garment.fabrics`, `mrelay_garment.catalog`, and Python stdlib/scientific libs.
"""

from __future__ import annotations

import pathlib
from typing import Any

from mrelay_garment.catalog.measurements import BodyMeasurements

from .auto_sew import IngestResult, auto_sew_and_audit
from .dxf_cleaner import ingest_dirty_dxf
from .garmentcode_parser import ingest_garmentcode_json
from .raster_pattern import ingest_raster_pattern_image
from .svg_parser import ingest_svg_pattern

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
_IMAGE_MAGIC_PREFIXES = (
    b"\x89PNG\r\n\x1a\n",  # PNG
    b"\xff\xd8\xff",       # JPEG
    b"BM",                 # BMP
    b"GIF87a",             # GIF87a
    b"GIF89a",             # GIF89a
    b"II*\x00",            # TIFF LE
    b"MM\x00*",            # TIFF BE
)


def _is_image_magic(raw: bytes) -> bool:
    if any(raw.startswith(sig) for sig in _IMAGE_MAGIC_PREFIXES):
        return True
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return True
    return False


def _detect_format_from_text(text: str) -> str:
    stripped = text.lstrip("\ufeff \t\r\n")
    low_head = stripped[:2048].lower()

    if low_head.startswith("data:image/"):
        return "image"
    if stripped.startswith("{") or stripped.startswith("["):
        return "garmentcode"
    if "<svg" in low_head or (low_head.startswith("<?xml") and "<svg" in text[:8192].lower()):
        return "svg"
    if "section" in low_head and ("entities" in low_head or "header" in low_head or "0\nsection" in low_head or "0\r\nsection" in low_head):
        return "dxf"
    # Fallback DXF group-code heuristic (line 0 == "0", line 1 == "SECTION" or "POLYLINE" or "LINE")
    lines = [ln.strip().upper() for ln in stripped.splitlines()[:12] if ln.strip()]
    if len(lines) >= 2 and lines[0] == "0" and lines[1] in {"SECTION", "LINE", "LWPOLYLINE", "POLYLINE", "SPLINE", "ARC"}:
        return "dxf"
    raise ValueError(
        "Could not auto-detect pattern format from input content; specify fmt='dxf'|'svg'|'garmentcode'|'image'."
    )


def _detect_source_format(source: str | bytes | pathlib.Path, fmt: str) -> str:
    norm = (fmt or "auto").strip().lower()
    alias_map = {
        "dxf": "dxf",
        "aama": "dxf",
        "astm": "dxf",
        "svg": "svg",
        "garmentcode": "garmentcode",
        "gc": "garmentcode",
        "sewfactory": "garmentcode",
        "json": "garmentcode",
        "image": "image",
        "raster": "image",
        "png": "image",
        "jpg": "image",
        "jpeg": "image",
        "photo": "image",
    }
    if norm != "auto":
        if norm in alias_map:
            return alias_map[norm]
        raise ValueError(f"Unsupported pattern format '{fmt}'. Expected auto, dxf, svg, garmentcode, or image.")

    # Auto-detect from Path
    if isinstance(source, pathlib.Path):
        ext = source.suffix.lower()
        if ext == ".dxf":
            return "dxf"
        if ext == ".svg":
            return "svg"
        if ext == ".json":
            return "garmentcode"
        if ext in _IMAGE_EXTS:
            return "image"
        raw = source.read_bytes()[:8192]
        if _is_image_magic(raw):
            return "image"
        return _detect_format_from_text(raw.decode("utf-8", errors="ignore"))

    # Auto-detect from bytes
    if isinstance(source, (bytes, bytearray)):
        head = bytes(source[:8192])
        if _is_image_magic(head):
            return "image"
        return _detect_format_from_text(head.decode("utf-8", errors="ignore"))

    # Auto-detect from str (data URI, filesystem path, or inline content)
    text = str(source)
    stripped = text.lstrip()
    if stripped[:32].lower().startswith("data:image/"):
        return "image"

    if "\n" not in text and "\r" not in text and len(text) < 512:
        p = pathlib.Path(text)
        ext = p.suffix.lower()
        if ext == ".dxf":
            return "dxf"
        if ext == ".svg":
            return "svg"
        if ext == ".json":
            return "garmentcode"
        if ext in _IMAGE_EXTS:
            return "image"
        try:
            if p.is_file():
                raw = p.read_bytes()[:8192]
                if _is_image_magic(raw):
                    return "image"
                return _detect_format_from_text(raw.decode("utf-8", errors="ignore"))
        except OSError:
            pass

    return _detect_format_from_text(text)


def ingest_raw_pattern(
    source: str | bytes | pathlib.Path,
    fmt: str = "auto",
    *,
    unit_override: str | None = None,
    auto_sew: bool = True,
    length_tol_pct: float = 0.15,
    rdp_eps_mm: float = 0.5,
    px_per_mm: float | None = None,
    calibration_square_cm: float = 10.0,
    fabric: str = "cotton_poplin",
    body: BodyMeasurements | None = None,
    profile: str = "womens_bunka",
) -> IngestResult:
    """Unified entry point to ingest, heal, B-Rep promote, auto-sew, and validate raw 2D patterns.

    Auto-detects format (`dxf`, `svg`, `garmentcode`, `image`) from file extension, data URI
    (`data:image/...`), magic bytes (`\\x89PNG`, `\\xff\\xd8`), or XML/JSON/DXF headers.
    """
    detected = _detect_source_format(source, fmt)

    if detected == "dxf":
        return ingest_dirty_dxf(
            source,
            unit_override=unit_override,
            auto_sew=auto_sew,
            length_tol_pct=length_tol_pct,
            rdp_eps_mm=rdp_eps_mm,
            fabric=fabric,
            body=body,
            profile=profile,
        )
    if detected == "svg":
        return ingest_svg_pattern(
            source,
            unit_override=unit_override,
            px_per_mm=px_per_mm,
            calibration_square_cm=calibration_square_cm,
            auto_sew=auto_sew,
            length_tol_pct=length_tol_pct,
            rdp_eps_mm=rdp_eps_mm,
            fabric=fabric,
            body=body,
            profile=profile,
        )
    if detected == "garmentcode":
        return ingest_garmentcode_json(
            source,
            unit_override=unit_override,
            auto_sew=auto_sew,
            length_tol_pct=length_tol_pct,
            fabric=fabric,
            body=body,
            profile=profile,
        )
    if detected == "image":
        return ingest_raster_pattern_image(
            source,
            px_per_mm=px_per_mm,
            calibration_square_cm=calibration_square_cm,
            auto_sew=auto_sew,
            length_tol_pct=length_tol_pct,
            rdp_eps_mm=rdp_eps_mm,
            fabric=fabric,
            body=body,
            profile=profile,
        )

    raise ValueError(f"Unhandled detected pattern format: {detected}")


__all__ = [
    "IngestResult",
    "ingest_raw_pattern",
    "ingest_dirty_dxf",
    "ingest_svg_pattern",
    "ingest_garmentcode_json",
    "ingest_raster_pattern_image",
    "auto_sew_and_audit",
]
