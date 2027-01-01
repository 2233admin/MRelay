"""Deep Dual-Mode Image-to-Pattern Reconstruction Engine for `mrelay_garment_core` v0.4.0.

Supports two explicit reconstruction modes plus an automatic CV router (`mode="auto"`):
- Mode A (`pattern_sheet`): 2D flat paper pattern photo / diagram with optional 10x10 cm
  calibration square. Delegates directly to Layer L2 `mrelay_garment.ingest.ingest_raw_pattern`
  for calibrated contour extraction, healing, auto-sewing, and `RawHealReport`.
- Mode B (`garment_photo`): Fashion photograph / technical flat sketch / front-view garment
  silhouette. Executes a 4-stage pipeline:
    1. Offline deterministic CV foreground segmentation (Pillow + NumPy + SciPy).
    2. Quantitative `GarmentVisualFeatures` extraction + optional multimodal `vision_analyzer`
       hook + bilingual CN/EN prompt fusion.
    3. Parametric `GarmentProject` synthesis via `CommandBus` + iterative 128x128 aspect-
       preserving 2D-projection Silhouette IoU refinement loop (`refine_silhouette=True`).
    4. End-to-end Rust 3D drape & physics QA (`auto_drape=True`).

Strict DAG Layer L3 (`agent`): imports only from `catalog/`, `document/`, `ingest/`,
`fabrics.py`, sibling `agent/` modules, stdlib, Pillow, NumPy, and SciPy.
Zero imports from `server/`, `studio/`, `harness/`, or `blocks.py`.
"""

from __future__ import annotations

import base64
import copy
import io
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from ..catalog.measurements import DRAFTING_PROFILES
from ..document.commands import CommandBus
from ..document.project import GarmentProject
from ..ingest import ingest_raw_pattern as _ingest_raw_pattern_l2
from .intent_compiler import compile_intent
from .nl_parser import CANONICAL_FABRIC_PRESETS, parse_nl_prompt

# ---------------------------------------------------------------------------
# Data Contracts
# ---------------------------------------------------------------------------

VALID_MODES: tuple[str, ...] = ("auto", "garment_photo", "pattern_sheet")
VALID_CATEGORIES: tuple[str, ...] = (
    "tshirt",
    "hoodie",
    "jacket",
    "shirt",
    "dress",
    "skirt",
    "pleated_skirt",
    "trousers",
    "bodice",
)
VALID_SLEEVE_CLASSES: tuple[str, ...] = ("sleeveless", "short", "three_quarter", "long")
VALID_NECKLINE_TYPES: tuple[str, ...] = ("crew", "v_neck", "scoop", "collar")


@dataclass
class GarmentVisualFeatures:
    """Quantitative geometric & appearance features extracted from a garment image."""

    aspect_ratio: float
    shoulder_width_ratio: float
    waist_width_ratio: float
    hem_width_ratio: float
    hem_to_waist_ratio: float
    sleeve_span_ratio: float
    sleeve_length_class: str
    neckline_depth_ratio: float
    neckline_type: str
    crotch_split_detected: bool
    inseam_ratio: float
    center_front_opening_score: float
    dominant_rgb: tuple[int, int, int]
    color_hex: str
    garment_category: str
    confidence: float
    analyzer_source: str = "deterministic_cv"
    pleat_texture_score: float = 0.0
    width_profile: list[float] = field(default_factory=list)
    vision_hints: dict[str, Any] = field(default_factory=dict)
    prompt_overrides: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["dominant_rgb"] = list(self.dominant_rgb)
        return d


@dataclass
class ImageToPatternResult:
    """Structured output of dual-mode image-to-pattern reconstruction."""

    ok: bool
    requested_mode: str
    detected_mode: str
    routing_reason: str
    project: GarmentProject
    visual_features: GarmentVisualFeatures | None = None
    template_used: str | None = None
    heal_report: dict[str, Any] | None = None
    initial_iou: float | None = None
    refined_iou: float | None = None
    iou_delta: float | None = None
    width_profile_mae: float | None = None
    profile_errors: dict[str, float] = field(default_factory=dict)
    refinement_steps: list[dict[str, Any]] = field(default_factory=list)
    drape_qa: dict[str, Any] | None = None
    commands_executed: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self, include_spec: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": self.ok,
            "requested_mode": self.requested_mode,
            "detected_mode": self.detected_mode,
            "routing_reason": self.routing_reason,
            "template_used": self.template_used,
            "visual_features": self.visual_features.to_dict() if self.visual_features is not None else None,
            "heal_report": copy.deepcopy(self.heal_report),
            "initial_iou": self.initial_iou,
            "refined_iou": self.refined_iou,
            "iou_delta": self.iou_delta,
            "width_profile_mae": self.width_profile_mae,
            "profile_errors": copy.deepcopy(self.profile_errors),
            "refinement_steps": copy.deepcopy(self.refinement_steps),
            "drape_qa": copy.deepcopy(self.drape_qa),
            "commands_executed": copy.deepcopy(self.commands_executed),
            "warnings": list(self.warnings),
            "project_summary": self.project.summary(),
        }
        if include_spec:
            payload["spec"] = copy.deepcopy(self.project.spec)
        return payload


# ---------------------------------------------------------------------------
# Image Loading & Normalization Helpers
# ---------------------------------------------------------------------------

_DATA_URI_RE = re.compile(r"^data:image/[a-zA-Z0-9.+\-]+;base64,(.+)$", re.DOTALL)


def load_image_source(image_source: Any) -> tuple[Image.Image, bytes]:
    """Load an image from path, bytes, data URI, base64 string, or `PIL.Image.Image`.

    Returns `(pil_rgba_image, raw_png_bytes)`.
    """
    if isinstance(image_source, Image.Image):
        img = image_source.copy()
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return img.convert("RGBA"), buf.getvalue()

    if isinstance(image_source, (bytes, bytearray)):
        raw = bytes(image_source)
        img = Image.open(io.BytesIO(raw))
        img.load()
        return img.convert("RGBA"), raw

    if isinstance(image_source, Path):
        raw = image_source.read_bytes()
        img = Image.open(io.BytesIO(raw))
        img.load()
        return img.convert("RGBA"), raw

    if isinstance(image_source, str):
        s = image_source.strip()
        if not s:
            raise ValueError("image_source string is empty.")

        m_uri = _DATA_URI_RE.match(s)
        if m_uri:
            raw = base64.b64decode(m_uri.group(1).strip())
            img = Image.open(io.BytesIO(raw))
            img.load()
            return img.convert("RGBA"), raw

        # Check filesystem path (guard against very long base64 strings raising OSError)
        if len(s) < 512 and "\n" not in s:
            p = Path(s)
            if p.exists() and p.is_file():
                raw = p.read_bytes()
                img = Image.open(io.BytesIO(raw))
                img.load()
                return img.convert("RGBA"), raw

        # Raw base64 payload fallback
        cleaned = re.sub(r"\s+", "", s)
        try:
            raw = base64.b64decode(cleaned, validate=True)
            img = Image.open(io.BytesIO(raw))
            img.load()
            return img.convert("RGBA"), raw
        except Exception as exc:
            raise ValueError(
                f"Could not decode image_source string as file path, data URI, or base64 image: {exc}"
            ) from exc

    raise TypeError(
        f"Unsupported image_source type '{type(image_source).__name__}'. "
        "Expected str, Path, bytes, data URI, base64, or PIL.Image.Image."
    )


def _resize_for_cv(img_rgba: Image.Image, max_side: int = 384) -> Image.Image:
    w, h = img_rgba.size
    if max(w, h) <= max_side:
        return img_rgba
    scale = max_side / float(max(w, h))
    nw = max(32, int(round(w * scale)))
    nh = max(32, int(round(h * scale)))
    return img_rgba.resize((nw, nh), Image.Resampling.BILINEAR)


def _otsu_threshold(values: np.ndarray, lo: float = 18.0, hi: float = 85.0) -> float:
    """Compute bounded Otsu threshold on 1D non-negative distance values."""
    vals = np.clip(values.ravel(), 0.0, 442.0)
    if vals.size == 0 or float(vals.max() - vals.min()) < 1e-3:
        return lo
    hist, bin_edges = np.histogram(vals, bins=128, range=(0.0, max(float(vals.max()), 1.0)))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return lo
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    w_bg = np.cumsum(hist)
    w_fg = total - w_bg
    mu_bg = np.cumsum(hist * centers) / np.maximum(w_bg, 1e-12)
    mu_total = float(np.sum(hist * centers) / total)
    mu_fg = (mu_total * total - np.cumsum(hist * centers)) / np.maximum(w_fg, 1e-12)
    between = w_bg * w_fg * (mu_bg - mu_fg) ** 2
    idx = int(np.argmax(between))
    thr = float(centers[idx])
    return float(np.clip(thr, lo, hi))


def segment_foreground_raw(img_rgba: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segment foreground pixels from RGBA image using alpha or border-sampled background color.

    Returns `(fg_mask_bool, rgb_float, bg_rgb)`.
    """
    arr = np.asarray(img_rgba, dtype=np.float32)
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]
    h, w = rgb.shape[:2]

    # Sample 4px border perimeter
    bw = max(2, min(6, min(h, w) // 24))
    border_alpha = np.concatenate(
        [
            alpha[:bw, :].ravel(),
            alpha[-bw:, :].ravel(),
            alpha[:, :bw].ravel(),
            alpha[:, -bw:].ravel(),
        ]
    )
    if float(np.mean(border_alpha)) < 190.0 and float(np.max(alpha)) > 200.0:
        fg = alpha > 128.0
        bg_rgb = np.array([255.0, 255.0, 255.0], dtype=np.float32)
        return fg, rgb, bg_rgb

    border_rgb = np.concatenate(
        [
            rgb[:bw, :, :].reshape(-1, 3),
            rgb[-bw:, :, :].reshape(-1, 3),
            rgb[:, :bw, :].reshape(-1, 3),
            rgb[:, -bw:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_rgb = np.median(border_rgb, axis=0)
    border_dist = np.linalg.norm(border_rgb - bg_rgb[None, :], axis=1)
    border_mad = float(np.median(np.abs(border_dist - np.median(border_dist))))
    noise_floor = max(18.0, float(np.percentile(border_dist, 92)) + 3.5 * border_mad + 8.0)

    dist = np.linalg.norm(rgb - bg_rgb[None, None, :], axis=2)
    thr = _otsu_threshold(dist, lo=min(noise_floor, 70.0), hi=95.0)
    thr = max(thr, min(noise_floor, 65.0))
    fg = dist > thr

    # Clean isolated 1px speckles while preserving thin details & crotch slits
    if fg.any():
        fg = ndimage.binary_opening(fg, structure=np.ones((2, 2), dtype=bool))
        fg = ndimage.binary_closing(fg, structure=np.ones((3, 3), dtype=bool))
    return fg, rgb, bg_rgb


# ---------------------------------------------------------------------------
# Auto Mode Routing (`pattern_sheet` vs `garment_photo`)
# ---------------------------------------------------------------------------


def _component_metrics(fg_mask: np.ndarray) -> list[dict[str, Any]]:
    h, w = fg_mask.shape
    total_area = float(h * w)
    labeled, n_raw = ndimage.label(fg_mask)
    if n_raw == 0:
        return []
    slices = ndimage.find_objects(labeled)
    comps: list[dict[str, Any]] = []
    for idx, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        ys, xs = sl
        sub = labeled[sl] == idx
        area = int(sub.sum())
        area_frac = area / max(total_area, 1.0)
        if area < 64 or area_frac < 0.0025:
            continue
        bh = int(ys.stop - ys.start)
        bw = int(xs.stop - xs.start)
        bbox_area = max(bh * bw, 1)
        fill_ratio = float(area) / float(bbox_area)
        aspect = float(bw) / float(max(bh, 1))
        # Interior-filled solidity estimate
        filled = ndimage.binary_fill_holes(sub)
        filled_area = int(filled.sum())
        hole_ratio = float(filled_area - area) / float(max(filled_area, 1))
        is_cal_square = (
            0.80 <= aspect <= 1.25
            and fill_ratio >= 0.86
            and 0.0025 <= area_frac <= 0.16
            and bh >= 10
            and bw >= 10
        )
        comps.append(
            {
                "label": idx,
                "area": area,
                "area_frac": area_frac,
                "bbox": (int(xs.start), int(ys.start), int(xs.stop), int(ys.stop)),
                "width": bw,
                "height": bh,
                "aspect": aspect,
                "fill_ratio": fill_ratio,
                "hole_ratio": hole_ratio,
                "is_calibration_square": is_cal_square,
            }
        )
    comps.sort(key=lambda c: c["area"], reverse=True)
    return comps


def detect_image_mode(img_rgba: Image.Image) -> tuple[str, str, dict[str, Any]]:
    """Classify an input image into `pattern_sheet` vs `garment_photo` using connected-component topology."""
    small = _resize_for_cv(img_rgba, max_side=384)
    fg, _, _ = segment_foreground_raw(small)
    comps = _component_metrics(fg)

    diag: dict[str, Any] = {
        "component_count": len(comps),
        "calibration_square_candidates": sum(1 for c in comps if c["is_calibration_square"]),
        "top_components": [
            {
                "area_frac": round(c["area_frac"], 4),
                "aspect": round(c["aspect"], 3),
                "fill_ratio": round(c["fill_ratio"], 3),
                "is_calibration_square": c["is_calibration_square"],
            }
            for c in comps[:6]
        ],
    }

    if len(comps) == 0:
        return "garment_photo", "no_foreground_components_fallback_to_garment_photo", diag

    has_cal_sq = any(c["is_calibration_square"] for c in comps)
    # 1. Explicit calibration square + at least one other flat pattern piece
    if has_cal_sq and len(comps) >= 2:
        non_sq = [c for c in comps if not c["is_calibration_square"]]
        if non_sq or len(comps) >= 2:
            return (
                "pattern_sheet",
                f"detected_calibration_square_and_{len(comps)}_separated_pattern_regions",
                diag,
            )

    # 2. Multiple substantial cleanly separated high-solidity flat pattern pieces
    if len(comps) >= 2:
        largest = comps[0]
        second = comps[1]
        size_ratio = second["area"] / float(max(largest["area"], 1))
        mean_fill = float(np.mean([c["fill_ratio"] for c in comps[: min(4, len(comps))]]))
        # Check non-overlapping bounding boxes between top two pieces
        ax0, ay0, ax1, ay1 = largest["bbox"]
        bx0, by0, bx1, by1 = second["bbox"]
        inter_w = max(0, min(ax1, bx1) - max(ax0, bx0))
        inter_h = max(0, min(ay1, by1) - max(ay0, by0))
        overlap_ratio = (inter_w * inter_h) / float(max(min((ax1 - ax0) * (ay1 - ay0), (bx1 - bx0) * (by1 - by0)), 1))

        if size_ratio >= 0.18 and overlap_ratio < 0.10 and mean_fill >= 0.68:
            return (
                "pattern_sheet",
                f"detected_{len(comps)}_separated_flat_pieces_mean_fill_{mean_fill:.2f}",
                diag,
            )

    return (
        "garment_photo",
        f"single_dominant_garment_silhouette_components_{len(comps)}",
        diag,
    )


# ---------------------------------------------------------------------------
# Stage 1 & 2: Deterministic CV Silhouette & Feature Extraction (Mode B)
# ---------------------------------------------------------------------------


def _extract_main_silhouette(img_rgba: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Extract cleaned binary silhouette mask cropped to garment bounding box.

    Returns `(cropped_mask, cropped_rgb, full_mask, bbox_xyxy)`.
    """
    small = _resize_for_cv(img_rgba, max_side=384)
    fg, rgb, _ = segment_foreground_raw(small)
    h, w = fg.shape

    labeled, n = ndimage.label(fg)
    if n == 0:
        # Defensive fallback: treat central rectangle as foreground so pipeline never crashes
        fallback = np.zeros((h, w), dtype=bool)
        fallback[h // 8 : 7 * h // 8, w // 4 : 3 * w // 4] = True
        return fallback[h // 8 : 7 * h // 8, w // 4 : 3 * w // 4], rgb[h // 8 : 7 * h // 8, w // 4 : 3 * w // 4], fallback, (w // 4, h // 8, 3 * w // 4, 7 * h // 8)

    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    main_lbl = int(np.argmax(counts))
    main_mask = labeled == main_lbl
    # Fill strictly interior holes (preserves neckline concavity and bottom crotch split!)
    main_mask = ndimage.binary_fill_holes(main_mask)

    ys, xs = np.where(main_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return main_mask[y0:y1, x0:x1], rgb[y0:y1, x0:x1], main_mask, (x0, y0, x1, y1)


def _row_center_run_and_span(row_mask: np.ndarray, center_x: int) -> tuple[int, int, int, int]:
    """For a 1D boolean scanline, return `(center_run_width, total_span_width, filled_pixels, num_runs)`."""
    idx = np.where(row_mask)[0]
    if idx.size == 0:
        return 0, 0, 0, 0
    total_span = int(idx[-1] - idx[0] + 1)
    filled = int(idx.size)
    # Identify contiguous runs
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.concatenate([[idx[0]], idx[breaks + 1]])
    ends = np.concatenate([idx[breaks], [idx[-1]]])
    n_runs = int(starts.size)

    # Find run covering or closest to center_x
    center_w = 0
    best_dist = 10**9
    for st, en in zip(starts, ends):
        if st <= center_x <= en:
            center_w = int(en - st + 1)
            break
        d = min(abs(int(st) - center_x), abs(int(en) - center_x))
        if d < best_dist:
            best_dist = d
            center_w = int(en - st + 1)
    return center_w, total_span, filled, n_runs


def _normalize_mask_to_grid(mask: np.ndarray, size: int = 128) -> np.ndarray:
    """Render a tight binary silhouette onto an aspect-preserving `size x size` grid.

    Preserves exact height/width aspect ratio while fitting cleanly inside `104 x 116` px
    centered horizontally so proportion edits directly alter Silhouette IoU.
    """
    ys, xs = np.where(mask)
    if ys.size == 0:
        return np.zeros((size, size), dtype=bool)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = mask[y0:y1, x0:x1]
    ch, cw = crop.shape
    max_h = int(round(size * 0.8125))  # 104 px at size=128
    max_w = int(round(size * 0.90625))  # 116 px at size=128
    scale = min(max_h / float(max(ch, 1)), max_w / float(max(cw, 1)))
    nh = max(2, int(round(ch * scale)))
    nw = max(2, int(round(cw * scale)))

    pil_crop = Image.fromarray((crop.astype(np.uint8) * 255), mode="L")
    pil_res = pil_crop.resize((nw, nh), Image.Resampling.BILINEAR)
    arr = np.asarray(pil_res, dtype=np.uint8) > 127

    canvas = np.zeros((size, size), dtype=bool)
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = arr
    return canvas


def extract_visual_features_cv(
    img_rgba: Image.Image,
) -> tuple[GarmentVisualFeatures, np.ndarray]:
    """Run Stage 1+2 deterministic CV silhouette & structural feature extraction."""
    crop_mask, crop_rgb, _, _ = _extract_main_silhouette(img_rgba)
    ch, cw = crop_mask.shape
    center_x = cw // 2

    # 1. Sample 64 vertical slices for width profiles
    n_slices = 64
    ys_sample = np.linspace(0, max(ch - 1, 0), n_slices)
    center_widths = np.zeros(n_slices, dtype=np.float64)
    span_widths = np.zeros(n_slices, dtype=np.float64)
    filled_widths = np.zeros(n_slices, dtype=np.float64)
    run_counts = np.zeros(n_slices, dtype=np.int32)

    for i, yf in enumerate(ys_sample):
        r = int(round(yf))
        cw_i, sw_i, fw_i, nr_i = _row_center_run_and_span(crop_mask[r], center_x)
        center_widths[i] = float(cw_i)
        span_widths[i] = float(sw_i)
        filled_widths[i] = float(fw_i)
        run_counts[i] = nr_i

    # 2. Crotch split detection (trousers / pants)
    # Scan bottom 58% of height for a vertical background split around horizontal center
    crotch_rows = np.zeros(ch, dtype=bool)
    mid_lo = max(0, int(round(0.36 * cw)))
    mid_hi = min(cw, int(round(0.64 * cw)))
    left_lim = max(1, int(round(0.45 * cw)))
    right_lim = min(cw - 1, int(round(0.55 * cw)))
    for r in range(int(round(0.22 * ch)), ch):
        row = crop_mask[r]
        has_left = bool(row[:left_lim].any())
        has_right = bool(row[right_lim:].any())
        if not (has_left and has_right):
            continue
        # Look for background pixel(s) in the central band between left and right foreground
        mid_seg = row[mid_lo:mid_hi]
        if mid_seg.size > 0 and not bool(mid_seg.all()):
            # Confirm center_x or immediate neighbor is background and separates left & right runs
            bg_in_mid = np.where(~mid_seg)[0] + mid_lo
            if bg_in_mid.size >= 2:
                # Verify foreground exists strictly left of bg gap and strictly right of bg gap
                gap_l, gap_r = int(bg_in_mid[0]), int(bg_in_mid[-1])
                if row[:gap_l].any() and row[gap_r + 1 :].any():
                    crotch_rows[r] = True

    bottom_band = crotch_rows[int(round(0.65 * ch)) : int(round(0.96 * ch))]
    crotch_detected = False
    inseam_ratio = 0.0
    if bottom_band.size > 0 and float(np.mean(bottom_band)) >= 0.65:
        # Walk upward from bottom to find continuous crotch apex
        r_bottom = int(round(0.92 * ch))
        crotch_y = r_bottom
        gap_allowance = max(2, int(round(0.02 * ch)))
        missed = 0
        for r in range(r_bottom, int(round(0.18 * ch)), -1):
            if crotch_rows[r]:
                crotch_y = r
                missed = 0
            else:
                missed += 1
                if missed > gap_allowance:
                    break
        inseam_ratio = float(max(0.0, min(0.95, (ch - crotch_y) / float(max(ch, 1)))))
        if inseam_ratio >= 0.30:
            crotch_detected = True

    # 3. Torso reference width vs full span (sleeve separation)
    # Central torso width uses `center_widths` in middle band (or filled_widths for trousers)
    if crotch_detected:
        hip_band = span_widths[int(0.18 * n_slices) : int(0.42 * n_slices)]
        torso_ref_px = float(np.median(hip_band[hip_band > 0])) if np.any(hip_band > 0) else float(cw)
    else:
        # For tops/dresses, use median of center_widths in upper-mid torso [0.22..0.52]
        # where sleeves (if present) separate from torso into side runs
        mid_band = center_widths[int(0.24 * n_slices) : int(0.55 * n_slices)]
        pos_mid = mid_band[mid_band > 0]
        if pos_mid.size > 0:
            # Guard against upper shoulder/armpit fused band by taking 40th percentile of center_widths
            torso_ref_px = float(np.percentile(pos_mid, 40))
        else:
            torso_ref_px = float(max(cw * 0.5, 1.0))

    torso_ref_px = max(torso_ref_px, 4.0)
    aspect_ratio = float(ch) / torso_ref_px

    # Key horizontal ratios relative to torso_ref_px
    top_w = float(np.median(center_widths[int(0.05 * n_slices) : int(0.16 * n_slices)]))
    shoulder_w = float(np.percentile(span_widths[int(0.08 * n_slices) : int(0.20 * n_slices)], 75))
    waist_band = center_widths[int(0.38 * n_slices) : int(0.56 * n_slices)]
    waist_w = float(np.median(waist_band[waist_band > 0])) if np.any(waist_band > 0) else torso_ref_px
    hem_band = center_widths[int(0.84 * n_slices) : int(0.95 * n_slices)]
    hem_w = float(np.median(hem_band[hem_band > 0])) if np.any(hem_band > 0) else float(np.median(span_widths[-8:]))

    shoulder_width_ratio = float(shoulder_w / torso_ref_px)
    waist_width_ratio = float(waist_w / torso_ref_px)
    hem_width_ratio = float(hem_w / torso_ref_px)

    # For standalone skirts (narrowest at top waist), compare hem to top waist as well
    top_to_hem_flare = float(hem_w / max(top_w, 4.0))
    waist_to_hem_flare = float(hem_w / max(waist_w, 4.0))

    # 4. Sleeve detection from lateral protrusions outside central torso column
    upper_span = float(np.max(span_widths[int(0.12 * n_slices) : int(0.65 * n_slices)]))
    sleeve_span_ratio = float(upper_span / torso_ref_px)

    # Measure vertical drop of outer lateral pixels (|x - center_x| > 0.62 * torso_ref_px)
    lateral_half = 0.60 * torso_ref_px
    left_outer_x = max(0, int(round(center_x - lateral_half)))
    right_outer_x = min(cw, int(round(center_x + lateral_half)))
    outer_cols_mask = np.zeros_like(crop_mask)
    if left_outer_x > 0:
        outer_cols_mask[:, :left_outer_x] = crop_mask[:, :left_outer_x]
    if right_outer_x < cw:
        outer_cols_mask[:, right_outer_x:] = crop_mask[:, right_outer_x:]

    # Require outer pixels to occur in the upper half (y < 0.55) so skirt hem flare isn't misread as sleeves!
    upper_outer = outer_cols_mask[: int(round(0.55 * ch)), :]
    upper_outer_frac = float(upper_outer.sum()) / float(max(ch * torso_ref_px, 1.0))
    # Also check whether outer lateral region is widest in upper/mid vs bottom hem
    outer_ys = np.where(outer_cols_mask.any(axis=1))[0]
    outer_top_y = float(outer_ys.min()) / float(max(ch, 1)) if outer_ys.size > 0 else 1.0
    outer_bot_y = float(outer_ys.max()) / float(max(ch, 1)) if outer_ys.size > 0 else 0.0

    # Sleeves start high (y < 0.35) and extend laterally beyond torso
    has_sleeves = (
        not crotch_detected
        and sleeve_span_ratio >= 1.32
        and upper_outer_frac >= 0.04
        and outer_top_y <= 0.35
    )
    if not has_sleeves:
        sleeve_length_class = "sleeveless"
    else:
        # Measure how far down the sleeve pixels extend on the outer strip
        sleeve_drop_ratio = outer_bot_y
        if sleeve_drop_ratio >= 0.64 or sleeve_span_ratio >= 2.05:
            sleeve_length_class = "long"
        elif sleeve_drop_ratio >= 0.46 or sleeve_span_ratio >= 1.72:
            sleeve_length_class = "three_quarter"
        else:
            sleeve_length_class = "short"

    # 5. Neckline concavity & type
    # Restrict top-edge scan to central torso region around center_x
    half_t = int(round(0.5 * torso_ref_px))
    tx0 = max(0, center_x - half_t)
    tx1 = min(cw, center_x + half_t)
    t_width = max(tx1 - tx0, 4)

    top_profile = np.full(t_width, ch, dtype=np.float64)
    for j, x in enumerate(range(tx0, tx1)):
        col_fg = np.where(crop_mask[:, x])[0]
        if col_fg.size > 0:
            top_profile[j] = float(col_fg[0])

    # Shoulder peaks sit around 15%..32% and 68%..85% across torso width
    sh_l = top_profile[int(0.12 * t_width) : int(0.32 * t_width)]
    sh_r = top_profile[int(0.68 * t_width) : int(0.88 * t_width)]
    sh_vals = np.concatenate([sh_l, sh_r])
    y_shoulder = float(np.percentile(sh_vals, 25)) if sh_vals.size > 0 else float(np.min(top_profile))

    neck_center_band = top_profile[int(0.45 * t_width) : int(0.55 * t_width)]
    y_neck_center = float(np.max(neck_center_band)) if neck_center_band.size > 0 else y_shoulder
    neck_depth_px = max(0.0, y_neck_center - y_shoulder)
    neckline_depth_ratio = float(neck_depth_px / float(max(ch, 1)))

    # Distinguish V-neck vs scoop vs crew vs collar
    if neckline_depth_ratio < 0.022:
        # Check if center-top rises ABOVE shoulder peaks (hood / high stand collar)
        y_center_min = float(np.min(neck_center_band)) if neck_center_band.size > 0 else y_shoulder
        if (y_shoulder - y_center_min) / float(max(ch, 1)) > 0.03:
            neckline_type = "collar"
        else:
            neckline_type = "crew"
    else:
        # Measure width of neckline concavity at 30% vs 80% depth
        y_hi = y_shoulder + 0.30 * neck_depth_px
        y_lo = y_shoulder + 0.80 * neck_depth_px
        w_hi = int(np.sum(top_profile[int(0.25 * t_width) : int(0.75 * t_width)] > y_hi))
        w_lo = int(np.sum(top_profile[int(0.25 * t_width) : int(0.75 * t_width)] > y_lo))
        taper_ratio = float(w_lo) / float(max(w_hi, 1))
        if neckline_depth_ratio >= 0.075 and taper_ratio <= 0.48:
            neckline_type = "v_neck"
        elif neckline_depth_ratio >= 0.085:
            neckline_type = "scoop"
        else:
            neckline_type = "crew"

    # 6. Center-front opening score (zipper / placket / cardigan / jacket)
    luma = 0.299 * crop_rgb[:, :, 0] + 0.587 * crop_rgb[:, :, 1] + 0.114 * crop_rgb[:, :, 2]
    grad_x = np.abs(ndimage.sobel(luma, axis=1))
    # Erode silhouette mask slightly to exclude outer silhouette boundary edges
    interior = ndimage.binary_erosion(crop_mask, iterations=max(2, min(5, cw // 40)))
    y_cf0 = int(round(max(y_neck_center + 3, 0.16 * ch)))
    y_cf1 = int(round(0.90 * ch))
    x_cf0 = max(0, center_x - max(2, int(round(0.05 * torso_ref_px))))
    x_cf1 = min(cw, center_x + max(3, int(round(0.05 * torso_ref_px))))

    center_front_opening_score = 0.0
    if y_cf1 > y_cf0 + 6 and x_cf1 > x_cf0 and not crotch_detected:
        cf_strip = grad_x[y_cf0:y_cf1, x_cf0:x_cf1]
        cf_int = interior[y_cf0:y_cf1, x_cf0:x_cf1]
        if cf_int.any():
            row_max = np.max(np.where(cf_int, cf_strip, 0.0), axis=1)
            # Compare central edge strength against lateral interior background gradient
            lat_mask = interior[y_cf0:y_cf1, :].copy()
            lat_mask[:, x_cf0:x_cf1] = False
            lat_vals = grad_x[y_cf0:y_cf1, :][lat_mask]
            baseline = float(np.percentile(lat_vals, 75)) if lat_vals.size > 10 else 10.0
            edge_thresh = max(35.0, baseline * 2.2 + 15.0)
            strong_row_frac = float(np.mean(row_max > edge_thresh))
            # Also check mean central strength normalized to [0, 1]
            strength_norm = float(np.clip((float(np.mean(row_max)) - baseline) / 140.0, 0.0, 1.0))
            center_front_opening_score = round(float(np.clip(0.65 * strong_row_frac + 0.35 * strength_norm, 0.0, 1.0)), 4)

    # 7. Pleat vertical texture score in lower garment half
    pleat_texture_score = 0.0
    y_pl0 = int(round(0.40 * ch))
    y_pl1 = int(round(0.90 * ch))
    if y_pl1 > y_pl0 + 6:
        pl_int = interior[y_pl0:y_pl1, :]
        if pl_int.any():
            gx_pl = np.where(pl_int, grad_x[y_pl0:y_pl1, :], 0.0)
            col_energy = np.mean(gx_pl, axis=0)
            active_cols = np.where(pl_int.any(axis=0))[0]
            if active_cols.size >= 8:
                ce = col_energy[active_cols]
                peaks = int(np.sum((ce[1:-1] > ce[:-2]) & (ce[1:-1] > ce[2:]) & (ce[1:-1] > 18.0)))
                pleat_texture_score = round(float(np.clip(peaks / 8.0, 0.0, 1.0)), 4)

    # 8. Dominant interior RGB & hex color
    color_mask = interior if interior.sum() >= 20 else crop_mask
    fg_pixels = crop_rgb[color_mask]
    med_rgb = np.median(fg_pixels, axis=0)
    dom_rgb = (int(np.clip(round(med_rgb[0]), 0, 255)), int(np.clip(round(med_rgb[1]), 0, 255)), int(np.clip(round(med_rgb[2]), 0, 255)))
    color_hex = f"#{dom_rgb[0]:02x}{dom_rgb[1]:02x}{dom_rgb[2]:02x}"

    # 9. Category classification + flare index
    # Decide whether standalone skirt vs dress vs trousers vs top
    is_standalone_skirt = (
        not crotch_detected
        and not has_sleeves
        and neckline_depth_ratio < 0.028
        and top_to_hem_flare >= 1.22
        and aspect_ratio <= 2.35
    )

    if is_standalone_skirt:
        hem_to_waist_ratio = top_to_hem_flare
        waist_width_ratio = float(top_w / torso_ref_px)
    else:
        hem_to_waist_ratio = waist_to_hem_flare

    confidence = 0.78
    if crotch_detected:
        category = "trousers"
        confidence = min(0.96, 0.80 + 0.20 * inseam_ratio)
    elif is_standalone_skirt:
        category = "pleated_skirt" if (pleat_texture_score >= 0.30 or top_to_hem_flare >= 1.40) else "skirt"
        confidence = min(0.94, 0.76 + 0.15 * min(top_to_hem_flare - 1.0, 1.0))
    elif aspect_ratio >= 1.62 and hem_to_waist_ratio >= 1.20:
        category = "dress"
        confidence = min(0.94, 0.75 + 0.12 * min(hem_to_waist_ratio - 1.0, 1.0))
    elif center_front_opening_score >= 0.38 and (has_sleeves or aspect_ratio >= 1.15):
        category = "jacket"
        confidence = min(0.93, 0.74 + 0.20 * center_front_opening_score)
    elif has_sleeves:
        if neckline_type == "collar" and sleeve_length_class == "long" and aspect_ratio >= 1.25:
            category = "hoodie" if float(np.min(neck_center_band)) < y_shoulder - 0.06 * ch else "shirt"
            confidence = 0.82
        else:
            category = "tshirt"
            confidence = 0.86 if sleeve_length_class in ("short", "long") else 0.80
    elif aspect_ratio >= 1.75:
        category = "dress"
        confidence = 0.74
    else:
        category = "bodice"
        confidence = 0.76

    norm_profile = [round(float(w_i / torso_ref_px), 4) for w_i in center_widths]

    features = GarmentVisualFeatures(
        aspect_ratio=round(aspect_ratio, 4),
        shoulder_width_ratio=round(shoulder_width_ratio, 4),
        waist_width_ratio=round(waist_width_ratio, 4),
        hem_width_ratio=round(hem_width_ratio, 4),
        hem_to_waist_ratio=round(hem_to_waist_ratio, 4),
        sleeve_span_ratio=round(sleeve_span_ratio, 4),
        sleeve_length_class=sleeve_length_class,
        neckline_depth_ratio=round(neckline_depth_ratio, 4),
        neckline_type=neckline_type,
        crotch_split_detected=bool(crotch_detected),
        inseam_ratio=round(inseam_ratio, 4),
        center_front_opening_score=round(center_front_opening_score, 4),
        dominant_rgb=dom_rgb,
        color_hex=color_hex,
        garment_category=category,
        confidence=round(float(confidence), 4),
        analyzer_source="deterministic_cv",
        pleat_texture_score=round(pleat_texture_score, 4),
        width_profile=norm_profile,
    )
    target_grid = _normalize_mask_to_grid(crop_mask, size=128)
    return features, target_grid


def _fuse_vision_and_prompt(
    features: GarmentVisualFeatures,
    *,
    prompt: str,
    vision_hints: dict[str, Any] | None,
) -> tuple[GarmentVisualFeatures, dict[str, Any]]:
    """Merge optional multimodal vision LLM output and bilingual CN/EN prompt overrides into features."""
    f = copy.deepcopy(features)
    extra: dict[str, Any] = {
        "fabric": None,
        "add_zipper": False,
        "zipper_open_ratio": 0.0,
        "add_pleats": False,
        "pleat_count": 6,
        "fit_ease": "regular",
        "collar_style": None,
        "extra_length_cm": 0.0,
        "extra_flare_deg": 0.0,
    }

    # 1. Merge multimodal vision_analyzer hints if supplied
    if isinstance(vision_hints, dict) and vision_hints:
        f.analyzer_source = "vision_llm+cv"
        f.vision_hints = copy.deepcopy(vision_hints)

        v_cat = str(vision_hints.get("garment_category") or vision_hints.get("category") or "").strip().lower()
        cat_aliases = {
            "t-shirt": "tshirt",
            "t_shirt": "tshirt",
            "tee": "tshirt",
            "top": "tshirt",
            "sweater": "tshirt",
            "pullover": "tshirt",
            "blazer": "jacket",
            "coat": "jacket",
            "cardigan": "jacket",
            "pants": "trousers",
            "jeans": "trousers",
            "a_line_skirt": "skirt",
            "a-line skirt": "skirt",
            "a_line_dress": "dress",
            "gown": "dress",
            "blouse": "shirt",
        }
        v_cat = cat_aliases.get(v_cat, v_cat)
        if v_cat in VALID_CATEGORIES:
            f.garment_category = v_cat
            f.confidence = max(f.confidence, float(vision_hints.get("confidence", 0.90)))

        v_neck = str(vision_hints.get("neckline_type") or vision_hints.get("neckline") or "").strip().lower()
        neck_aliases = {"v-neck": "v_neck", "vneck": "v_neck", "round": "crew", "crewneck": "crew", "lapel": "collar", "hood": "collar"}
        v_neck = neck_aliases.get(v_neck, v_neck)
        if v_neck in VALID_NECKLINE_TYPES:
            f.neckline_type = v_neck

        v_sleeve = str(vision_hints.get("sleeve_length_class") or vision_hints.get("sleeve_length") or vision_hints.get("sleeves") or "").strip().lower()
        sleeve_aliases = {"3/4": "three_quarter", "none": "sleeveless", "no_sleeve": "sleeveless"}
        v_sleeve = sleeve_aliases.get(v_sleeve, v_sleeve)
        if v_sleeve in VALID_SLEEVE_CLASSES:
            f.sleeve_length_class = v_sleeve

        v_fabric = str(vision_hints.get("fabric") or "").strip().lower()
        if v_fabric in CANONICAL_FABRIC_PRESETS:
            extra["fabric"] = v_fabric

        if vision_hints.get("zipper") or vision_hints.get("has_zipper"):
            extra["add_zipper"] = True
            if "zipper_open_ratio" in vision_hints:
                extra["zipper_open_ratio"] = float(np.clip(float(vision_hints["zipper_open_ratio"]), 0.0, 1.0))

        if vision_hints.get("pleats") or vision_hints.get("has_pleats"):
            extra["add_pleats"] = True
            if "pleat_count" in vision_hints:
                extra["pleat_count"] = max(2, int(vision_hints["pleat_count"]))

        v_fit = str(vision_hints.get("fit") or vision_hints.get("ease") or "").strip().lower()
        if v_fit in ("oversized", "loose", "relaxed", "fitted", "slim", "tight"):
            extra["fit_ease"] = v_fit

        v_collar = str(vision_hints.get("collar_style") or "").strip().lower()
        if v_collar in ("lapel", "sailor", "shawl", "hood"):
            extra["collar_style"] = v_collar

    # 2. Fuse bilingual CN/EN prompt overrides (highest priority — explicit user intent)
    raw_prompt = str(prompt or "").strip()
    if raw_prompt:
        lower = raw_prompt.lower()
        overrides: dict[str, Any] = {}
        parsed = parse_nl_prompt(raw_prompt)

        # Category overrides from prompt
        if any(k in lower for k in ("百褶裙", "pleated skirt", "pleated midi skirt")):
            f.garment_category = "pleated_skirt"
            extra["add_pleats"] = True
            overrides["garment_category"] = "pleated_skirt"
        elif any(k in lower for k in ("a-line skirt", "a字裙", "半身裙", "半裙", "midi skirt", "mini skirt", "skirt")) and not any(
            k in lower for k in ("连衣裙", "dress")
        ):
            f.garment_category = "pleated_skirt" if ("pleat" in lower or "褶" in raw_prompt) else "skirt"
            overrides["garment_category"] = f.garment_category
        elif any(k in lower for k in ("连衣裙", "a-line dress", "dress", "gown")):
            f.garment_category = "dress"
            overrides["garment_category"] = "dress"
        elif any(k in lower for k in ("西裤", "长裤", "裤子", "trousers", "pants", "jeans")):
            f.garment_category = "trousers"
            overrides["garment_category"] = "trousers"
        elif any(k in lower for k in ("连帽卫衣", "卫衣", "hoodie")):
            f.garment_category = "hoodie"
            f.sleeve_length_class = "long"
            extra["collar_style"] = "hood"
            overrides["garment_category"] = "hoodie"
        elif any(k in lower for k in ("夹克", "西装", "外套", "jacket", "blazer")):
            f.garment_category = "jacket"
            overrides["garment_category"] = "jacket"
        elif any(k in lower for k in ("t恤", "t-shirt", "tshirt", "tee")):
            f.garment_category = "tshirt"
            overrides["garment_category"] = "tshirt"
        elif any(k in lower for k in ("衬衫", "shirt", "blouse")):
            f.garment_category = "shirt"
            overrides["garment_category"] = "shirt"

        # Neckline overrides
        if parsed.neckline_style in VALID_NECKLINE_TYPES:
            f.neckline_type = parsed.neckline_style
            overrides["neckline_type"] = parsed.neckline_style
        elif any(k in lower for k in ("翻领", "立领", "lapel", "collar")):
            f.neckline_type = "collar"
            overrides["neckline_type"] = "collar"

        # Sleeve overrides
        if any(k in lower for k in ("无袖", "sleeveless")):
            f.sleeve_length_class = "sleeveless"
            overrides["sleeve_length_class"] = "sleeveless"
        elif any(k in lower for k in ("短袖", "short sleeve", "short-sleeve")):
            f.sleeve_length_class = "short"
            overrides["sleeve_length_class"] = "short"
        elif any(k in lower for k in ("七分袖", "three-quarter", "3/4 sleeve")):
            f.sleeve_length_class = "three_quarter"
            overrides["sleeve_length_class"] = "three_quarter"
        elif any(k in lower for k in ("长袖", "long sleeve", "long-sleeve")):
            f.sleeve_length_class = "long"
            overrides["sleeve_length_class"] = "long"

        # Fit / flare / length cues
        if any(k in lower for k in ("宽松", "廓形", "oversized", "loose", "relaxed")):
            extra["fit_ease"] = "oversized"
            overrides["fit_ease"] = "oversized"
        elif any(k in lower for k in ("修身", "紧身", "fitted", "slim")):
            extra["fit_ease"] = "fitted"
            overrides["fit_ease"] = "fitted"

        if any(k in lower for k in ("a-line", "a字", "扩摆", "flared", "flare")):
            extra["extra_flare_deg"] = max(extra["extra_flare_deg"], 14.0)
            overrides["flare"] = True

        if any(k in lower for k in ("中长", "midi")):
            extra["extra_length_cm"] = 10.0
            overrides["length_style"] = "midi"
        elif any(k in lower for k in ("长款", "maxi")):
            extra["extra_length_cm"] = 18.0
            overrides["length_style"] = "maxi"
        elif any(k in lower for k in ("短款", "mini", "cropped")):
            extra["extra_length_cm"] = -8.0
            overrides["length_style"] = "short"

        if parsed.fabric:
            extra["fabric"] = parsed.fabric
            overrides["fabric"] = parsed.fabric

        for mop in parsed.md_ops:
            if mop.get("op") == "zipper":
                extra["add_zipper"] = True
                extra["zipper_open_ratio"] = float(mop.get("open_ratio", 0.0))
                overrides["zipper_open_ratio"] = extra["zipper_open_ratio"]

        for comp in parsed.components:
            if comp.get("component") == "pleats":
                extra["add_pleats"] = True
                extra["pleat_count"] = int(comp.get("pleat_count", 6))
                overrides["pleat_count"] = extra["pleat_count"]
            elif comp.get("component") == "collar":
                extra["collar_style"] = str(comp.get("style", "lapel"))
                overrides["collar_style"] = extra["collar_style"]

        f.prompt_overrides = overrides

    return f, extra


# ---------------------------------------------------------------------------
# Stage 3: 2D Pattern Projection & Iterative Silhouette IoU Refinement
# ---------------------------------------------------------------------------


def _rotate_translate_poly(
    pts: np.ndarray,
    pivot: tuple[float, float],
    angle_deg: float,
    target_xy: tuple[float, float],
) -> np.ndarray:
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    shifted = pts - np.array([[pivot[0], pivot[1]]], dtype=np.float64)
    rot = np.empty_like(shifted)
    rot[:, 0] = c * shifted[:, 0] - s * shifted[:, 1]
    rot[:, 1] = s * shifted[:, 0] + c * shifted[:, 1]
    return rot + np.array([[target_xy[0], target_xy[1]]], dtype=np.float64)


def _extract_front_assembly_polygons(project: GarmentProject, sleeve_angle_deg: float = 38.0) -> list[np.ndarray]:
    """Assemble front-view 2D pattern polygons in a unified metric flat-lay coordinate frame (meters)."""
    panels = project.spec.get("panels") or []
    by_id = {str(p["id"]): p for p in panels}
    polys: list[np.ndarray] = []

    # 1. Trousers: juxtapose left & right front legs around x=0 at crotch seam
    if "trouser_front_left" in by_id and "trouser_front_right" in by_id:
        pl = np.asarray(by_id["trouser_front_left"]["outer_loop"], dtype=np.float64)
        pr = np.asarray(by_id["trouser_front_right"]["outer_loop"], dtype=np.float64)
        # Ensure left panel lies on x <= 0 and right panel lies on x >= 0 touching at crotch
        pl_shift = pl.copy()
        pr_shift = pr.copy()
        if float(pl_shift[:, 0].max()) > 0.02 or float(pr_shift[:, 0].min()) < -0.02:
            # Align inner crotch edges near x=0 with small realistic crotch overlap
            pl_shift[:, 0] -= float(pl_shift[:, 0].max()) - 0.005
            pr_shift[:, 0] -= float(pr_shift[:, 0].min()) + 0.005
        polys.append(pl_shift)
        polys.append(pr_shift)
        return polys

    # 2. Bodice / Jacket front (either intact or split into *_left / *_right for zipper)
    bodice_front_polys: list[np.ndarray] = []
    for pid, p in by_id.items():
        pl = pid.lower()
        if any(k in pl for k in ("bodice_front", "jacket_front", "shirt_front")) and "pocket" not in pl and "lining" not in pl:
            pts = np.asarray(p["outer_loop"], dtype=np.float64)
            if pts.ndim == 2 and pts.shape[0] >= 3:
                bodice_front_polys.append(pts)

    bodice_y_min = 0.0
    bodice_y_max = 0.42
    bodice_x_min = -0.20
    bodice_x_max = 0.20
    if bodice_front_polys:
        all_b = np.vstack(bodice_front_polys)
        bodice_x_min = float(all_b[:, 0].min())
        bodice_x_max = float(all_b[:, 0].max())
        bodice_y_min = float(all_b[:, 1].min())
        bodice_y_max = float(all_b[:, 1].max())
        polys.extend(bodice_front_polys)

    # 3. Skirt front (if dress, stack directly below bodice waist; if standalone skirt, place directly)
    skirt_p = by_id.get("skirt_front")
    if skirt_p is not None:
        sk = np.asarray(skirt_p["outer_loop"], dtype=np.float64)
        if bodice_front_polys:
            sk_y_max = float(sk[:, 1].max())
            sk = sk.copy()
            sk[:, 1] += bodice_y_min - sk_y_max
        polys.append(sk)

    # 4. Sleeves attached to front bodice armhole shoulders
    if bodice_front_polys:
        sh_y = bodice_y_min + 0.86 * (bodice_y_max - bodice_y_min)
        left_sleeve_p = by_id.get("sleeve_left") or by_id.get("jacket_top_sleeve_left")
        right_sleeve_p = by_id.get("sleeve_right") or by_id.get("jacket_top_sleeve_right")

        if left_sleeve_p is not None:
            sl = np.asarray(left_sleeve_p["outer_loop"], dtype=np.float64)
            cap_x = 0.5 * (float(sl[:, 0].min()) + float(sl[:, 0].max()))
            cap_y = float(sl[:, 1].max())
            # Project sleeve width slightly slimmer (half-circumference flat-lay width ~ 0.58x)
            sl_flat = sl.copy()
            sl_flat[:, 0] = cap_x + 0.58 * (sl_flat[:, 0] - cap_x)
            sl_placed = _rotate_translate_poly(
                sl_flat,
                pivot=(cap_x, cap_y),
                angle_deg=-abs(sleeve_angle_deg),
                target_xy=(bodice_x_min + 0.02, sh_y),
            )
            polys.append(sl_placed)

        if right_sleeve_p is not None:
            sr = np.asarray(right_sleeve_p["outer_loop"], dtype=np.float64)
            cap_x = 0.5 * (float(sr[:, 0].min()) + float(sr[:, 0].max()))
            cap_y = float(sr[:, 1].max())
            sr_flat = sr.copy()
            sr_flat[:, 0] = cap_x + 0.58 * (sr_flat[:, 0] - cap_x)
            sr_placed = _rotate_translate_poly(
                sr_flat,
                pivot=(cap_x, cap_y),
                angle_deg=+abs(sleeve_angle_deg),
                target_xy=(bodice_x_max - 0.02, sh_y),
            )
            polys.append(sr_placed)

    if not polys and panels:
        for p in panels[:2]:
            pts = np.asarray(p.get("outer_loop", []), dtype=np.float64)
            if pts.ndim == 2 and pts.shape[0] >= 3:
                polys.append(pts)
    return polys


def project_front_pattern_mask(
    project: GarmentProject,
    size: int = 128,
    sleeve_angle_deg: float = 38.0,
) -> np.ndarray:
    """Rasterize the front 2D pattern assembly onto a normalized aspect-preserving `size x size` binary mask."""
    polys = _extract_front_assembly_polygons(project, sleeve_angle_deg=sleeve_angle_deg)
    if not polys:
        return np.zeros((size, size), dtype=bool)

    all_pts = np.vstack(polys)
    x_min, x_max = float(all_pts[:, 0].min()), float(all_pts[:, 0].max())
    y_min, y_max = float(all_pts[:, 1].min()), float(all_pts[:, 1].max())
    span_x = max(x_max - x_min, 1e-4)
    span_y = max(y_max - y_min, 1e-4)

    max_h = float(round(size * 0.8125))
    max_w = float(round(size * 0.90625))
    scale = min(max_h / span_y, max_w / span_x)
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)

    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    for poly in polys:
        px = (poly[:, 0] - cx) * scale + 0.5 * size
        # Flip Y so top of garment (max y in meters) maps to top of image (small row index)
        py = (cy - poly[:, 1]) * scale + 0.5 * size
        coords = [(float(x), float(y)) for x, y in zip(px, py)]
        if len(coords) >= 3:
            draw.polygon(coords, fill=255)
    return np.asarray(img, dtype=np.uint8) > 127


def compute_silhouette_metrics(
    target_mask: np.ndarray,
    pred_mask: np.ndarray,
) -> dict[str, float]:
    """Compute Silhouette IoU, normalized width-profile MAE, and key proportion errors."""
    inter = int(np.logical_and(target_mask, pred_mask).sum())
    union = int(np.logical_or(target_mask, pred_mask).sum())
    iou = float(inter) / float(max(union, 1))

    def _mask_profile(m: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        ys, xs = np.where(m)
        if ys.size == 0:
            return np.zeros(32, dtype=np.float64), 1.0, 0.0, 0.0
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        sub = m[y0:y1, x0:x1]
        sh, sw = sub.shape
        rows = np.linspace(0, max(sh - 1, 0), 32)
        prof = np.zeros(32, dtype=np.float64)
        for i, rf in enumerate(rows):
            r = int(round(rf))
            cols = np.where(sub[r])[0]
            prof[i] = float(cols[-1] - cols[0] + 1) / float(max(sh, 1)) if cols.size > 0 else 0.0
        aspect = float(sh) / float(max(sw, 1))
        waist_v = float(np.median(prof[12:18]))
        hem_v = float(np.median(prof[27:31]))
        return prof, aspect, waist_v, hem_v

    p_tgt, asp_tgt, w_tgt, h_tgt = _mask_profile(target_mask)
    p_prd, asp_prd, w_prd, h_prd = _mask_profile(pred_mask)
    mae = float(np.mean(np.abs(p_tgt - p_prd)))

    return {
        "iou": round(iou, 4),
        "width_profile_mae": round(mae, 4),
        "waist_err": round(float(w_prd - w_tgt), 4),
        "hem_err": round(float(h_prd - h_tgt), 4),
        "aspect_err": round(float(asp_prd - asp_tgt), 4),
    }


def _apply_neckline_shaping(project: GarmentProject, neckline_type: str) -> bool:
    """Safely carve V-neck or scoop depth on front bodice panel's `neckline` edge without self-intersection."""
    if neckline_type not in ("v_neck", "scoop"):
        return False
    front = None
    for p in project.spec.get("panels", []):
        pid = str(p.get("id", "")).lower()
        if any(k in pid for k in ("bodice_front", "jacket_front", "shirt_front")) and "pocket" not in pid:
            front = p
            break
    if front is None:
        return False

    neck_edge = None
    for e in front.get("named_edges", []):
        if str(e.get("name", "")).lower() == "neckline":
            neck_edge = e
            break
    if neck_edge is None:
        return False

    loop = front.get("outer_loop") or []
    n = len(loop)
    if n < 6:
        return False

    i0 = int(neck_edge.get("start_idx", 0))
    i1 = int(neck_edge.get("end_idx", 0))
    # Walk vertex indices along neckline edge
    idxs: list[int] = [i0]
    cur = i0
    for _ in range(n):
        if cur == i1:
            break
        cur = (cur + 1) % n
        idxs.append(cur)
    if len(idxs) < 3:
        return False

    ys = [float(pt[1]) for pt in loop]
    h_panel = max(ys) - min(ys)
    drop_m = (0.065 if neckline_type == "v_neck" else 0.045) * max(h_panel, 0.35)
    interior_idxs = idxs[1:-1]
    m = len(interior_idxs)
    for k, vidx in enumerate(interior_idxs):
        t = (k + 1) / float(m + 1)
        if neckline_type == "v_neck":
            weight = 1.0 - abs(2.0 * t - 1.0)  # triangular V profile
        else:
            weight = math.sin(math.pi * t)  # smooth scoop U profile
        loop[vidx][1] = round(float(loop[vidx][1]) - drop_m * weight, 6)

    project.last_drape = None
    project.history.push(project.spec, label=f"Reshape front neckline to {neckline_type}", command_kind="edit_panel")
    return True


def _apply_panel_color_metadata(project: GarmentProject, color_hex: str) -> None:
    """Attach dominant RGB hex color metadata to panels for 3D visualization."""
    for panel in project.spec.get("panels", []):
        panel.setdefault("visual", {})["color_hex"] = color_hex
    project.metadata["dominant_color_hex"] = color_hex


def _select_sleeve_angle(target_mask: np.ndarray, project: GarmentProject) -> float:
    """Choose the flat-lay sleeve projection angle that best aligns with the input silhouette."""
    best_angle = 38.0
    best_iou = -1.0
    for ang in (22.0, 34.0, 48.0, 62.0):
        pred = project_front_pattern_mask(project, size=128, sleeve_angle_deg=ang)
        score = compute_silhouette_metrics(target_mask, pred)["iou"]
        if score > best_iou:
            best_iou = score
            best_angle = ang
    return best_angle


def _build_initial_project(
    features: GarmentVisualFeatures,
    extra: dict[str, Any],
    *,
    prompt: str,
    size: str | None,
    profile: str | None,
    fabric: str | None,
    target_project: GarmentProject | None,
    bus: CommandBus,
) -> tuple[GarmentProject, str, list[dict[str, Any]]]:
    """Synthesize initial parametric `GarmentProject` from visual features + prompt cues via `CommandBus`."""
    cat = features.garment_category
    template_map = {
        "trousers": "trousers",
        "skirt": "pleated_skirt",
        "pleated_skirt": "pleated_skirt",
        "dress": "a_line_dress",
        "jacket": "tailored_jacket",
        "tshirt": "bodice_shirt",
        "hoodie": "bodice_shirt",
        "shirt": "bodice_shirt",
        "bodice": "bodice_shirt",
    }
    template = template_map.get(cat, "bodice_shirt")

    default_fabric_map = {
        "trousers": "wool_melton",
        "skirt": "cotton_twill",
        "pleated_skirt": "silk_satin",
        "dress": "silk_satin",
        "jacket": "wool_melton",
        "tshirt": "jersey_knit",
        "hoodie": "jersey_knit",
        "shirt": "cotton_poplin",
        "bodice": "cotton_poplin",
    }
    chosen_fabric = fabric or extra.get("fabric") or default_fabric_map.get(cat, "cotton_poplin")
    if chosen_fabric not in CANONICAL_FABRIC_PRESETS:
        chosen_fabric = "cotton_poplin"

    resolved_profile = profile if (profile and profile in DRAFTING_PROFILES) else (
        target_project.profile if target_project is not None else "womens_bunka"
    )
    resolved_size = str(size or "M")

    project = target_project if target_project is not None else GarmentProject.from_template(
        template,
        profile=resolved_profile,
        size=resolved_size,
        fabric=chosen_fabric,
    )

    executed: list[dict[str, Any]] = []

    def _run(cmd: dict[str, Any]) -> None:
        res = bus.execute(project, cmd)
        executed.append({"command": res.command, "stage": res.stage, "summary": res.summary, "ok": res.ok})

    # Always build through CommandBus when reusing an existing project (or ensure requested template/fabric)
    if target_project is not None:
        _run(
            {
                "type": "create_garment",
                "template": template,
                "profile": resolved_profile,
                "size": resolved_size,
                "fabric": chosen_fabric,
            }
        )
    else:
        executed.append(
            {
                "command": "create_garment",
                "stage": 2,
                "summary": f"Created '{template}' ({resolved_profile}, size={resolved_size}, fabric={chosen_fabric})",
                "ok": True,
            }
        )

    # Add sleeves for tops if visual features detected sleeves and template is bodice_shirt
    if template == "bodice_shirt" and features.sleeve_length_class != "sleeveless":
        for side in ("left", "right"):
            _run(
                {
                    "type": "add_component",
                    "component": "sleeve",
                    "style": "set_in",
                    "side": side,
                    "target_panel": "bodice_front",
                    "fabric": chosen_fabric,
                }
            )
        # Adjust sleeve length according to short / three_quarter / long
        if features.sleeve_length_class == "short":
            _run({"type": "adjust_fit", "sleeve_delta_cm": -28.0})
        elif features.sleeve_length_class == "three_quarter":
            _run({"type": "adjust_fit", "sleeve_delta_cm": -12.0})

    # Add collar/hood if requested or hoodie detected
    collar_style = extra.get("collar_style")
    if collar_style is None and cat == "hoodie":
        collar_style = "hood"
    elif collar_style is None and cat == "shirt" and features.neckline_type == "collar":
        collar_style = "lapel"
    if collar_style and template == "bodice_shirt":
        _run(
            {
                "type": "add_component",
                "component": "collar",
                "style": collar_style,
                "target_panel": "bodice_front",
                "auto_sew": True,
                "fabric": chosen_fabric,
            }
        )

    # Fit ease & prompt length cues
    fit_cmd: dict[str, Any] = {"type": "adjust_fit"}
    if extra.get("fit_ease") == "oversized":
        fit_cmd["bust_delta_cm"] = 6.0
        fit_cmd["waist_delta_cm"] = 6.0
    elif extra.get("fit_ease") == "fitted":
        fit_cmd["waist_delta_cm"] = -2.5
    if abs(float(extra.get("extra_length_cm", 0.0))) > 0.1:
        fit_cmd["length_delta_cm"] = float(extra["extra_length_cm"])
    if len(fit_cmd) > 1:
        _run(fit_cmd)

    # Add pleats for pleated skirts or explicit prompt cue
    if (cat == "pleated_skirt" or extra.get("add_pleats")) and "skirt_front" in project.panel_ids():
        _run(
            {
                "type": "add_component",
                "component": "pleats",
                "target_panel": "skirt_front",
                "pleat_type": "box",
                "pleat_count": int(extra.get("pleat_count", 6)),
                "add_to_existing": True,
            }
        )

    # Apply initial A-line hem flare if high flare index detected or explicitly requested
    if (features.hem_to_waist_ratio >= 1.30 or float(extra.get("extra_flare_deg", 0.0)) > 0.0) and "skirt_front" in project.panel_ids():
        flare_deg = max(float(extra.get("extra_flare_deg", 0.0)), min(20.0, (features.hem_to_waist_ratio - 1.15) * 24.0))
        if flare_deg >= 6.0:
            for sk_pid in ("skirt_front", "skirt_back"):
                if sk_pid in project.panel_ids():
                    p_obj = project.get_panel(sk_pid)
                    pts = p_obj.get("outer_loop", [])
                    xs = [float(pt[0]) for pt in pts]
                    ys = [float(pt[1]) for pt in pts]
                    hinge = [round(0.5 * (min(xs) + max(xs)), 5), round(max(ys), 5)]
                    _run(
                        {
                            "type": "edit_panel",
                            "panel_id": sk_pid,
                            "op": "slash_and_spread",
                            "args": {
                                "slash_edge_name": "hem",
                                "slash_u": 0.5,
                                "hinge_xy": hinge,
                                "amount": round(flare_deg, 2),
                                "mode": "pivot_angle_deg",
                            },
                        }
                    )

    # Reshape front neckline if V-neck / scoop detected or requested
    if features.neckline_type in ("v_neck", "scoop"):
        if _apply_neckline_shaping(project, features.neckline_type):
            executed.append(
                {
                    "command": "reshape_neckline",
                    "stage": 3,
                    "summary": f"Reshaped front neckline to '{features.neckline_type}'",
                    "ok": True,
                }
            )

    # Apply center-front zipper if detected (high opening score on non-jacket or explicit zipper request)
    if extra.get("add_zipper"):
        zip_prompt = prompt if ("拉链" in prompt or "zipper" in prompt.lower()) else f"add zipper open {int(round(float(extra.get('zipper_open_ratio', 0.0)) * 100))}%"
        zip_intent = parse_nl_prompt(zip_prompt, context={"panel_ids": project.panel_ids()})
        # Keep only zipper MD ops so we don't re-create template
        zip_intent.template = None
        zip_intent.md_ops = [m for m in zip_intent.md_ops if m.get("op") == "zipper"]
        if not zip_intent.md_ops:
            zip_intent.md_ops = [
                {
                    "op": "zipper",
                    "action": "add",
                    "location": "center_front",
                    "open_ratio": float(extra.get("zipper_open_ratio", 0.0)),
                    "target_landmark": "bodice_front",
                }
            ]
        zip_intent.components = []
        zip_intent.fit_adjustments = {}
        zip_intent.run_drape = False
        zip_intent.run_diagnostics = False
        zip_intent.export_formats = []
        zip_intent.export_3d_assets = []
        zip_intent.grade_sizes = []
        zip_plan = compile_intent(zip_intent, project=project)
        for zcmd in zip_plan.commands:
            _run(zcmd)

    # Apply remaining non-template prompt edits (measurements, notches, seam allowance, additional MD ops)
    if prompt:
        p_intent = parse_nl_prompt(prompt, context={"panel_ids": project.panel_ids()})
        p_intent.template = None
        p_intent.profile = None
        p_intent.size_code = None
        p_intent.run_drape = False
        p_intent.run_diagnostics = False
        p_intent.fabric = None
        p_intent.neckline_style = None
        # Filter out ops already handled above (zipper, pleats, collar)
        p_intent.md_ops = [m for m in p_intent.md_ops if m.get("op") != "zipper"]
        p_intent.components = [c for c in p_intent.components if c.get("component") not in ("pleats", "collar", "sleeve")]
        p_plan = compile_intent(p_intent, project=project)
        for pcmd in p_plan.commands:
            _run(pcmd)

    _apply_panel_color_metadata(project, features.color_hex)
    return project, template, executed


def _run_silhouette_refinement(
    project: GarmentProject,
    target_mask: np.ndarray,
    features: GarmentVisualFeatures,
    bus: CommandBus,
    max_iters: int = 4,
) -> tuple[float, float, dict[str, float], list[dict[str, Any]]]:
    """Iteratively refine pattern proportions via `CommandBus` to maximize 2D-projection Silhouette IoU."""
    has_sleeves = any("sleeve" in pid.lower() for pid in project.panel_ids())
    sleeve_angle = _select_sleeve_angle(target_mask, project) if has_sleeves else 38.0

    pred0 = project_front_pattern_mask(project, size=128, sleeve_angle_deg=sleeve_angle)
    m0 = compute_silhouette_metrics(target_mask, pred0)
    initial_iou = float(m0["iou"])
    best_iou = initial_iou
    best_metrics = dict(m0)
    steps: list[dict[str, Any]] = []

    is_skirt_like = features.garment_category in ("skirt", "pleated_skirt", "dress")
    is_trousers = features.garment_category == "trousers"

    for it in range(1, max(1, int(max_iters)) + 1):
        # Propose physically grounded candidate edits driven by current silhouette residuals
        aspect_err = float(best_metrics["aspect_err"])  # pred_aspect - tgt_aspect
        waist_err = float(best_metrics["waist_err"])    # pred_waist - tgt_waist
        hem_err = float(best_metrics["hem_err"])        # pred_hem - tgt_hem

        candidates: list[tuple[str, list[dict[str, Any]]]] = []

        # Candidate 1: Combined length + girth proportional correction
        # Positive aspect_err means predicted pattern is TOO TALL/NARROW relative to target -> shorten or widen
        # Negative aspect_err means predicted pattern is TOO SHORT/WIDE relative to target -> lengthen or narrow
        length_delta = float(np.clip(-aspect_err * 18.0, -14.0, 18.0))
        width_scale_cm = float(np.clip(-waist_err * 32.0, -10.0, 12.0))
        hem_hip_cm = float(np.clip(-hem_err * 32.0, -10.0, 14.0))

        fit_a: dict[str, Any] = {"type": "adjust_fit"}
        if abs(length_delta) >= 1.0:
            fit_a["length_delta_cm"] = round(length_delta, 2)
        if is_trousers:
            if abs(width_scale_cm) >= 0.8:
                fit_a["waist_delta_cm"] = round(width_scale_cm, 2)
            if abs(hem_hip_cm) >= 0.8:
                fit_a["hip_delta_cm"] = round(hem_hip_cm, 2)
        elif is_skirt_like:
            if abs(width_scale_cm) >= 0.8:
                fit_a["waist_delta_cm"] = round(width_scale_cm, 2)
            if abs(hem_hip_cm) >= 0.8:
                fit_a["hip_delta_cm"] = round(hem_hip_cm, 2)
        else:
            if abs(width_scale_cm) >= 0.8:
                fit_a["bust_delta_cm"] = round(width_scale_cm, 2)
                fit_a["waist_delta_cm"] = round(width_scale_cm * 0.85, 2)
        if len(fit_a) > 1:
            candidates.append(("proportional_fit_correction", [fit_a]))

        # Candidate 2: Pure length step (handles aspect mismatch cleanly)
        if abs(aspect_err) >= 0.04:
            len_step = float(np.clip(-aspect_err * 22.0 / it, -12.0, 16.0))
            if abs(len_step) >= 1.0:
                candidates.append(("length_step", [{"type": "adjust_fit", "length_delta_cm": round(len_step, 2)}]))

        # Candidate 3: Pure width / ease step
        if abs(waist_err) >= 0.02 or abs(hem_err) >= 0.02:
            w_step = float(np.clip(-0.5 * (waist_err + hem_err) * 36.0 / it, -8.0, 10.0))
            if abs(w_step) >= 0.8:
                fit_w: dict[str, Any] = {"type": "adjust_fit"}
                if is_trousers or is_skirt_like:
                    fit_w["hip_delta_cm"] = round(w_step, 2)
                    fit_w["waist_delta_cm"] = round(w_step * 0.6, 2)
                else:
                    fit_w["bust_delta_cm"] = round(w_step, 2)
                    fit_w["waist_delta_cm"] = round(w_step, 2)
                candidates.append(("width_step", [fit_w]))

        # Candidate 4: Hem flare via slash_and_spread when skirt/dress hem is narrower than target
        if is_skirt_like and hem_err < -0.025 and "skirt_front" in project.panel_ids():
            spread_deg = round(float(np.clip(-hem_err * 90.0, 6.0, 18.0)), 2)
            spread_cmds: list[dict[str, Any]] = []
            for sk_pid in ("skirt_front", "skirt_back"):
                if sk_pid in project.panel_ids():
                    p_obj = project.get_panel(sk_pid)
                    pts = p_obj.get("outer_loop", [])
                    xs = [float(pt[0]) for pt in pts]
                    ys = [float(pt[1]) for pt in pts]
                    hinge = [round(0.5 * (min(xs) + max(xs)), 5), round(max(ys), 5)]
                    spread_cmds.append(
                        {
                            "type": "edit_panel",
                            "panel_id": sk_pid,
                            "op": "slash_and_spread",
                            "args": {
                                "slash_edge_name": "hem",
                                "slash_u": 0.5,
                                "hinge_xy": hinge,
                                "amount": spread_deg,
                                "mode": "pivot_angle_deg",
                            },
                        }
                    )
            if spread_cmds:
                candidates.append((f"hem_flare_{spread_deg}deg", spread_cmds))

        # Candidate 5: Sleeve length fine-tune for sleeved tops
        if has_sleeves and it <= 2:
            for sdelta in (-6.0, 6.0):
                candidates.append((f"sleeve_tune_{sdelta:+.0f}cm", [{"type": "adjust_fit", "sleeve_delta_cm": sdelta}]))

        if not candidates:
            break

        # Evaluate each candidate via history-safe checkpoint & rollback, keeping the best strict improvement
        best_cand_name: str | None = None
        best_cand_cmds: list[dict[str, Any]] | None = None
        best_cand_metrics: dict[str, float] | None = None
        best_cand_iou = best_iou

        checkpoint_idx = project.history.cursor
        for cname, ccmds in candidates:
            try:
                for cmd in ccmds:
                    bus.execute(project, cmd)
                pred_c = project_front_pattern_mask(project, size=128, sleeve_angle_deg=sleeve_angle)
                mc = compute_silhouette_metrics(target_mask, pred_c)
                if mc["iou"] > best_cand_iou + 1e-4:
                    best_cand_iou = mc["iou"]
                    best_cand_name = cname
                    best_cand_cmds = ccmds
                    best_cand_metrics = mc
            except Exception:
                pass
            finally:
                if project.history.cursor > checkpoint_idx:
                    bus.execute(project, {"type": "rollback", "index": checkpoint_idx})

        if best_cand_cmds is not None and best_cand_metrics is not None and best_cand_name is not None:
            iou_before = best_iou
            for cmd in best_cand_cmds:
                bus.execute(project, cmd)
            best_iou = float(best_cand_metrics["iou"])
            best_metrics = dict(best_cand_metrics)
            steps.append(
                {
                    "iteration": it,
                    "action": best_cand_name,
                    "iou_before": round(iou_before, 4),
                    "iou_after": round(best_iou, 4),
                    "iou_gain": round(best_iou - iou_before, 4),
                    "accepted": True,
                }
            )
        else:
            steps.append(
                {
                    "iteration": it,
                    "action": "converged_no_higher_iou_candidate",
                    "iou_before": round(best_iou, 4),
                    "iou_after": round(best_iou, 4),
                    "iou_gain": 0.0,
                    "accepted": False,
                }
            )
            break

    return initial_iou, best_iou, best_metrics, steps


# ---------------------------------------------------------------------------
# Stage 4: End-to-End Rust 3D Drape & QA
# ---------------------------------------------------------------------------


def _run_drape_qa(
    project: GarmentProject,
    template_used: str | None,
    bus: CommandBus,
) -> dict[str, Any]:
    """Run Rust 3D physics drape simulation through `CommandBus` and return QA metrics."""
    pd_map = {
        "a_line_dress": 30.0,
        "pleated_skirt": 35.0,
        "trousers": 30.0,
        "tailored_jacket": 40.0,
        "bodice_shirt": 40.0,
    }
    pd_mm = pd_map.get(template_used or "", 38.0)
    steps = 10 if template_used in ("a_line_dress", "pleated_skirt", "trousers") else 8
    res = bus.execute(
        project,
        {
            "type": "simulate_drape",
            "steps": steps,
            "substeps": 4,
            "particle_distance_mm": pd_mm,
        },
    )
    diag = (res.data or {}).get("diagnostics") or {}
    return {
        "ok": bool(res.ok),
        "particle_distance_mm": pd_mm,
        "steps": steps,
        "substeps": 4,
        "max_penetration_mm": float(diag.get("max_penetration_mm", 0.0)),
        "penetrating_verts": int(diag.get("penetrating_verts", 0)),
        "max_seam_gap_mm": float(diag.get("max_seam_gap_mm", 0.0)),
        "layer_inversions": int(diag.get("layer_inversions", 0)),
        "max_strain_pct": float(diag.get("max_strain_pct", 0.0)),
        "solve_time_ms": float(diag.get("solve_time_ms", 0.0)),
    }


# ---------------------------------------------------------------------------
# Main Engine Class & Convenience Entrypoint
# ---------------------------------------------------------------------------


class ImageToPatternEngine:
    """Deep Dual-Mode Image-to-Pattern Reconstruction Engine (Mode A `pattern_sheet` + Mode B `garment_photo`)."""

    def detect_mode(self, image_source: Any) -> tuple[str, str, dict[str, Any]]:
        """Inspect an image and route between `pattern_sheet` and `garment_photo`."""
        img_rgba, _ = load_image_source(image_source)
        return detect_image_mode(img_rgba)

    def extract_visual_features(
        self,
        image_source: Any,
        *,
        prompt: str = "",
        vision_analyzer: Callable[[Image.Image, str], dict[str, Any]] | None = None,
    ) -> tuple[GarmentVisualFeatures, np.ndarray]:
        """Extract `GarmentVisualFeatures` and normalized 128x128 silhouette mask."""
        img_rgba, _ = load_image_source(image_source)
        cv_feats, target_grid = extract_visual_features_cv(img_rgba)
        vision_hints: dict[str, Any] | None = None
        if vision_analyzer is not None:
            raw_hints = vision_analyzer(img_rgba.convert("RGB"), str(prompt or ""))
            if isinstance(raw_hints, dict):
                vision_hints = raw_hints
        fused, _ = _fuse_vision_and_prompt(cv_feats, prompt=prompt, vision_hints=vision_hints)
        return fused, target_grid

    def reconstruct(
        self,
        image_source: Any,
        *,
        mode: str = "auto",
        prompt: str = "",
        size: str | None = None,
        profile: str | None = None,
        fabric: str | None = None,
        auto_drape: bool = True,
        refine_silhouette: bool = True,
        max_refinement_iters: int = 4,
        calibration_square_cm: float = 10.0,
        vision_analyzer: Callable[[Image.Image, str], dict[str, Any]] | None = None,
        target_project: GarmentProject | None = None,
        bus: CommandBus | None = None,
    ) -> ImageToPatternResult:
        """Reconstruct an editable, draped 2D sewing pattern `GarmentProject` from an image."""
        req_mode = str(mode or "auto").strip().lower()
        if req_mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Expected one of {VALID_MODES}.")

        cbus = bus if bus is not None else CommandBus()
        img_rgba, raw_bytes = load_image_source(image_source)

        if req_mode == "auto":
            detected_mode, routing_reason, _ = detect_image_mode(img_rgba)
        else:
            detected_mode = req_mode
            routing_reason = f"explicit_mode_{req_mode}"

        # --------------------------------------------------------------
        # Mode A: 2D Paper Pattern Sheet -> Layer L2 ingest_raw_pattern
        # --------------------------------------------------------------
        if detected_mode == "pattern_sheet":
            chosen_fabric = fabric if (fabric in CANONICAL_FABRIC_PRESETS) else "cotton_poplin"
            ingest_res = _ingest_raw_pattern_l2(
                raw_bytes,
                fmt="raster",
                auto_sew=True,
                calibration_square_cm=float(calibration_square_cm),
                fabric=chosen_fabric,
            )
            heal_dict = ingest_res.heal_report.to_dict() if hasattr(ingest_res.heal_report, "to_dict") else copy.deepcopy(ingest_res.heal_report)

            ingested_spec = copy.deepcopy(ingest_res.spec)
            ingested_profile = str(profile or ingested_spec.get("profile") or "womens_bunka")
            ingested_spec.setdefault("profile", ingested_profile)
            ingested_spec.setdefault("size", str(size or "M"))
            fabrics_map = dict(ingested_spec.get("fabrics") or {})
            if chosen_fabric not in fabrics_map:
                fabrics_map[chosen_fabric] = copy.deepcopy(cbus.fabrics.get(chosen_fabric))
            ingested_spec["fabrics"] = fabrics_map

            if target_project is not None:
                if not ingested_spec.get("avatar") and target_project.spec.get("avatar"):
                    ingested_spec["avatar"] = copy.deepcopy(target_project.spec["avatar"])
                target_project.spec = ingested_spec
                target_project.profile = ingested_profile
                target_project.last_drape = None
                target_project.active_stage = 2
                target_project.metadata["image_to_pattern_mode"] = "pattern_sheet"
                target_project.history.push(
                    target_project.spec,
                    label=f"Image-to-pattern (pattern_sheet): {len(target_project.panel_ids())} panels",
                    command_kind="ingest_raw_pattern",
                )
                project = target_project
            else:
                project = GarmentProject(
                    spec=ingested_spec,
                    profile=ingested_profile,
                    active_stage=2,
                    initial_label=f"Image-to-pattern (pattern_sheet): {ingest_res.panel_count} panels",
                )
                project.metadata["image_to_pattern_mode"] = "pattern_sheet"

            executed: list[dict[str, Any]] = [
                {
                    "command": "ingest_raw_pattern",
                    "stage": 2,
                    "summary": (
                        f"Ingested 2D pattern sheet: {len(project.panel_ids())} panels, "
                        f"{len(project.spec.get('seams', []))} auto-sewn seams"
                    ),
                    "ok": True,
                }
            ]
            warnings = list(ingest_res.warnings)

            drape_qa: dict[str, Any] | None = None
            if auto_drape and project.panel_ids():
                try:
                    drape_qa = _run_drape_qa(project, None, cbus)
                    executed.append(
                        {
                            "command": "simulate_drape",
                            "stage": 5,
                            "summary": f"Draped ingested sheet (max_pen={drape_qa['max_penetration_mm']:.2f}mm)",
                            "ok": bool(drape_qa["ok"]),
                        }
                    )
                except Exception as exc:
                    warnings.append(f"Auto-drape on raw pattern sheet skipped: {exc}")

            return ImageToPatternResult(
                ok=True,
                requested_mode=req_mode,
                detected_mode="pattern_sheet",
                routing_reason=routing_reason,
                project=project,
                visual_features=None,
                template_used=None,
                heal_report=heal_dict,
                initial_iou=None,
                refined_iou=None,
                iou_delta=None,
                width_profile_mae=None,
                profile_errors={},
                refinement_steps=[],
                drape_qa=drape_qa,
                commands_executed=executed,
                warnings=warnings,
            )

        # --------------------------------------------------------------
        # Mode B: Fashion Photo / Technical Flat Silhouette
        # --------------------------------------------------------------
        cv_feats, target_grid = extract_visual_features_cv(img_rgba)
        vision_hints: dict[str, Any] | None = None
        if vision_analyzer is not None:
            raw_hints = vision_analyzer(img_rgba.convert("RGB"), str(prompt or ""))
            if isinstance(raw_hints, dict):
                vision_hints = raw_hints

        features, extra = _fuse_vision_and_prompt(cv_feats, prompt=prompt, vision_hints=vision_hints)

        project, template_used, executed = _build_initial_project(
            features,
            extra,
            prompt=prompt,
            size=size,
            profile=profile,
            fabric=fabric,
            target_project=target_project,
            bus=cbus,
        )
        project.metadata["image_to_pattern_mode"] = "garment_photo"
        project.metadata["garment_category"] = features.garment_category

        # Stage 3: Quantitative Silhouette IoU evaluation & optional refinement
        if refine_silhouette:
            initial_iou, refined_iou, best_metrics, ref_steps = _run_silhouette_refinement(
                project,
                target_grid,
                features,
                cbus,
                max_iters=max_refinement_iters,
            )
        else:
            has_sleeves = any("sleeve" in pid.lower() for pid in project.panel_ids())
            sang = _select_sleeve_angle(target_grid, project) if has_sleeves else 38.0
            pred0 = project_front_pattern_mask(project, size=128, sleeve_angle_deg=sang)
            best_metrics = compute_silhouette_metrics(target_grid, pred0)
            initial_iou = float(best_metrics["iou"])
            refined_iou = initial_iou
            ref_steps = []

        iou_delta = round(refined_iou - initial_iou, 4)
        profile_errors = {
            "waist_err": float(best_metrics["waist_err"]),
            "hem_err": float(best_metrics["hem_err"]),
            "aspect_err": float(best_metrics["aspect_err"]),
        }

        # Stage 4: End-to-End Rust 3D Drape & QA
        drape_qa = None
        warnings: list[str] = []
        if auto_drape:
            drape_qa = _run_drape_qa(project, template_used, cbus)
            executed.append(
                {
                    "command": "simulate_drape",
                    "stage": 5,
                    "summary": (
                        f"Draped reconstructed {features.garment_category} "
                        f"(max_pen={drape_qa['max_penetration_mm']:.2f}mm, "
                        f"gap={drape_qa['max_seam_gap_mm']:.2f}mm)"
                    ),
                    "ok": bool(drape_qa["ok"]),
                }
            )

        return ImageToPatternResult(
            ok=True,
            requested_mode=req_mode,
            detected_mode="garment_photo",
            routing_reason=routing_reason,
            project=project,
            visual_features=features,
            template_used=template_used,
            heal_report=None,
            initial_iou=round(initial_iou, 4),
            refined_iou=round(refined_iou, 4),
            iou_delta=iou_delta,
            width_profile_mae=float(best_metrics["width_profile_mae"]),
            profile_errors=profile_errors,
            refinement_steps=ref_steps,
            drape_qa=drape_qa,
            commands_executed=executed,
            warnings=warnings,
        )


def reconstruct_pattern_from_image(
    image_source: Any,
    *,
    mode: str = "auto",
    prompt: str = "",
    size: str | None = None,
    profile: str | None = None,
    fabric: str | None = None,
    auto_drape: bool = True,
    refine_silhouette: bool = True,
    max_refinement_iters: int = 4,
    calibration_square_cm: float = 10.0,
    vision_analyzer: Callable[[Image.Image, str], dict[str, Any]] | None = None,
    target_project: GarmentProject | None = None,
    bus: CommandBus | None = None,
) -> ImageToPatternResult:
    """Convenience entrypoint wrapping `ImageToPatternEngine().reconstruct(...)`."""
    return ImageToPatternEngine().reconstruct(
        image_source,
        mode=mode,
        prompt=prompt,
        size=size,
        profile=profile,
        fabric=fabric,
        auto_drape=auto_drape,
        refine_silhouette=refine_silhouette,
        max_refinement_iters=max_refinement_iters,
        calibration_square_cm=calibration_square_cm,
        vision_analyzer=vision_analyzer,
        target_project=target_project,
        bus=bus,
    )


__all__ = [
    "VALID_MODES",
    "VALID_CATEGORIES",
    "VALID_SLEEVE_CLASSES",
    "VALID_NECKLINE_TYPES",
    "GarmentVisualFeatures",
    "ImageToPatternResult",
    "ImageToPatternEngine",
    "load_image_source",
    "detect_image_mode",
    "extract_visual_features_cv",
    "project_front_pattern_mask",
    "compute_silhouette_metrics",
    "reconstruct_pattern_from_image",
]
