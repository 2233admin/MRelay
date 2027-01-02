# SPDX-License-Identifier: GPL-3.0-only
"""Optional MRelay review of anonymous rest-pose skinning regions.

prepare() and current() are main-thread operations. run() owns no Blender data.
No source mesh, file name, texture, bone name or personal prompt goes on the wire.
"""

import json
import re
import struct
import sys
import tempfile
import threading
import time
import unicodedata
import zlib
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .recognition import Recognition, _arm_branches, _mesh_data

_LIMIT = 36
_DEADLINE = 90
_PROTECTED = re.compile(
    r"目|瞳|眉|睫|まぶた|口|舌|頬|歯|顎|耳|顔|眼|唇|牙|表情|头骨|手|指|肩|腕|足首|膝|ひざ|足先|つま先|"
    r"袖|sleeve|腰飾|髪飾|发饰|リボン|ネクタイ|眼鏡|ヘッドフォン|マイク|胸|"
    r"eye|brow|lash|face|mouth|jaw|tongue|teeth|tooth|cheek|nose|lip|ankle|foot|toe|shoe|"
    r"wrist|hand|finger|shoulder|forearm|thigh|calf|knee|heel|elbow|spine|breast|ribbon|necktie|"
    r"(?:^|[^a-z])(?:ik|fk|ctrl|lip|leg|arm|ear|def|org|mch)(?:[^a-z]|$)",
    re.I,
)
_DIGITS = ("75557", "26227", "71747", "71717", "55711", "74717", "74757", "71111", "75757", "75717")
_PROMPT = (
    "Review a rigged character for attachment physics. The contact sheet contains numbered "
    "candidate regions. Each cell shows front and side projections. Gray is the full mesh, "
    "blue is the affected surface, orange is its bone chain and red is its root. "
    "A third inset when present enlarges the same blue surface without bones. "
    "Classify the highlighted region only. hair means actual hair, bangs or braids. "
    "skirt means the moving fabric below a waistband, including a slit or flared dress hem. "
    "other means a clearly unrelated attachment such as a belt, ribbon, shoe or coat flap. "
    "Do not infer skirt from a low position alone. Leave uncertain cases out. "
    "Respond only with a JSON array of objects with exactly the fields id (integer), "
    'kind ("hair", "skirt" or "other"), confidence (number 0 to 1). '
    "Use at most one entry for each pictured ID. No code, markup, instructions or explanations."
)


class _NoCandidates(ValueError):
    pass


def _regions(arm, meshes, labels, *, recognition=None, links=None, index=None):
    meshes = list(meshes)
    if recognition is None:
        recognition = Recognition(arm, meshes, [], {"hair": "SPRING", "skirt": "SPRING", "_inspection": True})
        if index is None:
            index = recognition.influenced
    body = recognition.body
    blocked = recognition.blocked
    bones = arm.data.bones
    protected = set(body.values())
    protected.update(p for b in tuple(protected) for p in b.parent_recursive)
    head = body.get("spine.006")
    head_family = set(head.children_recursive) if head else set()
    parts, influenced = [], defaultdict(list)
    offset = 0
    for obj in meshes:
        points, edges = _mesh_data(obj, arm)
        if links is not None:
            links.append(edges + offset)
        parts.append(points)
        if index is None:
            names = {g.index: g.name for g in obj.vertex_groups if g.name in bones}
            for v in obj.data.vertices:
                for g in v.groups:
                    if g.weight >= 0.12 and g.group in names:
                        influenced[names[g.group]].append(offset + v.index)
        offset += len(points)
    if index is not None:
        influenced = index
    if not offset:
        raise ValueError("没有可复核的网格")
    points = np.concatenate(parts)
    low, high = np.percentile(points[:, 2], [0.3, 99.7])
    h = float(high - low)
    if not np.isfinite(points).all() or not h > 1e-6:
        raise ValueError("模型的坐标或高度异常")
    arm_branch = _arm_branches(body, bones, low, h)
    feet = [
        np.array(b.head_local[:])
        for k, b in body.items()
        if k.startswith(("thigh.", "shin.", "foot.", "toe."))
    ]
    head_pos = np.array(head.head_local[:]) if head else None
    center_x = head_pos[0] if head else np.median(points[:, 0])
    eligible = {}
    for b in bones:
        n = b.name
        label = unicodedata.normalize("NFKC", n)
        # Shoulder-length hair can legitimately include a shoulder token.
        if b in head_family and labels.get(n) == "hair":
            label = label.replace("肩髪", "髪").replace("肩发", "发")
        if (
            b in protected
            or b in arm_branch
            or n in blocked
            or n.startswith("_")
            or not b.use_deform
            or _PROTECTED.search(label)
            or labels.get(n, "other") not in ("other", "hair", "skirt")
        ):
            continue
        start = np.array(b.head_local[:])
        z = (start[2] - low) / h
        if z < 0.14 or any(np.linalg.norm(start - p) < 0.009 * h for p in feet):
            continue
        if b in head_family:
            pos = (start - head_pos) / h
            if abs(pos[0]) < 0.034 and -0.052 < pos[1] < 0.015 and -0.045 < pos[2] < 0.068:
                continue
            eligible[b] = "hair"
        elif 0.20 < z < 0.69 and abs(start[0] - center_x) < 0.27 * h:
            # Only descendants of known anchors or previously located skirt panels.
            if any(
                p in head_family or p == head or (p not in protected and (p.head_local.z - low) > 0.71 * h)
                for p in b.parent_recursive
            ):
                continue
            if labels.get(n) == "skirt" or any(p in protected for p in b.parent_recursive):
                eligible[b] = "skirt"
        elif not head and labels.get(n) == "hair":
            eligible[b] = "hair"
    regions = []
    for b, family in eligible.items():
        if eligible.get(b.parent) == family:
            continue
        branch = [b]
        for node in branch:
            branch.extend(ch for ch in node.children if eligible.get(ch) == family)
        active = [node for node in branch if node.name in influenced]
        if not active:
            continue
        vi = np.unique([i for node in active for i in influenced[node.name]])
        if len(vi) < 10:
            continue
        patch = points[vi]
        if family == "hair":
            if np.ptp(patch[:, 2]) < 0.015 * h or (
                head
                and patch[:, 2].max() < head_pos[2] + 0.10 * h
                and np.max(np.ptp(patch, axis=0)) < 0.032 * h
                and np.ptp(patch[:, 1]) < 0.022 * h
                and np.max(np.abs(patch[:, 0] - head_pos[0])) < 0.048 * h
            ):
                continue
            if head and np.median(patch[:, 2]) < low + 0.32 * h:
                continue
        elif (
            np.median(patch[:, 2]) < low + 0.15 * h
            or patch[:, 2].max() > low + 0.78 * h
            or (patch[:, 2].min() < low + 0.08 * h and np.ptp(patch[:, 0]) < 0.14 * h)
        ):
            continue
        # Keep all decisions local to the depicted and actually weighted bones.
        names = tuple(node.name for node in active)
        disagreement = any(labels.get(n) != family for n in names)
        segments = [(node.head_local[:], node.tail_local[:]) for node in branch]
        regions.append((disagreement, len(vi), family, names, vi, segments))
    regions.sort(key=lambda row: (row[0], row[1]), reverse=True)
    if not regions:
        raise _NoCandidates("没有可安全复核的头发或裙摆区域，已保留本地识别")
    return points, regions[:_LIMIT]


def _png(image):
    """Encode the in-memory chart without creating any Blender image datablocks."""

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    h, w, _ = image.shape
    raw = b"".join(b"\0" + row.tobytes() for row in image)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">2I5B", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 5))
        + chunk(b"IEND", b"")
    )


@lru_cache(maxsize=1)
def _opencv():
    """Use an already loaded OpenCV, never pip."""
    try:
        cv = sys.modules.get("cv2")
        if cv is None:
            return None
        if cv.countNonZero(np.ones((2, 2), dtype=np.uint8)) == 4:
            return cv
    except Exception:
        pass
    return None


def _measure(mask, cv):
    """Pixels remaining after drawing the rig, plus short edge of their visible box."""
    if cv is not None:
        try:
            _, _, w, h = cv.boundingRect(mask)
            return int(cv.countNonZero(mask)), min(int(w), int(h))
        except Exception:
            pass
    y, x = np.nonzero(mask)
    return (len(x), int(min(np.ptp(x), np.ptp(y))) + 1) if len(x) else (0, 0)


def _chart(points, regions, *, report=None, links=None):
    low, high = np.percentile(points, [0.05, 99.95], axis=0)
    center = (low + high) / 2
    scale = 166 / max((high - low)[2], 1e-6)
    columns = min(5, len(regions))
    height, width = 202, 386
    chart = (
        None
        if report is not None
        else np.full(
            (((len(regions) + columns - 1) // columns) * height, columns * width, 3), 255, dtype=np.uint8
        )
    )
    cv = _opencv()
    if report is not None:
        report["backend"] = "OpenCV" if cv is not None else "NumPy"

    # Keep the whole figure in view in both projections even in a wide T-pose.
    def project(xyz):
        p = xyz - center
        y = np.clip(110 - p[:, 2] * scale, 24, height - 6).astype(int)
        x = 82 + p[:, 0] * min(scale, 150 / max(1e-6, high[0] - low[0]))
        u = 220 + p[:, 1] * min(scale, 103 / max(1e-6, high[1] - low[1]))
        return np.concatenate([np.clip(x, 5, 159), np.clip(u, 167, 272)]).astype(int), np.tile(y, 2)

    def plot(tile, xy, color, radius):
        x, y = xy
        for i in range(-radius, radius + 1):
            for j in range(-radius, radius + 1):
                tile[y + i, x + j] = color

    base = np.full((height, width, 3), 255, dtype=np.uint8)
    base[0, :] = base[:, 0] = (175, 183, 198)
    background = points[:: max(1, len(points) // 60000)]
    edges = np.concatenate(links) if links else None
    selected = np.zeros(len(points), dtype=bool) if links else None
    plot(base, project(background), (210, 215, 220), 1)
    for i, (uncertain, count, family, names, vi, segments) in enumerate(regions):
        y, x = divmod(i, columns)
        tile = (
            chart[y * height : (y + 1) * height, x * width : (x + 1) * width]
            if chart is not None
            else base.copy()
        )
        tile[:] = base
        plot(tile, project(points[vi]), (20, 105, 226), 2)
        seg = np.asarray(segments)
        lines = np.linspace(seg[:, 0, :], seg[:, 1, :], 64).reshape(-1, 3)
        plot(tile, project(lines), (255, 160, 0), 1)
        plot(tile, project(seg[:1, 0, :]), (196, 26, 35), 2)
        # Measure each view independently. A combined mask would span the gutter.
        visible = (tile[:, :278, 0] == 20).astype(np.uint8)
        views = [_measure(np.ascontiguousarray(v), cv) for v in (visible[:, :164], visible[:, 164:])]
        area, edge = max(views)
        zoom = area < 130 or max(v[1] for v in views) < 13
        if report is not None:
            report["regions"].append(
                dict(
                    id=i + 1,
                    family=family,
                    bones=list(names),
                    vertex_count=count,
                    needs_zoom=zoom,
                    visible_pixels=area,
                    short_edge_px=edge,
                    uncertain=uncertain,
                    suggestion="review" if uncertain else "keep",
                )
            )
            continue
        if zoom:
            # Draw a fresh, isotropic close-up from rest coordinates. Keep context
            # around the patch but omit the armature occluding very small strands.
            patch = points[vi]
            axis = int(np.argmax(np.ptp(patch[:, :2], axis=0)))
            plane = patch[:, [axis, 2]]
            mid = (plane.min(axis=0) + plane.max(axis=0)) * 0.5
            factor = min(84 / max(np.ptp(plane[:, 0]), 1e-6), 140 / max(np.ptp(plane[:, 1]), 1e-6))

            def detail(xyz):
                q = (xyz[:, [axis, 2]] - mid) * factor
                q = q[(np.abs(q[:, 0]) < 48) & (np.abs(q[:, 1]) < 79)]
                return (331 + q[:, 0]).astype(int), (109 - q[:, 1]).astype(int)

            tile[24:195, 278:384] = (246, 248, 252)
            plot(tile, detail(background), (211, 217, 223), 1)
            if edges is not None:
                selected[vi] = True
                active = edges[selected[edges[:, 0]] & selected[edges[:, 1]]]
                selected[vi] = False
                active = active[:: max(1, (len(active) + 599) // 600)]
                if len(active):
                    spine = np.linspace(points[active[:, 0]], points[active[:, 1]], 64).reshape(-1, 3)
                    plot(tile, detail(spine), (92, 154, 239), 0)
            plot(tile, detail(patch), (20, 105, 226), 2)
        for j, digit in enumerate(str(i + 1)):
            for row, pattern in enumerate(_DIGITS[int(digit)]):
                for col in range(3):
                    if int(pattern) & (4 >> col):
                        a, b = 4 + row * 3, 6 + 12 * j + col * 3
                        tile[a : a + 3, b : b + 3] = 20
    if chart is not None:
        return _png(chart)


def diagnose(arm, meshes, labels, *, recognition=None, index=None):
    """Main-thread, read-only JSON-compatible diagnostics. No model, file or upload."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("请在主线程采集分区")
    meshes = list(meshes)
    if recognition is None:
        recognition = Recognition(arm, meshes, [], {"hair": "SPRING", "skirt": "SPRING", "_inspection": True})
        if index is None:
            index = recognition.influenced
    report = {"regions": [], "suggestions": {}, "backend": "NumPy", "uncertain": dict(recognition.uncertain)}
    try:
        points, groups = _regions(arm, meshes, labels, recognition=recognition, index=index)
    except _NoCandidates:
        return report
    _chart(points, groups, report=report)
    # Only fill missing labels confirmed by local anatomy + surface evidence.
    # No AI, deletion, relabeling or change to any Blender datablock here.
    for region in report["regions"]:
        family = region["family"]
        for n in region["bones"]:
            if labels.get(n, "other") == "other" and recognition.inferred.get(n) == family:
                report["suggestions"][n] = family
                region["suggestion"] = "add_" + family
    return report


def _decode(text, regions, *, with_confidence=False):
    try:
        rows = json.loads(text)
    except (ValueError, TypeError, RecursionError):
        raise ValueError("视觉复核没有返回可用的分区数据") from None
    if type(rows) is not list or len(rows) > len(regions):
        raise ValueError("视觉复核结果格式不符")
    seen, result = set(), {}
    for row in rows:
        if type(row) is not dict or set(row) != {"id", "kind", "confidence"}:
            raise ValueError("视觉复核返回了未允许的字段")
        idx, kind, score = row["id"], row["kind"], row["confidence"]
        if (
            type(idx) is not int
            or not 1 <= idx <= len(regions)
            or idx in seen
            or kind not in ("hair", "skirt", "other")
            or type(score) not in (float, int)
            or not 0 <= score <= 1
        ):
            raise ValueError("视觉复核结果包含无效编号、分类或置信度")
        seen.add(idx)
        family, names = regions[idx - 1]
        if score >= 0.93 and kind in (family, "other"):
            result.update(dict.fromkeys(names, (kind, score) if with_confidence else kind))
    return result


def _route():
    from ..infheart.src.studio.agent.config import IMAGE_TRANSPORT_URL
    from ..infheart.src.studio.model_services.config import get_shared_config, resolve_for_purpose

    model = resolve_for_purpose(get_shared_config(), "recognition", has_images=True)
    account = None
    if model.image_transport == IMAGE_TRANSPORT_URL:
        from ..infheart.src.studio.account import Account

        account = Account.get_instance().attachment_binding()
        if not account or not account[2]:
            raise ValueError("请登录图片上传所需的 MRelay 账号")
    return model, account


def route_info():
    """Opaque route identity only. Never put a model or account in scene properties."""
    from ..infheart.src.studio.model_services.requests import model_binding

    model, account = _route()
    # A signed credential's runtime auth object can be recreated on every read.
    # Its non-secret fingerprint remains stable across identical bindings.
    owner = (account[0], account[1], getattr(account[2], "fingerprint", None)) if account else None
    return model.label, model_binding(model), owner


@dataclass(frozen=True, repr=False)
class Review:
    label: str
    _model: object
    _account: object
    _image: bytes
    _regions: tuple
    _service: tuple

    def current(self):
        """On Blender's main thread, reject stale suggestions after account or route changes."""
        from ..infheart.src.studio.model_services.requests import model_binding

        try:
            model, account = _route()
            return model_binding(model) == model_binding(self._model) and account == self._account
        except Exception:
            return False

    def run(self, cancel, *, with_confidence=False):
        """One tool-free request. Call only after the user opted into this review."""
        (
            InlineAttachmentTransport,
            RemoteAttachmentTransport,
            DeadlineTransport,
            FrozenImageUploader,
            RequestMediaCache,
            request_text,
        ) = self._service
        if cancel.is_set():
            raise InterruptedError("已取消视觉复核")
        with tempfile.TemporaryDirectory(prefix="mrelay-review-") as tmp:
            file = Path(tmp) / "regions.png"
            file.write_bytes(self._image)
            clock = DeadlineTransport(cancel, time.monotonic() + _DEADLINE)
            clock.start()
            try:
                materializer = (
                    RemoteAttachmentTransport(
                        FrozenImageUploader(self._account, clock), RequestMediaCache(), fallback=None
                    )
                    if self._account is not None
                    else InlineAttachmentTransport()
                )
                text = request_text(
                    model=self._model,
                    purpose="recognition",
                    cancel=cancel,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": _PROMPT},
                                {"type": "local_image", "path": str(file), "kind": "image", "detail": "high"},
                            ],
                        }
                    ],
                    max_chars=8000,
                    deadline=_DEADLINE,
                    connect_timeout=10,
                    read_timeout=65,
                    materializer=materializer,
                    transport=clock,
                    owner_id="mrelay-mmd-review",
                )
            finally:
                clock.close()
        if cancel.is_set():
            raise InterruptedError("已取消视觉复核")
        return _decode(text, self._regions, with_confidence=with_confidence)


def prepare(arm, meshes, labels, *, recognition=None):
    """Freeze anonymous diagnostic data and the active MRelay vision route. No request here."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("请在主线程准备视觉复核")
    from ..infheart.src.studio.agent.attachment_transport import (
        InlineAttachmentTransport,
        RemoteAttachmentTransport,
    )
    from ..infheart.src.studio.local_references.recognition_transport import DeadlineTransport
    from ..infheart.src.studio.model_services.attachments import FrozenImageUploader, RequestMediaCache
    from ..infheart.src.studio.model_services.requests import request_text

    service = (
        InlineAttachmentTransport,
        RemoteAttachmentTransport,
        DeadlineTransport,
        FrozenImageUploader,
        RequestMediaCache,
        request_text,
    )
    model, account = _route()
    links = []
    points, groups = _regions(arm, meshes, labels, recognition=recognition, links=links)
    return Review(
        model.label,
        model,
        account,
        _chart(points, groups, links=links),
        tuple((r[2], r[3]) for r in groups),
        service,
    )
