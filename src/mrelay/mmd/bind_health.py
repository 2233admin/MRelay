# SPDX-License-Identifier: GPL-3.0-only
"""Conservative, read-only checks of rest-space skin influences.

No frame evaluation, pose changes, operators or temporary objects. Compare with
the actual bones in armature space, never assume a left/right sign or Z-up.
"""

import re
import unicodedata
from collections import defaultdict

import numpy as np

_PARTS = {
    "head": {"head", "頭", "头", "頭部", "头部", "머리"},
    "face": {"eye", "eyeball", "face", "eyes", "目", "目先", "眼", "眼球", "顔", "脸", "jaw", "あご"},
    "arm": {
        "upperarm",
        "arm",
        "forearm",
        "lowerarm",
        "elbow",
        "armstretch",
        "forearmstretch",
        "腕",
        "ひじ",
        "肘",
        "上臂",
        "前臂",
        "手臂",
        "小臂",
        "팔",
    },
    "hand": {"hand", "wrist", "手", "手首", "手腕", "손"},
    "foot": {"foot", "ankle", "足首", "足首d", "脚踝", "脚", "踝", "발"},
    "toe": {"toe", "toes", "toe01", "toes01", "toebase", "ball", "つま先", "足先", "足先ex", "脚尖"},
    "shin": {"leg", "legstretch", "shin", "lowerleg", "calf", "knee", "膝", "ひざ", "ひざd", "小腿"},
}
_ROLES = {word: role for role, words in _PARTS.items() for word in words}
_HAIR = re.compile(
    r"(?<![a-z])(?:hair|bangs|ponytail|twintail)|(?<!c)hair$|髪|头发|頭髮|刘海|瀏海|辫|辮|ヘア|ツインテール|mawei|liuhai"
)
_SKIRT = re.compile(r"skirt|スカート|裙|(?<![a-z])qun(?![a-z])")
_PROP = re.compile(
    r"weapon|sword|shield|spear|prop(?:s|[_. ]|$)|cape|mantle|bag|staff|刀|武器|剣|剑|盾|披风|披風|マント|鞄"
)
_TIPS = {
    "foot_head": "检查头面部与发根的脚骨权重，参照相邻头骨或发骨重新分配。",
    "arm_hair": "抬臂时观察发束，核对手臂权重与相邻发骨，保留刻意搭在肩上的发束。",
    "cross_foot": "分别抬脚检查鞋袜与脚趾，核对对应脚骨。跨中线的衣摆不要直接镜像。",
    "limb_skirt": "检查裙片的骨骼组，按邻近裙骨或骨盆恢复，单独确认绑带和手持裙摆。",
    "head_foot": "转头检查脚部，核对头骨是否意外参与鞋袜或脚趾变形。",
}


def _role(name):
    text = unicodedata.normalize("NFKC", name).lower().rsplit(":", 1)[-1].rsplit("|", 1)[-1]
    if text == "def-spine.006":
        return "head", ""
    text = re.sub(
        r"^(?:(?:mixamorig\d*|def|j[_. ]?bip(?:_c)?|cc[_. ]?base|bip\d*|b(?=[_. -]))[_. -]*)+", "", text
    )
    text = re.sub(r"\.(?:\d{3}|x)$", "", text)
    side = ""
    for token, code in (("left", "L"), ("right", "R"), ("左", "L"), ("右", "R"), ("l", "L"), ("r", "R")):
        if text.startswith(token) and (
            len(token) > 1 or token in "左右" or text[1:2] in ("_", " ", ".", "-")
        ):
            text, side = text[len(token) :], code
            break
        if text.endswith(token) and (
            len(token) > 1 or token in "左右" or text[-2:-1] in ("_", " ", ".", "-")
        ):
            text, side = text[: -len(token)], code
            break
    key = re.sub(r"[_. -]", "", text)
    return _ROLES.get(key), side


def _semantic(name):
    text = unicodedata.normalize("NFKC", name).lower()
    if _PROP.search(text):
        return "prop"
    if _HAIR.search(text):
        return "hair"
    if _SKIRT.search(text):
        return "skirt"
    return ""


def _skeleton(arm, recognition):
    labels, anchors = {}, {}
    for bone in arm.data.bones:
        meta = getattr(arm.pose.bones.get(bone.name), "mmd_bone", None) if arm.pose else None
        names = [n for n in (bone.name, getattr(meta, "name_j", ""), getattr(meta, "name_e", "")) if n]
        role, side = next((p for p in map(_role, names) if p[0]), (None, ""))
        if role in ("foot", "head") and (side or role == "head"):
            key = role if role == "head" else side
            if key not in anchors or (not anchors[key].use_deform and bone.use_deform):
                anchors[key] = bone
        if not bone.use_deform:
            continue
        if not role:
            role = recognition.kind(bone.name) if recognition else None
            if role not in ("hair", "skirt"):
                role = next((s for s in map(_semantic, names) if s), None)
        if role:
            labels[bone.name] = (role, side)
    if recognition:
        for key, role in (("head", "spine.006"), ("L", "foot.L"), ("R", "foot.R")):
            bone = recognition.body.get(role)
            if bone:
                anchors.setdefault(key, bone)
    return labels, {k: np.asarray(b.head_local) for k, b in anchors.items()}


def _segment_distance(xyz, bone, height):
    a = np.asarray(bone.head_local)
    axis = np.asarray(bone.tail_local) - a
    # FBX omits leaf tails. Importers may invent a one-unit end, long enough
    # to make a foot bone appear to reach into the torso of a small character.
    if not bone.children:
        axis *= min(1.0, 0.18 * height / max(1.0e-9, float(np.linalg.norm(axis))))
    t = np.clip(((xyz - a) @ axis) / max(1.0e-12, float(axis @ axis)), 0.0, 1.0)
    return np.linalg.norm(xyz - a - t[:, None] * axis, axis=1)


def _mesh(obj, arm, labels, anchors, height, recognition):
    from .recognition import _mesh_data

    xyz, edges = _mesh_data(obj, arm)
    n = len(xyz)
    groups = {g.index: (g.name, *labels[g.name]) for g in obj.vertex_groups if g.name in labels}
    if not groups or not n or not np.isfinite(xyz).all():
        return
    # Corroboration from independent region groups, nearby mesh edges or materials.
    votes = {k: np.zeros(n, dtype=np.float32) for k in ("head", "hair", "skirt", "L", "R", "prop")}
    drivers = defaultdict(list)
    deform = {
        g.index for g in obj.vertex_groups if g.name in arm.data.bones and arm.data.bones[g.name].use_deform
    }
    for i, v in enumerate(obj.data.vertices):
        row = [(g.group, g.weight) for g in v.groups if g.group in deform and g.weight > 0.0]
        total = sum(w for _, w in row)
        if total < 0.1 or total > 1.5:
            continue
        for index, w in row:
            if index not in groups:
                continue
            name, role, side = groups[index]
            weight = w / total
            vote = "head" if role == "face" else side if role in ("foot", "toe") else role
            if vote in votes:
                votes[vote][i] += weight
            if role in _PARTS and role != "face" and weight >= 0.20:
                drivers[index].append((i, weight))
    if not drivers:
        return
    if recognition and recognition.extra.get(obj):
        votes["skirt"][list(recognition.extra[obj])] = 1.0
    slots = {i: kind for i, slot in enumerate(obj.material_slots) if (kind := _semantic(slot.name))}
    if slots:
        ids_by_label = defaultdict(list)
        for poly in obj.data.polygons:
            if poly.material_index in slots:
                ids_by_label[slots[poly.material_index]].extend(poly.vertices)
        for label, ids in ids_by_label.items():
            votes[label][ids] = 1.0
    # Never infer anatomical ownership from a wardrobe mesh's X coordinate alone.
    evidence = {}
    for key, weights in votes.items():
        strong = weights >= 0.55
        counts = np.bincount(edges[strong[edges[:, 0]], 1], minlength=n)
        counts += np.bincount(edges[strong[edges[:, 1]], 0], minlength=n)
        evidence[key] = (weights >= 0.25) | (counts >= 2)
    named = _semantic(obj.name)
    if named in ("skirt", "hair") and np.ptp(xyz, axis=0).max() < height:
        evidence[named][:] = True
    head = anchors.get("head")
    for index, values in drivers.items():
        name, role, side = groups[index]
        ids = np.array([i for i, _ in values], dtype=int)
        weight = np.array([w for _, w in values])
        points = xyz[ids]
        distance = _segment_distance(points, arm.data.bones[name], height) / height
        allowed = ~evidence["prop"][ids]

        def finding(key, mask, region):
            keep = mask & allowed
            if not keep.any():
                return
            hit = ids[keep]
            yield dict(
                code=key,
                mesh=obj.name,
                region=region,
                bone=name,
                count=len(hit),
                max_weight=round(float(weight[keep].max()), 3),
                vertices=hit[:12].tolist(),
            )

        if role in ("foot", "toe", "shin"):
            if head is not None:
                near = np.linalg.norm(points - head, axis=1) < height * 0.19
                confirmed = evidence["head"][ids] | evidence["hair"][ids] | (weight >= 0.6)
                yield from finding("foot_head", near & confirmed & (distance > 0.48), "头部或头发")
            if side and "L" in anchors and "R" in anchors:
                other = "R" if side == "L" else "L"
                opposite = np.linalg.norm(points - anchors[other], axis=1) / height
                own = np.linalg.norm(points - anchors[side], axis=1) / height
                valid = (opposite < 0.105) & (own - opposite > 0.035) & (opposite < 0.66 * own)
                valid &= ~evidence["skirt"][ids] & ~evidence["hair"][ids]
                valid &= evidence[other][ids] | ((weight >= 0.65) & (opposite < 0.055))
                yield from finding("cross_foot", valid, "右脚" if side == "L" else "左脚")
        if role in ("arm", "hand"):
            yield from finding("arm_hair", evidence["hair"][ids] & (distance > 0.155), "头发")
        if role in ("arm", "hand", "toe", "foot"):
            yield from finding("limb_skirt", evidence["skirt"][ids] & (distance > 0.28), "裙片")
        if role == "head":
            feet = evidence["L"][ids] | evidence["R"][ids]
            yield from finding("head_foot", feet & ~evidence["hair"][ids] & (distance > 0.65), "脚部")


def inspect(arm, meshes, recognition=None):
    """Return JSON-safe suggestions, with no changes to the character or scene."""
    labels, anchors = _skeleton(arm, recognition)
    feet = [anchors[s] for s in "LR" if s in anchors]
    height = (
        float(np.linalg.norm(anchors["head"] - np.mean(feet, axis=0))) if feet and "head" in anchors else 0.0
    )
    details, warnings, tips = [], [], []
    checked = 0
    if height > 1.0e-6:
        for obj in meshes:
            if obj.type != "MESH" or obj.parent_type == "BONE" or _semantic(obj.name) == "prop":
                continue
            mods = [m for m in obj.modifiers if m.type == "ARMATURE"]
            if any(
                m.object != arm
                or not m.use_vertex_groups
                or m.use_bone_envelopes
                or m.vertex_group not in ("", "mmd_sdef_mask", "MR • QDEF")
                for m in mods
            ):
                continue
            if not obj.data.vertices or not any(g.name in labels for g in obj.vertex_groups):
                continue
            checked += 1
            details.extend(_mesh(obj, arm, labels, anchors, height, recognition))
    details.sort(key=lambda item: (-item["count"], item["mesh"], item["bone"]))
    for item in details:
        message = f"{item['region']}有 {item['count']} 个点受「{item['bone']}」影响，请复核"
        if message not in warnings:
            warnings.append(message)
        tip = _TIPS[item["code"]]
        if tip not in tips:
            tips.append(tip)
    summary = (
        f"发现 {len(details)} 处疑似串权重"
        if details
        else ("未发现明显跨部位权重" if checked else "未找到可比对的人形头脚骨架或网格，已跳过")
    )
    if not checked:
        tips.append("未能核对跨部位权重，请检查头脚骨名称和骨架修改器的蒙皮方式。")
    elif len(feet) < 2:
        tips.append("只识别到单侧脚骨，未核对左右脚之间的串权重。")
    return dict(
        summary=summary,
        warnings=warnings[:8],
        tips=tips,
        details=details,
        checked_meshes=checked,
        needs_review=bool(details),
    )
