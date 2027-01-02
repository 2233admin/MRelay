# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Where the joints of a body are, read off its own surface. No bpy, and no numbers of any one body.

The body is one net in a T or A pose, feet down, facing -Y, its left at +X. A limb is walked from its end inward: the
rings of points equally far from a fingertip are its cross-sections, their middles its bone, the narrowest ring past the
hand its wrist, and the ring that suddenly is a whole chest its shoulder. Left is measured, right is its mirror."""

from __future__ import annotations

import itertools

import numpy as np

from .tips import _roads, _walk

FINGERS = "thumb", "index", "middle", "ring", "pinky"


def _rings(points, far, step, until):
    """(how far, middle, how wide) of every ring. A ring is as wide as its points are spread about their middle."""
    out = []
    for d in np.arange(0, until, step):
        ring = points[(far >= d) & (far < d + step)]
        if len(ring) > 2:
            middle = (ring.min(0) + ring.max(0)) / 2
            out.append((d + step / 2, *middle, np.sqrt(((ring - ring.mean(0)) ** 2).sum(1).mean())))
    return np.array(out)


def _along(line, share):
    """A point of a polyline, by its share of the length."""
    far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    return np.array([np.interp(share * far[-1], far, line[:, i]) for i in range(3)])


def _slices(points, low, high, many=60):
    edges = np.linspace(low, high, many + 1)
    out = []
    for a, b in itertools.pairwise(edges):
        q = points[(points[:, 2] >= a) & (points[:, 2] < b)]
        if len(q) > 3:
            out.append(
                ((a + b) / 2, *(q[:, :2].min(0) + q[:, :2].max(0)) / 2, np.ptp(q[:, 0]), np.ptp(q[:, 1]))
            )
    return np.array(out)


def _crotch(points, floor, tall):
    """The lowest height at which something crosses the middle."""
    near = points[np.abs(points[:, 0]) < 0.004 * tall]
    return float(near[:, 2].min()) if len(near) else floor + 0.45 * tall


def measure(points, faces):
    """{joint: place} for the middle and the left side."""
    p = np.asarray(points, float)
    roads = _roads(p, np.asarray(faces))
    used = np.array([bool(r) for r in roads])
    floor, tall = p[used, 2].min(), float(np.ptp(p[used, 2]))
    step = tall / 150
    out = {}

    hand = int(np.argmax(np.where(used, p[:, 0], -np.inf)))  # the fingertip furthest out
    far = _walk(roads, [hand], 0.6 * tall)
    rings = _rings(p, far, step, 0.5 * tall)
    body = np.nonzero(rings[:, 1] - rings[:, 4] < 0.25 * rings[:, 1].max())[0]
    chest = body[0] if len(body) else len(rings) - 1
    arm = rings[:chest]
    wide = np.convolve(np.pad(arm[:, 4], 1, "edge"), np.ones(3) / 3, "valid")
    palm = int(np.argmax(wide[: len(wide) // 2]))
    arm_end = wide[palm : palm + max(len(wide) // 3, 2)]
    wrist = palm + int(np.nonzero(arm_end < 1.12 * arm_end.min())[0][0])
    line = arm[wrist:, 1:4]
    out["hand_l"], out["upperarm_l"] = line[0], line[-1]
    # the last ring is the armpit; the joint sits half an arm deeper, under the round of the shoulder
    deeper = line[-1] - line[-max(len(line) // 4, 2)]
    out["upperarm_l"] = line[-1] + deeper / np.linalg.norm(deeper) * np.median(arm[wrist:, 4]) * 0.5
    out["lowerarm_l"] = _along(line, 0.5)

    held = np.nonzero(far <= arm[wrist, 0])[0]
    ends = _ends_of(roads, held, far, arm[wrist, 0])
    way = out["hand_l"] - p[ends].mean(0)
    # the thumb is the one that ends nearest the wrist; the others follow it across the palm
    thumb = min(ends, key=lambda e: np.linalg.norm(p[e] - out["hand_l"]))
    rest = sorted((e for e in ends if e != thumb), key=lambda e: np.linalg.norm(p[e] - p[thumb]))
    lines = {}
    for name, e in zip(FINGERS, [thumb, *rest], strict=False):
        bands = _rings(p, _walk(roads, [e], 0.9 * np.linalg.norm(way)), step * 0.6, 0.9 * np.linalg.norm(way))
        alone = 1
        while alone < len(bands) and bands[alone, 4] < 1.5 * np.median(bands[: max(alone, 2), 4]):
            alone += 1
        lines[name] = p[e], bands[:, 1:4], alone
    # a loose hand curls its fingers, so how far the tips are from the thumb tells nothing: the four stand in a row
    mids = {n: line[max(alone // 2, 1)] for n, (_, line, alone) in lines.items()}
    four = np.array([m for n, m in mids.items() if n != "thumb"])
    straight = way / np.linalg.norm(way)
    flat = four - four.mean(0)
    flat = flat - np.outer(flat @ straight, straight)
    row = np.linalg.svd(flat, full_matrices=False)[2][0]
    row = row * (np.sign((mids["thumb"] - four.mean(0)) @ row) or 1)
    order = sorted((n for n in lines if n != "thumb"), key=lambda n: -mids[n] @ row)
    lines = {"thumb": lines["thumb"]} | {
        new: lines[old] for new, old in zip([f for f in FINGERS if f != "thumb"], order, strict=False)
    }
    same = int(np.median([n for name, (*_, n) in lines.items() if name != "thumb"] or [1]))
    for name, (tip, line, alone) in lines.items():
        root = line[min(max((alone if name == "thumb" else same) - 1, 1), len(line) - 1)]
        inner = root + (out["hand_l"] - root) * 0.18
        for i, share in enumerate((0, 0.45, 0.75), 1):
            out[f"{name}_0{i}_l"] = inner + (tip - inner) * share
        out[f"{name}_tip_l"] = tip

    crotch = _crotch(p[used], floor, tall)
    leg = p[used & (p[:, 0] > 0) & (p[:, 2] < crotch) & (p[:, 0] < out["hand_l"][0] * 0.8)]
    cuts = _slices(leg, floor, crotch)
    low = cuts[
        (cuts[:, 0] - floor > 0.12 * (crotch - floor)) & (cuts[:, 0] - floor < 0.45 * (crotch - floor))
    ]
    thin = low[:, 3] * low[:, 4]
    ankle = low[np.nonzero(thin < 1.15 * thin.min())[0][0]]
    top = cuts[-1]
    out["thigh_l"] = np.array([top[1], top[2], crotch + 0.06 * tall * 0.5])
    out["foot_l"] = np.array([ankle[1], ankle[2], ankle[0]])
    knee = (out["thigh_l"] + out["foot_l"]) / 2
    at = cuts[np.argmin(np.abs(cuts[:, 0] - knee[2]))]
    out["calf_l"] = np.array([at[1], at[2], knee[2]])
    toe = leg[leg[:, 2] < ankle[0]]
    front = toe[np.argmin(toe[:, 1])]
    out["toe_l"] = np.array([toe[:, 0].mean(), front[1], floor])
    out["ball_l"] = out["foot_l"] * 0.35 + out["toe_l"] * 0.65
    out["ball_l"][2] = floor + 0.1 * (ankle[0] - floor)

    shoulder = out["upperarm_l"][2]
    core = p[used & (np.abs(p[:, 0]) < abs(out["upperarm_l"][0]))]
    spine = _slices(core, crotch, floor + tall, 90)
    above = spine[(spine[:, 0] > shoulder) & (spine[:, 0] < shoulder + 0.3 * tall)]
    neck = above[np.argmin(above[:, 3])]
    under = above[
        np.nonzero(above[:, 3] < 1.15 * neck[3])[0]
    ]  # the neck, and not yet the chin in front of it
    neck = under[np.argmin(under[:, 4])]
    skull = under[-1, 0]
    middle = spine[:, 0], spine[:, 2]

    def at_height(z, back=0.0):
        cut = spine[np.argmin(np.abs(spine[:, 0] - z))]
        return np.array([0.0, np.interp(z, *middle) + back * cut[4], z])

    out["pelvis"] = at_height(out["thigh_l"][2] + 0.02 * tall, 0.1)
    base = shoulder + 0.35 * (neck[0] - shoulder)
    for i, name in enumerate(("spine_01", "spine_02", "spine_03", "neck_01"), 1):
        out[name] = at_height(out["pelvis"][2] + (base - out["pelvis"][2]) * i / 4, 0.1 if i < 4 else 0)
    out["head"] = np.array([0.0, neck[2], skull])
    out["head_top"] = np.array([0.0, out["head"][1], floor + tall])
    chest_at = out["neck_01"]
    out["clavicle_l"] = chest_at + (out["upperarm_l"] - chest_at) * 0.2
    return out


def _ends_of(roads, held, far, wrist):
    """The fingertips: points of the hand further from the wrist than all around them. Two fingers lie close side by
    side, but it is a long way along the skin from one tip to the other."""
    ring = np.nonzero((far > wrist * 0.95) & (far <= wrist))[0]
    inside = set(held.tolist())
    hand = [{b: d for b, d in r.items() if b in inside} if a in inside else {} for a, r in enumerate(roads)]
    down = _walk(hand, ring)
    down[~np.isfinite(down)] = -1
    long, left, out = down[held].max(), set(held[down[held] > 0.35 * down[held].max()].tolist()), []
    for a in sorted(left, key=lambda a: -down[a]):
        if a not in left:
            continue
        around = np.nonzero(_walk(hand, [a], 0.22 * long) <= 0.22 * long)[0]
        left.difference_update(around.tolist())
        if down[a] >= down[around].max():
            out.append(int(a))
    return out[:5]


SKELETON = (  # bone, parent, where it starts, where it points
    ("pelvis", "root", "pelvis", "spine_01"),
    ("spine_01", "pelvis", "spine_01", "spine_02"),
    ("spine_02", "spine_01", "spine_02", "spine_03"),
    ("spine_03", "spine_02", "spine_03", "neck_01"),
    ("neck_01", "spine_03", "neck_01", "head"),
    ("head", "neck_01", "head", "head_top"),
    ("clavicle_l", "spine_03", "clavicle_l", "upperarm_l"),
    ("upperarm_l", "clavicle_l", "upperarm_l", "lowerarm_l"),
    ("lowerarm_l", "upperarm_l", "lowerarm_l", "hand_l"),
    ("hand_l", "lowerarm_l", "hand_l", "middle_01_l"),
    ("thigh_l", "pelvis", "thigh_l", "calf_l"),
    ("calf_l", "thigh_l", "calf_l", "foot_l"),
    ("foot_l", "calf_l", "foot_l", "ball_l"),
    ("ball_l", "foot_l", "ball_l", "toe_l"),
)


def skeleton(joints):
    """[(bone, parent, head, tail)], the right side mirrored. Names are those of Unreal's mannequin."""
    bones = list(SKELETON)
    for name in FINGERS:
        for i, tail in ((1, f"{name}_02_l"), (2, f"{name}_03_l"), (3, f"{name}_tip_l")):
            if f"{name}_01_l" in joints:
                parent = "hand_l" if i == 1 else f"{name}_0{i - 1}_l"
                bones.append((f"{name}_0{i}_l", parent, f"{name}_0{i}_l", tail))
    out = [("root", None, np.zeros(3), np.array([0, 0, 0.1 * joints["head_top"][2]]))]
    flip = np.array([-1, 1, 1])
    for bone, parent, a, b in bones:
        if bone == "hand_l" and b not in joints:
            b = "hand_l"
        out.append((bone, parent, joints[a], joints[b]))
    other = [
        (n[:-2] + "_r", m[:-2] + "_r" if m.endswith("_l") else m, a * flip, b * flip)
        for n, m, a, b in out
        if n.endswith("_l")
    ]
    return out + other
