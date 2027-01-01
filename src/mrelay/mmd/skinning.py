# SPDX-License-Identifier: GPL-3.0-only
"""Rest-space skinning, seam repair and numerical pose checks for upright bipeds."""

import math
import re

import numpy as np


def audit(root, progress=None):
    """Inspect existing MMD skinning without changing any Blender datablock."""
    from .weight_audit import inspect_weights

    return inspect_weights(root, progress, write=False)


def repair(root, progress=None):
    """Repair isolated defects only. Never invoke the new-binding solver here."""
    from .weight_audit import inspect_weights

    return inspect_weights(root, progress, write=True)


def _unit(v):
    return v / max(1.0e-8, float(np.linalg.norm(v)))


def _role(name):
    """Identify the principal joints without relying on generated control names."""
    jp = {
        "肩": "shoulder",
        "腕": "upper_arm",
        "ひじ": "forearm",
        "肘": "forearm",
        "手首": "hand",
        "足": "thigh",
        "ひざ": "shin",
        "膝": "shin",
        "足首": "foot",
        "つま先": "toe",
    }
    if name[:1] in ("左", "右") and name[1:] in jp:
        return jp[name[1:]] + (".L" if name.startswith("左") else ".R")
    return name.removeprefix("DEF-")


def _geometry(arm, meshes):
    chunks, topology, slices = [], [], []
    first = 0
    inverse = arm.matrix_world.inverted_safe()
    for mesh in meshes:
        data = mesh.data
        coords = np.empty((len(data.vertices), 3), dtype=np.float32)
        data.vertices.foreach_get("co", coords.ravel())
        matrix = np.asarray(inverse @ mesh.matrix_world, dtype=np.float32)
        chunks.append(coords @ matrix[:3, :3].T + matrix[:3, 3])
        edges = np.empty((len(data.edges), 2), dtype=np.int32)
        data.edges.foreach_get("vertices", edges.ravel())
        topology.append(edges + first)
        slices.append((mesh, first, first + len(coords)))
        first += len(coords)
    if not first:
        raise ValueError("绑定需要有效顶点")
    return np.concatenate(chunks), np.concatenate(topology), slices


def _frame(bones):
    a = np.array([b.head_local[:] for b in bones], dtype=np.float32)
    b = np.array([b.tail_local[:] for b in bones], dtype=np.float32)
    scale = float(np.ptp(np.vstack([a, b]), axis=0).max())
    if scale < 1.0e-7 or not np.isfinite(scale):
        raise ValueError("绑定骨架没有有效长度")
    roles = {_role(x.name): i for i, x in enumerate(bones)}
    side = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    origin = np.median(a, axis=0)
    for pair in ("thigh", "upper_arm", "shin", "foot"):
        if pair + ".L" in roles and pair + ".R" in roles:
            left, right = (a[roles[pair + s]] for s in (".L", ".R"))
            if np.linalg.norm(left - right) > scale * 0.005:
                side, origin = _unit(left - right), (left + right) * 0.5
                break
    return (a - origin) / scale, (b - origin) / scale, origin, scale, side, roles


def _distances(xyz, a, b):
    # Squared distance to each finite bone, including both end caps.
    distances = np.empty((len(xyz), len(a)), dtype=np.float32)
    for j, (head, tail) in enumerate(zip(a, b)):
        vec = tail - head
        relative = xyz - head
        t = np.clip((relative @ vec) / max(float(vec @ vec), 1.0e-12), 0.0, 1.0)
        relative -= t[:, None] * vec
        distances[:, j] = np.einsum("ij,ij->i", relative, relative)
    return distances


def _normalize(w):
    sums = w.sum(axis=1)
    w /= np.maximum(sums, 1.0e-12)[:, None]
    return w


def _sides(bones, heads, tails, side, xyz):
    groups = {1: [], -1: []}
    midline = xyz @ side
    for j, b in enumerate(bones):
        role = _role(b.name)
        if not re.search(r"\.[LR](?:\.|$)", role):
            continue
        sign = 1 if ".L" in role else -1
        if min(float(heads[j] @ side) * sign, float(tails[j] @ side) * sign) >= -0.003:
            groups[sign].append(j)
    return [
        (np.flatnonzero(midline * sign < -0.017), cols)
        for sign, cols in groups.items()
        if cols and len(cols) < len(bones)
    ]


def _trim_sides(w, sides):
    # Reapply after diffusion so a topology link across the sagittal plane
    # cannot put right-side influences back on a left limb (or vice versa).
    changed = 0
    for rows, cols in sides:
        if not len(rows):
            continue
        selected = np.ix_(rows, cols)
        changed += int((w[selected] > 0.0001).any(axis=1).sum())
        w[selected] = 0.0
    return changed


def _limit(w, changed=None):
    if w.shape[1] > 4:
        rows = np.flatnonzero(changed) if changed is not None else None
        for i in range(0, len(w) if rows is None else len(rows), 16000):
            part = slice(i, i + 16000) if rows is None else rows[i : i + 16000]
            block = w[part]
            cut = np.argpartition(block, -4, axis=1)[:, :-4]
            np.put_along_axis(block, cut, 0.0, axis=1)
            if rows is not None:
                w[part] = block
    w[w < 0.0001] = 0.0
    return _normalize(w)


class _Surface:
    """One graph per character, including matching points across split UVs and meshes."""

    def __init__(self, xyz, edges):
        x, y = edges.T
        lengths = np.linalg.norm(xyz[x] - xyz[y], axis=1)
        keep = lengths > 1.0e-6
        self.x, self.y, self.lengths = x[keep], y[keep], lengths[keep]
        self.src = np.concatenate((self.x, self.y))
        self.dst = np.concatenate((self.y, self.x))
        self.weight = 1.0 / np.maximum(np.tile(self.lengths, 2), 0.0015)
        denom = np.bincount(self.src, weights=self.weight, minlength=len(xyz))
        self.weight /= np.maximum(denom[self.src], 1.0e-10)
        self.isolated = denom == 0.0
        _, groups, counts = np.unique(
            np.rint(xyz * 100000).astype(np.int64), axis=0, return_inverse=True, return_counts=True
        )
        groups = groups.ravel()
        self.duplicates = np.flatnonzero(counts[groups] > 1)
        _, self.keys, self.counts = np.unique(
            groups[self.duplicates], return_inverse=True, return_counts=True
        )

    def seams(self, w):
        if not len(self.duplicates):
            return
        avg = np.zeros((len(self.counts), w.shape[1]), dtype=np.float32)
        np.add.at(avg, self.keys, w[self.duplicates])
        avg /= self.counts[:, None]
        w[self.duplicates] = avg[self.keys]

    def mean(self, w):
        out = np.empty_like(w)
        for j in range(w.shape[1]):
            out[:, j] = np.bincount(self.src, weights=self.weight * w[self.dst, j], minlength=len(w))
        out[self.isolated] = w[self.isolated]
        return out

    def mean_flagged(self, w, flags):
        """Gather only the one-ring edges of detected strain outliers."""
        rows = np.flatnonzero(flags)
        take = flags[self.src]
        dense = np.empty(len(flags), dtype=np.int32)
        dense[rows] = np.arange(len(rows), dtype=np.int32)
        src, dst = dense[self.src[take]], self.dst[take]
        weights = self.weight[take]
        out = np.empty((len(rows), w.shape[1]), dtype=w.dtype)
        for j in range(w.shape[1]):
            out[:, j] = np.bincount(src, weights=weights * w[dst, j], minlength=len(rows))
        isolated = self.isolated[rows]
        out[isolated] = w[rows[isolated]]
        return out


def _islands(count, graph):
    """Union mesh edges and weld UV duplicates for classification only."""
    parent = np.arange(count, dtype=np.int32)
    left, right = graph.x, graph.y
    if len(graph.duplicates):
        order = np.argsort(graph.keys)
        ordered = graph.duplicates[order]
        a, b = ordered[:-1], ordered[1:]
        shared = np.diff(graph.keys[order]) == 0
        left = np.concatenate((left, a[shared]))
        right = np.concatenate((right, b[shared]))
    while len(left):
        a, b = parent[left], parent[right]
        active = a != b
        if not active.any():
            break
        a, b = a[active], b[active]
        np.minimum.at(parent, np.maximum(a, b), np.minimum(a, b))
        while (parent[parent] != parent).any():
            parent = parent[parent]
        left, right = a, b
    order = np.argsort(parent)
    return np.split(order, np.flatnonzero(np.diff(parent[order])) + 1)


def _ease(distance, half_width):
    t = np.clip(0.5 + 0.5 * distance / half_width, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _sleeve_blends(x, y, z, heads, roles, side, chest, shoulders, sleeves):
    """Blend detached sleeve caps and the body under them in the same rest space.

    A sleeve that starts inside a torso shell cannot move as a rigid upper arm
    while that shell stays on the chest. Use the same falloff across both layers
    at their contact, preserving the existing elbow blend towards the cuff.
    """
    if not shoulders or not sleeves:
        return
    for suffix, q in ((".L", 1), (".R", -1)):
        upper, lower = roles["upper_arm" + suffix], roles["forearm" + suffix]
        pivot = float(heads[upper] @ side) * q
        span = float(heads[lower] @ side) * q - pivot
        if pivot < 0.04 or span < 0.055:
            continue
        sx = x * q
        torso = np.concatenate([part[sx[part] > 0.0] for part in shoulders])
        if not len(torso):
            continue
        extent = np.concatenate(
            [np.full(np.count_nonzero(sx[part] > 0.0), sx[part].max()) for part in shoulders]
        )
        # Merge overlapping falloffs once, even for a double-layered cap.
        coverage = np.zeros(len(torso), dtype=x.dtype)
        half = min(0.90 * pivot, 0.65 * span, 0.095)
        split_patch = all(sx[part].min() > 0 or sx[part].max() < 0 for part in shoulders)

        def influence(distance):
            if split_patch:
                # A separate deltoid must also stay attached to its inner
                # collar and blend fully into the arm at its outer edge.
                return _ease(distance - pivot - 0.012, half * 0.66)
            # Leave a little support from the chest at the end of a loose
            # sleeve to avoid stretching the cap around the elbow pivot.
            return 0.96 * _ease(distance - 0.92 * pivot, half)

        for ii in sleeves:
            a, b = sx[ii].min(), sx[ii].max()
            if (
                abs(a - pivot) > 0.24 * span
                or b > pivot + 1.12 * span
                or b - a < 0.28 * span
                or z[ii].max() < heads[upper, 2] - 0.48 * span
                or z[ii].min() < heads[lower, 2] - 0.04
            ):
                continue
            depth, height = np.ptp(y[ii]), np.ptp(z[ii])
            if min(depth, height) < 0.13 * span or max(depth, height) > 1.15 * span:
                continue
            # Require actual shoulder geometry inside the proximal sleeve
            # envelope. Do not bind floating arm accessories to the torso.
            gap = np.maximum.reduce(
                (
                    y[ii].min() - y[torso],
                    y[torso] - y[ii].max(),
                    z[ii].min() - z[torso],
                    z[torso] - z[ii].max(),
                )
            )
            contact = (gap <= 0.004) & (sx[torso] >= a) & (sx[torso] < a + 0.45 * (b - a))
            if np.count_nonzero(contact) < 4:
                continue
            cap = torso[contact]
            cuff = ii[sx[ii] < a + 0.45 * (b - a)]
            if not len(cuff):
                continue

            def sample(indices):
                subset = indices[:: 1 + len(indices) // 256]
                return np.column_stack((sx[subset], y[subset], z[subset]))

            delta = sample(cap)[:, None, :] - sample(cuff)
            close = np.sum(delta * delta, axis=2).min(axis=1) < min(0.012, 0.10 * span) ** 2
            if np.count_nonzero(close) < 3:
                continue
            fade = min(0.085, 0.68 * span)
            overlap = (extent >= a) * (1.0 - _ease(gap - 0.006 - 0.5 * fade, 0.5 * fade))
            coverage = np.maximum(coverage, overlap)
            yield ii, chest, 1.0 - influence(sx[ii])
        if coverage.any():
            yield torso, upper, influence(sx[torso]) * coverage


PARTS = ("other", "head", "hair", "torso", "arm", "sleeve", "hip", "skirt", "leg")


def _fit_islands(xyz, w, graph, heads, tails, roles, side, blends, parts=None, labels=None, locks=None):
    """Resolve detached hair, garments, shoes and limb shells as whole surfaces.

    Only a new, upright human rig uses this pass. Keep imported skins on the
    conservative repair path. Smooth anatomical transitions in rest coordinates
    keep duplicate clothing shells in step without joining mesh datablocks.
    """
    need = ("upper_arm", "forearm", "hand", "thigh", "shin", "foot")
    if not all(k + s in roles for s in (".L", ".R") for k in need):
        return {}
    spine = [
        roles.get(n, roles.get(m))
        for n, m in (
            ("下半身", "spine"),
            ("上半身", "spine.001"),
            ("上半身2", "spine.003"),
            ("首", "spine.004"),
            ("頭", "spine.006"),
        )
    ]
    if None in spine:
        return {}
    pelvis, waist, chest, neck, head = spine
    up = np.array((0.0, 0.0, 1.0), dtype=np.float32)
    back = _unit(np.cross(up, side))
    x = xyz @ side
    y = (xyz - heads[head]) @ back
    z = xyz[:, 2]
    skull = heads[head, 2]
    neck_z = heads[neck, 2]
    counts = {}
    if labels is None:
        labels = np.zeros(len(xyz), dtype=np.uint8)
    shoulders, sleeves = [], []
    for ii in _islands(len(w), graph):
        if not len(ii):
            continue
        px, py, pz = x[ii], y[ii], z[ii]
        sign = 1 if px.mean() >= 0 else -1
        suffix = ".L" if sign == 1 else ".R"
        upper, lower, hand, thigh, shin, foot = (roles[k + suffix] for k in need)
        sx = px * sign
        width = np.ptp(px)
        x0, x1 = sx.min(), sx.max()
        z0, z1 = pz.min(), pz.max()
        ymid, zm = py.mean(), pz.mean()
        knee, ankle = heads[shin, 2], heads[foot, 2]
        reach = abs(heads[lower] @ side)
        arm_z = heads[upper, 2]
        # A detached lock may extend to the floor. Its top remains near the
        # skull, its bulk behind the neck, and it does not envelop the torso.
        hanging = (
            z1 >= neck_z - 0.036
            and z0 < knee + 0.04
            and (py.min() > -0.035 or (z1 > skull and np.median(py[pz < knee + 0.04]) > 0.095))
            and py.max() > 0.10
            and ymid > 0.055
            and np.min(np.abs(px[pz >= z1 - 0.1])) < 0.155
        )
        if (
            locks is not None
            and len(ii) >= 12
            and z1 > skull + 0.01
            and z0 < skull - 0.15
            and py.min() > -0.03
            and py.max() > 0.10
            and ymid > 0.045
            and np.min(np.abs(px[pz >= z1 - 0.075])) < 0.155
        ):
            locks.append(ii)
        if hanging:
            w[ii] = 0.0
            w[ii, head] = 1.0
            counts["head"] = counts.get("head", 0) + len(ii)
            labels[ii] = PARTS.index("hair")
            continue
        # A skirt/coat joined to a jacket can extend below the knee. Distinguish
        # it from a continuous body by the absence of ankles and foot geometry.
        jacket = (
            z0 > ankle + 0.09
            and z0 < 0.075
            and z1 > arm_z - 0.025
            and width > 0.28
            and x0 < -0.08
            and x1 > 0.08
        )
        # Large fused bodies with feet must stay spatially skin-bound.
        if z0 < knee and z1 > arm_z and not jacket:
            continue
        back_strand = z1 > skull - 0.01 and py.max() > 0.092 and ymid > 0.045 and z0 > knee
        behind = py.min() > 0.135 and z0 > knee and ymid > 0.17
        detail = None
        if back_strand or behind or (z0 >= neck_z - 0.025 and x1 < 0.225):
            kind = "head"
            if (
                ((back_strand or behind) and z1 > neck_z and z1 - z0 > 0.075)
                or (
                    z1 > skull + 0.052
                    and z0 < skull + 0.032
                    and (x0 > 0.012 or ymid > 0.005 or np.ptp(py) < 0.055)
                )
                or (z1 > skull + 0.077 and z0 > skull + 0.025 and z1 - z0 > 0.026)
            ):
                detail = "hair"
            w[ii] = 0.0
            w[ii, head] = 1.0
        elif z0 < knee - 0.07 and z1 < 0.135 and x0 < -0.025 and x1 < 0.125 and width < 0.23:
            # Trousers joined at the crotch. Use the actual side below the
            # pelvis, and fade the common upper rings back to the pelvis.
            kind = "leg"
            w[ii] = 0.0
            for s, q in ((".L", 1), (".R", -1)):
                idx = ii[px * q >= 0] if q > 0 else ii[px * q > 0]
                t, k, f = (roles[name + s] for name in ("thigh", "shin", "foot"))
                height = z[idx]
                follow = _ease(-height - 0.023, 0.087)
                bend = _ease(heads[k, 2] - height, 0.104)
                boot = _ease(heads[f, 2] + 0.018 - height, 0.058)
                w[idx, pelvis] = 1.0 - follow
                w[idx, t] = follow * (1.0 - bend)
                w[idx, k] = follow * bend * (1.0 - boot)
                w[idx, f] = follow * bend * boot
        elif (
            x0 > -0.012
            and x1 < 0.15
            and (
                (z0 < knee + 0.085 and z1 < 0.129)
                or (
                    # Thigh straps and small holsters move with one leg. Avoid
                    # applying this to a panel spanning the hips or a skirt hem.
                    z1 < -0.045
                    and width < 0.087
                    and x1 < 0.106
                    and abs(ymid) < 0.105
                    and np.ptp(py) < 0.135
                    and sx.mean() > 0.022
                )
            )
        ):
            kind = "leg"
            w[ii] = 0.0
            # Use anatomical bands instead of Euclidean nearest neighbours:
            # vertices on the inside of a boot stay on the same foot.
            bend = _ease(knee - pz, 0.104)
            boot = _ease(ankle + 0.018 - pz, 0.058)
            w[ii, thigh] = 1.0 - bend
            w[ii, shin] = bend * (1.0 - boot)
            w[ii, foot] = bend * boot
            toe = roles.get("toe" + suffix)
            if toe is not None:
                along = (xyz[ii] - heads[toe]) @ _unit(tails[toe] - heads[toe])
                w[ii, toe] = w[ii, foot] * _ease(along, 0.029)
                w[ii, foot] -= w[ii, toe]
        elif (
            x0 > 0.042
            and x1 > max(0.112, reach * 0.59)
            and zm > 0.073
            and z1 > heads[hand, 2] - 0.025
            and z0 > -0.06
            and ymid < 0.12
        ):
            kind = "arm"
            sleeves.append(ii)
            # A short outer layer with a cuff on the arm shaft. Exclude a
            # connected hand or a whole bare arm continuing to the fingers.
            wrist_x = abs(heads[hand] @ side)
            bell = (
                np.ptp(py) > 0.078
                and z1 - z0 > 0.046
                and x1 < abs(tails[hand] @ side) + 0.021
                and x0 < wrist_x
            )
            if bell or (
                x1 < wrist_x + 0.009
                and width > 0.026
                and np.ptp(py) > 0.033
                and z1 - z0 > 0.026
                and x0 < wrist_x - 0.035
            ):
                detail = "sleeve"
            w[ii] = 0.0
            axis = heads[hand] - heads[upper]
            axis -= back * (axis @ back)
            axis = _unit(axis)
            current = xyz[ii]
            along = (current - heads[lower]) @ axis
            elbow = _ease(along, 0.10)
            wrist = _ease((current - heads[hand]) @ axis, 0.043)
            w[ii, upper] = 1.0 - elbow
            w[ii, lower] = elbow * (1.0 - wrist)
            w[ii, hand] = elbow * wrist
        elif z0 > knee + 0.025 and z1 < 0.155 and zm < 0.115:
            # Detached hips and flared panels follow the pelvis. Keep only a
            # little leg follow on the hem, so a knee lift cannot tear a panel.
            kind = "hip"
            # A panel descending below the hip, with lateral or fore/aft
            # flare outside the leg envelope. Do not tag belts or thigh straps.
            short = (
                z0 < 0.032
                and z1 - z0 > 0.057
                and z1 > 0.015
                and (width > 0.215 or (x1 > 0.14 and np.ptp(py) > 0.117))
            )
            if short or (
                z0 < -0.045
                and z1 - z0 > 0.05
                and z1 > -0.07
                and (width > 0.133 or x1 > 0.13 or np.ptp(py) > 0.16)
                and (x1 > 0.116 or py.min() < -0.122 or py.max() > 0.096 or z0 < -0.12)
            ):
                detail = "skirt"
            w[ii] = 0.0
            follow = 0.23 * _ease(0.027 - pz, 0.16)
            w[ii, pelvis] = 1.0
            for s, q in ((".L", 1), (".R", -1)):
                influence = follow * _ease(q * px - 0.038, 0.03)
                w[ii, roles["thigh" + s]] = influence
                w[ii, pelvis] -= influence
        elif (
            jacket
            or (z0 > knee + 0.04 and x1 < 0.16 and width < 0.27 and z1 > arm_z)
            or (z0 > -0.035 and x1 < 0.139 and width < 0.265)
        ):
            kind = "torso"
            if (not jacket and x0 < -0.025 and x1 > 0.025 and z0 < arm_z - 0.06 and z1 > arm_z - 0.03) or (
                x0 > 0.012
                and x0 < abs(heads[upper] @ side)
                and x1 > abs(heads[upper] @ side) + 0.014
                and x1 < reach
                and z0 > arm_z - 0.105
                and z1 > arm_z - 0.025
                and z1 < skull
                and abs(ymid) < 0.068
                and np.ptp(py) > 0.024
            ):
                shoulders.append(ii)
            w[ii] = 0.0
            first = _ease(pz - heads[waist, 2], 0.055)
            second = _ease(pz - heads[chest, 2], 0.075)
            third = _ease(pz - neck_z, 0.052)
            fourth = _ease(pz - skull, 0.044)
            w[ii, pelvis] = 1.0 - first
            w[ii, waist] = first * (1.0 - second)
            w[ii, chest] = first * second * (1.0 - third)
            w[ii, neck] = first * second * third * (1.0 - fourth)
            w[ii, head] = first * second * third * fourth
            if jacket:
                for s, q in ((".L", 1), (".R", -1)):
                    idx = ii[px * q > 0.02]
                    u, l, h = (roles[name + s] for name in ("upper_arm", "forearm", "hand"))
                    axis = heads[h] - heads[u]
                    axis -= back * (axis @ back)
                    axis = _unit(axis)
                    current = xyz[idx]
                    elbow = _ease((current - heads[l]) @ axis, 0.10)
                    wrist = _ease((current - heads[h]) @ axis, 0.043)
                    radial = x[idx] * q
                    # Blend the sleeve into the torso only around the armpit.
                    mix = _ease(radial - abs(heads[u] @ side) - 0.012, 0.065)
                    mix *= _ease(z[idx] - arm_z + 0.095 + 0.88 * (radial - 0.085), 0.074)
                    mix *= _ease(neck_z + 0.035 - z[idx], 0.053)
                    w[idx] *= 1.0 - mix[:, None]
                    w[idx, u] = mix * (1.0 - elbow)
                    w[idx, l] = mix * elbow * (1.0 - wrist)
                    w[idx, h] = mix * elbow * wrist
        else:
            continue
        labels[ii] = PARTS.index(detail or kind)
        counts[kind] = counts.get(kind, 0) + len(ii)
    blends.extend(_sleeve_blends(x, y, z, heads, roles, side, chest, shoulders, sleeves))
    if parts is not None:
        parts.update(zip(PARTS, np.bincount(labels, minlength=len(PARTS)).tolist()))
    return counts


def _poses(bones, heads, tails, roles, side):
    """Freeze subtree membership and approximate eight LBS limb tests in bind space."""
    lookup = {b.name: i for i, b in enumerate(bones)}
    up = np.array([0, 0, 1], dtype=np.float32)
    forward = _unit(np.cross(side, up))
    tests = []
    for suffix in (".L", ".R"):
        for joint, angle, direction, chain in (
            ("upper_arm", 60, up, ("upper_arm", "forearm", "hand")),
            ("forearm", 80, forward, ("forearm", "hand")),
            ("thigh", 45, forward, ("thigh", "shin", "foot", "toe")),
            ("shin", 80, -forward, ("shin", "foot", "toe")),
        ):
            key = joint + suffix
            j = roles.get(key)
            if j is None:
                continue
            pivot = heads[j]
            axis = _unit(np.cross(tails[j] - pivot, direction))
            if np.linalg.norm(axis) < 0.5:
                axis = side
            indices = {j}
            indices.update(lookup[b.name] for b in bones[j].children_recursive if b.name in lookup)
            # Rigify deform chains may be siblings under mechanism bones.
            indices.update(i for k, i in roles.items() if k.split(".")[0] in chain and suffix in k)
            if "hand" in chain:
                indices.update(
                    i for k, i in roles.items() if suffix in k and k.startswith(("f_", "thumb", "palm"))
                )
            tests.append((key, pivot, axis, math.radians(angle), sorted(indices)))
    return tests


def _check(xyz, w, surface, tests, cache=None, *, strains=None):
    x, y, lengths = surface.x, surface.y, surface.lengths
    strain = np.zeros(len(x), dtype=np.float32)
    summaries = {}
    for key, pivot, axis, angle, joints in tests:
        weight = w[:, joints].sum(axis=1)
        # Rigidly co-moving edges preserve their length exactly.
        subset = np.flatnonzero(np.abs(weight[x] - weight[y]) > 0.0005)
        if not len(subset):
            summaries[key] = 0
            continue
        shift = cache.get(key) if cache is not None else None
        if shift is None:
            delta = xyz - pivot
            shift = np.cross(axis, delta) * math.sin(angle) + (np.outer(delta @ axis, axis) - delta) * (
                1.0 - math.cos(angle)
            )
            if cache is not None:
                cache[key] = shift
        moved = xyz + shift * weight[:, None]
        bent = np.linalg.norm(moved[x[subset]] - moved[y[subset]], axis=1)
        # A floor in character heights avoids magnifying UV micro-edges.
        stress = np.abs(bent - lengths[subset]) / np.maximum(lengths[subset], 0.003)
        summaries[key] = int(np.count_nonzero(stress > 0.55))
        strain[subset] = np.maximum(strain[subset], stress)
    bad = strain > 0.55
    if strains is not None:
        strains[:] = strain
    flags = np.zeros(len(xyz), dtype=bool)
    flags[x[bad]] = True
    flags[y[bad]] = True
    score = float(np.square(np.maximum(strain - 0.35, 0.0)).sum())
    return (
        flags,
        score,
        {
            "bad_edges": int(bad.sum()),
            "bad_vertices": int(flags.sum()),
            "max_strain": round(float(strain.max(initial=0)), 5),
            "poses": summaries,
        },
    )


def _surface_guard(xyz, flags, slices, tests, cache):
    """An edge improvement must not introduce a collapsed or stretched face."""
    from .pose_quality import _cross, _rotate_delta

    faces = []
    for obj, start, end in slices:
        if not flags[start:end].any():
            continue
        data = obj.data
        data.calc_loop_triangles()
        tri = np.empty((len(data.loop_triangles), 3), dtype=np.int32)
        data.loop_triangles.foreach_get("vertices", tri.ravel())
        tri += start
        faces.append(tri[flags[tri].any(axis=1)])
    if not faces:
        return None
    tri = np.concatenate(faces)
    pos = xyz[tri]
    area = np.linalg.norm(_cross(pos), axis=1)
    span = np.square(pos - np.roll(pos, 1, axis=1)).sum(axis=2).max(axis=1)
    use = (area > 2.0e-6) & (area > 0.055 * span)
    tri, area = tri[use], area[use]
    if not len(tri):
        return None
    ids, local = np.unique(tri, return_inverse=True)
    local = local.reshape(-1, 3)
    offsets = {
        key: cache[key][ids] if key in cache else _rotate_delta(xyz[ids] - pivot, axis, angle)
        for key, pivot, axis, angle, _ in tests
    }

    def unsafe(weights):
        out = []
        limbs = {}

        def check(delta):
            ratio = np.linalg.norm(_cross((xyz[ids] + delta)[local]), axis=1) / area
            out.append((ratio > 2.1) | (ratio < 0.24))

        for key, pivot, axis, angle, joints in tests:
            delta = offsets[key] * weights[np.ix_(ids, joints)].sum(axis=1)[:, None]
            check(delta)
            if key.startswith("thigh."):
                limbs[key[-1]] = delta, axis, angle
            if key.startswith("shin.") and key[-1] in limbs:
                parent, axis, angle = limbs[key[-1]]
                check(parent + delta + _rotate_delta(delta, axis, angle))
        return np.asarray(out)

    return tri, unsafe


def _refine_stress(xyz, w, graph, tests, cache, sides, locks, score, result, slices):
    """Relax only the ends of overstretched edges on newly generated skins.

    Neighbourhood smoothing can stall when nearby sound edges dominate the
    average. Exchange a small amount along each failing edge, then retry all
    poses. Separate arrays for the residual keep this pass reversible.
    """
    if not result["bad_edges"] or cache is None or w.nbytes > 64 * 1024**2:
        return w, result, 0
    pinned = np.zeros(len(w), bool)
    for ids in locks:
        pinned[ids] = True
    dup = graph.duplicates
    if len(dup):
        pin = np.bincount(graph.keys, weights=pinned[dup], minlength=len(graph.counts)) > 0
        pinned[dup] = pin[graph.keys]
    strain = np.empty(len(graph.x), dtype="f")
    flags, _, _ = _check(xyz, w, graph, tests, cache, strains=strain)
    if len(dup):
        active = np.bincount(graph.keys, weights=flags[dup], minlength=len(graph.counts)) > 0
        flags[dup] = active[graph.keys]
    if flags.sum() > 6000:
        return w, result, 0
    guard = _surface_guard(xyz, flags, slices, tests, cache)
    if guard:
        faces, unsafe = guard
        original = unsafe(w)
    rounds = 0
    for _ in range(4):
        bad = strain > 0.55
        if not bad.any():
            break
        x, y = graph.x[bad], graph.y[bad]
        src, dst = np.r_[x, y], np.r_[y, x]
        mask = ~pinned[src]
        src, dst = src[mask], dst[mask]
        if not len(src) or len(src) * w.shape[1] > 3000000:
            break
        affected, owner, count = np.unique(src, return_inverse=True, return_counts=True)
        avg = np.zeros((len(affected), w.shape[1]), w.dtype)
        np.add.at(avg, owner.ravel(), w[dst])
        delta = avg / count[:, None] - w[affected]
        changed = np.zeros(len(w), bool)
        changed[affected] = True
        if len(dup):
            active = np.bincount(graph.keys, weights=changed[dup], minlength=len(graph.counts)) > 0
            changed[dup] = active[graph.keys]
        trial = w.copy()
        residual = np.empty_like(strain)
        for gain in (0.18, 0.065):
            trial[changed] = w[changed]
            trial[affected] += gain * delta
            graph.seams(trial)
            _trim_sides(trial, sides)
            subset = trial[changed]
            _limit(subset)
            trial[changed] = subset
            if len(dup):
                trial[dup[~changed[dup]]] = w[dup[~changed[dup]]]
            if np.any(trial[changed].sum(axis=1) < 0.99999):
                continue
            _, value, stats = _check(xyz, trial, graph, tests, cache, strains=residual)
            # A fragile elbow must not veto a good knee correction. Revert
            # new hotspots together with their seam copies, then verify again.
            for retry in range(2):
                reject = (residual > 0.55) & (residual > strain + 1.0e-6)
                undo = np.zeros(len(w), bool)
                if guard:
                    undo[faces[(unsafe(trial) & ~original).any(axis=0)]] = True
                if not reject.any() and not undo.any():
                    break
                undo[graph.x[reject]] = True
                undo[graph.y[reject]] = True
                if len(dup):
                    active = np.bincount(graph.keys, weights=undo[dup], minlength=len(graph.counts)) > 0
                    undo[dup] = active[graph.keys]
                trial[undo] = w[undo]
                _, value, stats = _check(xyz, trial, graph, tests, cache, strains=residual)
            if (
                value >= score
                or stats["bad_edges"] > result["bad_edges"]
                or stats["max_strain"] > result["max_strain"]
                or np.any((residual > 0.55) & ~bad)
                or (guard and (unsafe(trial) & ~original).any())
                or any(n > result["poses"][k] for k, n in stats["poses"].items())
            ):
                continue
            w, score, result, strain = trial, value, stats, residual
            rounds += 1
            break
        else:
            break
    return w, result, rounds


def _commit(slices, bones, w, arm):
    for mesh, start, end in slices:
        values = w[start:end]
        if mesh.data.users > 1:
            mesh.data = mesh.data.copy()
        all_ids = list(range(end - start))
        for j, b in enumerate(bones):
            group = mesh.vertex_groups.get(b.name)
            if group is not None:
                group.remove(all_ids)
            indices = np.flatnonzero(values[:, j] > 0.0)
            if not len(indices):
                continue
            if group is None:
                group = mesh.vertex_groups.new(name=b.name)
            # Use a single batch for rigid regions. Preserve full precision at joints.
            rigid = values[indices, j] == 1.0
            if rigid.any():
                group.add(indices[rigid].tolist(), 1.0, "REPLACE")
            for i in indices[~rigid]:
                group.add([int(i)], float(values[i, j]), "REPLACE")
        if not any(m.type == "ARMATURE" and m.object == arm for m in mesh.modifiers):
            mod = mesh.modifiers.new("MRelay • Skin", "ARMATURE")
            mod.object = arm
        mesh.data.update()


def solve(arm, meshes, progress=None, *, repair=False):
    """Fit or repair a skin, keeping custom non-bone masks. Never change actual poses."""
    notify = progress or (lambda value, text: None)
    notify(0.0, "检查骨架和权重")
    meshes = list(meshes)
    bones = [b for b in arm.data.bones if b.use_deform]
    if not bones or not meshes:
        raise ValueError("找不到可用变形骨骼或网格")
    if any(obj.mode != "OBJECT" for obj in meshes):
        raise ValueError("请在物体模式下绑定")
    if any(
        mod.type == "ARMATURE" and mod.object and mod.object != arm for obj in meshes for mod in obj.modifiers
    ):
        raise ValueError("存在其他绑定，已保留原骨架")
    lookup = {b.name: j for j, b in enumerate(bones)}
    if any(g.lock_weight and g.name in lookup for obj in meshes for g in obj.vertex_groups):
        raise ValueError("已有锁定的骨骼权重，未覆盖")
    heads, tails, origin, scale, side, roles = _frame(bones)
    xyz, edges, slices = _geometry(arm, meshes)
    xyz = (xyz - origin) / scale
    if not np.isfinite(xyz).all():
        raise ValueError("检测到无效顶点坐标")
    graph = _Surface(xyz, edges)
    notify(0.13, "计算骨骼与顶点距离")
    distances = _distances(xyz, heads, tails)
    # A limited distance falloff blends across joint rings without capturing remote limbs.
    sides = _sides(bones, heads, tails, side, xyz)
    for rows, cols in sides:
        distances[np.ix_(rows, cols)] = np.inf
    nearest = distances.min(axis=1)
    nearest_index = distances.argmin(axis=1)
    fallback = np.empty_like(distances) if repair else distances
    np.add(distances, 0.00055, out=fallback)
    np.divide(nearest[:, None] + 0.00055, fallback, out=fallback)
    np.power(fallback, 3.0, out=fallback)
    _limit(fallback)
    w = np.zeros_like(fallback) if repair else fallback
    missing = wrong = far = 0
    if repair:
        for obj, start, end in slices:
            indices = {g.index: lookup[g.name] for g in obj.vertex_groups if g.name in lookup}
            for v in obj.data.vertices:
                for g in v.groups:
                    j = indices.get(g.group)
                    if j is not None and math.isfinite(g.weight):
                        w[start + v.index, j] = max(0.0, g.weight)
        holes = w.sum(axis=1) < 1.0e-6
        missing = int(holes.sum())
        _normalize(w)
        w[holes] = fallback[holes]
    tests = _poses(bones, heads, tails, roles, side)
    # Pose offsets are invariant while the solver changes only weights.
    cache = {} if xyz.nbytes * len(tests) <= 24 * 1024**2 else None
    notify(0.25, "试算抬手、弯肘、抬腿和屈膝")
    _, _, initial = _check(xyz, w, graph, tests, cache)
    notify(0.38, "修复错侧权重、漏绑和孤点")
    blends = []
    parts = {}
    locks = []
    regions = (
        {} if repair else _fit_islands(xyz, w, graph, heads, tails, roles, side, blends, parts, locks=locks)
    )
    wrong = _trim_sides(w, sides)
    # Preserve valid original weights. Remove only strong anatomical contradictions.
    if repair:
        bad = (distances > (np.sqrt(nearest)[:, None] + 0.18) ** 2) & (w > 0)
        far = int(bad.any(axis=1).sum())
        w[bad] = 0.0
        del bad
    del distances
    holes = w.sum(axis=1) < 0.001
    w[holes] = fallback[holes]
    _normalize(w)
    graph.seams(w)
    avg = graph.mean(w)
    spikes = np.abs(avg - w).sum(axis=1) > 1.55
    w[spikes] = avg[spikes]
    if not repair:
        w = 0.55 * w + 0.45 * avg
    del avg
    # Apply the common rest-space field after independent topology smoothing.
    # Otherwise the different tessellations pull the two contact layers apart.
    for rows, anchor, mix in blends:
        w[rows] *= 1.0 - mix[:, None]
        w[rows, anchor] += mix
    graph.seams(w)
    _trim_sides(w, sides)
    holes = w.sum(axis=1) < 0.001
    w[holes] = 0.0
    w[np.flatnonzero(holes), nearest_index[holes]] = 1.0
    del fallback
    _limit(w)
    notify(0.56, "校正接缝和关节过渡")
    flags, score, result = _check(xyz, w, graph, tests, cache)
    rounds = 0
    for pass_id in range(4):
        if not flags.any():
            break
        notify(0.60 + 0.06 * pass_id, "局部平滑与试姿复查")
        trial = w.copy()
        trial[flags] = 0.35 * w[flags] + 0.65 * graph.mean_flagged(w, flags)
        graph.seams(trial)
        _trim_sides(trial, sides)
        # Only the affected vertices and seam copies can gain influences.
        changed = flags.copy()
        if len(graph.duplicates):
            changed[graph.duplicates] |= np.count_nonzero(trial[graph.duplicates], axis=1) > 4
        _limit(trial, changed)
        changed_flags, new_score, stats = _check(xyz, trial, graph, tests, cache)
        if new_score >= score or stats["bad_edges"] > result["bad_edges"]:
            break
        flags, score, result = changed_flags, new_score, stats
        w = trial
        rounds += 1
    follow = {}
    extra = 0
    if not repair:
        if result["bad_edges"]:
            notify(0.82, "复测局部关节拉伸和压缩")
            w, result, extra = _refine_stress(
                xyz, w, graph, tests, cache, sides, locks, score, result, slices
            )
        from .hair_follow import adjust

        notify(0.84, "复核转头时长发与肩臂接触")
        follow = adjust(arm, xyz, w, heads, roles, side, slices, locks, tests)
    notify(0.86, "核对归一化和影响骨骼数")
    sums = w.sum(axis=1)
    unweighted = int((sums < 0.001).sum())
    max_influences = int((w > 0).sum(axis=1).max())
    error = float(np.abs(sums - 1.0).max())
    if unweighted or not np.isfinite(w).all() or error > 1.0e-5 or max_influences > 4:
        raise ValueError("蒙皮权重验收未通过，未写入")
    notify(0.91, "写入修复后的蒙皮")
    _commit(slices, bones, w, arm)
    report = dict(
        region_vertices=regions,
        parts=parts,
        hair_follow=follow,
        vertices=len(xyz),
        bones=len(bones),
        edges=len(graph.x),
        unweighted=unweighted,
        holes_filled=missing,
        wrong_side=wrong,
        distant=far,
        isolated_spikes=int(spikes.sum()),
        seam_vertices=len(graph.duplicates),
        passes=rounds,
        edge_passes=extra,
        pose_count=len(tests),
        stress_before=initial["bad_edges"],
        stress_after=result["bad_edges"],
        before=initial,
        after=result,
        max_influences=max_influences,
        weight_error=error,
        needs_review=bool(
            len(tests) < 8
            or not len(graph.x)
            or result["bad_edges"] > max(8, 0.003 * len(graph.x))
            or result["max_strain"] > 2.5
        ),
    )
    notify(1.0, "已检查蒙皮，部分关节需复核" if report["needs_review"] else "蒙皮检查完成")
    return report
