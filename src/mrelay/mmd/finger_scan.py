# SPDX-License-Identifier: GPL-3.0-only
"""Read the persistent branches of an open palm from a wrist-centred mesh."""

from types import SimpleNamespace

import numpy as np

from .skinning import _islands, _Surface, _unit


def _piece(points, edges, mask):
    ids = np.flatnonzero(mask)
    if len(ids) < 85 or len(ids) > 18000:
        return None
    index = np.full(len(mask), -1, dtype=np.int32)
    index[ids] = np.arange(len(ids))
    links = index[edges]
    links = links[(links >= 0).all(axis=1)]
    graph = _Surface(points[ids], links)
    return ids, graph


def _cuts(ids, graph, depth):
    # Join split UVs for topology only. Each cut then traces the same discrete
    # branches back towards the palm, even on unwelded OBJ and GLB imports.
    left, right = graph.x, graph.y
    if len(graph.duplicates):
        order = np.argsort(graph.keys)
        dup = graph.duplicates[order]
        same = np.diff(graph.keys[order]) == 0
        left = np.r_[left, dup[:-1][same]]
        right = np.r_[right, dup[1:][same]]
    local = depth[ids]
    order = np.argsort(-local)
    adjacency = [[] for _ in ids]
    for a, b in zip(left.tolist(), right.tolist()):
        adjacency[a].append(b)
        adjacency[b].append(a)
    groups = {}
    assigned = [None] * len(ids)
    for v in order.tolist():
        value = local[v]
        if value < 0.003:
            break
        parents = {assigned[j] for j in adjacency[v] if assigned[j] is not None}
        if not parents:
            groups[v] = [v]
            assigned[v] = v
            continue
        parent = max(parents, key=lambda k: len(groups[k]))
        if len(parents) > 1:
            for part in sorted(parents):
                rows = groups[part]
                if len(rows) >= 12 and 0.009 <= local[rows[0]] - value <= 0.065:
                    yield ids[rows], float(value)
        for part in parents - {parent}:
            rows = groups.pop(part)
            groups[parent].extend(rows)
            for i in rows:
                assigned[i] = parent
        groups[parent].append(v)
        assigned[v] = parent


def _shaft(points, axis):
    # Estimate the axis from the centres of the proximal and distal rings.
    # Two refinements remove the bias of a thumb pointing away from the arm.
    for _ in range(3):
        along = points @ axis
        lo, hi = np.percentile(along, [22, 78])
        start = points[along <= lo].mean(axis=0)
        end = points[along >= hi].mean(axis=0)
        axis = _unit(end - start)
    along = (points - start) @ axis
    a, b = np.percentile(along, [2, 99])
    if not 0.012 < b - a < 0.068:
        return None
    width = np.linalg.norm(points - start - along[:, None] * axis, axis=1)
    if np.percentile(width, 85) > min(0.011, (b - a) * 0.47):
        return None
    return start + axis * a, start + axis * b


def scan(xyz, edges, wrist, elbow, suffix):
    axis = _unit(wrist - elbow)
    delta = xyz - wrist
    forward = delta @ axis
    depth = np.linalg.norm(delta + 0.012 * axis, axis=1) - 0.012
    local = _piece(xyz, edges, (forward > -0.020) & (depth < 0.115))
    if local is None:
        return []
    ids, graph = local
    if len(graph.duplicates):
        # A split UV ring may contain several copies of every vertex. Run
        # branch detection once on the welded surface so seam copies cannot
        # leave the same knuckle in different components during a radial cut.
        _, first, inverse = np.unique(
            np.rint(xyz[ids] * 100000).astype(np.int64), axis=0, return_index=True, return_inverse=True
        )
        inverse = inverse.ravel()
        links = np.column_stack((inverse[graph.x], inverse[graph.y]))
        result = scan(xyz[ids[first]], links, wrist, elbow, suffix)
        for finger in result:
            order = np.full(len(first), -1, dtype=np.int32)
            order[finger.ids] = np.arange(len(finger.ids))
            selected = order[inverse] >= 0
            finger.ids = ids[selected]
            finger.weights = finger.weights[order[inverse[selected]]]
        return result
    # Ignore rings, sleeves, fingernails and nearby props disconnected from
    # the hand. Only a single convincing five-branch component is accepted.
    plans = []
    for island in _islands(len(ids), graph):
        if len(island) < 85:
            continue
        hand = ids[island]
        reach = float(depth[hand].max())
        if reach < 0.036 or reach > 0.110 or forward[hand].min() > 0.008:
            continue
        mask = np.zeros(len(xyz), bool)
        mask[hand] = True
        sub = _piece(xyz, edges, mask)
        if sub is None:
            continue
        candidates = []
        used = set()
        for ii, cut in _cuts(*sub, depth):
            if used.intersection(ii.tolist()) or cut > 0.77 * reach:
                continue
            if len(np.unique(np.round(xyz[ii], 5), axis=0)) < 11:
                continue
            shaft = _shaft(xyz[ii], _unit(delta[ii].mean(axis=0) + 0.012 * axis))
            if shaft is None:
                continue
            start, end = shaft
            candidates.append((ii, start, end, cut))
            used.update(ii.tolist())
        if len(candidates) != 5:
            continue
        candidates.sort(key=lambda item: item[3])
        thumb, *fingers = candidates
        if thumb[3] > 0.92 * np.median([item[3] for item in fingers]):
            continue
        tips = np.array([item[2] for item in fingers])
        direction = _unit(tips.mean(axis=0) - wrist)
        if direction @ axis < 0.68 or (thumb[2] - wrist) @ direction > 0.78 * reach:
            continue
        radial = thumb[2] - wrist
        radial = _unit(radial - direction * (direction @ radial))
        if not 0.013 < (thumb[2] - wrist) @ radial < 0.068:
            continue
        fingers.sort(key=lambda item: float(item[2] @ radial), reverse=True)
        across = np.array([item[2] @ radial for item in fingers])
        if np.min(-np.diff(across)) < 0.004 or np.ptp(across) > 0.075:
            continue
        if any(_unit(end - start) @ direction < 0.54 for _, start, end, _ in fingers):
            continue
        palm = _unit(np.cross(direction, radial)) * (1 if suffix == ".L" else -1)
        result = []
        for n, (ii, start, end, _) in enumerate([thumb] + fingers):
            shaft = _unit(end - start)
            length = np.linalg.norm(end - start)
            # The knuckle pivot lies just inside the visible webbing.
            start = start - shaft * min(0.004, length * 0.11)
            fractions = np.array((0.0, 0.36, 0.68, 1.0) if n == 0 else (0.0, 0.43, 0.745, 1.0))
            joints = start + fractions[:, None] * (end - start)
            normal = palm if n else _unit(palm * 0.65 - radial)
            normal = _unit(normal - shaft * (normal @ shaft))
            if np.linalg.norm(normal) < 0.95:
                break
            t = ((xyz[ii] - start) @ shaft) / np.linalg.norm(end - start)
            transitions = np.array([0.10, fractions[1], fractions[2]])
            q = np.clip(0.5 + (t[:, None] - transitions) / 0.36, 0.0, 1.0)
            q = q * q * (3.0 - 2.0 * q)
            weights = np.column_stack((1.0 - q[:, 0], q[:, 0] - q[:, 1], q[:, 1] - q[:, 2], q[:, 2]))
            if np.min(weights[:, 1:].sum(axis=0)) < 1.0:
                break
            result.append(SimpleNamespace(ids=ii, joints=joints, normal=normal, weights=weights))
        if len(result) == 5:
            plans.append(result)
    return plans[0] if len(plans) == 1 else []
