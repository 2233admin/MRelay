# SPDX-License-Identifier: GPL-3.0-only
"""Pure-NumPy mesh topology audit, BFS winding repair, mirror symmetry, and PUCT-MCTS planner."""

from __future__ import annotations

import math
from collections import Counter, defaultdict, deque

import numpy as np


def _face_edges(face: np.ndarray | list[int] | tuple[int, ...]) -> list[tuple[int, int]]:
    k = len(face)
    return [(int(face[i]), int(face[(i + 1) % k])) for i in range(k)]


def _signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    v = np.asarray(verts, dtype=float)
    vol = 0.0
    for f in faces:
        p0 = v[int(f[0])]
        for i in range(1, len(f) - 1):
            p1 = v[int(f[i])]
            p2 = v[int(f[i + 1])]
            vol += float(np.dot(p0, np.cross(p1, p2))) / 6.0
    return vol


def audit_mesh_topology(verts: np.ndarray, faces: np.ndarray) -> dict[str, int | float | bool]:
    """Audit manifoldness, watertightness, consistent winding, signed volume, and X-mirror symmetry."""
    v = np.asarray(verts, dtype=float)
    f_arr = np.asarray(faces, dtype=int)
    directed: Counter[tuple[int, int]] = Counter()
    undirected: Counter[tuple[int, int]] = Counter()
    degenerate = 0
    for f in f_arr:
        if len(set(f.tolist())) < len(f):
            degenerate += 1
        for a, b in _face_edges(f):
            directed[(a, b)] += 1
            undirected[(a, b) if a < b else (b, a)] += 1

    boundary = sum(1 for c in undirected.values() if c == 1)
    non_manifold = sum(1 for c in undirected.values() if c > 2)
    inconsistent = sum(
        1 for (a, b), c in directed.items() if c > 1 and undirected[(min(a, b), max(a, b))] == 2
    )
    vol = _signed_volume(v, f_arr) if len(f_arr) else 0.0

    # Symmetry RMS across X = 0 via nearest mirrored vertex
    if len(v):
        mirrored = v.copy()
        mirrored[:, 0] = -mirrored[:, 0]
        # Chunked pairwise distance for low memory
        sq_dists = np.empty(len(v), dtype=float)
        step = 256
        for start in range(0, len(v), step):
            block = mirrored[start : start + step]
            d2 = np.sum((block[:, None, :] - v[None, :, :]) ** 2, axis=2)
            sq_dists[start : start + step] = np.min(d2, axis=1)
        sym_rms = float(np.sqrt(np.mean(sq_dists)))
    else:
        sym_rms = 0.0

    return {
        "n_verts": len(v),
        "n_faces": len(f_arr),
        "n_degenerate_faces": int(degenerate),
        "n_boundary_edges": int(boundary),
        "n_non_manifold_edges": int(non_manifold),
        "n_inconsistent_edges": int(inconsistent),
        "is_watertight": bool(boundary == 0 and non_manifold == 0 and len(f_arr) > 0),
        "is_consistently_oriented": bool(inconsistent == 0 and non_manifold == 0),
        "signed_volume": float(vol),
        "symmetry_rms_x": sym_rms,
    }


def fix_winding_bfs(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Propagate consistent face winding via edge-adjacency BFS and orient closed shells outward.

    Strictly preserves vertex coordinates (zero vertex drift).
    """
    v = np.asarray(verts, dtype=float)
    out = np.array(faces, dtype=int, copy=True)
    n_faces = len(out)
    if n_faces == 0:
        return out

    edge_to_faces: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
    for fi, f in enumerate(out):
        for a, b in _face_edges(f):
            key = (a, b) if a < b else (b, a)
            edge_to_faces[key].append((fi, a, b))

    adj: list[list[tuple[int, bool]]] = [[] for _ in range(n_faces)]
    for entries in edge_to_faces.values():
        if len(entries) != 2:
            continue
        (f1, a1, b1), (f2, a2, b2) = entries
        same_dir = a1 == a2 and b1 == b2
        adj[f1].append((f2, same_dir))
        adj[f2].append((f1, same_dir))

    visited = [False] * n_faces
    for seed in range(n_faces):
        if visited[seed]:
            continue
        comp: list[int] = [seed]
        visited[seed] = True
        flip = {seed: False}
        q = deque([seed])
        while q:
            cur = q.popleft()
            for nxt, same_dir in adj[cur]:
                want_flip = flip[cur] ^ same_dir
                if not visited[nxt]:
                    visited[nxt] = True
                    flip[nxt] = want_flip
                    comp.append(nxt)
                    q.append(nxt)
        for fi in comp:
            if flip[fi]:
                out[fi] = out[fi][::-1]
        # Orient closed component outward (positive signed volume)
        comp_faces = out[comp]
        edge_counts = Counter((min(a, b), max(a, b)) for f in comp_faces for a, b in _face_edges(f))
        if edge_counts and set(edge_counts.values()) == {2} and _signed_volume(v, comp_faces) < 0.0:
            out[comp] = out[comp][:, ::-1]
    return out


def repair_mirror_symmetry_x(
    verts: np.ndarray,
    *,
    midline_tol: float = 1e-3,
    pair_tol: float = 0.08,
) -> tuple[np.ndarray, float]:
    """Enforce exact 1-to-1 mirror symmetry across X=0 and return (repaired_verts, max_shift)."""
    v = np.array(verts, dtype=float, copy=True)
    if len(v) == 0:
        return v, 0.0
    orig = v.copy()
    mid = np.abs(v[:, 0]) <= midline_tol
    v[mid, 0] = 0.0

    pos_idx = np.flatnonzero(v[:, 0] > midline_tol)
    neg_idx = np.flatnonzero(v[:, 0] < -midline_tol)
    if len(pos_idx) and len(neg_idx):
        mirrored_pos = v[pos_idx].copy()
        mirrored_pos[:, 0] = -mirrored_pos[:, 0]
        dmat = np.linalg.norm(mirrored_pos[:, None, :] - v[neg_idx][None, :, :], axis=2)
        # Greedy 1-to-1 closest pairing within pair_tol
        pairs: list[tuple[float, int, int]] = []
        for i, pi in enumerate(pos_idx):
            j = int(np.argmin(dmat[i]))
            dist = float(dmat[i, j])
            if dist <= pair_tol:
                pairs.append((dist, int(pi), int(neg_idx[j])))
        pairs.sort(key=lambda item: item[0])
        used_p: set[int] = set()
        used_n: set[int] = set()
        for _, pi, ni in pairs:
            if pi in used_p or ni in used_n:
                continue
            used_p.add(pi)
            used_n.add(ni)
            avg_x = 0.5 * (v[pi, 0] - v[ni, 0])
            avg_y = 0.5 * (v[pi, 1] + v[ni, 1])
            avg_z = 0.5 * (v[pi, 2] + v[ni, 2])
            v[pi] = (avg_x, avg_y, avg_z)
            v[ni] = (-avg_x, avg_y, avg_z)

    max_shift = float(np.max(np.linalg.norm(v - orig, axis=1)))
    return v, max_shift


def _deduplicate_faces(faces: np.ndarray) -> np.ndarray:
    seen: set[frozenset[int]] = set()
    kept = []
    for f in faces:
        key = frozenset(int(x) for x in f)
        if len(key) < len(f) or key in seen:
            continue
        seen.add(key)
        kept.append(f)
    return np.asarray(kept, dtype=int) if kept else np.empty((0, faces.shape[1]), dtype=int)


def _score_state(audit: dict[str, int | float | bool], sym_weight: float, drift: float) -> float:
    penalty = (
        10.0 * int(audit["n_inconsistent_edges"])
        + 12.0 * int(audit["n_non_manifold_edges"])
        + 8.0 * int(audit["n_degenerate_faces"])
        + (20.0 if bool(audit["is_watertight"]) and float(audit["signed_volume"]) < 0.0 else 0.0)
        + sym_weight * float(audit["symmetry_rms_x"])
        + 0.5 * drift
    )
    return 1.0 / (1.0 + penalty)


def plan_discrete_topology_repair(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    enforce_symmetry: bool = False,
    symmetry_tol: float = 1e-3,
    max_simulations: int = 48,
    c_puct: float = 1.4,
) -> dict[str, object]:
    """Go-style PUCT-MCTS discrete repair planner with zero-drift guard on valid meshes."""
    v0 = np.array(verts, dtype=float, copy=True)
    f0 = np.array(faces, dtype=int, copy=True)
    base_audit = audit_mesh_topology(v0, f0)
    sym_w = 50.0 if enforce_symmetry else 0.0

    # Zero-drift fast path: already clean meshes receive noop with 0.0 drift.
    sym_ok = (not enforce_symmetry) or (float(base_audit["symmetry_rms_x"]) <= symmetry_tol)
    vol_ok = (not bool(base_audit["is_watertight"])) or (float(base_audit["signed_volume"]) > 0.0)
    if (
        int(base_audit["n_inconsistent_edges"]) == 0
        and int(base_audit["n_non_manifold_edges"]) == 0
        and int(base_audit["n_degenerate_faces"]) == 0
        and vol_ok
        and sym_ok
    ):
        return {
            "verts": v0,
            "faces": f0,
            "actions": ["noop"],
            "drift": 0.0,
            "audit_before": base_audit,
            "audit_after": base_audit,
            "score": 1.0,
        }

    actions = ["dedup_faces", "fix_winding_bfs", "flip_all"]
    if enforce_symmetry:
        actions.append("repair_symmetry_x")

    def apply_action(v: np.ndarray, f: np.ndarray, act: str) -> tuple[np.ndarray, np.ndarray]:
        if act == "dedup_faces":
            return v, _deduplicate_faces(f)
        if act == "fix_winding_bfs":
            return v, fix_winding_bfs(v, f)
        if act == "flip_all":
            return v, f[:, ::-1].copy()
        if act == "repair_symmetry_x":
            v_new, _ = repair_mirror_symmetry_x(v)
            return v_new, f
        return v, f

    # Heuristic prior over discrete repair actions
    priors = {
        "dedup_faces": 0.35
        if int(base_audit["n_non_manifold_edges"]) + int(base_audit["n_degenerate_faces"]) > 0
        else 0.1,
        "fix_winding_bfs": 0.45 if int(base_audit["n_inconsistent_edges"]) > 0 or not vol_ok else 0.15,
        "flip_all": 0.25 if not vol_ok else 0.05,
        "repair_symmetry_x": 0.40 if enforce_symmetry and not sym_ok else 0.05,
    }
    p_sum = sum(priors[a] for a in actions)
    norm_p = {a: priors[a] / max(p_sum, 1e-9) for a in actions}

    # Compact depth-2 PUCT tree search (deterministic tie-breaking)
    visits: dict[tuple[str, ...], int] = defaultdict(int)
    value_sum: dict[tuple[str, ...], float] = defaultdict(float)

    best_seq: tuple[str, ...] = ()
    best_v, best_f = v0, f0
    best_audit = base_audit
    best_drift = 0.0
    best_score = _score_state(base_audit, sym_w, 0.0)

    for _ in range(max_simulations):
        seq: list[str] = []
        cur_v, cur_f = v0, f0
        for depth in range(3):
            parent_key = tuple(seq)
            parent_n = visits[parent_key] + 1
            best_act = None
            best_ucb = -1e9
            for act in actions:
                if act in seq:
                    continue  # Prune idempotent repeats
                child_key = (*seq, act)
                n_c = visits[child_key]
                q_c = value_sum[child_key] / n_c if n_c > 0 else 0.0
                ucb = q_c + c_puct * norm_p[act] * math.sqrt(parent_n) / (1 + n_c)
                if ucb > best_ucb:
                    best_ucb = ucb
                    best_act = act
            if best_act is None:
                break
            seq.append(best_act)
            cur_v, cur_f = apply_action(cur_v, cur_f, best_act)
            aud = audit_mesh_topology(cur_v, cur_f)
            drift = float(np.max(np.linalg.norm(cur_v - v0, axis=1))) if len(v0) else 0.0
            sc = _score_state(aud, sym_w, drift)
            if sc > best_score + 1e-12:
                best_score = sc
                best_seq = tuple(seq)
                best_v, best_f = cur_v, cur_f
                best_audit = aud
                best_drift = drift
            if depth == 0 and sc >= 0.9999:
                break
        # Backpropagate final sequence score
        aud_leaf = audit_mesh_topology(cur_v, cur_f)
        drift_leaf = float(np.max(np.linalg.norm(cur_v - v0, axis=1))) if len(v0) else 0.0
        val_leaf = _score_state(aud_leaf, sym_w, drift_leaf)
        for k in range(len(seq) + 1):
            key = tuple(seq[:k])
            visits[key] += 1
            value_sum[key] += val_leaf

    return {
        "verts": best_v,
        "faces": best_f,
        "actions": list(best_seq) if best_seq else ["noop"],
        "drift": best_drift,
        "audit_before": base_audit,
        "audit_after": best_audit,
        "score": best_score,
    }
