# SPDX-License-Identifier: GPL-3.0-only
"""Blender-independent adapter to Waifu Physics' Kawaii Physics solver.

The caller supplies evaluated linear chains and moving capsule endpoints in a
single Z-up centimetre space. Simulated joints use explicit end points so
that a one-bone lock of hair works exactly like the end of a longer chain.
"""

import math

import numpy as np

from .vendor.waifu.solver import build as wp
from .vendor.waifu.solver import forces, step_numpy, system, uemath


def _track(track, frames):
    a = np.asarray(track, dtype=np.float64)
    if a.shape != (frames, 2, 3) or not np.isfinite(a).all():
        raise ValueError("骨骼或碰撞体轨迹无效")
    return a


def _settings(kind, length, strength, stiffness, damping, bridges):
    hair = kind == "hair"
    g = system.Group()
    # Scale angular freedom gently instead of multiplying simulated offsets
    # after collision resolution. This also preserves lengths at all strengths.
    compliance = (1.0 + strength) * 0.5
    g.settings.update(
        stiffness=stiffness if stiffness is not None else (0.069 if hair else 0.125) / compliance,
        damping=damping if damping is not None else (0.176 if hair else 0.24),
        radius=min(2.5, length * (0.14 if hair else 0.19)),
        limit_angle=min(60.0, strength * (31.0 if hair else 27.0)),
    )
    g.curves.update(
        stiffness=lambda r: 1.32 - 0.53 * r,
        limit_angle=lambda r: 0.45 + 0.55 * r,
        radius=lambda r: 0.45 + 0.55 * r,
    )
    if not hair:
        # Finish with collision projection. A final XPBD link pass would pull
        # panels pushed apart by a rising knee back into the thigh capsule.
        g.iterations_before_collision = 2
        g.iterations_after_collision = 0
        g.constraint_subdivision_count = 1 if bridges else 0
        g.constraint_subdivision_feedback_scale = 0.78
    return g


def _links(rows, closed):
    # Rows contain indices of heads and one explicit tail per chain. Fixed
    # roots are never linked: Kawaii's XPBD can move both ends of a link.
    adjacent = list(zip(rows, rows[1:]))
    if closed and len(rows) > 2:
        adjacent.append((rows[-1], rows[0]))
    for a, b in adjacent:
        count = min(len(a), len(b)) - 1
        for j in range(1, count + 1):
            ia = a[round(j * (len(a) - 1) / count)]
            ib = b[round(j * (len(b) - 1) / count)]
            yield str(ia), str(ib), -1, False


def _leg(name):
    key = "".join(c for c in name.casefold() if c.isalnum())
    return key in ("左足", "右足", "左脚", "右脚") or any(k in key for k in ("thigh", "upleg", "upperleg"))


def _follow(group, rows, points, index, capsules, amount):
    """Use Kawaii's SyncSpec with each panel's nearest thigh, relative to its hip."""
    legs = [a for name, a, _ in capsules if _leg(name)]
    if not legs or not amount:
        return []
    result = []
    for run in rows:
        # Movement of the thigh *direction* excludes world translation.
        leg = min(legs, key=lambda a: np.linalg.norm(a[0, 0, :2] - points[0, run[0], :2]))
        direction = leg[:, 1] - leg[:, 0]
        delta = direction - direction[0]
        out = points[:, run[-1], :2] - leg[:, 0, :2]
        size = np.linalg.norm(out, axis=1) * np.linalg.norm(delta[:, :2], axis=1)
        scale = np.clip(np.sum(out * delta[:, :2], axis=1) / np.maximum(size, 1.0e-6), 0.0, 1.0)
        # Do not drag the opposite side of a skirt through the moving leg.
        shifts = delta * (amount * scale)[:, None]
        target = forces.SyncTargetSpec(
            int(index[run[1]]), rate_curve=lambda t, start=1.0 / (len(run) - 1): start + (1.0 - start) * t
        )
        spec = forces.SyncSpec(targets=[target], rest_location=(0.0, 0.0, 0.0))
        group.sync_bones.append(spec)
        result.append((spec, shifts))
    return result


def _shapes(capsules):
    """Prepare rotation and centre arrays once; only current-frame shapes are installed."""
    for _, a, r in capsules:
        vector = a[:, 1] - a[:, 0]
        lengths = np.linalg.norm(vector, axis=1)
        small = lengths < 1.0e-5
        vector[small] = (0.0, 0.0, 1.0)
        axis = np.zeros_like(vector)
        axis[:, 2] = 1.0
        q = uemath.find_between(axis, vector)
        yield (a.mean(axis=1), q, lengths, r)


def _stabilize(solved, points, first, last, runs, capsules, cuts, fps):
    """Damp alternating *secondary* offsets without filtering the keyed motion.

    Project back onto each animated segment length. Reject a whole chain for a
    frame if a joint or midpoint would enter a capsule or deepen an overlap.
    Do not look across a discontinuity or change either endpoint of the clip.
    """
    if len(solved) < 4:
        return 0
    keep = np.ones(len(solved), bool)
    keep[[0, -1]] = False
    for i in cuts:
        keep[i - 1 : i + 2] = False
    if not keep.any():
        return 0
    # Budget the extra checks independently of clip length.
    if len(last) * len(solved) * max(len(capsules), 1) > 5000000:
        return 0
    bones = solved[:, last] - solved[:, first]
    lag = bones - (points[:, last] - points[:, first])
    change = np.diff(lag, n=2, axis=0) * min(0.205, 0.205 * (fps / 24.0) ** 2)
    span = np.linalg.norm(bones[1:-1], axis=2, keepdims=True)
    scale = np.minimum(1.0, 0.11 * span / np.maximum(1.0e-9, np.linalg.norm(change, axis=2, keepdims=True)))
    adjusted = bones[1:-1] + change * scale
    bones[1:-1] = adjusted * span / np.maximum(1.0e-9, np.linalg.norm(adjusted, axis=2, keepdims=True))
    candidate = solved.copy()
    for j, (a, b) in enumerate(zip(first, last)):
        candidate[:, b] = candidate[:, a] + bones[:, j]
    bad = np.zeros((len(solved), len(last)), bool)
    if capsules:

        def samples(p):
            return np.concatenate([p[:, last], (p[:, first] + p[:, last]) * 0.5], axis=1)

        before, after = samples(solved), samples(candidate)
        for _, path, radius in capsules:
            anchor = path[:, 0, None]
            axis = path[:, 1, None] - anchor
            inv = 1.0 / np.maximum(1.0e-12, np.sum(axis * axis, axis=2))

            def d2(samples):
                delta = samples - anchor
                proj = np.clip(np.einsum("ijk,ijk->ij", delta, axis) * inv, 0.0, 1.0)
                delta -= proj[:, :, None] * axis
                return np.einsum("ijk,ijk->ij", delta, delta)

            new = d2(after)
            if not np.any(new < radius * radius):
                continue
            deeper = new + 1.0e-8 < np.minimum(radius * radius, d2(before))
            bad |= deeper[:, : len(last)] | deeper[:, len(last) :]
    total = start = 0
    for row in runs:
        end = start + len(row) - 1
        ok = keep & ~bad[:, start:end].any(axis=1)
        if ok.any():
            ids = np.ix_(ok, row[1:])
            solved[ids] = candidate[ids]
            total += int(ok.sum())
        start = end
    return total


def simulate(
    chains,
    rest,
    poses,
    colliders,
    fps,
    progress=None,
    *,
    strength=1.0,
    closed=True,
    leg_follow=0.32,
    stats=None,
    stiffness=None,
    damping=None,
    collision=True,
    gravity=None,
    floor=None,
    radii=None,
):
    """Return {bone: float64[frames,2,3]} without mutating the caller's geometry.

    stiffness and damping, when supplied, override the two group presets.
    closed links the last and first skirt chains. The collider switch is
    independent of leg_follow. A strength of zero is a true simulation bypass.
    """
    grouped = {k: [list(run) for run in chains.get(k, ()) if len(run)] for k in ("hair", "skirt")}
    names = [n for runs in grouped.values() for run in runs for n in run]
    if not 1 <= len(names) <= 512 or len(set(names)) != len(names):
        raise ValueError("需要 1–512 根互不重复的动态骨骼")
    if any(len(run) > 64 for runs in grouped.values() for run in runs):
        raise ValueError("单条动态链过长")
    if not 8 <= fps <= 240 or not 0.0 <= strength <= 2.0 or not 0.0 <= leg_follow <= 1.0:
        raise ValueError("帧率、摆动强度或腿部跟随量超出范围")
    if (stiffness is not None and not 0.01 <= stiffness <= 1.0) or (
        damping is not None and not 0.0 <= damping <= 1.0
    ):
        raise ValueError("刚度或阻尼超出范围")
    if any(n not in poses or n not in rest for n in names):
        raise ValueError("物理链缺少静止骨架或动画数据")
    frames = len(poses[names[0]])
    if not 1 <= frames <= 4096 or len(colliders) > 96:
        raise ValueError("请缩短帧范围或减少碰撞体")
    capsules = [(n, _track(a, frames), float(r)) for n, a, r in colliders]
    if any(not np.isfinite(r) or r <= 0.0 for _, _, r in capsules):
        raise ValueError("碰撞体半径必须为有限正数")
    output = {n: _track(poses[n], frames).copy() for n in names}
    if not strength:
        if stats is not None:
            stats.update(
                solver="OFF", frames=frames, steps=0, links=0, colliders=0, tip_peak_cm=0.0, resets=0
            )
        if progress:
            progress(1.0, "已保留原动作")
        return output

    tracks, rest_points, parents, lengths, pairs = [], [], [], [], []
    specs, runs_by_group = [], {}
    for kind, runs in grouped.items():
        if not runs:
            continue
        rows = []
        for run in runs:
            row = [len(tracks)]
            tracks.append(output[run[0]][:, 0])
            rest_points.append(np.asarray(rest[run[0]], dtype=float)[0])
            parents.append(-1)
            lengths.append(0.0)
            for name in run:
                a = np.asarray(rest[name], dtype=float)
                if a.shape != (2, 3) or not np.isfinite(a).all():
                    raise ValueError("静止骨骼坐标无效")
                length = float(np.linalg.norm(a[1] - a[0]))
                vector = output[name][:, 1] - output[name][:, 0]
                if length < 1.0e-4 or np.min(np.linalg.norm(vector, axis=1)) < 1.0e-4:
                    raise ValueError("零长动态骨骼 · " + name)
                # Simulate concatenated directions. Position offsets between
                # unconnected controls are not additional flexible bones.
                tracks.append(tracks[-1] + vector)
                rest_points.append(rest_points[-1] + a[1] - a[0])
                lengths.append(length)
                parents.append(row[-1])
                row.append(len(tracks) - 1)
                pairs.append((row[-2], row[-1]))
            rows.append(row)
        runs_by_group[kind] = rows
        segment = float(np.median([lengths[i] for run in rows for i in run[1:]]))
        group = _settings(kind, segment, strength, stiffness, damping, collision and bool(capsules))
        specs.append(
            wp.GroupSpec(
                group,
                [(str(r[0]), None) for r in rows],
                links=list(_links(rows, closed)) if kind == "skirt" else [],
            )
        )

    points = np.stack(tracks, axis=1)
    ref = np.asarray(rest_points)
    sk = wp.Skeleton(
        [str(i) for i in range(len(tracks))],
        parents,
        lengths,
        ref,
        np.tile([0.0, 0.0, 0.0, 1.0], (len(tracks), 1)),
    )
    # Keep e.g. 23.976 fps on exactly two substeps per frame, avoiding the
    # periodic catch-up tick caused by a nominal 48 Hz accumulator.
    ticks = math.ceil(48.0 / math.ceil(fps))
    rate = fps * ticks
    engine = wp.build(sk, specs, target_framerate=rate, max_substeps=8)
    engine.target_framerate = rate
    dt = np.float32(1.0) / np.float32(rate)
    frame_dt = dt * np.float32(ticks)
    if frame_dt / dt < ticks:
        frame_dt = np.nextafter(frame_dt, np.float32(np.inf))
    index = np.empty(len(tracks), np.int32)
    rows = np.flatnonzero(engine.bone >= 0)
    index[engine.bone[rows]] = rows
    first, last = np.asarray(pairs).T
    tail_rows = [run[-1] for runs in runs_by_group.values() for run in runs]
    sync = []
    if "skirt" in runs_by_group:
        sync = _follow(specs[-1].group, runs_by_group["skirt"], points, index, capsules, leg_follow)
    shapes = list(_shapes(capsules)) if collision else []
    solved = np.empty_like(points)
    roots = np.flatnonzero(np.asarray(parents) < 0)
    threshold = max(
        12.0,
        0.8
        * float(np.max([sum(lengths[i] for i in run) for runs in runs_by_group.values() for run in runs])),
    )
    # Short chains on a fast moving head can cross the teleport threshold
    # on consecutive frames. A continuous stroke retains its momentum.
    travel = np.diff(points[:, roots], axis=0)
    speed = np.linalg.norm(travel, axis=2)
    continuous = np.zeros_like(speed, dtype=bool)
    if frames > 2:
        for frame, adjacent in ((slice(1, None), slice(None, -1)), (slice(None, -1), slice(1, None))):
            diff = travel[frame] - travel[adjacent]
            continuous[frame] |= np.linalg.norm(diff, axis=2) < 0.45 * speed[frame]
    cut = np.any((speed > threshold) & (~continuous | (speed > 2.0 * threshold)), axis=1)
    resets = 0
    cuts = []
    for f, p in enumerate(points):
        if f % 8 == 0 and progress:
            progress(f / frames, "Kawaii 骨骼动力学 · %d / %d" % (f + 1, frames))
        if not f or cut[f - 1]:
            engine.frame_pose[index] = p
            engine.begin(engine.frame_pose, engine.frame_pose_rot)
            resets += int(f != 0)
            if f:
                cuts.append(f)
        for spec, delta in sync:
            spec.location = delta[f]
        if shapes:
            limits = [
                system.Shape(
                    system.CAPSULE if length[f] > 1.0e-5 else system.SPHERE_OUTER,
                    location=centre[f],
                    rotation=q[f],
                    radius=r,
                    length=length[f],
                )
                for centre, q, length, r in shapes
            ]
            engine.set_shapes([limits] * len(specs))
        engine.frame_pose[index] = p
        engine.step_frame(frame_dt, step_numpy)
        solved[f] = engine.loc[index]
        if not np.isfinite(solved[f]).all():
            raise ValueError("物理解算不稳定，请检查模型比例与动作")
    # Anchor to exact evaluated roots and retain each *animated* bone's length.
    vector = solved[:, last] - solved[:, first]
    length = np.linalg.norm(vector, axis=2)
    base = points[:, last] - points[:, first]
    if np.any(length < 1.0e-6):
        raise ValueError("物理链长度退化，请检查碰撞体")
    vector *= (np.linalg.norm(base, axis=2) / length)[:, :, None]
    solved[:, roots] = points[:, roots]
    for i, name in enumerate(names):
        a, b = pairs[i]
        solved[:, b] = solved[:, a] + vector[:, i]
    stabilized = _stabilize(
        solved,
        points,
        first,
        last,
        [run for group in runs_by_group.values() for run in group],
        capsules if collision else [],
        cuts,
        fps,
    )
    for i, name in enumerate(names):
        a, b = pairs[i]
        output[name][:, 0] = solved[:, a]
        output[name][:, 1] = solved[:, b]
    if gravity is not None:
        down = np.asarray(gravity, dtype=float)
        if down.shape != (3,) or not np.isfinite(down).all() or np.linalg.norm(down) < 1.0e-7:
            raise ValueError("重力方向无效")
        down = down / np.linalg.norm(down)
        diagnostics = stats if stats is not None else {}
        limits = capsules if collision else []
        diagnostics["gravity"] = down.tolist()
        if floor is not None:
            diagnostics["floor"] = float(floor)
        if grouped["hair"]:
            from . import sway_gravity_hair

            if progress:
                progress(0.95, "计算发束重力与支撑面")
            sway_gravity_hair.apply(
                grouped,
                rest,
                poses,
                limits,
                fps,
                output,
                down,
                diagnostics,
                strength=strength,
                floor=floor,
                radii=radii,
            )
        if grouped["skirt"]:
            from . import sway_gravity_skirt

            if progress:
                progress(0.98, "计算裙摆重力与裙片联动")
            sway_gravity_skirt.apply(
                grouped, rest, poses, limits, fps, output, down, diagnostics, strength=strength, floor=floor
            )
        if not all(np.isfinite(a).all() for a in output.values()):
            raise ValueError("重力解算产生了无效骨链")
    if stats is not None:
        ends = np.stack([output[run[-1]][:, 1] for runs in grouped.values() for run in runs], axis=1)
        delta = np.linalg.norm(ends - points[:, tail_rows], axis=2)
        stats.update(
            solver="Waifu Physics / Kawaii · NumPy",
            frames=frames,
            rate=rate,
            steps=frames * ticks,
            stabilized=stabilized,
            links=len(engine.link_a),
            colliders=len(shapes),
            sync=len(sync),
            tip_peak_cm=round(float(delta.max()), 4),
            resets=resets,
        )
    if progress:
        progress(1.0, "动力学求解完成")
    return output
