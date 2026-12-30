# SPDX-License-Identifier: GPL-3.0-only
"""Runs in the Python that has newton-physics: cloth over a moving body. Never imported.

python move_worker.py <folder with job.npz> <cuda:0 | cpu>
The solver is VBD of Newton (https://github.com/newton-physics/newton, Apache-2.0) with its Divide and
Truncate contact. The body is cloth to it as well, driven point by point, so there is one kind of contact.
"""

import faulthandler
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import motion

sys.path.pop(0)

FOLDER, DEVICE = Path(sys.argv[1]), sys.argv[2]
REPORT = FOLDER / "report.json"
REACH = 0.002  # the skin goes no further than this in a step
FADE = 0.03  # cloth further from the skin than this is not carried along
told = {"started": time.time(), "step": "open", "done": False, "error": ""}


def tell(**now):
    told.update(now, seconds=round(time.time() - told["started"], 1))
    REPORT.write_text(json.dumps(told, ensure_ascii=False, indent=1), encoding="utf-8")


def around(tri, count):
    out = [[] for _ in range(count)]
    for k, face in enumerate(tri):
        for p in face:
            out[p].append(k)
    return out


def main():
    import newton
    import warp as wp

    wp.config.quiet = True
    wp.set_device(DEVICE)
    job = np.load(FOLDER / "job.npz")
    how = json.loads(str(job["how"]))
    cloth, tri, poses, areas = job["points"], job["tri"], job["poses"], job["areas"]
    skin, skin_tri = job["skin"], job["skin_tri"]  # (frames, points, 3), seen from the trunk
    n, m, frames = len(cloth), skin.shape[1], len(skin)
    fastest = float(np.linalg.norm(np.diff(skin, axis=0), axis=2).max())  # in a frame, seen from the trunk
    per = how["substeps"] or int(np.clip(np.ceil(fastest / REACH), 20, 80))
    per += per % 2
    fastest /= per
    step = 1 / (how["fps"] * per)
    wait = round(how["settle"] * how["fps"])  # frames before the body starts

    build = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    mass = np.zeros(n)
    np.add.at(mass, tri.ravel(), np.repeat(areas * job["density"] / 3, 3))
    build.add_particles(cloth.tolist(), [(0.0, 0.0, 0.0)] * n, mass=mass.tolist(), radius=[0.001] * n)
    build.add_particles(skin[0].tolist(), [(0.0, 0.0, 0.0)] * m, mass=[0.0] * m, radius=[0.001] * m)
    stretch = job["stretch"].tolist()
    build.add_triangles(*tri.T.tolist(), tri_ke=stretch, tri_ka=stretch, tri_kd=[how["damp"]] * len(tri))
    none = [0.0] * len(skin_tri)
    build.add_triangles(*(skin_tri + n).T.tolist(), tri_ke=none, tri_ka=none, tri_kd=none)
    if len(build.tri_poses) != len(tri) + len(skin_tri):
        raise RuntimeError("有压扁的三角形，解算不能开始")
    hinge = job["hinges"]
    build.add_edges(
        *hinge[:, :4].T.tolist(),
        edge_ke=job["bend"].tolist(),
        edge_kd=[how["damp"]] * len(hinge),
    )
    edge = motion.hinges(skin_tri)[:, :4] + n
    build.add_edges(*edge.T.tolist(), edge_ke=[0.0] * len(edge), edge_kd=[0.0] * len(edge))
    for p, q in np.vstack([job["ties"], job["tacks"]]):
        build.add_spring(int(p), int(q), how["thread"], 0.0, 0.0)
    for p, q in job["pins"]:
        build.add_spring(int(p), int(q) + n, how["thread"], 0.0, 0.0)
    build.color(include_bending=True)
    model = build.finalize()

    inverse = model.tri_poses.numpy()
    inverse[: len(tri)] = poses
    model.tri_poses = wp.array(inverse, dtype=wp.mat22)
    size = model.tri_areas.numpy()
    size[: len(tri)] = areas
    model.tri_areas = wp.array(size, dtype=float)
    settled = model.edge_rest_angle.numpy()  # as the solve left it; "keep" of it is kept
    settled[: len(hinge)] *= job["keep"]
    model.edge_rest_angle = wp.array(settled, dtype=float)
    flags = model.particle_flags.numpy()
    flags[n:] |= int(newton.ParticleFlags.KINEMATIC)
    model.particle_flags = wp.array(flags, dtype=wp.int32)
    model.soft_contact_ke, model.soft_contact_kd = how["push"], how["push damp"]
    model.soft_contact_mu = how["friction"]

    near = around(tri, n)
    apart = {}
    for p, q in job["ties"].tolist():
        apart.setdefault(p, set()).update(near[q])
        apart.setdefault(q, set()).update(near[p])
    solver = newton.solvers.SolverVBD(
        model,
        iterations=how["iterations"],
        particle_enable_self_contact=True,
        particle_self_contact_margin=how["margin"],
        particle_self_contact_gap=how["gap"],
        particle_vertex_contact_buffer_size=how["pairs"],
        particle_edge_contact_buffer_size=2 * how["pairs"],
        particle_external_vertex_contact_filtering_map=apart or None,
    )

    total = (wait + frames - 1) * per
    at = np.clip(np.arange(1, total + 1) / per - wait, 0, frames - 1)
    pull, spin, grow, wind = motion.felt(job["turns"], job["places"], at, step)
    ways = [wp.array(x.astype("f4"), dtype=wp.vec3) for x in (pull, spin, grow, wind)]
    when = wp.array(at.astype("f4"), dtype=float)
    poses_of = wp.array(skin.astype("f4"), dtype=wp.vec3, ndim=2)
    clock = wp.zeros(1, dtype=int)
    air = float(how["air"])

    @wp.kernel
    def ride(
        x: wp.array[wp.vec3],
        v: wp.array[wp.vec3],
        mass: wp.array[float],
        clock: wp.array[int],
        pull: wp.array[wp.vec3],
        spin: wp.array[wp.vec3],
        grow: wp.array[wp.vec3],
        wind: wp.array[wp.vec3],
        air: float,
        f: wp.array[wp.vec3],
    ):
        k, i = clock[0], wp.tid()
        w = spin[k]
        carried = wp.cross(w, x[i])
        a = pull[k] - wp.cross(w, carried) - 2.0 * wp.cross(w, v[i]) - wp.cross(grow[k], x[i])
        f[i] = mass[i] * (a - air * (v[i] + carried + wind[k]))

    @wp.kernel
    def pose(
        poses: wp.array2d[wp.vec3],
        when: wp.array[float],
        clock: wp.array[int],
        now: wp.array[wp.vec3],
        by: wp.array[wp.vec3],
    ):
        i, t = wp.tid(), when[clock[0]]
        k = wp.min(int(t), poses.shape[0] - 2)
        s = t - float(k)
        by[i] = poses[k, i] * (1.0 - s) + poses[k + 1, i] * s - now[i]

    @wp.kernel
    def carry(
        skin: wp.uint64,
        by: wp.array[wp.vec3],
        full: float,
        none: float,
        step: float,
        x: wp.array[wp.vec3],
        v: wp.array[wp.vec3],
        gone: wp.array[wp.vec3],
    ):
        """Cloth close to the skin goes with it before anything is solved: a thigh moves further in a step
        than contact reaches. All layers go alike, less with distance, so none passes another. The speed this
        is worth is taken off for the solve and given back by `settle`: it pushes nothing, the view moves."""
        i = wp.tid()
        gone[i] = wp.vec3(0.0)
        hit = wp.mesh_query_point_sign_normal(skin, x[i], none)
        if not hit.result:
            return
        off = x[i] - wp.mesh_eval_position(skin, hit.face, hit.u, hit.v)
        far = wp.length(off)
        a = wp.mesh_get_index(skin, hit.face * 3)
        b = wp.mesh_get_index(skin, hit.face * 3 + 1)
        c = wp.mesh_get_index(skin, hit.face * 3 + 2)
        go = by[a] * hit.u + by[b] * hit.v + by[c] * (1.0 - hit.u - hit.v)
        gone[i] = go * wp.clamp((none - far) / (none - full), 0.0, 1.0)
        if hit.sign < 0.0 and far < full:  # it slipped in: out again, a little at a time
            away = hit.sign * off / far if far > 1e-6 else wp.mesh_eval_face_normal(skin, hit.face)
            x[i] = x[i] + away * wp.min(far + 0.0005, 0.0005)
        x[i] = x[i] + gone[i]
        v[i] = v[i] - gone[i] / step

    @wp.kernel
    def settle(gone: wp.array[wp.vec3], step: float, v: wp.array[wp.vec3]):
        i = wp.tid()
        v[i] = v[i] + gone[i] / step

    @wp.kernel
    def follow(by: wp.array[wp.vec3], first: int, now: wp.array[wp.vec3], x: wp.array[wp.vec3]):
        i = wp.tid()
        now[i] = now[i] + by[i]
        x[first + i] = now[i]

    @wp.kernel
    def tick(clock: wp.array[int]):
        clock[0] = clock[0] + 1

    one, two, control = model.state(), model.state(), model.control()
    control.particle_target_q = wp.clone(one.particle_q)
    at_skin = wp.array(skin[0].astype("f4"), dtype=wp.vec3)
    surface = wp.Mesh(points=at_skin, indices=wp.array(skin_tri.astype("i4").ravel(), dtype=int))
    by = wp.zeros(m, dtype=wp.vec3)
    full = how["margin"] + how["gap"]
    none = max(FADE, full + 2.5 * fastest)
    gone = wp.zeros(n, dtype=wp.vec3)
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()

    def pair():
        for now, then in ((one, two), (two, one)):
            now.clear_forces()
            wp.launch(pose, dim=m, inputs=[poses_of, when, clock, at_skin], outputs=[by])
            wp.launch(
                carry,
                dim=n,
                inputs=[surface.id, by, full, none, step],
                outputs=[now.particle_q, now.particle_qd, gone],
            )
            wp.launch(follow, dim=m, inputs=[by, n], outputs=[at_skin, now.particle_q])
            surface.refit()
            given = [now.particle_q, now.particle_qd, model.particle_mass, clock, *ways, air]
            wp.launch(ride, dim=n, inputs=given, outputs=[now.particle_f])
            wp.copy(control.particle_target_q, now.particle_q)  # or the solver puts the body back
            solver.step(now, then, control, contacts, step)
            wp.launch(settle, dim=n, inputs=[gone, step], outputs=[then.particle_qd])
            wp.launch(tick, dim=1, inputs=[clock])

    graph = None
    if wp.get_device().is_cuda:
        with wp.ScopedCapture() as capture:
            pair()
        graph = capture.graph
        clock.zero_()
        at_skin.assign(skin[0].astype("f4"))
        surface.refit()
        fresh = model.state()
        one.assign(fresh)
        two.assign(fresh)
    tell(step="solve", frames=wait + frames - 1)
    out = [cloth]
    for frame in range(wait + frames - 1):
        solver.rebuild_bvh(one)
        for _ in range(per // 2):
            wp.capture_launch(graph) if graph else pair()
        got = one.particle_q.numpy()[:n].copy()  # on the CPU it is a view
        if not np.isfinite(got).all():
            raise RuntimeError(f"第 {frame} 帧布飞了：substeps 加大，或者动作放慢")
        if frame >= wait - 1:
            out.append(got) if frame >= wait else out.__setitem__(0, got)
        tell(frame=frame + 1)
    np.savez(FOLDER / "moved.npz", points=np.array(out, "f4"))
    tell(done=True, step="done", rest={"settled": True})


tell()
LOG = open(FOLDER / "worker.log", "w", encoding="utf-8")  # noqa: SIM115 - open until the process ends
os.dup2(LOG.fileno(), 2)  # nobody reads the pipe, and a crash inside the driver is told nowhere else
faulthandler.enable(LOG)
try:
    main()
except Exception as error:
    tell(error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1800:])
    raise
