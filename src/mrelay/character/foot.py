# SPDX-License-Identifier: GPL-3.0-only
"""Legs and feet that stand: a skeleton with IK that finds the ground, down to each toe, and a shoe to slip into.

It is a rig, not a simulation. One control per foot says where it should go. Above the ground it swings free;
at the ground the sole stops, and what the control is pushed below it counts as weight: the toes part, the arch
comes down, the heel pad widens. Every toe has its own little IK and lies on whatever is under it. Rolling goes
over three pivots: heel, ball, tip. All of it is constraints and drivers, so any frame stands by itself.

Bones are named as MetaHuman and Unreal name theirs: thigh_l, calf_l, foot_l, ball_l, bigtoe_01_l.
"""

import bpy
import numpy as np
from mathutils import Matrix, Vector

from ..core.ops import REGISTRY, Operation, Param, Result
from ..lookdev import real_size, toon_ops, weave

MARK = "mrelay_foot_rig"
TOES = ("bigtoe", "indextoe", "middletoe", "ringtoe", "littletoe")
UP = Vector((0, 0, 1))


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _ankle(wide):
    """Which ring is the ankle: from below the first that is nearly as narrow as the shin gets."""
    wide = wide[: max(len(wide) // 3, 1)]
    return int(np.argmax(wide <= 1.12 * wide.min()))


class _Leg:
    """What is found on the mesh: where the joints of one leg are and which points are toes."""

    def __init__(self, points, faces, its, rings, height):
        self.its = its
        wide = np.array([r[2] for r in rings])
        low = _ankle(wide)
        self.ankle = Vector((*rings[low][1], rings[low][0]))
        foot = its[points[its, 2] < self.ankle.z + 1e-9]
        self.sole = float(points[foot, 2].min())
        flat = points[foot, :2] - rings[low][1]
        middle = (flat.min(axis=0) + flat.max(axis=0)) / 2
        front = np.linalg.svd(flat - flat.mean(axis=0), full_matrices=False)[2][0]
        front = front if front @ middle > 0 else -front  # the toes are farther from the ankle than the heel
        self.front = Vector((*front, 0)).normalized()
        self.side = self.front.cross(UP).normalized()  # to the right of one who looks along the foot
        along = points[foot] @ np.array(self.front)
        self.heel, self.tip = float(along.min()), float(along.max())
        self.long = self.tip - self.heel
        # What touches the ground: it rolls over the ends of that, not over the ends of the foot.
        down = along[points[foot, 2] < self.sole + 0.012 * self.long]
        self.stands = float(down.min()), float(down.max())
        across = points[foot] @ np.array(self.side)
        self.middle = float(across.min() + across.max()) / 2
        at = np.array([r[0] for r in rings])
        top = float(at.max())
        mid = np.array([r[1] for r in rings])

        def centre(z):
            return Vector((*(np.interp(z, at, mid[:, k]) for k in (0, 1)), z))

        knee = self.ankle.z + 0.57 * (top - self.ankle.z)
        # A knee that is dead straight does not know which way to bend.
        self.knee = centre(knee) + self.front * 0.004 * height
        self.hip = centre(min(top, knee + 0.98 * (knee - self.ankle.z)))
        self.left = self.ankle.x > 0
        self.toes = self._toes(points, faces, foot)
        self.ball = self.place(0.7, self.side.dot(self.ankle) + self._across(points, foot), 0.33)

    def _across(self, points, foot):
        along = points[foot] @ np.array(self.front)
        fore = points[foot][along > self.heel + 0.6 * self.long] @ np.array(self.side)
        return (fore.min() + fore.max()) / 2 - self.side.dot(self.ankle)

    def place(self, share, across, high):
        """A point so far along the foot, so far to its side, so high between sole and ankle."""
        out = self.front * (self.heel + share * self.long) + self.side * across
        out.z = self.sole + high * 0.5 * (self.ankle.z - self.sole)
        return out

    def _toes(self, points, faces, foot):
        """[(points of the toe, its base, its tip), ...] from the big one outwards. The foot is cut across from
        heel to tip, as the leg was from below: where a cut falls apart in five, there are the toes."""
        turn = np.array([self.side, UP, self.front])
        new = np.full(len(points), -1)
        new[foot] = np.arange(len(foot))
        mine = [tuple(new[list(f)]) for f in faces if (new[list(f)] >= 0).all()]
        there = points[foot] @ turn.T
        part, tubes = weave._tubes(there, mine, 90)
        found = []
        for one, rings in tubes.items():
            its = np.flatnonzero(part == one)
            if len(rings) >= 4 and len(its) and rings[0][0] > self.heel + 0.6 * self.long:
                found.append((float(np.mean([r[1][0] for r in rings])), its, rings))
        inner = -1.0 if (self.side.x > 0) == (self.ankle.x > 0) else 1.0  # the big toe is on the inner side
        found.sort(key=lambda f: -inner * f[0])
        out = []
        if len(found) == 5:
            for _, its, rings in found:
                base, tip = ((Vector((*r[1], r[0]))) for r in (rings[0], rings[-1]))
                out.append((foot[its], *(Vector(turn.T @ np.array(p)) for p in (base, tip))))
            return out
        # Toes in one piece, as in a sock: shares of the width stand in for them.
        fore = there[:, 2] > self.tip - 0.24 * self.long
        low, high = there[fore, 0].min(), there[fore, 0].max()
        cuts = np.cumsum([0, 0.32, 0.19, 0.18, 0.16, 0.15])
        spot = (there[:, 0] - low) / max(high - low, 1e-9)
        spot = 1 - spot if inner > 0 else spot
        for k in range(5):
            its = np.flatnonzero(fore & (spot >= cuts[k]) & (spot <= cuts[k + 1]))
            if not len(its):
                raise ValueError("脚的前端面太少，分不出脚趾")
            box = there[its]
            x, y = (box[:, a].min() / 2 + box[:, a].max() / 2 for a in (0, 1))
            ends = ((x, y, box[:, 2].min()), (x, y, box[:, 2].max()))
            out.append((foot[its], *(Vector(turn.T @ np.array(p)) for p in ends)))
        return out


def legs(points, faces):
    part, tubes = weave._tubes(points, faces)
    height, out = float(np.ptp(points[:, 2])), []
    for one, rings in tubes.items():
        wide = np.array([r[2] for r in rings])
        if len(rings) < 8:
            continue
        low = _ankle(wide)
        if low and wide[:low].max() > 1.5 * wide[low]:
            out.append(_Leg(points, faces, np.flatnonzero(part == one), rings, height))
    return out


def _weights(points, edges, leg, end):
    """{bone: share of each point}, handed down the chain joint by joint, then evened out over the mesh."""
    n = len(points)
    mine = np.zeros(n)
    mine[leg.its] = 1.0

    def past(joint, way, soft):
        """How far each point is on the other side of a joint."""
        return _smooth(((points - np.array(joint)) @ np.array(way.normalized())) / (2 * soft) + 0.5)

    shin, foot = (leg.ankle - leg.knee).normalized(), (leg.ball - leg.ankle).normalized()
    size = (leg.ankle - leg.knee).length
    out, left, was = {}, mine, None
    for bone, joint, way, soft in (
        ("thigh", leg.hip, leg.knee - leg.hip, 0.16 * size),
        ("calf", leg.knee, shin + (leg.knee - leg.hip).normalized(), 0.12 * size),
        ("foot", leg.ankle, shin + foot, 0.06 * size),
        ("ball", leg.ball, leg.front, 0.035 * size),
    ):
        got = left * past(joint, way, soft)
        out[bone], above = got, left - got
        if was:
            out[was] = above
        left, was = got, bone
    for name, (its, base, tip) in zip(TOES, leg.toes, strict=True):
        on = np.zeros(n)
        on[its] = 1.0
        way = tip - base
        first = out["ball"] * on * past(base + way * 0.1, way, 0.14 * way.length)
        second = first * past(base + way * 0.55, way, 0.14 * way.length)
        out[f"{name}_01"], out[f"{name}_02"] = first - second, second
        out["ball"] = out["ball"] - first
    # Two helpers in the sole: the arch, and the pad under the heel.
    for name, share, radius in (("arch", 0.42, 0.17), ("heel", 0.12, 0.13)):
        at = leg.front * (leg.heel + share * leg.long) + leg.side * leg.side.dot(leg.ankle)
        at.z = leg.sole
        near = np.linalg.norm((points - np.array(at)) * (1, 1, 1.6), axis=1) / (radius * leg.long)
        got = out["foot"] * np.exp(-(near**2)) * 0.9
        out[name], out["foot"] = got, out["foot"] - got
    count = np.maximum(np.bincount(edges.ravel(), minlength=n), 1)
    for name, share in out.items():
        for _ in range(3):
            total = np.bincount(edges[:, 0], share[edges[:, 1]], n) + np.bincount(
                edges[:, 1], share[edges[:, 0]], n
            )
            share = 0.5 * share + 0.5 * total / count
        out[name] = share
    return {f"{k}_{end}": s for k, s in out.items()}


def _bones(edit, leg, end, unit):
    def bone(name, head, tail, parent=None, deform=False, up=UP):
        made = edit.new(f"{name}_{end}")
        made.head, made.tail, made.use_deform = head, tail, deform
        made.align_roll(up)
        made.parent = edit.get(f"{parent}_{end}") if parent else edit["root"]
        return made

    f = leg.front
    bone("thigh", leg.hip, leg.knee, deform=True, up=f)
    bone("calf", leg.knee, leg.ankle, "thigh", True, f)
    bone("foot", leg.ankle, leg.ball, "calf", True)
    bone("ball", leg.ball, leg.ball + f * 0.12 * leg.long, "foot", True)
    under = leg.ankle.copy()
    under.z = leg.sole
    rod = f * 0.3 * leg.long
    bone("ctrl_foot", under, under + rod)
    bone("probe", under + UP * 0.5 * leg.long, under + UP * 0.5 * leg.long + rod, "ctrl_foot")
    bone("seek", under, under + rod, "ctrl_foot")
    bone("stand", under, under + rod, "seek")
    mid = leg.side * leg.side.dot(leg.ankle)
    for name, share, parent in (
        ("heelpivot", leg.stands[0], "stand"),
        ("tippivot", leg.stands[1], "heelpivot"),
    ):
        at = f * share + mid
        at.z = leg.sole
        bone(name, at, at + rod, parent)
    at = leg.ball.copy()
    at.z = leg.sole
    bone("ballpivot", at, at + rod, "tippivot")
    bone("ik_foot", leg.ankle, leg.ball, "ballpivot")
    bone("ik_ball", leg.ball, leg.ball + f * 0.12 * leg.long, "tippivot")
    bone("pole", leg.knee + f * 0.5, leg.knee + f * 0.5 + UP * 20 * unit)
    for name, share in (("arch", 0.42), ("heel", 0.12)):
        at = f * (leg.heel + share * leg.long) + mid
        at.z = leg.sole + 0.12 * leg.long
        bone(name, at, at + rod * 0.5, "foot", True)
    for name, (_, base, tip) in zip(TOES, leg.toes, strict=True):
        half = base.lerp(tip, 0.52) + UP * 0.06 * (tip - base).length
        bone(f"{name}_01", base, half, "ball", True)
        bone(f"{name}_02", half, tip, f"{name}_01", True)
        bone(f"ik_{name}", tip, tip + f * 12 * unit, "tippivot")


def _pole_angle(thigh, calf, pole):
    """How the chain must turn so that at rest the knee points at its pole."""
    line = thigh.tail_local - thigh.head_local
    side = (calf.tail_local - thigh.head_local).cross(pole.head_local - thigh.head_local).cross(line)
    angle = thigh.x_axis.angle(side)
    return -angle if thigh.x_axis.cross(side).angle(line) < 1 else angle


def _drive(owner, path, index, text, **names):
    """names: a data path on the armature, or (kind, first, second or axis) of its bones and other objects."""
    curve = owner.driver_add(path, index) if index is not None else owner.driver_add(path)
    driver = curve.driver
    driver.type = "SCRIPTED"
    rig = owner.id_data
    for name, what in names.items():
        var = driver.variables.new()
        var.name = name
        if isinstance(what, str):
            var.targets[0].id, var.targets[0].data_path = rig, what
        elif what[0] == "Z":
            var.type = "TRANSFORMS"
            aim = var.targets[0]
            aim.id, aim.bone_target = rig, what[1]
            aim.transform_type, aim.transform_space = "LOC_Z", "WORLD_SPACE"
        else:
            var.type = "LOC_DIFF"
            var.targets[0].id, var.targets[0].bone_target = rig, what[1]
            var.targets[1].id = what[2]
    driver.expression = text


def _tie(rig, leg, end, ground, shoe, unit, reach):
    pose = rig.pose.bones
    for p in pose:
        p.rotation_mode = "XYZ"

    def of(name):
        return pose[f"{name}_{end}"]

    ctrl = of("ctrl_foot")
    for key, value, low, text in (
        ("roll", 0.0, -1.0, "滚：负的翘脚尖，正的抬脚跟"),
        ("spread", 1.0, 0.0, "踩实时脚趾张开几分"),
        ("weight", 0.0, 0.0, "再加多少重量"),
        ("wear", 0.0, 0.0, "穿鞋：0 自己走，1 穿好"),
    ):
        ctrl[key] = value
        ctrl.id_properties_ui(key).update(min=low, max=3.0 if key == "spread" else 1.0, description=text)
    ctrl["load"] = 0.0
    own = f'pose.bones["{ctrl.name}"]["%s"]'

    def bind(name, kind, target=None, bone=None, **how):
        made = of(name).constraints.new(kind)
        if hasattr(made, "target"):
            made.target = target or rig
        if bone:
            made.subtarget = f"{bone}_{end}"
        for key, value in how.items():
            setattr(made, key, value)
        return made

    # The leg.
    angle = _pole_angle(*(rig.data.bones[f"{n}_{end}"] for n in ("thigh", "calf", "pole")))
    bind("calf", "IK", bone="ik_foot", chain_count=2, use_stretch=False, pole_target=rig).pole_subtarget = of(
        "pole"
    ).name
    of("calf").constraints[0].pole_angle = angle
    bind("foot", "COPY_ROTATION", bone="ik_foot")
    bind("ball", "COPY_ROTATION", bone="ik_ball")
    # The ground: the sole does not go through it; how far the control would have gone is the weight.
    if ground:
        bind(
            "probe", "SHRINKWRAP", ground, shrinkwrap_type="PROJECT", project_axis="NEG_Z"
        ).project_axis_space = "WORLD"
        bind("stand", "SHRINKWRAP", ground, shrinkwrap_type="NEAREST_SURFACE", wrap_mode="OUTSIDE")
        deep = {"g": ("Z", of("probe").name), "c": ("Z", ctrl.name)}
        text = f"min(max(0.3 + (g - c) / {15 * unit:.6g}, 0), 1) * 0.8 + w"
        _drive(ctrl, '["load"]', None, text, w=own % "weight", **deep)
    else:
        _drive(ctrl, '["load"]', None, "w", w=own % "weight")
    # Over heel, ball and tip.
    roll = {"r": own % "roll"}
    _drive(of("heelpivot"), "rotation_euler", 0, "max(-r, 0) * 0.6", **roll)
    _drive(of("ballpivot"), "rotation_euler", 0, "-min(max(r, 0), 0.65) * 1.15", **roll)
    _drive(of("tippivot"), "rotation_euler", 0, "-max(r - 0.65, 0) * 1.6", **roll)
    # What gives under weight.
    load = {"l": own % "load"}
    _drive(of("arch"), "location", 2, f"-l * {0.018 * leg.long:.6g}", **load)
    for axis, much in ((0, 0.09), (1, 0.05), (2, -0.1)):
        _drive(of("heel"), "scale", axis, f"1 + l * {much}", **load)
    middle = leg.side.dot(leg.toes[1][2])  # they part from the second toe
    for name, (_, _, tip) in zip(TOES, leg.toes, strict=True):
        toe = f"{name}_02"
        bind(toe, "IK", bone=f"ik_{name}", chain_count=2, use_stretch=False)
        off = leg.side.dot(tip) - middle
        gather = load | {"s": own % "spread", "w": own % "wear"}  # they close up to get into a shoe
        _drive(
            of(f"ik_{name}"),
            "location",
            0,
            f"(l * s * 0.24 - smoothstep(0.15, 0.4, w) * 0.3) * {off:.6g}",
            **gather,
        )
        if ground:
            pad = max(tip.z - leg.sole, 0.0)
            _drive(of(f"ik_{name}"), "location", 2, f"-l * {0.25 * pad:.6g}", **load)
            bind(f"ik_{name}", "SHRINKWRAP", ground, distance=0.8 * pad).wrap_mode = "OUTSIDE"
    if shoe:
        near = {"w": own % "wear", "d": ("far", ctrl.name, shoe["in"])}
        for key, text in (("mouth", "smoothstep(0, 0.45, w)"), ("in", "smoothstep(0.4, 1, w)")):
            made = bind("seek", "COPY_TRANSFORMS", shoe[key])
            _drive(made, "influence", None, f"{text} if d < {reach:.6g} else 0", **near)


def _shoe(ctx, name, leg, end, unit, sole):
    """Two marks that go with the shoe: before its mouth, and right in it."""
    obj = bpy.data.objects.get(name)
    if obj is None or obj.type != "MESH":
        raise ValueError(f"没有这只鞋：{name}")
    box = np.array([obj.matrix_world.inverted() @ (obj.matrix_world @ Vector(c)) for c in obj.bound_box])
    low, high = box.min(axis=0), box.max(axis=0)
    turn = obj.matrix_world.to_quaternion().to_matrix().to_4x4()
    grow = obj.matrix_world.to_scale()
    # The shoe's toe is at its -Y. The foot lies in the middle of it, its ankle behind.
    front, side = Vector((0, -1, 0)), Vector((-1, 0, 0))
    ankle = leg.front.dot(leg.ankle) - (leg.heel + leg.tip) / 2
    beside = leg.side.dot(leg.ankle) - leg.middle
    at = Vector((low + high) / 2 * np.array(grow)) + front * ankle + side * beside
    at.z = low[2] * grow.z + sole
    frame = Matrix((side, front, UP)).transposed().to_4x4()
    out = {}
    for key, back, up, pitch in (("in", 0.0, 0.0, 0.0), ("mouth", 0.55, 0.42, -0.6)):
        mark = bpy.data.objects.new(f"{obj.name}·{'鞋里' if key == 'in' else '鞋口'}", None)
        mark.empty_display_size, mark[MARK] = 20 * unit, end
        ctx.scene.collection.objects.link(mark)
        spot = at - front * back * leg.long + UP * up * leg.long
        mark.parent = obj
        world = Matrix.Translation(obj.matrix_world.translation) @ turn @ Matrix.Translation(spot) @ frame
        mark.matrix_world = world @ Matrix.Rotation(pitch, 4, "X")
        out[key] = mark
    return out


def _clear(ctx, obj):
    done = 0
    for mod in [k for k in obj.modifiers if k.type == "ARMATURE" and k.object and MARK in k.object]:
        rig = mod.object
        for bone in rig.data.bones:
            if group := obj.vertex_groups.get(bone.name):
                obj.vertex_groups.remove(group)
        obj.modifiers.remove(mod)
        marks = [bpy.data.objects.get(n) for n in rig.get("marks", ())]
        data = rig.data
        for old in [rig, *filter(None, marks)]:
            bpy.data.objects.remove(old)
        bpy.data.armatures.remove(data)
        done += 1
    return done


def _run(ctx, v):
    objects = toon_ops._targets(ctx, v["objects"], ("MESH",))
    if len(objects) != 1:
        raise ValueError("一次绑一个身体或一条腿")
    obj = objects[0]
    done = _clear(ctx, obj)
    if v["remove"]:
        return Result(True, f"拆掉了 {done} 副骨架", {"removed": done})
    if any(k.type == "ARMATURE" for k in obj.modifiers):
        raise ValueError(f"{obj.name} 已经有别的骨架了，先拿掉再绑脚")
    ground = bpy.data.objects.get(v["ground"]) if v["ground"] else None
    if v["ground"] and (ground is None or ground.type != "MESH" or ground == obj):
        raise ValueError(f"没有这块地面：{v['ground']}")
    ctx.view_layer.update()
    world, mesh, unit = obj.matrix_world, obj.data, real_size.mm(ctx, 1.0)
    points = np.array([world @ p.co for p in mesh.vertices])
    found = legs(points, [tuple(f.vertices) for f in mesh.polygons]) if len(points) else []
    if not found or len(found) > 2:
        raise ValueError("没认出脚：要竖着站的腿，脚踝比脚细，脚在下面")
    edges = np.array([e.vertices[:] for e in mesh.edges])
    rig = bpy.data.objects.new(f"脚骨架·{obj.name}", bpy.data.armatures.new("脚骨架"))
    rig[MARK], rig.show_in_front = True, True
    ctx.scene.collection.objects.link(rig)
    ends = [("l" if leg.left else "r") for leg in found]
    if len(set(ends)) < len(ends):
        ends = ["l", "r"] if found[0].ankle.x > found[1].ankle.x else ["r", "l"]
    before = ctx.view_layer.objects.active
    ctx.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    root = rig.data.edit_bones.new("root")
    root.head, root.tail = (0, 0, 0), (0, 0.1 * found[0].long, 0)
    for leg, end in zip(found, ends, strict=True):
        _bones(rig.data.edit_bones, leg, end, unit)
    bpy.ops.object.mode_set(mode="OBJECT")
    ctx.view_layer.objects.active = before
    taken, marks = np.zeros(len(points)), []
    for leg, end in zip(found, ends, strict=True):
        for name, share in _weights(points, edges, leg, end).items():
            group = obj.vertex_groups.new(name=name)
            taken += share
            for k in np.flatnonzero(share > 1e-4):
                group.add([int(k)], float(share[k]), "REPLACE")
        shoe = v["shoe_l"] if end == "l" else v["shoe_r"]
        shoe = _shoe(ctx, shoe, leg, end, unit, v["sole"] * unit) if shoe else None
        marks += [m.name for m in shoe.values()] if shoe else []
        _tie(rig, leg, end, ground, shoe, unit, v["reach"] * unit)
    rig["marks"] = marks
    still = obj.vertex_groups.new(name="root")
    for k in np.flatnonzero(taken < 1 - 1e-4):
        still.add([int(k)], float(1 - taken[k]), "REPLACE")
    mod = obj.modifiers.new("脚骨架", "ARMATURE")
    mod.object = rig
    obj.modifiers.move(len(obj.modifiers) - 1, 0)
    ctx.view_layer.update()
    names = [f"ctrl_foot_{e}" for e in ends]
    return Result(
        True,
        f"{rig.name}：移动 {'、'.join(names)} 走路；roll 滚脚，weight 加重，wear 穿鞋",
        {"rig": rig.name, "controls": names},
    )


REGISTRY.add(
    Operation(
        id="character.foot_rig",
        label="脚部绑定",
        description="给腿和脚搭一副带 IK 的骨架：脚碰到地面就停住，再往下压就算重量，脚趾张开、足弓变平、脚跟垫变宽；"
        "每根脚趾自己贴地；能滚脚；把鞋放在附近，脚会自己伸进去。骨骼名照 MetaHuman，不用烘焙",
        params=(
            Param("objects", "str", "身体或腿，一个网格；留空为选中的", default=""),
            Param("ground", "str", "地面，一个网格，可以不平；留空不找地", default=""),
            Param("shoe_l", "str", "左脚的鞋，鞋头朝它自己的 -Y", default=""),
            Param("shoe_r", "str", "右脚的鞋", default=""),
            Param("sole", "float", "鞋底多厚，毫米", default=10.0, min=0.0, max=1000.0),
            Param("reach", "float", "鞋离多近脚才找得到，毫米", default=700.0, min=1.0, max=100000.0),
            Param("remove", "bool", "拆掉", default=False),
        ),
        run=_run,
    )
)
