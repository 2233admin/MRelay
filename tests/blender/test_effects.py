"""Fronts, holograms, glitches, snow, strands: driven by one number, on any material, and off again whole."""

import bpy
import numpy as np
import pytest

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import front, real_size, soak, stocking, strands, stuff, tear, thick, toon_nodes, weave


@pytest.fixture(autouse=True)
def _scene(enabled):
    for kind in ("objects", "meshes", "materials", "node_groups"):
        for item in list(getattr(bpy.data, kind)):
            getattr(bpy.data, kind).remove(item)
    scene = bpy.context.scene
    scene.pop(real_size.METRE, None)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.1, segments=48, ring_count=32)
    ball = bpy.context.object
    ball.name = "Ball"
    mat = bpy.data.materials.new("Paint")
    out = next(n for n in mat.node_tree.nodes if n.type == "OUTPUT_MATERIAL")
    glow = mat.node_tree.nodes.new("ShaderNodeEmission")
    glow.inputs[0].default_value = (0, 1, 0, 1)
    mat.node_tree.links.new(glow.outputs[0], out.inputs[0])
    ball.data.materials.append(mat)
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    cam.data.type, cam.data.ortho_scale, cam.data.clip_start = "ORTHO", 0.24, 0.01
    cam.location, cam.rotation_euler = (0, -1, 0), (np.pi / 2, 0, 0)
    scene.collection.objects.link(cam)
    scene.camera, scene.world = cam, bpy.data.worlds.new("Black")
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0, 0, 0, 1)
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 4
    scene.render.resolution_x = scene.render.resolution_y = 64
    scene.view_settings.view_transform = "Raw"
    yield


def _run(op, **how):
    out = REGISTRY.invoke(op, {"objects": "Ball"} | how, bpy.context, actor="human")
    bpy.context.view_layer.update()
    return out


def _picture(tmp_path):
    scene = bpy.context.scene
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.filepath = str(tmp_path / "shot.exr")
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(scene.render.filepath, check_existing=False)
    pixels = np.array(image.pixels).reshape(64, 64, 4)[..., :3]
    bpy.data.images.remove(image)
    return pixels


def _green(pixels):
    """Where the paint of the ball shows, untouched."""
    return (np.abs(pixels - (0, 1, 0)) < 0.1).all(axis=2)


def _drive(value):
    control = next(o for o in bpy.data.objects if front.AMOUNT in o)
    control[front.AMOUNT] = value
    control.update_tag()
    bpy.context.view_layer.update()


def _shown(obj):
    obj.update_tag()
    bpy.context.view_layer.update()
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    out = np.empty(3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", out)
    return out.reshape(-1, 3)


@pytest.mark.parametrize("kind", list(front.KINDS))
def test_a_front_leaves_all_at_first_and_nothing_at_last(kind, tmp_path):
    whole = _green(_picture(tmp_path)).sum()
    assert _run("lookdev.front", preset=kind, amount=0.0).ok
    assert _green(_picture(tmp_path)).sum() > 0.97 * whole
    _drive(0.5)
    half = _green(_picture(tmp_path))
    assert 0.1 * whole < half.sum() < 0.9 * whole
    assert half[32:].sum() > half[:32].sum()  # it goes up: above it is as it was
    _drive(1.0)
    last = _picture(tmp_path)
    assert _green(last).sum() < 0.02 * whole
    if kind in front.GONE:
        assert (last.max(axis=2) > 0.05).sum() < 0.05 * whole


def test_what_appears_is_the_rest_of_what_goes(tmp_path):
    assert _run("lookdev.front", preset="光点消融", bits=0, glow=0, cap=False, amount=0.5).ok
    goes = _green(_picture(tmp_path))
    assert _run("lookdev.front", preset="光点消融", bits=0, glow=0, cap=False, amount=0.5, appear=True).ok
    comes = _green(_picture(tmp_path))
    assert goes.any() and comes.any() and (goes & comes).sum() < 0.05 * goes.sum()


def test_a_thing_shows_only_in_its_box_wherever_the_box_goes(tmp_path):
    box = bpy.data.objects.new("Box", None)
    box.empty_display_size, box.location = 0.1, (-0.1, 0, 0)
    bpy.context.scene.collection.objects.link(box)
    bpy.context.view_layer.update()
    assert _run("lookdev.front", preset="光点消融", inside="Box", ragged=0, glow=0).ok
    left = _green(_picture(tmp_path))
    box.location.x = 0.1
    right = _green(_picture(tmp_path))
    assert left[:, :32].sum() > 9 * left[:, 32:].sum() and right[:, 32:].sum() > 9 * right[:, :32].sum()


@pytest.mark.parametrize("op", ["lookdev.front", "lookdev.hologram"])
def test_the_outline_of_a_drawn_thing_goes_with_it_and_comes_back(op):
    assert _run("lookdev.toon_apply", part="skin").ok
    ball = bpy.data.objects["Ball"]

    def ink():
        mod = ball.modifiers[toon_nodes.OUTLINE]
        key = next(s.identifier for s in mod.node_group.interface.items_tree if s.name == "Material")
        return getattr(mod.properties.inputs, key).value

    before = ink()
    assert _run(op).ok
    assert ink() != before and any(n.type == "GROUP" and n.label for n in ink().node_tree.nodes)
    assert _run(op, remove=True).ok
    assert ink() == before


@pytest.mark.parametrize("op", ["lookdev.front", "lookdev.hologram", "lookdev.snow"])
def test_it_comes_off_and_leaves_nothing(op):
    kinds, ball = ("objects", "meshes", "materials"), bpy.data.objects["Ball"]
    before = [len(getattr(bpy.data, k)) for k in kinds]
    names = {a.name for a in ball.data.attributes}
    assert _run(op).ok and _run(op).ok
    assert _run(op, remove=True).ok
    bpy.data.orphans_purge()
    now = [len(getattr(bpy.data, k)) for k in kinds]
    assert now[0] == before[0] and now[2] <= before[2] and not ball.modifiers
    assert {a.name for a in ball.data.attributes} == names


def test_a_glitch_moves_slices_sideways_only_near_what_disturbs_it():
    ball = bpy.data.objects["Ball"]
    orb = bpy.data.objects.new("Orb", None)
    orb.location = (0, 0, 0.1)
    bpy.context.scene.collection.objects.link(orb)
    assert _run("lookdev.hologram", preset="只有故障", glitch=1.0, slice=10.0, near="Orb", reach=60.0).ok
    moved = 0
    for frame in range(1, 13):
        bpy.context.scene.frame_set(frame)
        points = _shown(ball)
        off = np.abs(np.linalg.norm(points, axis=1) - 0.1) > 1e-3
        moved += off.sum()
        assert not off[points[:, 2] < 0.03].any()
    assert moved > 0


def test_a_hologram_is_blue_and_keeps_the_background(tmp_path):
    assert _run("lookdev.hologram", glitch=0.0, amount=1.0).ok
    seen = _picture(tmp_path)[20:44, 20:44]
    assert seen[..., 2].mean() > 2 * seen[..., 0].mean() and seen[..., 2].mean() > 0.05


def test_snow_lies_on_top_and_not_below():
    assert _run("lookdev.snow", high=10.0).ok
    points = _shown(next(o for o in bpy.data.objects if thick.MARK in o))
    assert points[:, 2].min() > 0.02 and 0.104 < points[:, 2].max() < 0.125


def _spoon(z):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.03, location=(0, 0, z))
    bpy.context.object.name = "Spoon"
    bpy.context.view_layer.update()


def test_strands_join_two_things_and_break_when_they_part():
    _spoon(0.15)
    assert _run("lookdev.strands", to="Spoon", preset="酸奶", count=6, long=60.0).ok
    made = next(o for o in bpy.data.objects if thick.MARK in o)
    points = _shown(made)
    near = np.histogram(points[:, 2], bins=8, range=(0.1, 0.12))[0]
    assert (near > 0).all()  # from one to the other without a gap
    bpy.data.objects["Spoon"].location.z = 0.4
    points = _shown(made)
    assert not ((points[:, 2] > 0.15) & (points[:, 2] < 0.3)).any()
    assert (points[:, 2] > 0.3).any()  # what hangs from the spoon went with it
    bpy.data.objects["Spoon"].location.z = 0.15
    assert _shown(made)[:, 2].max() < 0.14


def test_strands_need_something_above():
    assert "没有这个网格物体" in _run("lookdev.strands", to="Nowhere").message
    assert set(strands.STUFF) == set(thick.POURS) == set(stuff.KINDS)


def test_foam_can_hide_the_whole_thing():
    assert _run("lookdev.foam", whole=True, high=8.0).ok
    points = _shown(next(o for o in bpy.data.objects if thick.MARK in o))
    out = points / np.linalg.norm(points, axis=1)[:, None]
    for way in np.random.default_rng(1).normal(size=(200, 3)):
        assert (out @ (way / np.linalg.norm(way))).max() > 0.995


def test_pulled_knitting_opens():
    ball = bpy.data.objects["Ball"]
    ball.shape_key_add(name="rest")
    wide = ball.shape_key_add(name="wide")
    wide.value = 0.0
    for point in wide.data:
        point.co *= 1.5
    assert _run("lookdev.layers", preset="黑丝袜").ok

    def measured():
        ball.update_tag()
        bpy.context.view_layer.update()
        mesh = ball.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        return np.array([d.value for d in mesh.attributes[weave.PULLED].data])

    before = measured()
    wide.value = 1.0
    assert measured() / before == pytest.approx(1.5, rel=0.02)
    assert _run("lookdev.layers", remove=True).ok
    assert not ball.modifiers


def test_two_legs_of_one_piece_are_two_tubes():
    """A pair of trousers: one ring above, two below."""
    ring = [(np.cos(a), np.sin(a)) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
    points, faces = [], []
    for side in (-1, 1):
        start = len(points)
        points += [(side * 1.2 + x, y, z) for z in np.linspace(0, 6, 13) for x, y in ring]
        faces += [
            (
                start + r * 16 + k,
                start + r * 16 + (k + 1) % 16,
                start + r * 16 + 16 + (k + 1) % 16,
                start + r * 16 + 16 + k,
            )
            for r in range(12)
            for k in range(16)
        ]
    top = len(points)
    points += [(2.5 * x, 1.5 * y, z) for z in (7, 8, 9) for x, y in ring]
    faces += [
        (
            top + r * 16 + k,
            top + r * 16 + (k + 1) % 16,
            top + r * 16 + 16 + (k + 1) % 16,
            top + r * 16 + 16 + k,
        )
        for r in range(2)
        for k in range(16)
    ]
    left, right = 12 * 16, 12 * 16 + 13 * 16
    faces += [(left + k, left + (k + 1) % 16, top + (k + 1) % 16, top + k) for k in range(16)]
    faces += [(right + k, right + (k + 1) % 16, top + (k + 1) % 16, top + k) for k in range(16)]
    part, tubes = weave._tubes(np.array(points, dtype=float), faces)
    a, b, hip = part[0], part[13 * 16], part[-1]
    assert len({a, b, hip}) == 3
    assert np.array([m for _, m, _ in tubes[a]])[:20] == pytest.approx(np.array([[-1.2, 0]] * 20), abs=0.05)


def test_one_dress_goes_where_the_other_comes(tmp_path):
    ball = bpy.data.objects["Ball"]
    new = ball.copy()
    new.name, new.data = "New", ball.data.copy()
    new.scale = (0.98,) * 3
    bpy.context.scene.collection.objects.link(new)
    red = ball.data.materials[0].copy()
    next(n for n in red.node_tree.nodes if n.type == "EMISSION").inputs[0].default_value = (1, 0, 0, 1)
    new.data.materials[0] = red
    assert _run("lookdev.front", preset="换装", into="New", bits=0, glow=0, amount=0.5).ok
    seen = _picture(tmp_path)
    old, comes = _green(seen), (np.abs(seen - (1, 0, 0)) < 0.1).all(axis=2)
    assert old[40:].sum() > 5 * old[:24].sum() and comes[:24].sum() > 5 * comes[40:].sum()
    _drive(1.0)
    assert not _green(_picture(tmp_path)).any()
    assert _run("lookdev.front", into="New", remove=True).ok
    assert not any(front.AMOUNT in o for o in bpy.data.objects)


def _poured(tmp_path, **how):
    """How green the ball still looks through what was poured on it, seen from above."""
    cam = bpy.context.scene.camera
    cam.location, cam.rotation_euler = (0, 0, 1), (0, 0, 0)
    spot = bpy.data.objects.get("Spot") or bpy.data.objects.new("Spot", None)
    spot.location = (0, 0, 0.1)
    if spot.name not in bpy.context.scene.collection.objects:
        bpy.context.scene.collection.objects.link(spot)
    _run("lookdev.pour", remove=True)
    assert _run("lookdev.pour", at="Spot", runs=0, wide=40.0, **how).ok
    return _picture(tmp_path)[29:35, 29:35, 1].mean()


def test_yogurt_can_be_made_clear_or_cloudy(tmp_path):
    clear = _poured(tmp_path, cloudy=0.0, whey=0.0)
    milky = _poured(tmp_path, cloudy=0.5, whey=0.0)
    paste = _poured(tmp_path, cloudy=1.0, whey=0.0)
    assert clear > 0.6 > paste + 0.4 and clear > milky + 0.03 and milky > paste + 0.03
    wheyed = _poured(tmp_path, cloudy=1.0, whey=1.0)
    assert wheyed > paste + 0.01


def test_a_poured_stuff_takes_its_colour_and_keeps_its_dials():
    assert _run("lookdev.pour", preset="酸奶", color="#FF0000", rough=0.9).ok
    mat = bpy.data.materials["酸奶"]
    dials = next(n for n in mat.node_tree.nodes if n.type == "GROUP" and n.node_tree.name == stuff.GROUP)
    assert tuple(dials.inputs["颜色"].default_value)[:3] == pytest.approx((1, 0, 0), abs=1e-3)
    assert dials.inputs["粗糙"].default_value == pytest.approx(0.9)


def _leg():
    """An upright tube as long as a shin, closed below."""
    bpy.ops.mesh.primitive_cylinder_add(radius=0.04, depth=0.3, vertices=48, location=(0.5, 0, 0.15))
    leg = bpy.context.object
    leg.name = "Leg"
    leg.data.materials.append(bpy.data.materials.new("Skin"))
    mod = leg.modifiers.new("fine", "REMESH")
    mod.mode, mod.voxel_size = "VOXEL", 0.008
    bpy.ops.object.modifier_apply(modifier="fine")
    return leg


def test_a_stocking_lies_on_the_leg_and_a_hand_pulls_it_off():
    leg = _leg()
    hand = bpy.data.objects.new("Hand", None)
    hand.location = (0.5, -0.1, 0.12)
    bpy.context.scene.collection.objects.link(hand)
    how = {"objects": "Leg", "hand": "Hand", "top": 200.0, "fine": 5.0, "folds": 0.0}
    assert _run("lookdev.stocking", amount=0.0, **how).ok
    sock = next(o for o in bpy.data.objects if stocking.MARK in o)
    points = _shown(sock)
    far = np.hypot(points[:, 0] - 0.5, points[:, 1])
    side = (points[:, 2] > 0.03) & (points[:, 2] < 0.19)
    assert points[:, 2].max() < 0.205 and (np.abs(far[side] - 0.0405) < 0.0025).all()
    assert _run("lookdev.stocking", amount=1.0, **how).ok
    sock = next(o for o in bpy.data.objects if stocking.MARK in o)
    assert _shown(sock)[:, 1].min() == pytest.approx(-0.1, abs=0.004)
    hand.location.y = -0.14
    assert _shown(sock)[:, 1].min() == pytest.approx(-0.14, abs=0.004)
    leg.location.x += 0.2
    assert np.abs(_shown(sock)[:, 0].mean() - 0.7) < 0.03
    assert _run("lookdev.stocking", objects="Leg", remove=True).ok
    assert not any(stocking.MARK in o for o in bpy.data.objects)


def test_what_a_hand_pulls_hangs_like_a_taut_skin():
    _leg()
    hand = bpy.data.objects.new("Hand", None)
    hand.location = (0.5, -0.1, 0.12)
    bpy.context.scene.collection.objects.link(hand)
    how = {"objects": "Leg", "hand": "Hand", "top": 200.0, "fine": 4.0, "folds": 0.0, "reach": 70.0}
    assert _run("lookdev.stocking", **how).ok
    sock = next(o for o in bpy.data.objects if stocking.MARK in o)
    points = _shown(sock)
    side = (points[:, 2] > 0.03) & (points[:, 2] < 0.19)
    assert np.hypot(points[side][:, 0] - 0.5, points[side][:, 1]).min() > 0.039  # nowhere in the leg
    # Seen from the side it falls in a hollow curve from the hand, the same way up and down.
    out = [-points[np.abs(points[:, 2] - z) < 0.003][:, 1].min() - 0.04 for z in (0.12, 0.14, 0.16, 0.185)]
    assert out[0] == pytest.approx(0.06, abs=0.004)
    assert out[0] - out[1] > 1.5 * (out[1] - out[2]) > 0 and out[3] < 0.004
    down = -points[np.abs(points[:, 2] - 0.10) < 0.003][:, 1].min() - 0.04
    assert down == pytest.approx(out[1], abs=0.005)
    # The material is told how far each place is lifted, for the lines that run to the hand.
    ribs = sock.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.attributes[weave.RIBS]
    lifted = np.array([v.vector[2] for v in ribs.data])
    assert lifted.max() == pytest.approx(1, abs=0.01) and (lifted < 0.01).any()


def _pulled(**how):
    """The stocking on the leg with a hand at its front, 60 mm off it unless it is moved."""
    leg = bpy.data.objects.get("Leg") or _leg()
    hand = bpy.data.objects.get("Hand")
    if hand is None:
        hand = bpy.data.objects.new("Hand", None)
        hand.location = (0.5, -0.1, 0.12)
        bpy.context.scene.collection.objects.link(hand)
    given = {"objects": leg.name, "hand": "Hand", "top": 200.0, "fine": 4.0, "folds": 0.0, "reach": 50.0}
    out = _run("lookdev.stocking", **(given | how))
    assert out.ok, out.message
    return next(o for o in bpy.data.objects if stocking.MARK in o), hand


def test_pulled_cloth_slides_over_the_leg_unless_it_sticks():
    rest = _shown(_pulled(amount=0.0)[0])
    beside = (rest[:, 1] > -0.02) & (rest[:, 1] < 0.02) & (np.abs(rest[:, 2] - 0.12) < 0.02)
    moved = {}
    for slip in (0.0, 1.0):
        now = _shown(_pulled(slip=slip)[0])
        moved[slip] = np.linalg.norm(now - rest, axis=1)[beside].mean()
        side = (rest[:, 2] > 0.04) & (rest[:, 2] < 0.18)
        assert np.hypot(now[side][:, 0] - 0.5, now[side][:, 1]).min() > 0.0385  # round it, not through it
    assert moved[1.0] > 0.002 > 5 * moved[0.0]


def _torn(sock):
    """How often it has torn by now, and how far it stands off the leg."""
    there = sock.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    return there.attributes[tear.RIP].data[0].value, -min(v.co.y for v in there.vertices) - 0.04


def test_drawn_too_far_it_tears_and_springs_back():
    sock, hand = _pulled(rip=80.0)
    assert _torn(sock) == pytest.approx((0, 0.06), abs=0.004)
    hand.location.y = -0.14  # 100 mm
    bpy.context.view_layer.update()
    assert _torn(sock) == pytest.approx((1, 0), abs=0.004)


def test_a_moving_hand_tears_it_again_and_again_and_it_does_not_heal():
    scene = bpy.context.scene
    old = scene.frame_start, scene.frame_end
    scene.frame_start, scene.frame_end = 1, 50
    try:
        _, hand = _pulled()
        for frame, off in ((1, 0.0), (11, 0.1), (21, 0.0), (31, 0.1), (41, 0.0), (50, 0.03)):
            hand.location.y = -0.04 - off
            hand.keyframe_insert("location", frame=frame)
        scene.frame_set(7)
        sock, _ = _pulled(rip=80.0)
        assert scene.frame_current == 7
        seen = {}
        for frame in (40, 1, 7, 13, 20, 28, 34, 50):  # in any order: it is keyed, not remembered
            scene.frame_set(frame)
            seen[frame] = _torn(sock)
        assert [seen[f][0] for f in (1, 7, 13, 20, 28, 34, 40, 50)] == [0, 0, 1, 1, 1, 2, 2, 2]
        assert seen[7][1] > 0.04 and seen[28][1] > 0.04 and seen[50][1] > 0.02  # in the hand
        assert seen[13][1] < 0.004 and seen[34][1] < 0.004  # sprung out of it
    finally:
        scene.frame_start, scene.frame_end = old
        scene.frame_set(1)


def test_a_hole_is_measured_round_the_leg():
    leg = _leg()
    assert tear.girth(tear.limb([leg]), (0.5, -0.04, 0.12), (0, -1, 0)) == pytest.approx(0.04, abs=0.002)
    bpy.ops.mesh.primitive_plane_add(size=0.2, rotation=(np.pi / 2, 0, 0))
    bpy.context.view_layer.update()
    assert tear.girth(tear.limb([bpy.context.object]), (0, 0, 0), (0, -1, 0)) == 1e3  # a flat cloth


def _stain():
    layer = bpy.data.objects["Ball"].data.attributes.get(soak.WET)
    return None if layer is None else np.array([v.value for v in layer.data])


def _at_front():
    spot = bpy.data.objects.new("Spot", None)
    spot.location = (0, -0.1, 0.02)
    bpy.context.scene.collection.objects.link(spot)


def test_cloth_gets_wet_round_what_is_poured_on_it_and_dries_when_it_is_cleared():
    _at_front()
    ball = bpy.data.objects["Ball"]
    assert _run("lookdev.pour", at="Spot", wide=12.0, far=30.0, soak=15.0).ok
    wet, points = _stain(), np.array([v.co for v in ball.data.vertices])
    assert wet[np.linalg.norm(points - (0, -0.1, 0.02), axis=1).argmin()] > 0.7
    assert (wet[points[:, 1] > 0] == 0).all()  # not on the far side
    stained = [n for n in ball.active_material.node_tree.nodes if n.type == "GROUP"]
    assert len(stained) == 1
    assert _run("lookdev.pour", at="Spot", wide=12.0, far=30.0, soak=15.0).ok
    assert len([n for n in ball.active_material.node_tree.nodes if n.type == "GROUP"]) == 1
    assert _run("lookdev.pour", remove=True).ok
    assert _stain() is None and not ball.active_material.get(soak.MARK)
    assert not [n for n in ball.active_material.node_tree.nodes if n.type == "GROUP"]


def test_a_stain_reaches_farther_down_than_up_and_shows_darker(tmp_path):
    _at_front()
    assert _run("lookdev.pour", at="Spot", wide=6.0, far=1.0, runs=0, whey=0.0, soak=25.0).ok
    wet = _stain()
    points = np.array([v.co for v in bpy.data.objects["Ball"].data.vertices])
    line = (np.abs(points[:, 0]) < 0.004) & (points[:, 1] < 0) & (wet > 0.1)
    high = points[line][:, 2]
    assert 0.02 - high.min() > high.max() - 0.02 + 0.006
    for thing in [o for o in bpy.data.objects if thick.MARK in o]:
        thing.hide_render = True
    seen = _picture(tmp_path)[..., 1]
    assert seen[30:42, 30:34].min() < 0.93 and seen[32, 8:11].min() > 0.95


def test_a_shared_material_stays_wet_for_the_other_cloth():
    _at_front()
    other = bpy.data.objects["Ball"].copy()
    other.data, other.name = other.data.copy(), "Other"
    other.location.x = 1.0
    bpy.context.scene.collection.objects.link(other)
    assert _run("lookdev.pour", at="Spot", soak=10.0).ok
    assert REGISTRY.invoke(
        "lookdev.pour", {"objects": "Other", "count": 1, "soak": 10.0}, bpy.context, actor="human"
    ).ok
    assert _run("lookdev.pour", remove=True).ok
    assert bpy.data.objects["Ball"].active_material.get(soak.MARK)


def test_a_second_pour_leaves_the_first_stain():
    _at_front()
    assert _run("lookdev.pour", at="Spot", wide=6.0, far=10.0, soak=10.0).ok
    first = _stain() > 0.3
    bpy.data.objects["Spot"].location = (0.03, 0.1, 0.02)
    assert _run("lookdev.pour", at="Spot", wide=6.0, far=10.0, soak=10.0).ok
    assert (_stain()[first] > 0.25).all() and (_stain() > 0.3).sum() > first.sum() + 5


def test_a_pool_that_does_not_run_is_still_there():
    _at_front()
    assert _run("lookdev.pour", at="Spot", wide=8.0, far=1.0, runs=0).ok
    thing = next(o for o in bpy.data.objects if thick.MARK in o)
    assert len(thing.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices) > 100


def test_drops_splash_beside_the_pool():
    def width(drops):
        _run("lookdev.pour", remove=True)
        assert _run("lookdev.pour", at="Spot", wide=10.0, far=5.0, runs=0, whey=0.0, drops=drops).ok
        thing = next(o for o in bpy.data.objects if thick.MARK in o)
        mesh = thing.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        return np.ptp([v.co.x for v in mesh.vertices])

    _at_front()
    assert width(12) > width(0) + 0.01
