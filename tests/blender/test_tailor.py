import json
from pathlib import Path

import bpy
import numpy as np
import pytest

STRIP = {"kind": "strip", "long": 0.4, "high": 0.1}


def op(which, /, **values):
    from mrelay.core.ops import REGISTRY

    found = REGISTRY.get(which)
    return found.run(bpy.context, found.validate(values))


def test_a_sheet_is_written_to_the_project():
    got = op("tailor.sheet", name="belt", pattern=json.dumps({"pieces": {"A": {"shape": STRIP}}}))
    assert got.ok and Path(got.outputs["path"]).read_text(encoding="utf-8").startswith("<svg")


@pytest.mark.parametrize("wrong", ["{", '{"pieces": {}}', '{"pieces": {"A": {}}}', "missing.json"])
def test_a_wrong_pattern_says_so(wrong):
    with pytest.raises(ValueError):
        op("tailor.sheet", name="belt", pattern=wrong)


def test_without_the_solver_add_on_it_says_what_to_install():
    from mrelay.tailor import dress

    try:
        dress.api()
    except ValueError as error:
        assert "ppf-contact-solver" in str(error)
        with pytest.raises(ValueError, match="ppf-contact-solver"):
            op("tailor.dress", name="belt", pattern=json.dumps({"pieces": {"A": {"shape": STRIP}}}))


def test_solving_needs_a_dressed_figure():
    with pytest.raises(ValueError, match=r"tailor\.dress"):
        op("tailor.solve", name="nothing", solver="C:/nowhere")


def grid(name, turn):
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=20, y_subdivisions=20, size=1)
    obj = bpy.context.object
    obj.name = name
    turned = np.array([v.co for v in obj.data.vertices]) + 0.003
    if turn:
        turned = turned[:, [0, 2, 1]]
    for v, p in zip(obj.data.vertices, turned, strict=True):
        v.co = p
    obj.data.update()
    return obj


def test_two_sheets_through_each_other_are_found_and_parallel_ones_are_not():
    flat, upright = grid("Flat", False), grid("Upright", True)
    upright.location = (0, 0.02, 0.02)  # off the rows of the other grid
    bpy.context.view_layer.update()
    got = op("tailor.check", objects="Flat,Upright")
    assert not got.ok and got.outputs["away_from_seams"] > 0
    upright.data = flat.data.copy()
    upright.location.z = 0.1
    bpy.context.view_layer.update()
    assert op("tailor.check", objects="Flat,Upright").outputs["total"] == 0


def test_a_piece_is_cut_into_even_triangles_with_its_edges_and_lines():
    from mrelay.tailor import cut, pattern

    line = [("pinch", pattern.bezier([[0, 0], [0, 0.1]]))]
    uv, tri, runs = cut.mesh(pattern.strip(0.4, 0.1, 0.5), line, 0.013)
    corner = uv[tri]
    a, b = corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]
    area = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
    assert (area > 0).all() and abs(area.sum() - 0.045) < 1e-6
    sides = np.linalg.norm(corner - np.roll(corner, 1, axis=1), axis=2)
    assert sides.max() < 0.025 and sides.min() > 0.004
    np.testing.assert_allclose(uv[runs["pinch"]][:, 0], 0, atol=1e-6)
    np.testing.assert_allclose(uv[runs["top"]][[0, -1]], [[0.25, 0.1], [-0.25, 0.1]], atol=1e-6)


def test_a_crossing_is_excused_only_where_both_are_sewn():
    from mrelay.tailor import dress

    flat, upright = grid("Hem A", False), grid("Hem B", True)
    upright.location = (0, 0.02, 0.02)
    bpy.context.view_layer.update()
    pair = [flat, upright]
    every = list(range(len(flat.data.vertices)))
    counts = []
    for seams in ([], [["Hem A", every, "Other", every, "x"]], [["Hem A", every, "Hem B", every, "x"]]):
        bpy.context.scene[dress.SEAMS] = json.dumps(seams)
        counts.append([dress.check(order, near=0.05)["away_from_seams"] for order in (pair, pair[::-1])])
    del bpy.context.scene[dress.SEAMS]
    assert counts[0] == counts[1] and counts[0][0] == counts[0][1] > 0 and counts[2] == [0, 0]


def test_every_open_seam_is_named():
    from mrelay.tailor import dress

    points = {"A": np.array([[0, 0, 0], [1, 0, 0]]), "B": np.array([[0, 0.02, 0], [1, 0.03, 0]])}
    bpy.context.scene[dress.SEAMS] = json.dumps([["A", [0, 1], "B", [0, 1], n] for n in ("one", "two")])
    assert dress.open_seams(bpy.context.scene, points) == {"one": 30, "two": 30}
    del bpy.context.scene[dress.SEAMS]


def test_the_body_that_was_dressed_is_checked_by_default():
    from mrelay.tailor import dress

    own, cloth = grid("Her", False), grid("Cloth", True)
    cloth.location = (0, 0.02, 0.02)
    cloth.data.uv_layers.new(name="Pattern")
    bpy.context.view_layer.update()
    bpy.context.scene[dress.BODY] = own
    got = op("tailor.check")
    del bpy.context.scene[dress.BODY]
    assert not got.ok and {"Cloth / Her", "Her / Cloth"} & set(got.outputs["pairs"])


def test_a_failed_dressing_leaves_nothing_behind():
    from mrelay.tailor import dress

    try:
        dress.api()
    except ValueError:
        pytest.skip("needs ZOZO's Contact Solver")
    grid("Her2", False)
    before = set(bpy.data.objects), set(bpy.data.materials)
    pieces = {
        "Good": {"shape": STRIP, "place": {"kind": "flat", "at": [0, 0, 2]}},
        "Bad": {"shape": STRIP, "place": {"kind": "typo"}},
    }
    with pytest.raises(ValueError):
        op("tailor.dress", name="belt", body="Her2", pattern=json.dumps({"pieces": pieces}))
    assert (set(bpy.data.objects), set(bpy.data.materials)) == before


def test_a_finer_piece_hangs_where_the_coarse_one_hangs():
    from mrelay.tailor import cut, dress, pattern

    edges = pattern.strip(0.4, 0.1, 0.5)

    def bent(uv):
        return np.c_[uv[:, 0], 0.3 * uv[:, 0] ** 2, uv[:, 1]]

    for turned in (False, True):
        coarse = dress.Piece("Coarse", edges, [], 0.02)
        coarse.make(bpy.context, bent(coarse.uv), 0.7, turned)
        bpy.context.view_layer.update()
        fine = cut.mesh(edges, [], 0.006)[0]
        points, over = dress.Drape([coarse.obj]).lay("Coarse", fine)
        assert over == turned and len(fine) > 4 * len(coarse.uv)
        assert np.abs(points - bent(fine)).max() < 0.001
        bpy.data.objects.remove(coarse.obj)


@pytest.mark.parametrize("h", [0.013, 0.0065, 0.0045])
def test_no_piece_of_the_maid_has_a_flat_triangle(h):
    from mrelay.tailor import cut, pattern

    maid = Path(__file__).parents[2] / "research" / "garment" / "maid" / "maid.json"
    plan = pattern.Pattern(json.loads(maid.read_text(encoding="utf-8")))
    for name, edges in plan.outline.items():
        uv, tri, _ = cut.mesh(edges, plan.lines[name], h)
        a, b, c = (uv[tri[:, k]] for k in range(3))
        area = ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / 2
        ring = np.vstack([e[:-1] for _, e in edges])
        x, y = ring.T
        whole = abs((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()) / 2
        assert area.min() > 0.01 * h * h, name
        assert area.sum() == pytest.approx(whole, rel=0.02) and len(np.unique(tri)) == len(uv), name


def test_seams_open_without_crushing_a_corner():
    from mrelay.tailor import cut

    sharp = [("a", np.array([[0, 0], [0.3, 0]])), ("b", np.array([[0.3, 0], [0, 0.08]]))]
    edges = [*sharp, ("c", np.array([[0, 0.08], [0, 0]]))]
    uv, tri, runs = cut.mesh(edges, [], 0.007)
    drawn = cut.drawn_in(uv, tri, [c for _, c in sharp], 0.04)
    a, b = (cut._areas(p, tri) for p in (uv, drawn))
    assert (b / a).min() >= 0.4
    middle = runs["a"][len(runs["a"]) // 3]
    assert drawn[middle, 1] > 0.004


def test_refining_needs_the_garment_on_screen():
    with pytest.raises(ValueError):
        op("tailor.refine", name="belt-2", pattern=json.dumps({"pieces": {"A": {"shape": STRIP}}}))


def test_a_layer_needs_the_one_before_on_screen():
    with pytest.raises(ValueError, match="上一层"):
        op("tailor.layer", name="belt-3", pattern=json.dumps({"pieces": {"A": {"shape": STRIP}}}))


SIZE = {
    "bust": 0.84, "waist": 0.66, "hip": 0.91, "back length": 0.38, "arm length": 0.52, "wrist": 0.15,
}  # fmt: skip


def test_a_drafted_dress_becomes_paper_patterns():
    data = {"size": SIZE, "draft": [{"do": "bodice"}, {"do": "sleeve"}, {"do": "skirt"}]}
    got = op("tailor.paper", name="frock", pattern=json.dumps(data))
    folder = Path(got.outputs["folder"])
    assert got.ok
    assert {f.name for f in folder.iterdir()} >= {
        "pattern.svg",
        "pattern.pdf",
        "pattern-A4.pdf",
        "pattern.dxf",
    }
    assert "princess" in json.dumps(op("tailor.steps").outputs)


def test_folds_are_baked_onto_the_flat_piece(tmp_path):
    from mrelay.tailor import bake, dress, pattern

    # a piece in the scene as the solver leaves it: flat on the table, folded in space
    fine = dress.Piece("A", pattern.strip(0.2, 0.2, 0.2), [], 0.003)
    x, y = fine.uv.T
    fine.make(bpy.context, np.c_[x, 0.002 * np.sin(x * 2 * np.pi / 0.04), y], 0.0, False)
    shape = {"kind": "strip", "long": 0.2, "high": 0.2}
    plan = pattern.Pattern({"mesh": 0.04, "pieces": {"A": {"shape": shape}}})
    obj, got = bake.bake(plan, tmp_path, 1.0, 512)
    assert got["faces"] < got["fine_faces"] / 20
    image = bpy.data.images["Folds normal"]
    pixels = np.empty(512 * 512 * 4, "f4")
    image.pixels.foreach_get(pixels)
    normal = pixels.reshape(512, 512, 4)[..., :3] * 2 - 1
    row = normal[256, 60:450]
    # folds that run up the piece turn the normal along x, by the slope of the wave, and not along y
    slope = np.abs(row[:, 0] / row[:, 2]).max()
    assert slope == pytest.approx(0.002 * 2 * np.pi / 0.04, rel=0.35)
    assert np.abs(row[:, 1]).max() < 0.08
    assert {f.name for f in tmp_path.iterdir()} == {"normal.png", "height.exr", "cavity.png", "guide.svg"}
    assert obj.data.uv_layers.active.name == bake.UV
    bpy.data.objects.remove(obj)


def test_baking_needs_the_garment_on_screen():
    with pytest.raises(ValueError, match="烘焙"):
        op("tailor.bake", name="belt", pattern=json.dumps({"pieces": {"Gone": {"shape": STRIP}}}))


def test_a_collar_that_touches_the_neck_opens_wider_all_round():
    from mrelay.tailor import dress

    bpy.ops.mesh.primitive_cylinder_add(radius=0.06, depth=0.1, vertices=64)
    fitting = dress.Dressing.__new__(dress.Dressing)
    fitting.figure, fitting.pieces, fitting.trees, fitting.notes = bpy.context.object, {}, {}, []
    bpy.context.view_layer.update()
    k = np.linspace(0, 2 * np.pi, 49)[:-1]
    out = np.c_[np.cos(k), np.sin(k), 0 * k]
    low, high = out * 0.058 + (0, 0, -0.02), out * 0.064 + (0, 0, 0.02)  # leans outwards, so it also looks up
    ring = [(i, (i + 1) % 48, 48 + (i + 1) % 48, 48 + i) for i in range(48)]
    way = np.vstack([out, out])
    way[:, 2] = 0.5
    way /= np.linalg.norm(way, axis=1)[:, None]
    points = fitting._clear("Collar", np.vstack([low, high]), ring, way)
    assert not fitting.notes
    assert np.linalg.norm(points[:, :2], axis=1).min() > 0.06


def test_even_edges_are_joined_and_gathered_ones_stay_stitched():
    from mrelay.tailor.dress import alike

    edge = np.c_[np.linspace(0, 0.2, 11), np.zeros(11)]
    assert alike(edge, edge * 1.05)
    assert not alike(edge * 2.2, edge)
    assert not alike(edge, edge[:-1])


def test_a_seam_from_left_to_right_is_named():
    """A skirt was once sewn to the wrong half of the back, and its waist never closed."""
    from mrelay.tailor.dress import swapped

    for name, x in (("Back L", 0.3), ("Back R", -0.3), ("Skirt", 0.0)):
        grid(name, False).location.x = x
    bpy.context.view_layer.update()
    points = [v.co.x for v in bpy.data.objects["Skirt"].data.vertices]
    left = [k for k, x in enumerate(points) if x > 0.2]
    joined = [["Skirt", left, "Back L", left, "right one"], ["Skirt", left, "Back R", [0, 1], "wrong one"]]
    assert swapped(joined) == ["wrong one"]


def test_cloth_that_dips_into_the_body_comes_out_and_the_rest_stays():
    from mrelay.tailor.dress import outside

    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.2, segments=48, ring_count=24)
    ball = bpy.context.object
    bpy.context.view_layer.update()
    x, y = np.meshgrid(np.linspace(-0.3, 0.3, 25), np.linspace(-0.3, 0.3, 25))
    cloth = np.c_[x.ravel(), y.ravel(), np.full(x.size, 0.198)]  # 2 mm too low on top of the ball
    corner = [(r * 25 + c) for r in range(24) for c in range(24)]
    faces = np.array([t for k in corner for t in ((k, k + 1, k + 26), (k, k + 26, k + 25))])
    out = outside(cloth, faces, ball, off=0.0015)
    assert np.linalg.norm(out, axis=1).min() > 0.2
    far = np.linalg.norm(cloth[:, :2], axis=1) > 0.15
    np.testing.assert_array_equal(out[far], cloth[far])


def test_no_stitch_is_left_between_points_that_become_one():
    from mrelay.tailor.dress import Welds

    w = Welds()  # a cup and a band, both welded to one strap, and gathered onto each other
    assert w.join("Cup", [0, 1, 2], "Strap", [5, 6, 7])
    assert w.join("Band", [9, 8], "Strap", [7, 8])
    assert w.stitch("Cup", [2, 3, 4, 5], "Band", [9, 10, 11]) == ([3, 4, 5], [10, 11])
    assert w.stitch("Sleeve", [0, 1, 2], "Cuff", [0, 1, 2]) == ([0, 1, 2], [0, 1, 2])
    assert w.join("Sleeve", [0, 9], "Cuff", [0, 9]) is None  # it would shut the stitch before it
    assert not w.one(("Sleeve", 9), ("Cuff", 9))
    w = Welds()  # shoulder, front and back neckline meet on a collar stand
    w.join("Front", [0, 1, 2], "Back", [0, 1, 2])
    w.join("Front", [2, 3, 4], "Stand", [6, 7, 8])
    assert w.join("Back", [2, 3, 4], "Stand", [6, 5, 4]) == ([3, 4], [5, 4])
    w = Welds()  # two seams close a corner: the ten millimetres between them have nothing left to sew
    w.join("Skirt", [0, 1], "Front", [0, 1])
    w.join("Skirt", [2, 3], "Front", [2, 3])
    assert w.join("Skirt", [1, 2], "Front", [1, 2]) == ([], [])


def test_a_flat_face_over_the_body_is_no_hole_but_a_point_under_the_skin_is():
    from mrelay.tailor import dress

    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.1, segments=64, ring_count=32)
    body = bpy.context.object
    tree = dress._tree(
        dress.points_of(body.data, body.matrix_world), [tuple(p.vertices) for p in body.data.polygons]
    )
    assert not dress.sunk(tree, (0.1005, 0, 0)) and not dress.sunk(tree, (0.0998, 0, 0))
    assert dress.sunk(tree, (0.095, 0, 0))


def test_the_finish_closes_the_last_millimetres_and_can_be_done_again():
    import json

    from mrelay.tailor import dress, finish, pattern

    strip = pattern.strip(0.2, 0.1)
    pieces = [dress.Piece(n, strip, [], 0.02) for n in ("Seal one", "Seal two")]
    for k, p in enumerate(pieces):
        flat = np.c_[p.uv[:, 0], np.zeros(len(p.uv)), p.uv[:, 1] * (1, -1)[k] - 0.006 * k]
        p.make(bpy.context, flat, 0.0, bool(k))
    bpy.context.scene[dress.SEAMS] = json.dumps(
        [["Seal one", p_run(pieces[0]), "Seal two", p_run(pieces[1]), "Seal one.bottom - Seal two.bottom"]]
    )
    for _ in range(2):
        finish._seal(["Seal one", "Seal two"])
        bpy.context.view_layer.update()
        a, b = (
            finish._points(bpy.data.objects[n])[0][p_run(p)]
            for n, p in zip(("Seal one", "Seal two"), pieces, strict=True)
        )
        np.testing.assert_allclose(a, b, atol=1e-5)


def p_run(piece):
    return [int(k) for k in piece.runs["bottom"]]


def test_cloth_goes_to_the_moving_body_and_comes_back(tmp_path):
    """What tailor.move writes and tailor.moved plays, with a solver between that only lifts the cloth."""
    import json

    from mrelay.tailor import dress, move, pattern

    scene = bpy.context.scene
    one = {"shape": {"kind": "strip", "long": 0.2, "high": 0.1}, "hold": ["bottom"]}
    plan = pattern.Pattern({"mesh": 0.02, "pieces": {"Sway A": one, "Sway B": one}})
    seam = []
    for k, n in enumerate(plan.outline):
        piece = dress.Piece(n, plan.outline[n], [], 0.02)
        way = -1 if k else 1
        piece.make(
            bpy.context, np.c_[piece.uv[:, 0], np.zeros(len(piece.uv)), piece.uv[:, 1] * way], 0.0, bool(k)
        )
        run = [int(p) for p in piece.runs["bottom"]]
        seam += [n, run]
    scene[dress.SEAMS] = json.dumps([[*seam, "the seam"]])
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=12, y_subdivisions=12, size=0.4)
    body = bpy.context.object
    body.rotation_euler[0] = 1.5707963
    body.location[1] = 0.02
    for frame, x in ((1, 0.0), (9, 0.4)):
        body.location[0] = x
        body.keyframe_insert("location", frame=frame)
    got = move.pack(bpy.context, plan, body, 1, 9, 0.8, tmp_path, {})
    job = np.load(tmp_path / "job.npz")
    assert got["points"] == sum(len(bpy.data.objects[n].data.vertices) for n in plan.outline) - len(seam[1])
    assert len(job["pins"]) == 3 * len(seam[1]) and not len(job["ties"])
    np.testing.assert_allclose(job["places"][-1], (0.4, 0, 0), atol=1e-6)
    np.testing.assert_allclose(job["skin"][-1], job["skin"][0], atol=1e-6)  # seen from itself it is still

    lifted = job["points"] + np.linspace(0, 0.05, 9)[:, None, None] * (0, -1, 0)
    np.savez(tmp_path / "moved.npz", points=lifted.astype("f4"))
    told = move.show(bpy.context, plan, tmp_path, None)
    assert told["frames"] == 9 and not told["torn"] and told["stretch"] < 1.01 and scene.frame_end == 9
    lifted[5, 0] += (0.3, 0, 0)  # one point that hung on something
    np.savez(tmp_path / "moved.npz", points=lifted.astype("f4"))
    caught = move.show(bpy.context, plan, tmp_path, 1)
    assert caught["torn"] and caught["torn_frame"] == 5
    before = dress.world(bpy.data.objects["Sway A"])
    scene.frame_set(9)
    shown = bpy.data.objects["Sway A"].evaluated_get(bpy.context.evaluated_depsgraph_get())
    after = dress.points_of(shown.data, shown.matrix_world)
    np.testing.assert_allclose(after - before, [(0.4, -0.05, 0)] * len(after), atol=1e-4)

    bpy.data.objects["Sway B"].location[0] = 0.2
    with pytest.raises(ValueError, match="停稳"):
        scene[dress.SEAMS] = json.dumps([[*seam[:3], seam[3][::-1], "the seam"]])
        move.pack(bpy.context, plan, body, 1, 9, 0.8, tmp_path, {})


def test_moving_cloth_needs_a_python_that_was_registered(tmp_path):
    with pytest.raises(Exception, match="完整路径"):
        op("tailor.move", name="sway", pattern=json_belt(), python="python", end=9)
    other = tmp_path / "python.exe"
    other.write_bytes(b"")
    with pytest.raises(Exception, match="登记"):
        op("tailor.move", name="sway", pattern=json_belt(), python=str(other), end=9)


def json_belt():
    import json

    return json.dumps({"pieces": {"A": {"shape": STRIP}}})


def test_a_solver_that_died_says_where_and_why(tmp_path, monkeypatch):
    import json

    from mrelay.tailor import ops

    class Dead:
        def poll(self):
            return 3221225477

    monkeypatch.setattr(ops, "_folder", lambda name: tmp_path)
    monkeypatch.setattr(ops.procenv, "stop", lambda proc: None)
    monkeypatch.setitem(ops._JOBS, tmp_path, Dead())
    (tmp_path / "report.json").write_text(json.dumps({"step": "open", "done": False, "error": ""}))
    (tmp_path / "worker.log").write_text("Windows fatal exception: access violation")
    told = op("tailor.status", name="sway")
    assert not told.ok and "open" in told.message and "3221225477" in told.message
    assert "access violation" in told.outputs["trace"]


def test_a_hand_that_comes_to_the_cloth_later_is_part_of_the_body(tmp_path):
    from mrelay.tailor import dress, move, pattern

    one = {"shape": {"kind": "strip", "long": 0.2, "high": 0.1}}
    plan = pattern.Pattern({"mesh": 0.02, "pieces": {"Lone": one}})
    piece = dress.Piece("Lone", plan.outline["Lone"], [], 0.02)
    piece.make(bpy.context, np.c_[piece.uv[:, 0], np.zeros(len(piece.uv)), piece.uv[:, 1]], 0.0, False)
    line = np.linspace(-0.2, 0.2, 9)
    trunk = [(x, 0.02, z) for z in line for x in line]
    hand = [(1.0, -0.05, 0.0), (1.05, -0.05, 0.0), (1.0, -0.05, 0.05)]
    faces = [(k, k + 1, k + 10, k + 9) for k in range(72) if k % 9 < 8]
    mesh = bpy.data.meshes.new("Body with a hand")
    mesh.from_pydata([*trunk, *hand], [], [*faces, (81, 82, 83)])
    body = bpy.data.objects.new("Body with a hand", mesh)
    bpy.context.collection.objects.link(body)
    body.shape_key_add(name="Basis")
    key = body.shape_key_add(name="Reach")
    for k in (81, 82, 83):
        key.data[k].co.x -= 1.0
    for frame, value in ((1, 0.0), (9, 1.0)):
        key.value = value
        key.keyframe_insert("value", frame=frame)
    bpy.context.scene.frame_set(1)
    got = move.pack(bpy.context, plan, body, 1, 9, 0.8, tmp_path, {})
    job = np.load(tmp_path / "job.npz")
    assert got["skin"] == 84 and len(job["skin_tri"]) == 129
    np.testing.assert_allclose(job["skin"][-1][81], (0.0, -0.05, 0.0), atol=1e-5)
    np.testing.assert_allclose(job["places"], 0, atol=1e-5)  # the hand does not turn the view
