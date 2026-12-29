from mrelay.character import garment, metahuman


def test_skeleton_uses_metahuman_names_and_keeps_every_joint_in_place():
    old = garment.skeleton(1.0)
    new = metahuman.skeleton(old)
    names = [b[0] for b in new]
    assert len(set(names)) == len(names)
    assert {
        "root",
        "pelvis",
        "spine_05",
        "neck_02",
        "head",
        "clavicle_l",
        "upperarm_r",
        "calf_l",
        "ball_r",
    } <= set(names)
    seen = set()
    for name, parent, _, _ in new:  # parents come first
        assert parent is None or parent in seen
        seen.add(name)
    ends = {b[0]: b[2:] for b in new}
    for name, _, head, tail in old:
        chain = metahuman.joints(name)
        assert ends[chain[0]][0] == head and ends[chain[-1]][1] == tail
    assert dict((b[0], b[1]) for b in new)["neck_01"] == "spine_05"


def test_names():
    assert metahuman.joints("forearm.R") == ("lowerarm_r",)
    assert metahuman.joints("lowerarm_r") == ("lowerarm_r",)
    assert metahuman.controls("eyeBlink") == (
        ("CTRL_expressions.eyeBlinkL", 1),
        ("CTRL_expressions.eyeBlinkR", -1),
    )
    assert metahuman.controls("smug") == (("CTRL_expressions.smug", 0),)
