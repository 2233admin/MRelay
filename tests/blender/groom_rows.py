"""Hair made of rows of separate locks, unlike the presets, which are cut out of one sheet.

The tests that follow single locks through a drawing need every lock to begin and end by itself."""

import json

import bpy


def _make(rows):
    from mrelay.character.groom import guide, style

    s = style.new()
    for r in rows:
        r = dict(r)
        flip = r.pop("flip", False)
        strokes = r.pop("strokes", ())
        g = style.add_group(s, r.pop("part"), r.pop("kind"), r.pop("name", ""), **r)
        for p, hair in strokes:
            style.add_strand(g, [(*guide.polar(a, d), up) for a, d, up in p], **hair)
        if flip:
            style.flip(s, style.duplicate(s, g["id"])["id"])
    return s


def short():
    return _make(
        [
            dict(part="底发", kind="base"),
            dict(
                part="后发",
                kind="fill",
                guide=dict(height=0.95, offset=0.1, fit_y=0.5, fit_x=0.3),
                hair=dict(thickness=0.11),
                fill=dict(count=9, position=85, interval=190, uneven_length=0.25, uneven=0.2),
            ),
            dict(
                part="鬓角",
                kind="fill",
                guide=dict(height=0.85, offset=0.2),
                hair=dict(thickness=0.1, curve="尖细"),
                fill=dict(count=2, position=62, interval=26, hairline=0.1),
                flip=True,
            ),
            dict(
                part="前发",
                kind="fill",
                guide=dict(height=0.62, offset=0.28),
                hair=dict(thickness=0.1),
                fill=dict(count=5, position=-52, interval=104, center_y=-0.12, arch=-0.25, bend=8),
            ),
            dict(
                part="呆毛",
                kind="draw",
                guide=dict(height=0.7, offset=0.1),
                hair=dict(width=0.14, thickness=0.05, curve="两头尖", root_in=0),
                strokes=[([(20, 0.05, 0.1), (30, 0.12, 0.4), (50, 0.3, 0.52), (60, 0.48, 0.4)], {})],
            ),
        ]
    )


def long():
    return _make(
        [
            dict(part="底发", kind="base"),
            dict(
                part="后发",
                kind="fill",
                guide=dict(height=2.3, offset=0.12, flare=0.03),
                hair=dict(thickness=0.12, curve="下段鼓", smoothness=18),
                fill=dict(count=9, position=112, interval=136, uneven_length=0.12),
            ),
            dict(
                part="鬓角",
                kind="fill",
                guide=dict(height=1.05, offset=0.2),
                hair=dict(thickness=0.09, smoothness=14),
                fill=dict(count=3, position=62, interval=44, hairline=0.06),
                flip=True,
            ),
            dict(
                part="前发",
                kind="fill",
                guide=dict(height=0.6, offset=0.28),
                hair=dict(thickness=0.1, curve="齐切"),
                fill=dict(count=6, position=-50, interval=100, center_y=-0.1, cover=1.2),
            ),
        ]
    )


STYLES = {"短发": short, "长直": long}


def load(name, **more):
    """Put one of them on the head of the scene the way a saved style is."""
    from mrelay.blender.prefs import project_root
    from mrelay.character.groom import style
    from mrelay.core.ops import REGISTRY

    root = project_root()
    root.mkdir(parents=True, exist_ok=True)
    (root / "rows.json").write_text(
        json.dumps(json.loads(style.dump(STYLES[name]())), ensure_ascii=False), "utf-8"
    )
    values = {"path": "rows.json", **more}
    result = REGISTRY.invoke("groom.load_preset", values, bpy.context, actor="test", project_root=root)
    assert result.ok, result.message
    return result
