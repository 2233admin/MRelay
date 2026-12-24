"""侧脸对图：鼻尖往前、鼻梁往里，脸的正面不变（只动 y）。布线、眼睛不动，嘴和口腔跟着走。

blender -b --python research/q-face/profile.py -- 输出.blend
数是量出来的：原图鼻尖和鼻梁差 0.17，改之前的模型只差 0.07，所以侧脸是钝的。
"""

import sys
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).parent
DOLL = HERE.parents[1] / "src/mrelay/character/assets/doll.blend"
# height, y of the outline in the side view of Q.png; above 5.2 the face stays as it was
WANT = [
    (4.45, -.758), (4.50, -.809), (4.55, -.850), (4.60, -.880), (4.65, -.905), (4.70, -.922), (4.75, -.933), (4.79, -.938),
    (4.83, -.912), (4.87, -.852), (4.92, -.806), (4.97, -.784), (5.03, -.776), (5.10, -.778), (5.17, -.786), (5.25, -.794),
]  # fmt: skip


def middle(head):
    """y of the subdivided face on its middle line at the heights of WANT."""
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    v = np.array([p.co for p in head.evaluated_get(dg).to_mesh().vertices])
    v = v[np.abs(v[:, 0]) < 0.03]
    # the outermost point at a height: inside the lips the mesh turns back into the mouth
    out = [v[np.abs(v[:, 2] - z) < 0.018][:, 1].min() for z, _ in WANT]
    return np.array(out)


def main():
    with bpy.data.libraries.load(str(DOLL)) as (source, target):
        target.objects = list(source.objects)
    dolls = set(target.objects)
    for o in dolls:
        bpy.context.scene.collection.objects.link(o)
    parts = {o.name: o for o in dolls}
    head = parts["Doll.Head"]
    z, want = np.array(WANT).T
    move = np.zeros(len(z))
    done = np.zeros(len(z))
    print("before", (middle(head) - want).round(3).tolist())
    for _ in range(6):
        move += (want - middle(head)) * 0.8
        move[[0, -1]] = 0
        move[1:-1] = (move[:-2] + 2 * move[1:-1] + move[2:]) / 4  # no ripple from row to row
        step, done = move - done, move.copy()
        for name in ("Doll.Head", "Doll.Lip", "Doll.Teeth.Upper", "Doll.Teeth.Lower", "Doll.Tongue"):
            o = parts[name]
            mesh = o.data
            blocks = [k.data for k in mesh.shape_keys.key_blocks] if mesh.shape_keys else []
            rest = np.array([p.co for p in mesh.vertices])
            dy = np.interp(rest[:, 2], z, step)
            if name != "Doll.Head":
                dy[:] = np.interp(4.59, z, step)  # the mouth moves as one
            # the snout is broad, the bridge lies between the eyes; the rest of the face is not touched
            if name == "Doll.Head":
                wide = np.where(dy < 0, 0.34, 0.15)
                dy *= np.exp(-((rest[:, 0] / wide) ** 2)) * (rest[:, 1] < -0.3)
            for block in [mesh.vertices, *blocks]:
                p = np.array([v.co for v in block])
                p[:, 1] += dy
                block.foreach_set("co", p.ravel().astype(np.float32))
            mesh.update()
    print("after", (middle(head) - want).round(3).tolist())
    bpy.data.libraries.write(sys.argv[-1], dolls, fake_user=True, compress=True)


main()
