"""Read-only numerical replay. Run from research/q-face, without Blender."""
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
WORK = ROOT / "work"
sys.path.insert(0, str(WORK))
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"


def snapshot(tag):
    return json.loads((WORK / (tag + ".json")).read_text(encoding="utf-8-sig"))


def main():
    before = snapshot("seam10y0")
    final = snapshot("mouth11flow4")
    for key in ("faces", "vid"):
        if before[key] != final[key]:
            raise ValueError("topology changed: " + key)
    if not all(len(set(f)) == 4 for f in final["faces"]):
        raise ValueError("invalid quad")
    moved = [i for i, a, b in zip(final["vid"], before["co"], final["co"], strict=True)
             if math.dist(a, b) > 0.000002]
    if len(moved) != 153 or any(693 <= i < 782 or 1060 <= i < 1151 for i in moved):
        raise ValueError("unexpected deformation mask")
    print("Half cage:", len(final["co"]), "verts,", len(final["faces"]), "quads,", len(moved), "moved")
    for name in ("Q-Face-Contours.blend", "Q.png"):
        import hashlib
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != hashes[name]:
            raise ValueError("file mismatch: " + name)
    print("Saved project and reference match SHA-256")
    if "--solve" in sys.argv:
        import numpy as np
        import m11finish4 as solver
        from m11polish import polish11
        for name, pair in [
            ("mouth11last0", solver.round12(1.15, 1050., 2450., .32, .42, 6.4)),
            ("mouth11polish0", polish11(.92, 6500., 9., 490., .62)),
            ("mouth11flow4", solver.relax11(.84)),
        ]:
            data = snapshot(name)
            for key, value in zip(("co", "lip"), pair):
                err = float(np.abs(value - solver.toq(data[key])).max())
                print(name, key, "max error (px)", round(err, 7))
                if not math.isfinite(err) or err > 0.05:
                    raise ValueError("solver diverged: " + name + " " + key)


if __name__ == "__main__":
    hashes = json.loads((ROOT / "sha256.json").read_text(encoding="utf-8-sig"))
    main()
