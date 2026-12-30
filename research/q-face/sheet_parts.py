"""Take the drawing apart into locks. See character.sheet_parts. Usage: python sheet_parts.py outdir"""

import json
import shutil
import sys
from pathlib import Path

import compare

VIEWS = {
    "front": {
        "box": [140, 30, 400, 300],
        "whorl": [266, 68],
        "skip": [[338, 72, 420, 170], [375, 160, 420, 300]],
        "colours": {"hair": [320, 130], "skin": [270, 240]},
        "cuts": [[[250, 74], [282, 74]]],
        "features": {"右眼": [184, 201, 246, 243], "左眼": [294, 199, 356, 240], "嘴": [264, 263, 280, 275]},
    },
    "right": {
        "box": [600, 30, 860, 300],
        "whorl": [677, 76],
        "skip": [[738, 72, 862, 176], [765, 150, 862, 300]],
        "colours": {"hair": [728, 170], "skin": [660, 250]},
        "cuts": [],
        "features": {"左眼": [658, 200, 712, 244], "左耳": [751, 208, 786, 260]},
    },
}

if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    run = compare.start()
    for view, how in VIEWS.items():
        how = {k: json.dumps(x) for k, x in how.items()}
        made = run("character.sheet_parts", sheet="Q.png", view=view, **how)
        print(view, made.message)
        shutil.copy(run.root / made.outputs["picture"], out / f"{view}.png")
        shutil.copytree(run.root / "parts", out / "parts", dirs_exist_ok=True)
