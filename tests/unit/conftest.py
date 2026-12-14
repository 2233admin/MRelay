import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "src" / "mrelay"
# Import `core` as a top-level package so tests never touch bpy.
sys.path.insert(0, str(PACKAGE))
