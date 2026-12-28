import sys
import threading
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "src" / "mrelay"
# Import `core` as a top-level package so tests never touch bpy.
sys.path.insert(0, str(PACKAGE))
# Blender's Windows Python has no timezone database; use the wheel the extension ships, as Blender does.
sys.path.insert(0, str(next((PACKAGE / "wheels").glob("tzdata-*.whl"))))
# Expose src/mrelay as a namespace package so relative imports (generation -> core) resolve
# without running mrelay/__init__.py, which imports bpy.
_namespace = types.ModuleType("mrelay")
_namespace.__path__ = [str(PACKAGE)]
sys.modules.setdefault("mrelay", _namespace)


@pytest.fixture
def fake():
    from fake_http import Server

    srv = Server()
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()
