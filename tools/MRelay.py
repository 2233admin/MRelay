# SPDX-License-Identifier: GPL-3.0-only
"""`import MRelay` loads the production backend on its own, without Studio, for tests and tools."""

from pathlib import Path

_root = Path(__file__).resolve().parents[1] / "src" / "mrelay" / "infheart" / "native"
__path__ = [str(_root)]
__package__ = __name__
__spec__.submodule_search_locations = __path__
__file__ = str(_root / "__init__.py")
exec(compile(Path(__file__).read_bytes(), __file__, "exec"))
