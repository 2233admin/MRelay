# SPDX-License-Identifier: GPL-3.0-only
"""Compatibility entry for the stdio MCP proxy. The implementation is packaged at
src/mrelay/agent/mcp_proxy.py; new configs should point there (Blender's copy button does)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

PROXY = Path(__file__).resolve().parents[1] / "src" / "mrelay" / "agent" / "mcp_proxy.py"


def load():
    spec = importlib.util.spec_from_file_location("mrelay_mcp_proxy", PROXY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    raise SystemExit(load().main())
