"""Local HTTP Studio Server Bridge for MRelay Garment Core (v0.3.5).

Strict DAG Layer L4 (`server`): exposes the unified `document.CommandBus`,
`GarmentProject` 2D/3D scenes, production exports, static Studio assets, and
lazy-loaded `GarmentCopilot` over Python's built-in `ThreadingHTTPServer`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .app import (
        DEFAULT_QUICK_PROMPTS,
        SERVER_VERSION,
        STUDIO_DIR,
        WORKFLOW_STAGES,
        StudioHTTPServer,
        StudioRequestHandler,
        StudioSessionManager,
        create_server,
    )

__all__ = [
    "SERVER_VERSION",
    "STUDIO_DIR",
    "WORKFLOW_STAGES",
    "DEFAULT_QUICK_PROMPTS",
    "StudioSessionManager",
    "StudioRequestHandler",
    "StudioHTTPServer",
    "create_server",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import app

        return getattr(app, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
