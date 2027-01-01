"""Strict Draft 2020-12 JSON Schema validation for TailorCraft-Harness v1 bounded 8-tool API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema

ALLOWED_ACTIONS: tuple[str, ...] = (
    "draft_garment",
    "edit_panel",
    "set_seam",
    "set_fabric",
    "arrange",
    "simulate_and_verify",
    "inspect_diagnostic",
    "snapshot_or_rollback",
)

_SCHEMA_CACHE: dict[str, Any] | None = None


def load_harness_action_schema() -> dict[str, Any]:
    global _SCHEMA_CACHE
    if _SCHEMA_CACHE is None:
        schema_path = Path(__file__).resolve().parents[3] / "ir" / "harness_actions_v1.schema.json"
        _SCHEMA_CACHE = json.loads(schema_path.read_text(encoding="utf-8"))
    return _SCHEMA_CACHE


def validate_action(action_obj: dict[str, Any]) -> None:
    """Validate an agent action dict against the bounded 8-tool JSON Schema."""
    schema = load_harness_action_schema()
    jsonschema.validate(instance=action_obj, schema=schema)
