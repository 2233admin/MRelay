# SPDX-License-Identifier: GPL-3.0-only
# Ported from InfHeartOS src/studio/agent/acp/options.py. Reads the model and other select controls a
# session advertises; no network, no process.
"""Model and other select controls advertised by an ACP v1 session."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SelectOption:
    id: str
    name: str
    category: str
    current: str
    choices: tuple[tuple[str, str], ...]
    legacy_model: bool = False

    def label(self, value: str) -> str:
        return next((name for key, name in self.choices if key == value), value)


def select_options(response: dict, *, previous: tuple[SelectOption, ...] = ()) -> tuple[SelectOption, ...]:
    options = []
    for item in response.get("configOptions") or ():
        if not isinstance(item, dict) or item.get("type") != "select" or not isinstance(item.get("id"), str):
            continue
        choices = []
        for group in item.get("options") or ():
            if not isinstance(group, dict):
                continue
            for entry in group.get("options", (group,)):
                if isinstance(entry, dict) and isinstance(entry.get("value"), str):
                    choices.append((entry["value"], str(entry.get("name") or entry["value"])))
        category = item.get("category") or {
            "model": "model",
            "thought_level": "thought_level",
            "reasoning_effort": "thought_level",
        }.get(item["id"], "")
        options.append(
            SelectOption(
                item["id"],
                str(item.get("name") or item["id"]),
                str(category),
                str(item.get("currentValue") or ""),
                tuple(choices),
            )
        )
    models = response.get("models")
    if any(option.category == "model" for option in options):
        return tuple(options)
    if isinstance(models, dict):
        choices = [
            (entry["modelId"], str(entry.get("name") or entry["modelId"]))
            for entry in models.get("availableModels") or ()
            if isinstance(entry, dict) and isinstance(entry.get("modelId"), str)
        ]
        if choices:
            options.append(
                SelectOption(
                    "session/set_model",
                    "Model",
                    "model",
                    str(models.get("currentModelId") or ""),
                    tuple(choices),
                    legacy_model=True,
                )
            )
    elif "models" not in response:
        # Config updates do not repeat the independent legacy model catalogue.
        options.extend(option for option in previous if option.legacy_model)
    return tuple(options)
