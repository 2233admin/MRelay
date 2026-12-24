"""Tripo automatic rigging parameters for one GLB result."""
from __future__ import annotations

from dataclasses import dataclass

RIG_ACTION = "auto_rig"
RIG_NAME = "Tripo Auto Rig"
RIG_ICON = "material_symbols/view_in_ar"
RIG_ROUTE = "animations/rig"
RIG_MODEL = "v3.0-20260909"
RIG_CREDITS = 25
RIG_TYPES = {
    "biped": "Biped humanoid",
    "quadruped": "Quadruped",
    "hexapod": "Hexapod",
    "octopod": "Octopod",
    "avian": "Bird or winged creature",
    "serpentine": "Serpentine",
    "aquatic": "Aquatic",
    "others": "Other skeleton types",
}


@dataclass(frozen=True)
class PreparedRig:
    """The frozen Tripo input and the optional compatibility advice."""

    source: str
    source_task: str
    recommended_type: str = ""
    check_notice: str = ""

    def params(self, rig_type: str) -> dict[str, str]:
        if rig_type not in RIG_TYPES:
            raise ValueError("Choose a skeleton type")
        return {
            "source_task": self.source_task,
            "rig_type": rig_type,
            "__approved_local_rig_input": self.source,
        }
