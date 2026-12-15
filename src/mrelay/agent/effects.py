# SPDX-License-Identifier: GPL-3.0-only
"""Effect labels for operations defined in other modules. The tier gate (core/tiers.py) reads them.

Anything not listed stays "undoable" (in-scene edits). Read-only listings are "readonly".
"""

from __future__ import annotations

from ..core.ops import Registry

LABELS: dict[str, tuple[str, ...]] = {
    "readonly": (
        "conversation.search",
        "delivery.usd_describe",
        "generation.check_services",
        "generation.list_models",
        "generation.optimize_prompt",
        "project.list_jobs",
        "scene.list",
    ),
    "writes_files": (
        "generation.fetch",
        "generation.first_last_video",
        "generation.image",
        "generation.image_to_glb",
        "generation.image_to_video",
        "generation.inpaint",
        "generation.panorama",
        "delivery.exchange_export",
        "delivery.exr_export",
        "delivery.psd_export",
        "delivery.usd_compose",
        "delivery.usd_export",
        "delivery.usd_variant",
        "lookdev.grade_image",
        "lookdev.layer_stack",
        "lookdev.make_environment",
        "lookdev.make_texture",
        "lookdev.relief_mesh",
        "lookdev.replace_region",
        "project.import_file",
        "project.import_result",
        "project.ingest_inbox",
        "project.snapshot",
        "shots.render_mp4",
        "shots.still",
        "sheet.add_image",
        "sheet.new",
    ),
    "destructive": (
        "interaction.clear_steps",
        "interaction.remove_step",
        "scene.remove_card",
    ),
}


def apply(registry: Registry) -> None:
    for effect, idents in LABELS.items():
        for ident in idents:
            registry.relabel(ident, effect)
