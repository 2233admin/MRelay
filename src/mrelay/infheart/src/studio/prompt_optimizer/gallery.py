"""Pure presentation helpers for the prompt-point gallery."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Callable

from .models import ITEM_ORIGIN_BUILTIN, CatalogCategory, CatalogItem, PromptCatalog


_ILLUSTRATIONS_ROOT = (Path(__file__).resolve().parents[3]
                       / "assets" / "icons" / "studio" / "illustrations")

# Retain the packaged category imagery alongside the authored wording examples.
_CATEGORY_COVERS: dict[str, tuple[str, float]] = {
    "subject": (str(_ILLUSTRATIONS_ROOT / "roles" / "character_artist_noah.webp"), 1.0),
    "attributes": (str(_ILLUSTRATIONS_ROOT / "settings" / "account" / "scene_render.jpg"), 2.0 / 3.0),
    "scene": (str(_ILLUSTRATIONS_ROOT / "roles" / "environment_designer_leia.webp"), 1.0),
    "lighting": (str(_ILLUSTRATIONS_ROOT / "welcome" / "opening.webp"), 16.0 / 9.0),
    "style": (str(_ILLUSTRATIONS_ROOT / "roles" / "scene_recreator_nova.webp"), 1.0),
    "composition": (str(_ILLUSTRATIONS_ROOT / "roles" / "scene_builder_mika.webp"), 1.0),
}


def category_cover(category_id: str) -> tuple[str, float]:
    """Return the packaged category image path and its source aspect ratio.

    User categories have no artwork of their own and share the subject cover.
    """
    return _CATEGORY_COVERS.get(category_id, _CATEGORY_COVERS["subject"])


_ITEM_COVERS: dict[tuple[str, str, str], tuple[Path, float]] = {
    ("image", "subject", item_id): (
        _ILLUSTRATIONS_ROOT / "prompt_optimizer" / f"{item_id}.webp", 3.0 / 4.0,
    )
    for item_id in (
        "single_character", "two_person_interaction", "group_scene",
        "creatures_pets", "product_still_life", "architecture_space",
        "vehicles_machines", "environment_subject",
    )
}


_ITEM_COVERS.update({
    ("image", "attributes", item_id): (
        _ILLUSTRATIONS_ROOT / "prompt_optimizer" / f"{item_id}.webp", 3.0 / 4.0,
    )
    for item_id in (
        "high_detail", "clean_silhouette", "accurate_proportions",
        "expressive_faces", "dynamic_poses", "clothing_accessories",
        "material_textures", "color_depth",
    )
})


_ITEM_COVERS.update({
    ("image", "scene", item_id): (
        _ILLUSTRATIONS_ROOT / "prompt_optimizer" / f"{item_id}.webp", 3.0 / 4.0,
    )
    for item_id in (
        "interior_space", "city_streets", "natural_landscape", "scifi_space",
        "ancient_setting", "daytime", "night_scene", "rain_snow",
    )
})


_ITEM_COVERS.update({
    ("image", "lighting", item_id): (
        _ILLUSTRATIONS_ROOT / "prompt_optimizer" / f"{item_id}.webp", 3.0 / 4.0,
    )
    for item_id in (
        "warm_light", "cool_light", "golden_hour", "volumetric_light",
        "neon_light", "soft_light", "hard_light", "backlight",
    )
})


_ITEM_COVERS.update({
    ("image", category_id, item_id): (
        _ILLUSTRATIONS_ROOT / "prompt_optimizer" / f"{item_id}.webp", 3.0 / 4.0,
    )
    for category_id, item_ids in (
        ("style", (
            "anime", "cartoon_style", "cyberpunk", "photorealistic",
            "cinematic", "illustration", "retro", "ink_wash",
        )),
        ("composition", (
            "rule_of_thirds", "centered_composition", "diagonal_composition",
            "symmetrical_composition", "close_up", "medium_shot",
            "wide_angle", "top_down_view",
        )),
    )
    for item_id in item_ids
})


# Video and 3D-model points keep their artwork in per-mode folders, since
# some ids (for example ``cyberpunk``) repeat across modes with other images.
_MODE_ITEM_IDS: dict[str, dict[str, tuple[str, ...]]] = {
    "video": {
        "subject": (
            "identity_continuity", "consistent_appearance", "stable_count", "stable_faces",
            "consistent_wardrobe", "stable_proportions", "occlusion_recovery", "enter_exit_frame",
        ),
        "attributes": (
            "motion_path", "action_rhythm", "pose_transitions", "expression_changes",
            "object_deformation", "stable_materials", "detail_preservation", "motion_blur",
        ),
        "scene": (
            "ambient_motion", "background_continuity", "weather_changes", "particle_motion",
            "wind_response", "flowing_water", "crowds_traffic", "time_space_transitions",
        ),
        "lighting": (
            "stable_exposure", "continuous_light_direction", "continuous_color_temperature",
            "smooth_tonal_transitions", "dynamic_volumetric_light", "neon_flicker",
            "tracking_shadows", "stable_highlights",
        ),
        "style": (
            "anime_animation", "animation_3d", "cyberpunk", "live_action_film",
            "hand_drawn_illustration", "vintage_film", "ink_wash_animation", "stop_motion",
        ),
        "composition": (
            "camera_movement", "tracking_shot", "dolly_shot", "orbit_shot",
            "focus_pull", "shot_size_changes", "eyeline_guidance", "opening_closing_frames",
        ),
    },
    "model": {
        "subject": (
            "character_model", "creature_model", "hard_surface_prop", "organic_prop",
            "weapon_tool", "vehicle_model", "building_asset", "furniture_asset",
        ),
        "attributes": (
            "clean_forms", "readable_silhouette", "balanced_proportions", "bevelled_edges",
            "surface_detail", "smooth_surfaces", "symmetrical_design", "distinct_parts",
        ),
        "scene": (
            "a_pose", "t_pose", "neutral_stance", "action_pose_model",
            "flat_base", "isolated_object", "front_facing", "real_world_scale",
        ),
        "lighting": (
            "pbr_materials", "hand_painted_texture", "metal_surfaces", "wood_stone",
            "fabric_leather", "plastic_ceramic", "weathering_wear", "flat_colors",
        ),
        "style": (
            "realistic_model", "stylized_model", "chibi_model", "cartoon_model",
            "low_poly_style", "voxel_style", "scifi_model", "fantasy_model",
        ),
        "composition": (
            "game_ready", "print_ready", "rig_friendly", "hero_asset",
            "background_prop", "modular_piece", "collectible_figure", "product_model",
        ),
    },
}

_ITEM_COVERS.update({
    (mode, category_id, item_id): (
        _ILLUSTRATIONS_ROOT / "prompt_optimizer" / mode / f"{item_id}.webp", 3.0 / 4.0,
    )
    for mode, categories in _MODE_ITEM_IDS.items()
    for category_id, item_ids in categories.items()
    for item_id in item_ids
})


@lru_cache(maxsize=256)
def item_cover(mode: str, category_id: str, item_id: str) -> tuple[str, float]:
    """Resolve dedicated artwork once per item, with a packaged fallback.

    Reload the add-on after installing artwork to refresh cached missing files.
    Keep filesystem checks out of subsequent per-frame card draws.
    """
    cover = _ITEM_COVERS.get((mode, category_id, item_id))
    if cover is not None:
        path, aspect = cover
        if path.is_file():
            return str(path), aspect
    return category_cover(category_id)


def gallery_entries(
    catalog: PromptCatalog,
    selected: set[str],
    search: str,
    category_id: str,
    selected_only: bool,
    translate: Callable[[str], str],
    color_filter: frozenset[str] = frozenset(),
    item_colors: Mapping[str, list[str]] | None = None,
) -> list[tuple[CatalogCategory, CatalogItem]]:
    """Return visible entries in catalog/category order without changing selection.

    A category's view includes the points linked into it; each entry keeps the
    category the point belongs to. "All" lists every point once. A nonempty
    ``color_filter`` keeps points whose ``item_colors`` share any of its tags.
    """

    query = search.strip().casefold()
    colors = item_colors or {}

    def visible(category: CatalogCategory, item: CatalogItem) -> bool:
        if selected_only and item.id not in selected:
            return False
        if color_filter and color_filter.isdisjoint(colors.get(item.id, ())):
            return False
        if not query:
            return True
        source_text = (category.label, item.label, item.note, item.example)
        # User wording is shown as typed, so only packaged text is translated.
        translated_text = tuple(
            translate(value) for value, origin in zip(
                source_text, (category.origin, item.origin, item.origin, item.origin))
            if value and origin == ITEM_ORIGIN_BUILTIN
        )
        return any(
            query in value.casefold()
            for value in (*source_text, *translated_text)
            if value
        )

    if not category_id:
        return [(category, item) for category in catalog.categories
                for item in category.items if visible(category, item)]
    shown = next((category for category in catalog.categories if category.id == category_id), None)
    if shown is None:
        return []
    homes = {item.id: category for category in catalog.categories for item in category.items}
    return [(homes.get(item.id, shown), item) for item in shown.gallery_items()
            if visible(homes.get(item.id, shown), item)]


class GalleryEntryCache:
    """Keep only the current immutable catalog/filter result for one window."""

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self._catalog = None
        self._translate = None
        self._key = None
        self._entries = ()

    def entries(
        self,
        catalog: PromptCatalog,
        selected: set[str],
        search: str,
        category_id: str,
        selected_only: bool,
        translate: Callable[[str], str],
        translation_state: object,
        color_filter: frozenset[str] = frozenset(),
        item_colors: Mapping[str, list[str]] | None = None,
    ) -> tuple[tuple[CatalogCategory, CatalogItem], ...]:
        query = search.strip().casefold()
        # Selection affects membership only in the selected-points view. The
        # cards still read their live selected/hover state every draw. Point
        # colors live in the customization, so a change also rebuilds the catalog.
        key = (query, category_id, selected_only,
               frozenset(selected) if selected_only else None,
               translation_state if query else None, color_filter)
        if (self._catalog is not catalog or self._translate is not translate
                or self._key != key):
            entries = tuple(gallery_entries(
                catalog, selected, query, category_id, selected_only, translate,
                color_filter, item_colors,
            ))
            self._catalog = catalog
            self._translate = translate
            self._key = key
            self._entries = entries
        return self._entries


def gallery_columns(width: float, scale: float, *, compact: bool = False) -> tuple[int, float]:
    """Fit equal cards into ``width`` using the gallery's scaled target sizing."""

    usable_width = max(0.0, float(width))
    ui_scale = max(0.0, float(scale))
    minimum_width = (280.0 if compact else 176.0) * ui_scale
    gap = 16.0 * ui_scale
    if minimum_width <= 0.0:
        return 1, usable_width
    columns = max(1, int((usable_width + gap) // (minimum_width + gap)))
    card_width = max(0.0, (usable_width - gap * (columns - 1)) / columns)
    return columns, card_width
