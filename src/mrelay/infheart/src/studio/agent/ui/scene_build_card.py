"""The scene build's confirmation card (W10, D11): one card for a whole space before anything is made.

Drawn inside the approval dialog (``approval_overlay.ApprovalOverlay``) for a ``SceneBuildApprovalDetails`` ticket.
One line per route says how many objects take it; the generation line carries the build's real price (every
generated slot costs the model's unit price, so a route change re-prices at once without asking the service). The
object list opens on demand, grouped by route; each object's route is a dropdown, and a change goes back into the
pending ticket (``GenerationApprovalManager.edit_details``), so what the user approves is what the build makes. A
copy follows its original and has no dropdown. Explanations live in hover cards; the card itself stays one line per
item. Routes this computer cannot take are not offered, nor generation beyond the build's limit (D14).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from slimgui import imgui

from ...generation.approval import GenerationApprovalManager, SceneBuildApprovalDetails, SceneSlotLine
from ...gui.app.themes import get_theme
from ...gui.controls import Dropdown, dropdown_style
from ...gui.dialog import ModalDialog
from ...gui.paint import draw_ellipsized_text
from ...gui.scene_build_hud import ROUTE_ORDER, route_label
from ...gui.tooltip import request_item_tooltip
from ...gui.widgets import CustomWidgets
from ...refinement.scene_build import MAX_GENERATED
from ..creation_strategy import HOST as CREATION_HOST
from ....i18n import _T
from ....i18n.translations.scene_build import CONTEXT as SCENE_BUILD_TCTX

ROUTE_HINTS = {
    "generate": "Made by image-to-3D from its region of your image, fitted into its blockout; spends credits.",
    "forma": "Modeled exactly to its blockout's size in Forma by the heroes; no credits.",
    "blender": "Built by a Blender script in a background Blender, then landed in one Undo step; no credits.",
    "keep": "The blockout stays as it is; you or the Agent can refine it later.",
}
# Why the build changed a route itself (scene_build.REASON_CODES), as the hover card says it.
REASON_HINTS = {
    "limit": "Moved off generation: a build generates at most 24 objects.",
    "budget": "Moved off generation to stay within your spending limits.",
    "unavailable": "Moved: its planned route is not available on this computer.",
}
_DROPDOWN_WIDTH = 190.0
_ROW_HEIGHT = 34.0


@dataclass
class _TicketState:
    """One ticket's card: whether its list is open, its dropdowns and the routes this computer takes."""

    expanded: bool = False
    dropdowns: dict[str, Dropdown] = field(default_factory=dict)
    routes: tuple[str, ...] = ()


def available_routes(*, generate: bool) -> tuple[str, ...]:
    """The routes this computer can take now, in card order (read once per ticket, not per frame)."""
    ready = {"generate": generate, "forma": CREATION_HOST.forma(), "blender": CREATION_HOST.blender(), "keep": True}
    return tuple(route for route in ROUTE_ORDER if ready[route])


def route_choices(line: SceneSlotLine, details: SceneBuildApprovalDetails,
                  routes: tuple[str, ...]) -> list[tuple[str, str]]:
    """A slot's dropdown: the routes it may take, its own always; generation stops at the build's limit (D14)."""
    full = len(details.generated) >= MAX_GENERATED and not line.is_generated
    return [(route, route_label(route)) for route in routes
            if route == line.route or not (route == "generate" and full)]


def summary_lines(details: SceneBuildApprovalDetails) -> list[tuple[str, str]]:
    """The card's route lines (route, text): how many take each route; generation with its price."""
    counts = details.route_counts()
    lines = []
    for route in ROUTE_ORDER:
        count = counts.get(route, 0)
        if count <= 0:
            continue
        text = _T("{route} · {count}", SCENE_BUILD_TCTX).format(route=route_label(route), count=count)
        if route == "generate":
            credits = details.estimated_credits
            price = (_T("{credits} CP", SCENE_BUILD_TCTX).format(credits=_credits(credits)) if credits is not None
                     else _T("price unknown", SCENE_BUILD_TCTX))
            text = f"{text} · {price}"
        lines.append((route, text))
    return lines


def _credits(value: int | float) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


class SceneBuildCard:
    """Draws scene build tickets in the approval dialog and keeps each ticket's route edits."""

    def __init__(self, dialog: ModalDialog) -> None:
        self._dialog = dialog
        self._states: dict[str, _TicketState] = {}

    def forget(self, alive: set[str]) -> None:
        """Drop the state of tickets that are no longer pending."""
        for ticket_id in tuple(self._states):
            if ticket_id not in alive:
                del self._states[ticket_id]

    @staticmethod
    def title(details: SceneBuildApprovalDetails) -> str:
        return _T("Scene build · {count} objects", SCENE_BUILD_TCTX).format(count=len(details.lines))

    def draw(self, ticket_id: str, details: SceneBuildApprovalDetails) -> None:
        state = self._states.get(ticket_id)
        if state is None:
            state = _TicketState(routes=available_routes(generate=details.unit_credits is not None))
            self._states[ticket_id] = state
        theme = get_theme()
        if details.generated:
            imgui.push_style_color(imgui.Col.TEXT, theme.palette.warning)
            imgui.text_wrapped(_T("This action uploads local reference images and spends account credits."))
            imgui.pop_style_color()
            self._dialog.gap(6.0)
        for route, text in summary_lines(details):
            imgui.text(text)
            request_item_tooltip(_T(ROUTE_HINTS[route], SCENE_BUILD_TCTX))
        if details.generated:
            imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
            imgui.text_wrapped(_T("3D model: {model}").format(model=details.model_model or _T("Default")))
            if details.available_credits is not None:
                imgui.text_wrapped(_T("Current balance: {credits}").format(credits=details.available_credits))
            imgui.pop_style_color()
        self._dialog.gap(6.0)
        label = (_T("Hide objects", SCENE_BUILD_TCTX) if state.expanded
                 else _T("Change routes ({count})", SCENE_BUILD_TCTX).format(count=len(details.lines)))
        if CustomWidgets.small_button(f"{label}##SceneBuildObjects{ticket_id}"):
            state.expanded = not state.expanded
        request_item_tooltip(_T("Choose how each object is made; the price updates as you change it.",
                                SCENE_BUILD_TCTX))
        if state.expanded:
            self._draw_objects(ticket_id, details, state)

    def _draw_objects(self, ticket_id: str, details: SceneBuildApprovalDetails, state: _TicketState) -> None:
        theme = get_theme()
        names = {line.slot_id: line.name for line in details.lines}
        width = self._dialog.px(_DROPDOWN_WIDTH)
        height = self._dialog.px(_ROW_HEIGHT)
        for route in ROUTE_ORDER:
            group = [line for line in details.lines if line.route == route]
            if not group:
                continue
            self._dialog.gap(4.0)
            imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
            imgui.text(route_label(route))
            imgui.pop_style_color()
            for line in group:
                start = imgui.get_cursor_screen_pos()
                available = imgui.get_content_region_avail()[0]
                name_right = start[0] + max(1.0, available - width - self._dialog.px(8.0))
                draw_ellipsized_text(imgui.get_window_draw_list(), (start[0], start[1]),
                                     (name_right, start[1] + height), line.name,
                                     imgui.get_color_u32(theme.palette.text))
                imgui.invisible_button(f"##SceneBuildName{ticket_id}{line.slot_id}",
                                       (max(1.0, name_right - start[0]), height))
                hint = _line_hint(line)
                if hint:
                    request_item_tooltip(hint)
                imgui.same_line()
                imgui.set_cursor_screen_pos((start[0] + available - width, start[1]))
                if line.copy_of:
                    imgui.push_style_color(imgui.Col.TEXT, theme.palette.text_muted)
                    imgui.text(_T("Same as {name}", SCENE_BUILD_TCTX).format(name=names.get(line.copy_of, "")))
                    imgui.pop_style_color()
                    imgui.set_cursor_screen_pos((start[0], start[1] + height + self._dialog.px(2.0)))
                    continue
                dropdown = state.dropdowns.get(line.slot_id)
                if dropdown is None:
                    dropdown = Dropdown(dropdown_style(), f"##SceneBuildRoute{ticket_id}{line.slot_id}")
                    state.dropdowns[line.slot_id] = dropdown
                changed, chosen = dropdown.size(width, height).render(
                    route_label(line.route), route_choices(line, details, state.routes), line.route)
                if changed and chosen != line.route:
                    edited = details.with_routes({line.slot_id: str(chosen)})
                    GenerationApprovalManager.get_instance().edit_details(ticket_id, edited)
                imgui.set_cursor_screen_pos((start[0], start[1] + height + self._dialog.px(2.0)))
        imgui.dummy((0.0, 0.0))


def _line_hint(line: SceneSlotLine) -> str:
    """An object's hover card: why its route was chosen, when the plan or the build said so."""
    if line.note in REASON_HINTS:
        return _T(REASON_HINTS[line.note], SCENE_BUILD_TCTX)
    return line.note


__all__ = ["SCENE_BUILD_TCTX", "SceneBuildCard", "available_routes", "route_choices", "summary_lines"]
