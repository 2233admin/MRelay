# SPDX-License-Identifier: GPL-3.0-only
# Adapted from Tripo InfHeartOS src/studio/agent/ui/skill_menu.py
# MRelay 2026-12-14: Blender gizmo controls and translated catalogue in place of ImGui.
from __future__ import annotations

from dataclasses import dataclass
import re

_MARKER = re.compile(r"^/(?P<name>[a-z0-9]+(?:-[a-z0-9]+)*(?:/[a-z0-9]+(?:-[a-z0-9]+)*)?)(?=$|\s)")
_QUERY = re.compile(r"^/(?P<query>[^\s/]*)$")
MAX_ROWS = 8


@dataclass(frozen=True)
class SkillOption:
    identifier: str
    name: str
    summary: str
    loaded: bool = False
    description: str = ""


def _identifier(entry) -> str:
    return str(entry.get("identifier") or entry.get("name") or "")


def _display_name(entry) -> str:
    identifier = _identifier(entry)
    display = str(entry.get("display_name") or identifier)
    return display


def skill_names(snapshots) -> dict[str, str]:
    """Every listed skill's name in the user's language, enabled or not."""
    return {_identifier(entry): _display_name(entry) for entry in snapshots if _identifier(entry)}


def options_from_snapshots(snapshots) -> tuple[SkillOption, ...]:
    """Enabled, valid skills as the menu shows them, in the user's language."""
    rows = []
    for entry in snapshots:
        if not entry.get("enabled") or not entry.get("valid", True):
            continue
        identifier = _identifier(entry)
        if not identifier:
            continue
        summary = str(entry.get("short_description") or "")
        rows.append(
            SkillOption(
                identifier,
                _display_name(entry),
                summary if summary else _first_sentence(entry.get("description")),
                bool(entry.get("loaded")),
                str(entry.get("description") or ""),
            )
        )
    return tuple(sorted(rows, key=lambda option: (not option.loaded, option.name.casefold())))


def _first_sentence(text) -> str:
    text = " ".join(str(text or "").split())
    cut = min((index for index in (text.find(". "), text.find("。")) if index > 0), default=-1)
    return (text[: cut + 1] if 0 < cut < 90 else text[:90]).strip()


def skill_query(draft: str, cursor: int) -> str | None:
    """The text after a leading "/" while the caret is still in that first word; None otherwise."""
    if cursor < 1 or cursor > len(draft):
        return None
    match = _QUERY.match(draft[:cursor])
    return match.group("query") if match else None


def match_skills(options, query: str) -> tuple[SkillOption, ...]:
    """Options whose name, identifier or summary contain the query, best matches first."""
    needle = query.casefold().strip()
    if not needle:
        return tuple(options)  # All pages remain reachable in the Blender picker.

    def rank(option: SkillOption) -> int | None:
        name, identifier = option.name.casefold(), option.identifier.casefold()
        if name.startswith(needle) or identifier.startswith(needle):
            return 0
        if needle in name or needle in identifier:
            return 1
        if needle in option.summary.casefold() or needle in option.description.casefold():
            return 2
        return None

    ranked = sorted(
        (
            (rank(option), index, option)
            for index, option in enumerate(options)
            if rank(option) is not None
        ),
        key=lambda row: row[:2],
    )
    return tuple(option for _rank, _index, option in ranked)


def draft_skill(draft: str) -> tuple[str, int] | None:
    """The skill marker at the start of a draft: (identifier, end of the marker and its space)."""
    match = _MARKER.match(draft)
    if not match:
        return None
    end = match.end()
    if end < len(draft) and draft[end] == " ":
        end += 1
    return match.group("name"), end


def with_skill(draft: str, identifier: str) -> str:
    """The draft with ``identifier``'s marker at its start, replacing a typed "/query" or another marker."""
    rest = draft
    marker = draft_skill(draft)
    if marker is not None:
        rest = draft[marker[1] :]
    else:
        typed = re.match(r"^/[^\s/]*\s?", draft)
        if typed:
            rest = draft[typed.end() :]
    return "/" + identifier + " " + rest.lstrip(" ")


def without_skill(draft: str) -> str:
    marker = draft_skill(draft)
    return draft[marker[1] :] if marker is not None else draft


def catalogue_rows(ui, loaded: str, query: str) -> list[tuple[int, SkillOption]]:
    """Keep the original collection index through ranking and pagination."""
    snapshots = [
        {
            "identifier": item.key,
            "display_name": item.name,
            "description": item.detail,
            "enabled": True,
            "loaded": item.key == loaded,
        }
        for item in ui.catalog
    ]
    options = options_from_snapshots(snapshots)
    indexes = {item.key: index for index, item in enumerate(ui.catalog)}
    for word in reversed(query.replace("_", "-").strip().removeprefix("/").split()):
        options = match_skills(options, word)
    return [(indexes[option.identifier], option) for option in options]


def page_rows(wm, page):
    """One source of truth for drawing, navigation and validating click targets."""
    st, ui = wm.mr_studio, wm.mrelay_skills
    quick = wm.mrelay_menu == "SKILLS"
    query = wm.mrelay_pick_query if quick else ui.query
    loaded = st.skill
    if quick and st.section == "CHAT":
        marker = draft_skill(wm.mr_chat.question)
        loaded = marker[0] if marker else ""
    rows = catalogue_rows(ui, loaded, query)
    # Surface the last inspected skill when starting an unfiltered chat picker.
    if quick and st.section == "CHAT" and not loaded and not query.strip():
        rows.sort(key=lambda pair: pair[0] != ui.selected)
    count = len(rows)
    pages = max(1, (count + MAX_ROWS - 1) // MAX_ROWS)
    page = max(0, min(page, pages - 1))
    start = page * MAX_ROWS
    return rows[start : start + MAX_ROWS], page, pages, count


def draw_rows(
    rows,
    y,
    height,
    selected,
    hover,
    box,
    text,
    measure,
    palette,
    *,
    quick=False,
    x=16,
    width=387,
    edge=None,
):
    """Blender rendering of SkillMenu.draw with the original two text columns."""
    normal, hover_bg, accent, fg, dim, white = palette
    inner = width
    for index, option in rows:
        key = ("pick:" if quick else "skill:") + str(index)
        active = index == selected and not quick
        box(x, y, inner, height - 1, accent if active else hover_bg if hover == key else normal, 3, key)
        if active and edge:
            box(x, y, 3, height - 1, edge)
        name_w = min(inner * 0.42, measure(option.name) + 2)
        tail = ("已选 · " if option.loaded else "") + option.summary
        baseline = y + height / 2 + 5
        if height >= 46:
            text(x + 10, baseline - 10, option.name, 14, white if active else fg, inner - 20)
            text(x + 10, baseline + 9, tail, 13, dim, inner - 20)
        else:
            text(x + 10, baseline, option.name, 14, white if active else fg, name_w)
            text(x + 22 + name_w, baseline, tail, 13, white if active else dim, inner - name_w - 30)
        y += height
