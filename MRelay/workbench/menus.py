# SPDX-License-Identifier: GPL-3.0-only
"""Skill browser and anchored popovers for the left workbench column."""

from . import mode_menu, skill_menu
from .. import automation, crew, palette as p
from ..skills.actions import available, label


def _listing(wm, state, c, x, y, width, row_height, *, quick=False):
    ui = wm.mrelay_skills
    rows, page, pages, count = skill_menu.page_rows(wm, state.page)
    query = wm.mrelay_pick_query if quick else ui.query
    c.btn(x, y, width - 146, query or "搜索名称、描述或 ID", "filter-pick" if quick else "search", d=29)
    c.btn(
        x + width - 141,
        y,
        80,
        "所有技能" if quick else "协作内容",
        "tab:SKILLS" if quick else "library",
        d=29,
    )
    c.btn(x + width - 56, y, 56, "关闭" if quick else "重载", "dismiss" if quick else "reload", d=29)
    y += 36
    skill_menu.draw_rows(
        rows,
        y,
        row_height,
        ui.selected,
        state.hover,
        c.box,
        c.text,
        c.measure,
        (p.SURFACE, p.HOVER, p.RAISED, p.TEXT, p.MUTED, p.TEXT),
        quick=quick,
        x=x,
        width=width,
        edge=p.ACCENT,
    )
    y += skill_menu.MAX_ROWS * row_height
    if not rows:
        c.text(
            x + width / 2,
            y - row_height * 4,
            "没有匹配的技能" if query else "尚未载入技能",
            14,
            p.MUTED,
            width,
            True,
        )
    c.text(x + 4, y + 23, f"{count} 项技能    {page + 1} / {pages}", 13, p.MUTED, width - 140)
    c.btn(x + width - 131, y + 5, 63, "上一页", "prev", d=27)
    c.btn(x + width - 63, y + 5, 63, "下一页", "next", d=27)
    return y + 39, next((option for i, option in rows if i == ui.selected), None)


def draw_skills(ctx, state, c, x, y, width, height):
    wm = ctx.window_manager
    ui = wm.mrelay_skills
    row_height = min(64, max(26, int((height - 212) / skill_menu.MAX_ROWS)))
    top, current = _listing(wm, state, c, x, y, width, row_height)
    bottom = y + height
    c.box(x, top, width, 1, p.LINE)
    if not current:
        c.text(x + 4, top + 25, "选择本页技能查看详情", 14, p.MUTED, width - 8)
        if ui.status:
            c.text(x + 4, top + 50, ui.status, 13, p.MUTED, width - 8)
        return

    item = ui.catalog[ui.selected]
    c.text(x + 4, top + 23, item.name, 15, p.TEXT, width - 94)
    c.btn(x + width - 86, top + 5, 86, "技能详情", "details", d=26)
    limit = bottom - 38
    if ui.last_file:
        limit -= 31
        c.btn(x, limit, width, "打开结果目录", "result", d=26)
    elif ui.status and not ui.status.startswith("已载入"):
        limit -= 21
        c.text(x + 4, limit + 16, ui.status, 13, p.MUTED, width - 8)
    lines = max(1, int((limit - top - 30) / 21))
    c.lines(x + 4, top + 48, item.detail, lines, width - 8)
    direct = available(item.key)
    slot = 86 if direct else (width - 5) / 2
    c.btn(x, bottom - 30, slot, "用于规划", "link")
    c.btn(x + slot + 5, bottom - 30, slot, "填入对话", "use")
    if direct:
        c.btn(
            x + 2 * slot + 10,
            bottom - 30,
            width - 2 * slot - 10,
            label(item.key),
            "action",
            strong=True,
        )


def draw_popover(ctx, state, c, x, anchor, width):
    wm = ctx.window_manager
    menu = wm.mrelay_menu
    if not menu:
        return
    st = wm.mr_studio
    # Hits are resolved in reverse paint order. The invisible backdrop is limited
    # to the left column so ordinary navigation in the viewport stays available.
    c.hit(0, 0, c.frame.panel, c.frame.height, "dismiss")
    if menu == "MODES":
        locked = bool(automation.active or st.proposal or st.busy)
        spec = mode_menu.studio_modes(st, crew.SPEEDS, locked)
        mode_menu.draw_modes(
            spec,
            c.box,
            c.text,
            c.btn,
            (p.SURFACE, p.LINE, p.TEXT, p.MUTED),
            x=x,
            anchor=anchor,
            width=width,
        )
        if not locked:
            c.btn(x,anchor-189,width,"手动分配建模任务","dispatch",d=30)
    elif menu == "SKILLS":
        row_height = min(46, int((anchor - 146) / skill_menu.MAX_ROWS))
        height = 123 + row_height * skill_menu.MAX_ROWS
        y = anchor - height - 6
        c.box(x, y, width, height, p.LINE, 6, "mode-bg")
        c.box(x + 1, y + 1, width - 2, height - 2, p.BG, 5)
        footer, _ = _listing(wm, state, c, x + 8, y + 8, width - 16, row_height, quick=True)
        c.text(
            x + 12,
            footer + 19,
            "选择后用于规划" if st.section == "PLAN" else "选择后插入对话",
            13,
            p.MUTED,
            width - 130,
        )
        c.btn(x + width - 99, footer, 91, "修改输入", "input", d=29)
