# SPDX-License-Identifier: GPL-3.0-only
"""Saved prompts bound to a skill and operation ids, kept in <project>/.mrelay/cards.json. No bpy."""

from __future__ import annotations

import json
import os
from collections.abc import Collection
from pathlib import Path
from typing import Any

FILE = "cards.json"
MAX_CARDS = 64
MAX_NAME = 40
MAX_TEXT = 4000
MAX_OPS = 8


def path(root: Path) -> Path:
    return Path(root) / ".mrelay" / FILE


def load(root: Path) -> list[dict[str, Any]]:
    target = path(root)
    if not target.is_file():
        return []
    data = json.loads(target.read_text(encoding="utf-8"))
    cards = data.get("cards") if isinstance(data, dict) else None
    if not isinstance(cards, list):
        raise ValueError("cards.json 格式不正确")
    return [card for card in cards if isinstance(card, dict) and isinstance(card.get("id"), str)]


def _store(root: Path, cards: list[dict[str, Any]]) -> None:
    target = path(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    payload = {"version": 1, "cards": cards}
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, target)


def _op_ids(raw: str, known: Collection[str]) -> list[str]:
    ids = [part.strip() for part in raw.replace("，", ",").split(",") if part.strip()]
    if len(ids) > MAX_OPS:
        raise ValueError(f"一张卡牌最多绑定 {MAX_OPS} 个操作")
    unknown = [ident for ident in ids if ident not in known]
    if unknown:
        raise ValueError(f"未登记的操作：{', '.join(unknown)}")
    return list(dict.fromkeys(ids))


def save(
    root: Path,
    *,
    name: str,
    text: str,
    skill: str,
    op_ids: str,
    known_ops: Collection[str],
    known_skills: Collection[str],
) -> dict[str, Any]:
    name, text = name.strip(), text.strip()
    if not 1 <= len(name) <= MAX_NAME:
        raise ValueError(f"卡牌名称需 1 至 {MAX_NAME} 字")
    if not 1 <= len(text) <= MAX_TEXT:
        raise ValueError(f"卡牌内容需 1 至 {MAX_TEXT} 字")
    skill = skill.strip()
    if skill and skill not in known_skills:
        raise ValueError(f"技能未找到：{skill}")
    ops = _op_ids(op_ids, known_ops)
    cards = load(root)
    if len(cards) >= MAX_CARDS:
        raise ValueError(f"卡牌最多 {MAX_CARDS} 张")
    card = {"id": os.urandom(8).hex(), "name": name, "text": text, "skill": skill, "ops": ops}
    _store(root, [*cards, card])
    return card


def get(root: Path, card_id: str) -> dict[str, Any]:
    for card in load(root):
        if card["id"] == card_id:
            return card
    raise ValueError("没有这张卡牌")


def remove(root: Path, card_id: str) -> dict[str, Any]:
    cards = load(root)
    kept = [card for card in cards if card["id"] != card_id]
    if len(kept) == len(cards):
        raise ValueError("没有这张卡牌")
    removed = next(card for card in cards if card["id"] == card_id)
    _store(root, kept)
    return removed


def brief(card: dict[str, Any]) -> str:
    """The text the planner plans from: the card's own words, then the operations it names."""
    ops = card.get("ops") or []
    lines = [str(card.get("text", ""))]
    if ops:
        lines.append(f"限定使用这些操作：{', '.join(ops)}")
    return "\n".join(line for line in lines if line)
