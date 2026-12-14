# SPDX-License-Identifier: GPL-3.0-only
"""Reviewed role, team, workflow and command documents. They never execute code."""

import json
import re
from pathlib import Path

KINDS = {"role": "角色", "team": "团队", "workflow": "工作流", "command_set": "指令集"}


def _path(root, key):
    if not isinstance(key, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", key) or len(key) > 64:
        raise ValueError("ID 使用小写字母、数字和单连字符，最多 64 位")
    directory = Path(root).resolve() / "agent_content"
    file = directory / (key + ".json")
    if directory.resolve() != directory or file.resolve() != file:
        raise ValueError("不支持链接目录或文件")
    return file


def _required(doc, *fields):
    if not isinstance(doc, dict):
        raise ValueError("内容必须为 JSON 对象")
    for field in fields:
        text = doc.get(field)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("缺少字段 " + field)


def read(root, key):
    file = _path(root, key)
    if not file.is_file() or file.stat().st_size > 65536:
        raise ValueError("找不到有效内容 " + key)
    doc = json.loads(file.read_text(encoding="utf-8-sig"))
    _required(doc, "kind", "name", "id")
    if doc["id"] != key or doc["kind"] not in KINDS:
        raise ValueError("类型或编号有误")
    return doc


def catalog(root):
    directory = _path(root, "index").parent
    for file in sorted(directory.glob("*.json")):
        try:
            yield read(root, file.stem)
        except (ValueError, OSError, RecursionError):
            continue


def validate(root, document, known_skills=frozenset()):
    _required(document, "kind", "id", "name")
    kind = document["kind"]
    _path(root, document["id"])
    if kind not in KINDS:
        raise ValueError("不支持的内容类型")
    if len(json.dumps(document, ensure_ascii=False, indent=2).encode()) > 65536:
        raise ValueError("内容超过 64 KiB")

    def require(key, expected):
        if read(root, key)["kind"] != expected:
            raise ValueError("引用类型不匹配 " + key)

    if kind == "role":
        _required(document, "mission")
        if not isinstance(document.get("command_sets", []), list):
            raise ValueError("command_sets 需要 ID 列表")
        for key in document.get("command_sets", []):
            require(key, "command_set")
        return
    field = {"workflow": "stages", "team": "members", "command_set": "commands"}[kind]
    items = document.get(field)
    if not isinstance(items, list) or not 1 <= len(items) <= (10 if kind == "command_set" else 64):
        raise ValueError("请检查条目数量 " + field)
    if kind in ("workflow", "team"):
        _required(document, "goal")
    if document.get("default_team_id"):
        require(document["default_team_id"], "team")
    seen = set()
    for item in items:
        if kind == "team":
            _required(item, "role_id", "slot")
            require(item["role_id"], "role")
            if item["slot"] not in ("lead", "worker", "reviewer", "specialist"):
                raise ValueError("未知团队岗位")
            continue
        _required(item, "id", "name", "prompt" if kind == "command_set" else "goal")
        _path(root, item["id"])
        if item["id"] in seen:
            raise ValueError("条目 ID 重复")
        seen.add(item["id"])
        if item.get("role_id"):
            require(item["role_id"], "role")
        if item.get("skill_ref") and item["skill_ref"] not in known_skills:
            raise ValueError("技能未登记或未启用")


def save(root, document):
    validate(root, document)
    file = _path(root, document["id"])
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("x", encoding="utf8") as out:
        json.dump(document, out, ensure_ascii=False, indent=2)
    return file


def instructions(root, key, index=0, skill_text=lambda name: ""):
    """Build bounded, readable context for a specific reviewed command or stage."""
    doc = read(root, key)
    validate(root, doc)
    kind = doc["kind"]
    parts = [doc["name"]]
    if kind == "command_set":
        entry = doc["commands"][index]
        if entry.get("skill_ref"):
            parts.append(skill_text(entry["skill_ref"]))
        parts.append(entry["prompt"])
    elif kind == "role":
        parts.append(doc["mission"])
    elif kind == "team":
        parts.append(doc["goal"])
        for member in doc["members"]:
            role = read(root, member["role_id"])
            parts.append(" · ".join((member["slot"], role["name"], role["mission"])))
    else:
        stage = doc["stages"][index]
        parts.extend((doc["goal"], stage["name"], stage["goal"]))
        if stage.get("role_id"):
            parts.append(instructions(root, stage["role_id"]))
        if doc.get("default_team_id"):
            parts.append(instructions(root, doc["default_team_id"]))
        for field in ("input_types", "output_types", "review_required", "confirmation_required"):
            if field in stage:
                parts.append(field + " = " + json.dumps(stage[field], ensure_ascii=False))
    return "\n".join(parts)
