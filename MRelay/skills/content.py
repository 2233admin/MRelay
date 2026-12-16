# SPDX-License-Identifier: GPL-3.0-only
"""Reviewed role, team, workflow and command documents. They never execute code."""
import json
from functools import lru_cache
from copy import deepcopy
from pathlib import Path
import re


KINDS = {"role": "角色", "team": "团队", "workflow": "工作流", "command_set": "指令集"}


def _path(root, key):
    if not isinstance(key, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", key) or len(key)>64:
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


_BUNDLED = Path(__file__).resolve().parent / "library"
_PREFIX = "builtin/"
_SLOTS = {"lead":"统筹","worker":"制作","reviewer":"复核","specialist":"专项"}


def _installed():
    """Read installed declarative definitions, never user scripts or tool grants."""
    for kind in ("roles","command_sets","teams","workflows"):
        for file in sorted((_BUNDLED/kind).glob("*.json")):
            if file.resolve()==file and file.stat().st_size<=65536:
                doc=json.loads(file.read_text(encoding="utf-8-sig"))
                if doc.get("id")!=file.stem or doc.get("schema")!=1 or doc.get("kind") not in KINDS:
                    raise ValueError("无效的内置定义 "+file.name)
                yield doc


@lru_cache(maxsize=1)
def _index():
    return {doc["id"]:doc for doc in _installed()}


def library():
    for doc in _index().values():
        yield deepcopy(doc)


def read(root, key):
    if isinstance(key,str) and key.startswith(_PREFIX):
        identifier=key[len(_PREFIX):]
        found=_index().get(identifier)
        if found is None:
            raise ValueError("未找到内置内容 "+identifier)
        return deepcopy(found)
    file = _path(root, key)
    if not file.is_file() or file.stat().st_size>65536:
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


def validate(root, document, *, builtin=False):
    from . import names
    _required(document, "kind", "id", "name")
    if document.get("schema",1)!=1:
        raise ValueError("仅支持 schema 1")
    kind = document["kind"]
    _path(root, document["id"])
    if kind not in KINDS:
        raise ValueError("不支持的内容类型")
    if len(json.dumps(document, ensure_ascii=False, indent=2).encode()) > 65536:
        raise ValueError("内容超过 64 KiB")

    def require(key, expected):
        if not isinstance(key,str):
            raise ValueError("引用必须是内容 ID")
        if read(root, _PREFIX+key if builtin else key)["kind"] != expected:
            raise ValueError("引用类型不匹配 " + key)

    if kind == "role":
        _required(document, "mission")
        if not isinstance(document.get("command_sets", []), list):
            raise ValueError("command_sets 需要 ID 列表")
        for key in document.get("command_sets", []):
            require(key, "command_set")
        return
    field = {"workflow":"stages", "team":"members", "command_set":"commands"}[kind]
    items = document.get(field)
    if not isinstance(items, list) or not 1 <= len(items) <= (10 if kind == "command_set" else 64):
        raise ValueError("请检查条目数量 " + field)
    if kind in ("workflow","team"):
        _required(document, "goal")
    if document.get("default_team_id"):
        require(document["default_team_id"], "team")
    seen = set()
    for item in items:
        if kind == "team":
            _required(item, "role_id", "slot")
            require(item["role_id"], "role")
            if item["slot"] not in ("lead","worker","reviewer","specialist"):
                raise ValueError("未知团队岗位")
            continue
        _required(item, "id", "name", "prompt" if kind == "command_set" else "goal")
        _path(root, item["id"])
        if item["id"] in seen:
            raise ValueError("条目 ID 重复")
        seen.add(item["id"])
        if item.get("role_id"):
            require(item["role_id"], "role")
        if item.get("skill_ref") and item["skill_ref"] not in names():
            raise ValueError("技能未登记或未启用")


def save(root, document):
    validate(root, document)
    file = _path(root, document["id"])
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("x", encoding="utf8") as out:
        json.dump(document, out, ensure_ascii=False, indent=2)
    return file


def choices(doc):
    field={"workflow":"stages","command_set":"commands"}.get(doc["kind"])
    return [entry["name"] for entry in doc.get(field,[])] if field else []


def _assignments(root, team, prefix, stage=None):
    rows=[]
    for member in team["members"]:
        if stage is not None:
            ids=member.get("stage_ids",[])
            slots=stage.get("required_slots",[])
            if (ids and stage["id"] not in ids) or (not ids and slots and member["slot"] not in slots):
                continue
        role=read(root,prefix+member["role_id"])
        if role["kind"]!="role":
            raise ValueError("成员未引用角色")
        rows.append(" · ".join((_SLOTS[member["slot"]],role["name"],role["mission"])))
    return rows


def instructions(root, key, index=0, *, compact=False):
    """Expand one definition into an editable request, never execute its content."""
    from . import get_instructions
    doc=read(root,key)
    prefix=_PREFIX if key.startswith(_PREFIX) else ""
    validate(root,doc,builtin=bool(prefix))
    kind=doc["kind"]
    parts=[doc["name"]]
    if kind in {"workflow","command_set"} and not 0<=index<len(choices(doc)):
        raise ValueError("请选择有效的指令或阶段")
    if kind=="command_set":
        entry=doc["commands"][index]
        parts.extend((entry["name"],entry["prompt"]))
        if entry.get("skill_ref") and not compact:
            parts.append(get_instructions(entry["skill_ref"]))
    elif kind=="role":
        parts.append(doc["mission"])
        if doc.get("description"):
            parts.append(doc["description"])
    elif kind=="team":
        parts.extend((doc["goal"],*_assignments(root,doc,prefix)))
    else:
        stage=doc["stages"][index]
        parts.extend((doc["goal"],f"阶段 {index+1}/{len(doc['stages'])} · {stage['name']}",stage["goal"]))
        if stage.get("role_id"):
            parts.append(instructions(root,prefix+stage["role_id"],compact=compact))
        elif doc.get("default_team_id"):
            team=read(root,prefix+doc["default_team_id"])
            validate(root,team,builtin=bool(prefix))
            parts.extend(_assignments(root,team,prefix,stage))
        for field,title in (("input_types","输入"),("output_types","交付")):
            if stage.get(field):
                parts.append(title+" · "+"、".join(map(str,stage[field])))
        if stage.get("review_required"):
            parts.append("列出核验结果和未解决问题。")
        if stage.get("confirmation_required"):
            parts.append("执行前先交由用户确认。")
    if prefix:
        parts.append("仅拟定方案。不得自行执行脚本、外发文件、扣费或覆盖已有数据。")
    return "\n".join(parts)
