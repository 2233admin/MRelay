"""Map ACP form elicitation to the same question card used by Genesis."""
from __future__ import annotations

from collections.abc import Callable
import json
import math
import time
from typing import TYPE_CHECKING
from uuid import uuid4

from ..transcript import QuestionBlock

if TYPE_CHECKING:
    from ..sessions import Session


def form_block(params: dict) -> QuestionBlock | None:
    schema = params.get("requestedSchema") or {}
    if not isinstance(schema, dict):
        return None
    fields = schema.get("properties") or {}
    if params.get("mode") != "form" or schema.get("type") != "object" or not isinstance(fields, dict):
        return None
    required = schema.get("required") or []
    if not isinstance(required, list) or any(not isinstance(key, str) or key not in fields for key in required):
        return None
    companions: dict[str, str] = {}
    for key, field in fields.items():
        if not isinstance(field, dict):
            return None
        codex = (field.get("_meta") or {}).get("codex") or {}
        if codex.get("isSecret") or field.get("format") == "password":
            return None
        if codex.get("role") == "user_note" and codex.get("questionId") in fields:
            companions[codex["questionId"]] = key
        elif key.endswith("_custom") and key[:-7] in fields and key not in required:
            companions[key[:-7]] = key
    questions = []
    for key, field in fields.items():
        if key in companions.values():
            continue
        kind = field.get("type")
        if kind not in {"boolean", "string", "number", "integer", "array"}:
            return None
        item = field.get("items", {}) if kind == "array" else field
        if not isinstance(item, dict):
            return None
        variants = item.get("oneOf") or item.get("anyOf") or ()
        options = [{"id": str(choice["const"]), "label": str(choice.get("title") or choice["const"]),
                    "description": str(choice.get("description") or "")}
                   for choice in variants if isinstance(choice, dict) and "const" in choice]
        if not options and item.get("enum"):
            names = item.get("enumNames") or ()
            options = [{"id": str(value), "label": str(names[i] if i < len(names) else value)}
                       for i, value in enumerate(item["enum"])]
        if kind == "boolean":
            options = [{"id": "true", "label": "Yes", "translate_label": True},
                       {"id": "false", "label": "No", "translate_label": True}]
        if kind == "array" and not options:
            return None
        companion = companions.get(key, "")
        if companion and (fields[companion].get("_meta") or {}).get("codex"):
            options = [choice for choice in options if choice["id"] != "None of the above"]
        # OpenCode puts its short header in title and the actual question in description.
        # Codex puts the full question in title and identifies its alternative field in metadata.
        opencode_choice = bool(companion and companion == key + "_custom" and options)
        title = field.get("title") or params.get("message") or key
        description = field.get("description")
        if description and description != title and "codex" not in (field.get("_meta") or {}):
            title = description if opencode_choice else f"{title}\n{description}"
        questions.append({"id": key, "question": str(title), "options": options,
                          "multiple": kind == "array", "optional": key not in required and not opencode_choice,
                          "allow_custom": not options or bool(companion), "custom_field": companion})
    if not questions:
        return None
    return QuestionBlock(call_id="acp-form-" + uuid4().hex, arguments=json.dumps(schema, ensure_ascii=False),
                         questions=questions)


def resolve_form(session: Session, call_id: str, answers: list[dict],
                 normalize: Callable[[list[dict], list[dict]], list[dict]], *, skipped: bool,
                 cancelled: bool) -> tuple[bool, str]:
    with session.transcript.lock:
        block = session.pending_question()
        if not isinstance(block, QuestionBlock) or block.call_id != call_id:
            return False, "Question has already been resolved"
        result: dict = {"action": "cancel" if cancelled else "decline"}
        normalized = []
        if not skipped:
            fields = json.loads(block.arguments)["properties"]
            supplied = {a.get("question_id"): a for a in answers if isinstance(a, dict)
                        and (a.get("selected_option_ids") or a.get("custom"))}
            content: dict = {}
            try:
                for question in block.questions:
                    key = question["id"]
                    if key not in supplied and question["optional"]:
                        continue
                    answer, = normalize([question], [supplied[key]] if key in supplied else [])
                    custom = answer["custom"]
                    selected = answer["selected_option_ids"]
                    field = fields[key]
                    kind = field["type"]
                    if custom and not question["allow_custom"]:
                        raise ValueError("Choose one of the offered answers")
                    companion = question["custom_field"]
                    if custom and companion:
                        content[companion] = custom
                        if (fields[companion].get("_meta") or {}).get("codex"):
                            content[key] = "None of the above"
                    elif kind == "array":
                        if not field.get("minItems", 0) <= len(selected) <= field.get("maxItems", len(selected)):
                            raise ValueError("Check the number of selected answers")
                        content[key] = selected
                    elif kind == "boolean":
                        content[key] = selected[0] == "true"
                    elif kind in ("integer", "number"):
                        try:
                            number = int(custom) if kind == "integer" else float(custom)
                        except ValueError:
                            return False, "Enter a number in the requested range"
                        if not math.isfinite(number) or not field.get("minimum", number) <= number <= field.get("maximum", number):
                            raise ValueError("Enter a number in the requested range")
                        content[key] = number
                    else:
                        value = custom or selected[0]
                        if not field.get("minLength", 0) <= len(value) <= field.get("maxLength", len(value)):
                            raise ValueError("Check the length of your answer")
                        content[key] = value
                    normalized.append(answer)
            except (ValueError, OverflowError) as exc:
                return False, str(exc)
            result = {"action": "accept", "content": content}
        block.answers = normalized
        block.result = json.dumps(result, ensure_ascii=False)
        block.finished_at = time.time()
        block.status = "cancelled" if cancelled else "skipped" if skipped else "answered"
        session.mark_updated()
        session.transcript.touch()
    return True, ""
