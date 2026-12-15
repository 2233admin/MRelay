"""One registry of operations shared by the UI, the Agent and MCP."""

from __future__ import annotations

import math
import re
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from . import audit

Kind = Literal["int", "float", "bool", "str", "enum", "path"]
Actor = Literal["human", "agent", "mcp", "schedule"]
_ID = re.compile(r"[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*")
_PY = {"int": int, "float": (int, float), "bool": bool, "str": str, "path": str}


@dataclass(frozen=True)
class Param:
    name: str
    kind: Kind
    label: str
    default: Any = None
    min: float | None = None
    max: float | None = None
    choices: tuple[str, ...] = ()
    required: bool = False
    subtype: str = ""

    def validate(self, value: Any) -> Any:
        if self.kind == "enum":
            if value not in self.choices:
                raise ValueError(f"{self.name}: must be one of {self.choices}")
            return value
        if self.kind in ("int", "float") and isinstance(value, bool):
            raise ValueError(f"{self.name}: expected {self.kind}")
        if not isinstance(value, _PY[self.kind]):
            raise ValueError(f"{self.name}: expected {self.kind}")
        if self.kind == "float":
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"{self.name}: expected a finite float")
        if self.min is not None and value < self.min:
            raise ValueError(f"{self.name}: below {self.min}")
        if self.max is not None and value > self.max:
            raise ValueError(f"{self.name}: above {self.max}")
        return value

    def schema(self) -> dict:
        kinds = {
            "int": "integer",
            "float": "number",
            "bool": "boolean",
            "str": "string",
            "path": "string",
            "enum": "string",
        }
        out: dict[str, Any] = {"type": kinds[self.kind], "description": self.label}
        if self.choices:
            out["enum"] = list(self.choices)
        if self.min is not None:
            out["minimum"] = self.min
        if self.max is not None:
            out["maximum"] = self.max
        if self.default is not None:
            out["default"] = self.default
        return out


@dataclass
class Result:
    ok: bool
    message: str = ""
    outputs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Operation:
    id: str
    label: str
    description: str
    run: Callable[[Any, dict[str, Any]], Result]
    params: tuple[Param, ...] = ()
    undo: bool = True
    agent: bool = True
    scheduled: bool = False

    def __post_init__(self):
        if not _ID.fullmatch(self.id):
            raise ValueError(f"operation id must look like 'module.action': {self.id}")
        names = [p.name for p in self.params]
        if len(names) != len(set(names)):
            raise ValueError(f"{self.id}: duplicate parameter names")

    def validate(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        known = {p.name: p for p in self.params}
        unknown = set(raw) - set(known)
        if unknown:
            raise ValueError(f"{self.id}: unknown parameters {sorted(unknown)}")
        values = {}
        for p in self.params:
            if p.name in raw:
                values[p.name] = p.validate(raw[p.name])
            elif p.required:
                raise ValueError(f"{self.id}: missing {p.name}")
            elif p.default is not None:
                values[p.name] = p.default
        return values

    def tool_schema(self) -> dict:
        return {
            "name": self.id,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": {p.name: p.schema() for p in self.params},
                "required": [p.name for p in self.params if p.required],
                "additionalProperties": False,
            },
        }


def inside(path: str | Path, root: Path) -> Path:
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise PermissionError(f"{resolved} is outside the project folder")
    return resolved


def confine(op: Operation, values: Mapping[str, Any], root: Path | None) -> None:
    """Non-human actors may only touch paths inside the project folder."""
    paths = [values[p.name] for p in op.params if p.kind == "path" and values.get(p.name)]
    if paths and root is None:
        raise PermissionError(f"{op.id}: path parameters need a project folder")
    for value in paths:
        inside(value, root)


Observer = Callable[[Operation, Actor, dict[str, Any], Result], None]


class Registry:
    def __init__(self):
        self._ops: dict[str, Operation] = {}
        self._observers: list[Observer] = []

    def add(self, op: Operation) -> Operation:
        if op.id in self._ops:
            raise ValueError(f"duplicate operation {op.id}")
        self._ops[op.id] = op
        return op

    def get(self, ident: str) -> Operation:
        return self._ops[ident]

    def add_observer(self, callback: Observer) -> None:
        """Called after every invoke that reached an operation; an exception in one never breaks invoke."""
        if callback not in self._observers:
            self._observers.append(callback)

    def remove_observer(self, callback: Observer) -> None:
        if callback in self._observers:
            self._observers.remove(callback)

    def all(self) -> list[Operation]:
        return sorted(self._ops.values(), key=lambda op: op.id)

    def tool_schemas(self) -> list[dict]:
        return [op.tool_schema() for op in self.all() if op.agent]

    def invoke(
        self,
        ident: str,
        raw: Mapping[str, Any],
        context: Any,
        *,
        actor: Actor,
        log_path: Path | None = None,
        project_root: Path | None = None,
    ) -> Result:
        record: dict[str, Any] = {"op": ident, "actor": actor}
        op: Operation | None = None
        values: dict[str, Any] = {}
        try:
            op = self.get(ident)
            if actor != "human" and not (op.agent or (actor == "schedule" and op.scheduled)):
                raise PermissionError(f"{ident} is not available to {actor}")
            values = op.validate(raw)
            record["params"] = values
            if actor != "human":
                confine(op, values, project_root)
            result = op.run(context, values)
        except Exception as error:
            result = Result(False, f"{type(error).__name__}: {error}")
            record["trace"] = traceback.format_exc(limit=3)
        if op is not None:
            self._notify(op, actor, values, result, record)
        record.update(ok=result.ok, message=result.message, outputs=result.outputs)
        audit.append(log_path, record)
        return result

    def _notify(
        self, op: Operation, actor: Actor, values: dict[str, Any], result: Result, record: dict
    ) -> None:
        for callback in list(self._observers):
            try:
                callback(op, actor, values, result)
            except Exception as error:
                record["observer_error"] = f"{type(error).__name__}: {error}"


REGISTRY = Registry()
