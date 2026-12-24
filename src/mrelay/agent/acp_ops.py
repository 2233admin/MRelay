# SPDX-License-Identifier: GPL-3.0-only
# Probe flow ported from InfHeartOS src/studio/agent/acp/host.py (initialize, session/new, close).
"""External ACP agents: preset status (read-only) and a human-triggered probe of advertised options.

The probe starts the agent only through core.procenv, with a registered absolute path."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from ..core import procenv
from ..core.ops import REGISTRY, Operation, Param, Result
from . import acp_client, acp_options, acp_profiles
from . import runtime as runtime_mod

PROBE_TIMEOUT = 60.0
MAX_CHOICES = 100


def probe_agent(policy: procenv.Policy, program: str, args: Sequence[str], cwd: Path) -> list[dict]:
    """Start the agent, open one session and read its select options, then close both."""
    connection = acp_client.ACPConnection.spawn(policy, [program, *args], cwd=cwd)
    session_id = ""
    try:
        connection.initialize(timeout=PROBE_TIMEOUT)
        session = connection.request(
            "session/new", {"cwd": str(cwd), "mcpServers": []}, timeout=PROBE_TIMEOUT
        )
        session_id = str(session.get("sessionId") or "")
        return [
            {
                "id": option.id,
                "name": option.name,
                "category": option.category,
                "current": option.current,
                "choices": [{"value": value, "name": name} for value, name in option.choices[:MAX_CHOICES]],
            }
            for option in acp_options.select_options(session)
        ]
    finally:
        connection.close(session_id)


def _presets(ctx, v):
    registered = runtime_mod.current().processes.programs
    rows = [acp_profiles.status(preset, registered) for preset in acp_profiles.PRESETS]
    summary = "；".join(f"{row['name']}：{row['reason']}" for row in rows)
    return Result(True, summary, {"presets": rows})


def _probe(ctx, v):
    rt = runtime_mod.current()
    preset = acp_profiles.by_key(v["preset"])
    program = acp_profiles.locate(preset)
    if not program:
        return Result(False, f"本机未找到 {preset.name}")
    options = probe_agent(rt.processes, program, preset.args, rt.project_root)
    return Result(True, f"{preset.name} 宣告 {len(options)} 组选项", {"options": options})


REGISTRY.add(
    Operation(
        id="acp.presets",
        label="外部代理预设",
        description="列出六个外部 ACP 代理预设在本机的安装与登记状态，不启动代理，不检查登录",
        params=(),
        run=_presets,
        undo=False,
        agent=True,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="acp.probe",
        label="检查外部代理选项",
        description="人工触发：启动已登记的外部代理，读取其宣告的模型与选项后关闭",
        params=(
            Param(
                "preset",
                "enum",
                "代理预设",
                required=True,
                choices=tuple(p.key for p in acp_profiles.PRESETS),
            ),
        ),
        run=_probe,
        undo=False,
        agent=False,
        effect="readonly",
    )
)
