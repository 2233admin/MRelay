# SPDX-License-Identifier: GPL-3.0-only
# Adapted from Tripo InfHeartOS src/studio/agent/mcp/runtime_env.py
# MRelay 2026-12-14: local stdio subset, no runtime installers or mirror checks.
STARTUP_TOTAL_TIMEOUT = 30.0
_PACKAGE_RUNNER_FAMILIES = {
    "uvx": "uv",
    "uv": "uv",
    "npx": "node",
    "npm": "node",
    "node": "node",
}
RUNTIME_FAMILIES: dict[str, tuple[str, ...]] = {
    "uv": ("uvx", "uv"),
    "node": ("npx", "node", "npm"),
}
_FAMILY_SETTING_KEY = {"uv": "uv_executable", "node": "node_executable"}


def command_basename(command: str) -> str:
    """去掉目录与 Windows 扩展名后的命令名; 配置里可能写着任意平台的绝对路径。"""
    name = str(command).strip().replace("\\", "/").rsplit("/", 1)[-1].lower()
    for suffix in (".exe", ".cmd", ".bat"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def package_runner_family(command: str) -> str:
    """``uvx`` / ``uv`` 返回 ``uv``, ``npx`` / ``npm`` / ``node`` 返回 ``node``, 其它返回空串。"""
    return _PACKAGE_RUNNER_FAMILIES.get(command_basename(command), "")
