# MRelay 协作内容库

SPDX-License-Identifier: GPL-3.0-only

本目录根据用户提供的 Tripo / InfHeartOS.zip 内以下 JSON 内容改编。MRelay 于 2026-12-14 重写中文职责与工作指令，调整标识及引用。保留原作者权利，许可证见发行包。

| 原目录（相对 `InfHeartOS/src/studio/agent/`） | 本目录 | 内容 |
| --- | --- | --- |
| `bundled_roles/` | `roles/` | 11 个角色 |
| `bundled_command_sets/` | `command_sets/` | 12 个指令集，共 67 条 |
| `bundled_teams/` | `teams/` | 4 个团队 |
| `bundled_workflows/` | `workflows/` | 4 个工作流，共 22 个阶段 |

标识调整包括 `scene-genesis-production` → `scene-pipeline`、`scene-genesis-crew` → `scene-production-crew`、`scene-genesis` → `scene-design`、`role-team-smoke` → `production-review`、`generate-tripo-assets` → `prepare-model-assets`、`load-tripo-assets` → `load-model-assets`、`tripo-assets` → `model-assets`。

内容库保留角色、团队成员、阶段分工与指令的关联，去除原有角色肖像、品牌文案及固定案例。MRelay 将选中内容整理为可编辑文本，使用者决定是否发送或规划。另可主动为内置团队或阶段准备本地制作队列，逐项确认后执行已绑定的 Blender 工具。定义本身不会启动外部工具、加载脚本或授予权限。内置条目以 `builtin/` 区分同名项目条目。
