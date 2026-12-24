---
name: create-agent-content
description: "根据目标选择角色、指令集、工作流或团队，并按对应格式生成可审阅的 JSON。"
license: GPL-3.0-only
metadata:
  display_name: "创建协作内容"
---

<!-- Tripo InfHeartOS src/studio/agent/bundled_skills/create-agent-content/SKILL.md | MRelay 2026-12-14: localized interface and adapted workflow -->

# 创建协作内容

根据目标选择角色、指令集、工作流或团队，并按对应格式生成可审阅的 JSON。

只使用当前会话真实可用且获授权的工具。下文的上游工具名描述操作意图，缺少接口时给出 Blender 手工步骤。不要声称已执行未经核验的操作。

按目标选取对应技能。长期职责使用 create-role，常用指令使用 create-command-set，分阶段计划使用 create-workflow，多角色分工使用 create-team。先检查所需引用是否已定义。

- kind 为 role，包含 id、name、mission。可增加 routing_tags 字符串列表与 command_sets 指令集 ID 列表。
- kind 为 command_set，包含 id、name、commands。每个指令包含 id、name、prompt，可用 skill_ref 引用已启用的技能。
- kind 为 workflow，包含 id、name、goal、stages。每阶段包含 id、name、goal，可附 role_id、input_types、output_types、review_required、confirmation_required。
- kind 为 team，包含 id、name、goal、members。成员包含 role_id 和 slot，slot 限 lead、worker、reviewer 或 specialist。成员须已登记。

一次输出一个 JSON 对象。由用户审阅后保存。
