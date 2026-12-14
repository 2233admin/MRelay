---
name: create-command-set
description: "整理可复用的动作指令并附带可选的技能引用。"
license: GPL-3.0-only
metadata:
  display_name: "创建指令集"
---

<!-- Tripo InfHeartOS src/studio/agent/bundled_skills/create-command-set/SKILL.md | MRelay 2026-12-14: localized interface and adapted workflow -->

# 创建指令集

整理可复用的动作指令并附带可选的技能引用。

只使用当前会话真实可用且获授权的工具。下文的上游工具名描述操作意图，缺少接口时给出 Blender 手工步骤。不要声称已执行未经核验的操作。

## 编写规则


1. 采用用户已有的领域、动作和数量要求。
3. 不询问能从上下文可靠推断的内容。

## 设计规则

- 每条指令只完成一个清晰动作，覆盖准备、执行、检查和交付，而不是堆叠同义按钮。
- `prompt` 写明目标、范围、安全边界和验证要求。
- 仅在确实需要完整专业流程时填写 `skill_ref`；引用前确认该 Agent Skill 已注册。
- 指令 ID 使用小写连字符格式，集合最多 10 项。


## MRelay 数据格式
仅输出一个 JSON 对象，ID 使用小写字母、数字和单连字符。kind 为 command_set，包含 id、name、commands。每个指令包含 id、name、prompt，可用 skill_ref 引用已启用的技能。 不生成脚本、不调用外部工具、不自动安装或开始制作。
