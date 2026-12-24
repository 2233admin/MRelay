---
name: create-role
description: "定义长期职责、角色匹配标签和行为边界。"
license: GPL-3.0-only
metadata:
  display_name: "创建角色"
---

<!-- Tripo InfHeartOS src/studio/agent/bundled_skills/create-role/SKILL.md | MRelay 2026-12-14: localized interface and adapted workflow -->

# 创建角色

定义长期职责、角色匹配标签和行为边界。

只使用当前会话真实可用且获授权的工具。下文的上游工具名描述操作意图，缺少接口时给出 Blender 手工步骤。不要声称已执行未经核验的操作。

## 编写规则


2. 只在答案会实质改变角色时，每轮询问一个编号选择。优先确认：主要职责、主动程度、风险容忍、验证强度。
3. 不把记忆或经验写入角色定义。它们属于角色实例状态，由任务执行后产生。
4. ID 使用小写连字符格式。

## 生成规则

- `mission` 只描述长期职责，不包含当前任务。
- 英文基础 `name` 与 `translations.zh_HANS.name` 都必须包含头衔和名称；技术 ID 只保留职责，不包含角色名称。
- `behavior` 使用 0 到 1 的数值设置 `initiative`、`planning`、`creativity`、`risk_tolerance`、`verification` 和 `communication`。
- `routing_tags` 表示角色能做什么；`stage_tags` 表示适合哪些阶段。
- `team_slots` 从 `lead`、`worker`、`reviewer`、`specialist` 中选择。
- `command_sets` 和 `command_slots` 只能引用注册表中已有内容，或与角色在同一预览中创建的指令集。
- 不通过提示词扩大工具权限，也不取消删除、覆盖、发布或付费操作的确认边界。


## MRelay 数据格式
仅输出一个 JSON 对象，ID 使用小写字母、数字和单连字符。kind 为 role，包含 id、name、mission。可增加 routing_tags 字符串列表与 command_sets 指令集 ID 列表。 不生成脚本、不调用外部工具、不自动安装或开始制作。
