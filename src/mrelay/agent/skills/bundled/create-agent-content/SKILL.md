---
name: create-agent-content
description: "按目标选择角色、指令集、工作流或团队之一，生成一份可审阅的 JSON 定义。本技能只生成定义，保存由人工通过 skills.save_content 完成。"
license: GPL-3.0-only
metadata:
  display_name: "创建协作内容"
---

<!-- 改写自 Tripo InfHeartOS 同名技能（GPL-3.0-only）；MRelay M7b 按注册操作与 M7 接口约定重写。 -->

# 创建协作内容

## 何时使用
- 用户想沉淀可复用的角色、指令、流程或团队。

## 选择类型
- 长期职责：role，参见 create-role。
- 常用指令组合：command_set，参见 create-command-set。
- 有先后阶段的制作流程：workflow，参见 create-workflow。
- 多个角色的分工：team，参见 create-team。

## 输出要求
- 一次只输出一个 JSON 对象，包含 `kind`、`id`、`name`。
- `id` 使用小写字母、数字和单连字符，最长 64 位。单份定义不超过 64 KiB。
- role 含 `mission`，可选 `routing_tags` 与 `command_sets`。
- command_set 含 `commands`（1 至 10 项），每项含 `id`、`name`、`prompt`，可选 `skill_ref`。
- workflow 含 `goal` 与有序的 `stages`，每阶段含 `id`、`name`、`goal`，可选 `default_team_id`。
- team 含 `goal` 与 `members`，成员用 `role_id` 与 `slot` 指定岗位（lead、worker、reviewer、specialist）。

## 验收与保存
- 引用的角色、指令集、团队须已保存，或在同一份预览中一并给出。
- 用户审阅后，由人工在面板的技能区通过 `skills.save_content`（`skill`，`document_json`）保存。

## 边界
- 不生成脚本，不调用外部工具，不开始制作。
