---
name: create-command-set
description: "整理可复用的动作指令，每个指令含名称与提示词，可选绑定技能，共 1 至 10 条。输出 command_set 的 JSON，由人工通过 skills.save_content 保存。"
license: GPL-3.0-only
metadata:
  display_name: "创建指令集"
---

<!-- 改写自 Tripo InfHeartOS 同名技能（GPL-3.0-only）；MRelay M7b 按注册操作与 M7 接口约定重写。 -->

# 创建指令集

## 何时使用
- 同一类制作步骤要反复使用，希望整理成几条指令。
- 只需要一段常用提示词时，用卡牌更简单。

## 编写规则
1. 采用用户已有的领域、动作和数量要求，不擅自增减。
2. 每条指令只完成一个清晰动作，覆盖准备、执行、检查和交付，不堆叠同义内容。
3. `prompt` 写明目标、范围、边界和验证要求。
4. 只有确实需要完整专业流程时才填写 `skill_ref`，且该技能须已登记。
5. 指令 `id` 使用小写连字符，集合最多 10 项。

## 输出
- 仅输出一个 JSON 对象，`kind` 为 command_set，包含 `id`、`name`、`commands`。
- 由人工审阅后，通过 `skills.save_content` 保存。

## 边界
- 不生成脚本，不调用外部工具，不自动开始制作。
