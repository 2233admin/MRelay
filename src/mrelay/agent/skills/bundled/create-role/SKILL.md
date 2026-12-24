---
name: create-role
description: "定义角色的长期职责与匹配标签，输出 role 的 JSON。职责只写长期范围，不写当前任务。"
license: GPL-3.0-only
metadata:
  display_name: "创建角色"
---

<!-- 改写自 Tripo InfHeartOS 同名技能（GPL-3.0-only）；MRelay M7b 按注册操作与 M7 接口约定重写。 -->

# 创建角色

## 何时使用
- 用户想为某类长期工作定义一个固定的角色。

## 编写规则
1. 只问会实质改变定义的问题，每轮最多一个。优先确认：主要职责、需要的验证强度、可以接受的风险。
2. `mission` 只描述长期职责，不包含当前任务。
3. 不把记忆、经验或历史结果写进定义。它们属于任务执行后的记录。
4. `routing_tags` 表示角色能做什么；`command_sets` 只能引用已登记的指令集。
5. `id` 使用小写连字符。

## 输出
- 仅输出一个 JSON 对象，`kind` 为 role，包含 `id`、`name`、`mission`，可选 `routing_tags` 与 `command_sets`。
- 由人工审阅后，通过 `skills.save_content` 保存。

## 边界
- 不通过提示词扩大工具权限。删除、覆盖、发布和付费操作仍需人工确认。
