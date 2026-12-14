---
name: create-team
description: "把已保存的角色组织为团队，为每位成员指定岗位（lead、worker、reviewer 或 specialist）并写明目标。输出 team 的 JSON，由人工保存。"
license: GPL-3.0-only
metadata:
  display_name: "创建团队"
---

<!-- 改写自 Tripo InfHeartOS 同名技能（GPL-3.0-only）；MRelay M7b 按注册操作与 M7 接口约定重写。 -->

# 创建团队

## 何时使用
- 多个已保存的角色要按岗位协作完成同一目标。

## 编写规则
1. 采用用户已经指定的角色、岗位和协调方式。
2. `members` 只能引用已登记的角色，或与团队在同一份预览中一并给出的角色。
3. `slot` 只能取 lead、worker、reviewer、specialist。
4. 角色能力不足时先说明缺口，不用不存在的角色编号填充。
5. 团队定义不保存任务状态或具体执行记录。

## 输出
- 仅输出一个 JSON 对象，`kind` 为 team，包含 `id`、`name`、`goal`、`members`。成员含 `role_id` 与 `slot`。
- 由人工审阅后，通过 `skills.save_content` 保存。

## 边界
- 不生成脚本，不调用外部工具，不自动开始制作。
