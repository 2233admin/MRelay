---
name: create-workflow
description: "设计有先后顺序的制作阶段，每个阶段写清目标、输入输出，评审阶段标明需要核验的产物。输出 workflow 的 JSON，由人工保存。"
license: GPL-3.0-only
metadata:
  display_name: "创建工作流"
---

<!-- 改写自 Tripo InfHeartOS 同名技能（GPL-3.0-only）；MRelay M7b 按注册操作与 M7 接口约定重写。 -->

# 创建工作流

## 何时使用
- 制作需要分成有先后、有验收的阶段。

## 编写规则
1. 直接采用用户给出的目标、阶段和团队，不擅自增加阶段。
2. 每个阶段有唯一的小写连字符 `id`，写明 `goal`、输入类型和输出类型。
3. 需要审核的阶段设置 `review_required`，并写明可核验的产物，例如 `observe.scene` 或 `verify.*` 的结果。
4. `default_team_id` 只能引用已保存的团队，或同一份预览中的团队。
5. 创建工作流本身不修改场景。

## 输出
- 仅输出一个 JSON 对象，`kind` 为 workflow，包含 `id`、`name`、`goal`、`stages`。
- 由人工审阅后，通过 `skills.save_content` 保存。

## 边界
- 不生成脚本，不调用外部工具，不自动开始制作。
