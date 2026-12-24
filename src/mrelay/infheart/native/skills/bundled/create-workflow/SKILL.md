---
name: create-workflow
description: "设计有顺序、输入输出和审核条件的制作阶段。"
license: GPL-3.0-only
metadata:
  display_name: "创建工作流"
---

<!-- Tripo InfHeartOS src/studio/agent/bundled_skills/create-workflow/SKILL.md | MRelay 2026-12-14: localized interface and adapted workflow -->

# 创建工作流

设计有顺序、输入输出和审核条件的制作阶段。

只使用当前会话真实可用且获授权的工具。下文的上游工具名描述操作意图，缺少接口时给出 Blender 手工步骤。不要声称已执行未经核验的操作。

## 编写规则


1. 直接采用用户已经给出的目标、阶段和团队。
3. 创建工作流不执行场景修改。

## 计划规则

- 每个阶段有唯一小写连字符 ID、明确 `goal`、输入类型和输出类型。
- `required_tags` 是硬匹配条件；`preferred_tags` 只影响排序。
- `required_slots` 使用 `lead`、`worker`、`reviewer` 或 `specialist`。
- 用户一次挂载并选择自动执行后，不为每个普通阶段重复确认。工具自身的删除、覆盖、发布、付费和外部传输审批仍然有效。
- 评审阶段设置 `review_required=true`，并要求可核验产物或报告。
- `default_team_id` 只能引用已有团队，或与工作流在同一预览中创建的团队。


## MRelay 数据格式
仅输出一个 JSON 对象，ID 使用小写字母、数字和单连字符。kind 为 workflow，包含 id、name、goal、stages。每阶段包含 id、name、goal，可附 role_id、input_types、output_types、review_required、confirmation_required。 不生成脚本、不调用外部工具、不自动安装或开始制作。
