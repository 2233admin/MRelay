---
name: create-team
description: "组织已登记角色，明确岗位、分工与协作方式。"
license: GPL-3.0-only
metadata:
  display_name: "创建团队"
---

<!-- Tripo InfHeartOS src/studio/agent/bundled_skills/create-team/SKILL.md | MRelay 2026-12-14: localized interface and adapted workflow -->

# 创建团队

组织已登记角色，明确岗位、分工与协作方式。

只使用当前会话真实可用且获授权的工具。下文的上游工具名描述操作意图，缺少接口时给出 Blender 手工步骤。不要声称已执行未经核验的操作。

## 编写规则


1. 采用用户已经指定的角色、岗位和协调方式。
3. 角色能力不足时先说明缺口，不能用不存在的角色 ID 填充。

## 组合规则

- `members` 只能引用注册表中已有角色，或与团队在同一预览中创建的角色。
- `slot` 使用 `lead`、`worker`、`reviewer` 或 `specialist`。
- `stage_ids` 为空表示可参与任意匹配阶段；填写时只负责指定阶段。
- 团队模板不保存任务状态、记忆、经验或具体角色实例 ID。


## MRelay 数据格式
仅输出一个 JSON 对象，ID 使用小写字母、数字和单连字符。kind 为 team，包含 id、name、goal、members。成员包含 role_id 和 slot，slot 限 lead、worker、reviewer 或 specialist。成员须已登记。 不生成脚本、不调用外部工具、不自动安装或开始制作。
