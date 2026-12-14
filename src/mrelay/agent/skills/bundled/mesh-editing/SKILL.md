---
name: mesh-editing
description: "规划修改器、变换、原点与法线处理。优先使用可编辑副本和已允许的修改器操作。"
license: GPL-3.0-only
metadata:
  display_name: "网格编辑"
---

<!-- Tripo InfHeartOS src/studio/agent/bundled_skills/mesh-editing/SKILL.md | MRelay 2026-12-14: localized interface and adapted workflow -->

# 网格编辑

规划修改器、变换、原点与法线处理。优先使用可编辑副本和已允许的修改器操作。

只使用当前会话真实可用且获授权的工具。下文的上游工具名描述操作意图，缺少接口时给出 Blender 手工步骤。不要声称已执行未经核验的操作。

# Mesh Editing

Inspect the object first, then send one bounded batch; every batch is one undo step.


## Workflow

1. `get_object_detail_summary` for the target: type, mode, modifiers, animation, constraints, vertex count.
3. `edit_mesh_objects` once; read `applied` and `error`, fix only the failing operation and resend the rest.
4. Verify with `get_object_detail_summary` (counts, remaining modifiers) and `get_clean_view3d_as_image`; use `verify_scene_contract` for acceptance criteria.

## Rules

- Objects must be in Object mode and inside the current view layer; leave Edit mode first (`run_python` `bpy.ops.object.mode_set`) and say so.
- Booleans, mirrors, arrays, decimation: add the modifier with `apply_scene_changes` (`add_modifier`), then `apply_modifier` here. Do not rebuild geometry by hand.
- Joining keeps the target's data-block; other objects disappear. Ask before joining objects the user may still need separately.
- One Ctrl+Z reverts the whole batch; mention that when reporting destructive results.
- Anything not listed (edit-mode selections, UV work, sculpt) remains `run_python` territory - state that explicitly.
