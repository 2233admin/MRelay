---
name: node-graph-editing
description: "梳理材质、世界环境、合成及几何节点连接。以目标节点树实际可用的端口为准。"
license: GPL-3.0-only
metadata:
  display_name: "节点编辑"
---

<!-- Tripo InfHeartOS src/studio/agent/bundled_skills/node-graph-editing/SKILL.md | MRelay 2026-12-14: localized interface and adapted workflow -->

# 节点编辑

梳理材质、世界环境、合成及几何节点连接。以目标节点树实际可用的端口为准。

只使用当前会话真实可用且获授权的工具。下文的上游工具名描述操作意图，缺少接口时给出 Blender 手工步骤。不要声称已执行未经核验的操作。

# Node Graph Editing

Read the graph first, then send one bounded batch of edits; verify visually afterwards.


## Workflow

1. Locate the target datablock: `get_objects_summary` / `get_object_detail_summary` give material slot names; `search_scene_entities` finds materials, node groups and images by name.
2. `get_node_graph` the tree. Note exact node names, socket indexes when names repeat (Math and Mix nodes have several inputs called `Value`/`A`/`B`), and which inputs are already linked.
4. `edit_node_graph` once. Read `applied` and `error`; when an error is reported, fix only that operation and resend the remaining ones.
5. Verify: `get_node_graph` again for structure, and `get_clean_view3d_as_image` in Material Preview / Rendered shading or a render thumbnail for appearance. Use `verify_scene_contract` for object-level acceptance criteria.


## Rules

- Never guess socket names: when the same name appears more than once, use the index shown by `get_node_graph`.
- Colors and vectors are lists, not strings. Colors use linear RGB in 0-1 plus optional alpha.
- Images must already exist in `bpy.data.images`; loading a file from disk is a separate step (`run_python` with `bpy.data.images.load`).
- Enabling `use_nodes` on a material / world / light happens automatically when editing; the result reports `use_nodes_enabled`.
- Every batch is one undo step; if the user dislikes the result, one Ctrl+Z reverts the whole batch.
- Fall back to `run_python` only for work these operations cannot express (node group interfaces, frames layout, drivers).
