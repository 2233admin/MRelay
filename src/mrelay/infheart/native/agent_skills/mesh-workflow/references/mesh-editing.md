---
name: mesh-editing
description: "按 LLM 建模管线的失败证据局部修复网格、修改器、变换、原点与法线，在可回退副本上复检。"
license: GPL-3.0-only
metadata:
  display_name: "网格编辑"
---

<!-- Tripo InfHeartOS src/studio/agent/bundled_skills/mesh-editing/SKILL.md | MRelay 2026-12-14: localized interface and adapted workflow -->

# 网格编辑

## 定位问题

读取 mesh-workflow 的交付清单、最近一次 pipeline_gate 的 routing.tasks 及操作历史。用 object 和 samples 定位异常区域，核对当前模式、修改器、父级、约束、动画、形态键及共享数据。求值后的编号可能与可编辑网格不同，先定位对应面或在独立求值副本上重查。

## 选择最小改动

- 拓扑失败时先辨别开放边界是否符合设计。对意外裂缝、重复面、退化面和布尔碎片分别处理。保留 UV 缝、锐边与材质界线。检查边环后再用 stitch_patch 修补四边开口。
- 超出预算时先找三角形贡献最大的部件，在副本上降低不可见细节、圆周分段或倒角密度。检查侧影和关节环线。保留参考原件。
- 变换或法线异常时先检查负缩放和父级。只在目标允许时烘焙变换。确认法线朝向，再做平滑和角法线调整。
- 材质、UV 或权重问题转到对应阶段，避免用重建网格掩盖关联数据缺失。

## 执行与复查

从 mrelay_model_step 或 MRelay 的 model.list_steps 列出的工具中选择操作，参考 mesh-workflow 的 references/modeling-tools.md。静态网格操作通常要求物体模式，edit_align 要求编辑模式。切换模式前保留选区与活动对象。只按授权改动，避免合并仍需独立活动的对象。

每次只改一个可逆单元。核对工具返回和改动前后的对象范围、三角形、边界及受影响通道。若失败，恢复到上次可用状态再更换办法。不要假定整批操作能一次撤销。变更拓扑后废弃旧编号，重查 UV、材质和蒙皮，最后以原条件重跑 pipeline_gate。