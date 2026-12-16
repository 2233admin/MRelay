---
name: scene-replication
description: "根据获准使用的参考素材拆分主体和空间关系，在独立场景中组合可编辑的几何与光照。"
license: GPL-3.0-only
metadata:
  display_name: "场景参考重建"
---

<!-- Tripo InfHeartOS src/studio/agent/bundled_skills/scene-replication/SKILL.md | MRelay 2026-12-14: localized interface and adapted workflow -->

# 场景参考重建

根据获准使用的参考素材拆分主体和空间关系，在独立场景中组合可编辑的几何与光照。

只使用当前会话真实可用且获授权的工具。下文的上游工具名描述操作意图，缺少接口时给出 Blender 手工步骤。不要声称已执行未经核验的操作。

## 参考拆分

   - Identify the moment, subject, setting, era, camera angle, lens feel, lighting, color language, depth layers, and must-match relationships.
   - If a user reference already exists, use it as the visual target; do not generate a replacement image without a reason.
   - Record unresolved geometry, scale, and occlusion assumptions.

按前中后景建立资产清单，记录单位、比例、遮挡、相机、灯光和素材来源。仅使用本人创作或已获授权的参考素材。在独立集合中搭建几何，优先沿用项目已有资产。用同机位预览比较比例、轮廓和光影。



- 优先复用项目资产、可编辑的 Blender 几何和可用的本地生成服务。只有用户明确选择外部服务并批准上传时，才可提交指定素材。外部服务不可用时保留本地制作结果。
- Never bypass image or model generation permission gates, upload approval, budget limits, or file overwrite confirmation.
- Do not use a preview image as a substitute for a successful 3D model output.
- Do not delete or overwrite the user's scene. Build in an isolated root collection and keep source assets editable.
- If a crop is ambiguous, ask for one focused decision or record the ambiguity; do not invent hidden geometry as fact.
