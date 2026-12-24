---
name: scene-health-check
description: "核对场景和 LLM 管线交付网格，检查预算、拓扑、UV、材质和蒙皮，按对象和失败阶段报告修复证据。"
license: GPL-3.0-only
metadata:
  display_name: "场景体检"
---

<!-- Tripo InfHeartOS src/studio/agent/bundled_skills/scene-health-check/SKILL.md | MRelay 2026-12-14: localized interface and adapted workflow -->

# 场景体检

默认只读。先确定对象清单、单位、目标用途、输出格式和当前帧。检查整个场景时优先读取「几何与 Agent 协作」导出的场景报告，详见 references/checklist.md。另查摄像机、灯光、时间范围、渲染配置、缺失贴图和路径。不要把有意隐藏的辅助物、共享数据或非均匀缩放直接判为错误。

## 交付网格门禁

沿用 mesh-workflow 的 contract，不用临时选区取代交付清单。在物体模式读取当前帧求值网格。直接通过 Python 修改几何或 UV 的执行者应先调用 mesh.update()。Studio 优先调用只读工具 mrelay_pipeline_gate，按下方关键字传参。工具不可用且获授权时才用 mp.step。替换对象和必检项。

~~~python
import bpy
from MRelay.automation import modeling_plan as mp
report = mp.step(bpy.context, "pipeline_gate", names=["Body"],
                 limit_exclusive=12000, closed=True, require_uv=True,
                 require_materials=True)
print(report["triangles"], report["asset_observations"])
print(report["issues"], report["routing"])
~~~

- limit_exclusive 为 1 至 12000 的整数。全部交付网格合计恰好达到上限也失败。require_connected 逐个网格查连通性，不能用它证明各部件装配正确。
- require_uv 检查渲染 UV 缺失、非有限值和退化三角形。另查重叠、拉伸和纹素密度。require_materials 通过后仍需核对纹理和实际着色。
- require_rig 检查可用于视口和渲染的骨架修改器与变形骨。require_weights 同时要求骨架和顶点组，检查未绑定、权重归一和 max_influences。角色另测极端姿态、穿插、表情、物理和动态阴影。
- VRM 等交付另查格式版本、骨骼映射、MToon、ORM、法线和描边，按实际要求重载文件并检查。未执行的项目保持未验证。

## 报告和处理

列出范围、指标、阻塞项、警告、修复和复测差异。保留 routing.tasks 中的阶段、对象名、错误码和样本。仅在有修复授权时按 mesh-editing 处理，先保留副本。禁止无授权删除数据、清理孤立项、改写单位或覆盖文件。修复后沿用原条件复查。