---
name: ai-studio-asset-loader
description: "按 MRelay 项目任务 ID 核对结果和来源，选择正确的素材导入方式。"
license: GPL-3.0-only
metadata:
  display_name: "资产入库与导回"
---

<!-- Tripo InfHeartOS src/studio/agent/bundled_skills/ai-studio-asset-loader/SKILL.md | MRelay 2026-12-14: localized interface and adapted workflow -->

# 资产入库与导回

按 MRelay 项目任务 ID 核对结果和来源，选择正确的素材导入方式。

只使用当前会话真实可用且获授权的工具。下文的上游工具名描述操作意图，缺少接口时给出 Blender 手工步骤。不要声称已执行未经核验的操作。

在场景与资产中按任务 ID 查找项目记录，核对状态、格式、来源和结果路径。图像、视频可转入参考画板；网格选择导入当前场景或新场景。已导入的对象先核对来源，避免重复。



逐项报告，其他编号继续加载：

- `not_found`：编号不在当前项目历史中。
- `not_ready`：任务未完成且没有输出。
- `file_missing`：历史存在，但本地结果文件已被清理或未随 `.blend` 一起提供。
- `unsupported_type`：音频、文本或未知类型，本 Skill 不自动放入场景。
- `import_failed`：原生导入函数返回空值或抛出异常。
- `ambiguous_existing_model`：存在疑似旧模型，但证据不足以自动关联。

不要把失败项伪装成成功，也不要使用预览图替代视频或模型主输出。
