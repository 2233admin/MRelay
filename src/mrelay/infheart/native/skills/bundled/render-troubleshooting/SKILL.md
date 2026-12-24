---
name: render-troubleshooting
description: "区分相机、灯光、材质、可见性和渲染器问题，逐项核实。"
license: GPL-3.0-only
metadata:
  display_name: "渲染排错"
---

<!-- Tripo InfHeartOS src/studio/agent/bundled_skills/render-troubleshooting/SKILL.md | MRelay 2026-12-14: localized interface and adapted workflow -->

# 渲染排错

区分相机、灯光、材质、可见性和渲染器问题，逐项核实。

只使用当前会话真实可用且获授权的工具。下文的上游工具名描述操作意图，缺少接口时给出 Blender 手工步骤。不要声称已执行未经核验的操作。

配套资料：references/diagnostic-playbook.md。

# Render Troubleshooting

Diagnose before tuning. Change one cause category at a time and preserve the user's intended look.

## Workflow

1. Capture the symptom:
   - Record the render engine, Blender version when available, frame, camera, resolution, device, output format, and exact error text.
   - Distinguish render failure, incorrect image, excessive time, and excessive memory.
   - Compare viewport, rendered viewport, and final render only when the distinction matters.
2. Inspect state:
   - Check active camera, scene and view layer, object and collection render visibility, lights, world, compositor, sequencer, render border, output path, and color management.
   - Verify external images, volumes, libraries, caches, and linked assets are available.
3. Reduce cost, not meaning:
   - Reproduce at lower resolution and samples while keeping the same engine, camera, view layer, material path, and relevant effects.
   - Do not switch engines or rebuild materials merely to make the symptom disappear.
4. Follow the matching branch:
   - Empty, black, transparent, or wrong camera.
   - Missing or incorrect objects, materials, textures, lighting, or color.
   - Noise, fireflies, aliasing, shadow, transparency, displacement, or compositing artifacts.
   - Slow render, excessive memory, device failure, crash, or hang.
   - Read `references/diagnostic-playbook.md` for branch-specific checks.
5. Form and test one hypothesis:
   - State the evidence and smallest safe test.
   - Apply a temporary or reversible test first.
   - Observe the preview and retain the change only if it addresses the symptom without unacceptable side effects.
6. Restore quality:
   - After identifying the cause, choose production settings based on the scene rather than preserving diagnostic reductions.
   - Re-test a representative crop or frame before launching a full render.
7. Report:
   - Separate confirmed cause, contributing factors, and untested possibilities.
   - Include settings changed and how the result was verified.

## Safety

Do not purge data, overwrite outputs, permanently disable scene features, clear simulation caches, switch render engines, or save over the current file without explicit approval.

Do not respond to noise by blindly increasing samples. First identify whether the dominant source is lighting, indirect illumination, volumes, transmission, caustics, geometry, or denoising.

## Result format

Return the symptom, confirmed cause or leading hypothesis, evidence, minimal fix, verification result, and any production-quality tradeoffs.
