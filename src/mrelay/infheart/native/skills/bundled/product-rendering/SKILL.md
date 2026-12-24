---
name: product-rendering
description: "安排相机、布光、材质与预览。可通过镜头和图像与视频面板生成渲染结果。"
license: GPL-3.0-only
metadata:
  display_name: "产品渲染"
---

<!-- Tripo InfHeartOS src/studio/agent/bundled_skills/product-rendering/SKILL.md | MRelay 2026-12-14: localized interface and adapted workflow -->

# 产品渲染

安排相机、布光、材质与预览。可通过镜头和图像与视频面板生成渲染结果。

只使用当前会话真实可用且获授权的工具。下文的上游工具名描述操作意图，缺少接口时给出 Blender 手工步骤。不要声称已执行未经核验的操作。

配套资料：references/studio-guide.md。

# Product Rendering

Create a deliberate studio image around the existing product. Preserve the product model unless the user asks to alter it.

## Workflow

1. Define the shot:
   - Identify the product, target mood, required views, background, aspect ratio, and output constraints.
   - If a reference image is attached, treat it as direction rather than proof of hidden geometry.
2. Inspect the scene:
   - Read object dimensions, transforms, materials, active camera, lights, render engine, and color management.
   - Capture the current viewport before making meaningful changes.
3. Prepare non-destructively:
   - Organize new staging objects, lights, and cameras in a dedicated collection when possible.
   - Avoid applying transforms, modifiers, or material replacements to the product unless necessary and requested.
   - Add a neutral floor or sweep only when it supports the shot.
4. Compose the camera:
   - Choose focal length and camera distance together; do not frame by extreme focal length alone.
   - Preserve intentional verticals and product proportions.
   - Set clipping and focus distance explicitly.
5. Build materials:
   - Preserve existing approved materials.
   - Correct physically implausible values or missing texture connections before compensating with lights.
   - Use `material-authoring` when a material requires substantial construction or diagnosis.
6. Light in layers:
   - Establish the key light and highlight shape first.
   - Add fill only to control contrast, then rim or background separation if needed.
   - Use large emitters for broad reflections and flags or cards when reflection shape matters.
   - Read `references/studio-guide.md` for camera, lighting, background, and sampling guidance.
7. Preview and iterate:
   - Render a low-cost preview at the intended aspect ratio.
   - Inspect silhouette, proportion, contact, highlight flow, material separation, exposure, and background.
   - Make a small number of targeted corrections, then preview again.
8. Finalize:
   - Confirm resolution, transparent background requirement, output format, color management, samples, denoising, and output path.
   - Do not launch an expensive final render or overwrite an existing output without user approval when cost or destination is uncertain.

## Quality bar

- The product reads clearly at thumbnail size.
- Perspective does not unintentionally distort the product.
- Highlights describe form instead of clipping or creating random hotspots.
- Contact shadows anchor the product without looking dirty.
- Materials remain distinguishable in grayscale value as well as color.
- The background supports the product and contains no accidental horizon, banding, or intersections.

## Result format

Report the camera and lighting approach, important material or render changes, preview verification, final output settings, and anything still requiring user choice.
