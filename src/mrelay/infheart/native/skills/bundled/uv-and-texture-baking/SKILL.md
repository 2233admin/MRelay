---
name: uv-and-texture-baking
description: "规划展开、像素密度、烘焙设置和贴图检查。通过 Blender 原生工具操作，保留原 UV。"
license: GPL-3.0-only
metadata:
  display_name: "UV 与纹理烘焙"
---

<!-- Tripo InfHeartOS src/studio/agent/bundled_skills/uv-and-texture-baking/SKILL.md | MRelay 2026-12-14: localized interface and adapted workflow -->

# UV 与纹理烘焙

规划展开、像素密度、烘焙设置和贴图检查。通过 Blender 原生工具操作，保留原 UV。

只使用当前会话真实可用且获授权的工具。下文的上游工具名描述操作意图，缺少接口时给出 Blender 手工步骤。不要声称已执行未经核验的操作。

配套资料：references/baking-guide.md。

# UV and Texture Baking

Treat UV replacement and texture-file output as potentially destructive. Inspect existing data and agree on the deliverables before editing.

## Workflow

1. Define deliverables:
   - Identify target objects, destination renderer or engine, map types, resolution, bit depth, color space, UV set, tile or UDIM policy, and output location.
   - For high-to-low baking, identify source and target objects and whether a cage is provided.
   - Ask before overwriting an existing UV map or image file.
2. Inspect prerequisites:
   - Check object scale, transforms, topology, normals, modifiers, material slots, existing UV maps, image nodes, and shared mesh data.
   - Detect mirrored or overlapping UVs and determine whether they are intentional.
   - Preserve lightmap, decal, and export-specific UV sets.
3. Plan seams and unwrap:
   - Place seams where geometry naturally separates, visibility is low, or material boundaries support them.
   - Minimize distortion without creating excessive fragmentation.
   - Use a method suited to the shape; do not use Smart UV Project as an automatic default for every asset.
4. Normalize and pack:
   - Establish texel density from the intended viewing distance and texture budget.
   - Scale islands consistently unless selected regions intentionally receive more density.
   - Pack with padding that accounts for final resolution, mipmaps, filtering, dilation, and expected downscaling.
   - Read `references/baking-guide.md` for map-specific setup, padding, cages, and artifact diagnosis.
5. Configure the bake:
   - Create or select the destination image explicitly.
   - Ensure the intended image node is active for every target material where Blender requires it.
   - Set map-specific color space and bit depth.
   - For selected-to-active baking, validate source/target selection, transforms, normals, ray distance or cage, and material coverage.
6. Test cheaply:
   - Bake a small representative map or reduced resolution first.
   - Inspect seams, skew, projection misses, gradients, mirrored detail, cage intersections, and padding.
   - Correct the cause before running all final maps.
7. Bake and verify:
   - Bake maps individually so failures remain attributable.
   - Save generated images to the agreed paths; do not assume unsaved Blender images are durable.
   - Reconnect the baked textures in a validation material and inspect under representative lighting.
   - Verify at final mip or display scale, not only when zoomed in.

## Safety

Do not apply modifiers, triangulate destructively, delete UV maps, alter source meshes, repack intentional overlaps, or overwrite images without approval.

Duplicate shared mesh data before changing UVs only when the user wants object-specific UVs; otherwise preserve intentional instancing.

## Result format

Report the UV set and packing policy, measured or target texel density, bake settings, output files, validation results, and unresolved artifacts or assumptions.
