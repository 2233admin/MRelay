---
name: lighting-setup
description: "布置三点灯光或 HDRI 环境。HDRI 用 lookdev.make_environment 设为世界环境；MRelay 不能创建灯光，灯光需人工添加，之后用 observe.scene 核对，并以 verify.exposure 验收。"
license: GPL-3.0-only
metadata:
  display_name: "布光"
---

<!-- MRelay M7b 新增，按注册操作与 M7 接口约定编写。 -->

# 布光

## 何时使用
- 为产品或场景布光，或更换环境光。

## 方式
1. HDRI 环境：`lookdev.make_environment`（`source` 为项目内的 2:1 全景图，`apply_world` 为真）。它修复接缝，把结果保存到项目 textures 下，并设为世界环境。
2. 三点灯光：主光决定主要的高光与明暗方向；补光只用来控制对比，强度低于主光；轮廓光把边缘与背景分开，强度低于主体。灯光由用户在 Blender 中添加。MRelay 没有创建灯光的操作。

## 验收
- `observe.scene` 中的 `lights` 列出预期数量与类型，`frame_range` 不变。
- `observe.render`（`camera`）出预览。
- `verify.exposure`（`path`，`low`，`high`）：`clipped_high` 与 `clipped_low` 在项目约定内，`mean` 落在目标范围。

## 边界
- 更换世界环境会影响整个场景的反射。先在沙盒中试（`sandbox.open`），确认后再合并（`sandbox.merge`，需人工确认）。
