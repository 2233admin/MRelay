---
name: uv-and-texture-baking
description: "用 lookdev.make_texture 导出无缝底色或 PBR 贴图并检查结果。UV 展开与烘焙没有注册操作，本技能只给出人工步骤与验收方法。"
license: GPL-3.0-only
metadata:
  display_name: "UV 与贴图"
---

<!-- 改写自 Tripo InfHeartOS 同名技能（GPL-3.0-only）；MRelay M7b 按注册操作与 M7 接口约定重写。 -->

# UV 与贴图

## 何时使用
- 需要从图片导出可复用的贴图，或需要 UV 与烘焙的人工步骤。

## MRelay 能做的
1. `lookdev.make_texture`（`source`，`kind`）：`tile` 导出无缝底色，`pbr` 估算五张 PBR 图。结果保存在项目 textures 下。
2. `observe.render`（`camera`）在标准光照下查看贴图效果。
3. `verify.exposure`（`path`，`low`，`high`）检查明暗范围。

## 人工完成的部分
- UV 展开：按接缝位置、像素密度与岛屿打包，保留已有 UV。不对共享网格默认展开。
- 烘焙：每张图单独烘焙，设置颜色空间与位深，保存到约定路径。
- 具体参数参见 `references/baking-guide.md`。

## 边界
- 不覆盖已有的图片或 UV 层。覆盖需人工确认。
