---
name: product-rendering
description: "为单个产品安排相机、环境光和地面，用低成本预览检查，再输出最终图。取景用 shots.create_shot，环境用 lookdev.make_environment，预览用 observe.render。"
license: GPL-3.0-only
metadata:
  display_name: "产品渲染"
---

<!-- 改写自 Tripo InfHeartOS 同名技能（GPL-3.0-only）；MRelay M7b 按注册操作与 M7 接口约定重写。 -->

# 产品渲染

## 何时使用
- 为一个产品或对象做静物或展示图。

## 操作顺序
1. `observe.scene`：读取对象尺寸、相机、灯光与单位。
2. 取景：`shots.create_shot`（`mode` 为 static，`focus` 为真，`margin` 为留白百分比，`fstop`）新建相机并框住主体。再用 `shots.activate_camera`（`camera`）设为活动相机。
3. 落地：`geometry.place_on_surface`（`dir_z` 为 -1，`offset` 为 0）把产品放到地面上。
4. 环境光：`lookdev.make_environment`（`source` 为项目内 2:1 全景图，`apply_world` 为真）。三点布光参见 lighting-setup。
5. 预览：`observe.render`（`camera`，`size` 取 512 左右），检查轮廓、比例与高光。
6. 出图：`shots.still`（`samples`）输出 PNG 到项目目录。

## 验收
- `verify.in_frame`（`camera`，`objects`，`margin`）通过。
- `verify.exposure`（预览图的 `path`，`low`，`high`）通过。
- 最终图与最后一次预览一致。

## 边界
- 不替换已批准的材质。
- 覆盖已有输出文件需人工确认。
