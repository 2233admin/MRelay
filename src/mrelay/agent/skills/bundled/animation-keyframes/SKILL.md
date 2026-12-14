---
name: animation-keyframes
description: "检查和安排镜头区间、当前帧与落下入场的时间点。MRelay 没有通用关键帧编辑操作，其它动画数据需人工修改。"
license: GPL-3.0-only
metadata:
  display_name: "动画与关键帧"
---

<!-- 改写自 Tripo InfHeartOS 同名技能（GPL-3.0-only）；MRelay M7b 按注册操作与 M7 接口约定重写。 -->

# 动画与关键帧

## 何时使用
- 确认动画的帧范围，或安排物体落下入场、镜头切换的时间点。

## 操作顺序
1. `checkpoint.create`（`label`）：修改前记录检查点。
2. `observe.scene`（`scope` 为 ALL）：读取 `frame_range` 与各对象的 `location`。
3. 镜头时间：`shots.preview_range`（`camera`）设置镜头区间；先用 `shots.jump_to_frame`（`frame`）跳到切点，再用 `shots.cut`（`camera`）在当前帧切镜。
4. 落下入场：`interaction.drop_in`。`height` 为 0 时按包围盒自动，`start_frame` 为 -1 时从当前帧开始。它只写入 location Z 的线性关键帧，其它通道不变。

## 验收
- `shots.jump_to_frame` 到关键时刻后，`observe.scene` 中 location Z 与预期一致。
- `observe.diff`（`checkpoint`）列出的改动只包含预期字段。

## 注意
- 数值使用 Blender 单位。秒换算为帧：秒乘以帧率。
- 旋转、形态键和镜头焦距的动画不在 MRelay 操作范围内，需人工在动画编辑器中完成，并在报告中说明。
- 失败时用 `checkpoint.restore`（`checkpoint`）回退。
