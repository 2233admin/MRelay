---
name: lookdev-turntable
description: "为选中的模型新建环绕相机，检查落地入场，输出单帧预览与 MP4 短片，用于审看模型外观。"
license: GPL-3.0-only
metadata:
  display_name: "外观转台"
---

<!-- MRelay M7b 新增，按注册操作与 M7 接口约定编写。 -->

# 外观转台

## 何时使用
- 审看一个模型的外观，或交付转台短片。

## 操作顺序
1. `observe.scene`（`scope` 为 SELECTED）：确认主体与包围盒。
2. 入场（可选）：`interaction.drop_in`（`focus` 为真）让主体落下入场。
3. 环绕相机：`shots.create_shot`（`mode` 为 orbit，`frames` 默认 96，`arc` 默认 100 度，`elevation`，`margin`，`focus` 为真）。再用 `shots.preview_range`（`camera`）设置镜头区间，`shots.activate_camera`（`camera`）设为活动相机。
4. 单帧预览：`shots.jump_to_frame`（`frame`）跳到首帧，用 `shots.still`（`samples`）或 `observe.render`（`camera`）出图。
5. 短片：`shots.render_mp4`（`width`、`height` 必须为偶数，`fps` 默认 24，`samples`）。

## 验收
- 首帧与末帧分别通过 `verify.in_frame`（`camera`，`objects`，`margin`）。
- 预览图通过 `verify.exposure`（`path`，`low`，`high`）。

## 边界
- 短片渲染耗时较长，先用预览确认再输出。
- 覆盖已有的输出文件需人工确认。
