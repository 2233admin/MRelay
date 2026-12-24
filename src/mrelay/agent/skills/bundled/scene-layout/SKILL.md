---
name: scene-layout
description: "按比例安排布景：把物体贴到表面、落地、沿轴或网格排列、按密度散布，并用落地、重叠与画框检查验收。"
license: GPL-3.0-only
metadata:
  display_name: "布景与比例"
---

<!-- MRelay M7b 新增，按注册操作与 M7 接口约定编写。 -->

# 布景与比例

## 何时使用
- 要搭桌面、街景或陈列类布景，或让多个物体按规则摆放。

## 先定比例
- `observe.scene` 读取 `unit_scale` 与各对象的包围盒。尺寸按米核对，与目标不一致时先报告，不靠缩放掩盖。

## 放置（需在物体模式下执行）
1. 单个物体贴到表面：`geometry.place_on_surface`（`dir_x`、`dir_y`、`dir_z`，默认向下投射；`offset`；`align` 为真时对齐法线）。
2. 落地或排列：`geometry.layout`，`mode` 取 GROUND（落地）、GRID、ROW、COLUMN、X、Y、Z；`gap`、`columns` 控制间距；`jitter` 与 `seed` 控制随机偏移。
3. 散布：`geometry.scatter`，以活动网格为源、另一选中网格为目标，设置 `count` 或 `density`、`scale_min`、`scale_max`、`rotation`、`min_distance`、`align`。散布的是链接副本。

## 验收
- `verify.grounded`（`objects`，`tolerance`）：没有悬空或穿地的对象。
- `verify.no_overlap`（`objects`）：没有互相穿插的对象。
- `verify.in_frame`（`camera`，`objects`，`margin`）：布景在画框内。
- `observe.render`（`camera`）低分辨率预览。

## 边界
- 布景前用 `checkpoint.create`（`label`）记录检查点，失败时用 `checkpoint.restore` 回退。
- 修改在沙盒中完成（`sandbox.open`）。
