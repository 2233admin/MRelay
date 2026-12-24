---
name: mesh-editing
description: "为活动网格添加基础几何或镜像、倒角、实体化、线性阵列、布尔修改器，并用观察与落地检查确认结果。变换、法线等其它网格操作不在本技能范围内。"
license: GPL-3.0-only
metadata:
  display_name: "网格编辑"
---

<!-- 改写自 Tripo InfHeartOS 同名技能（GPL-3.0-only）；MRelay M7b 按注册操作与 M7 接口约定重写。 -->

# 网格编辑

## 何时使用
- 需要新建基础几何体，或给模型加修改器。

## 操作顺序
1. `observe.scene`（`scope` 为 SELECTED）：确认活动对象是网格，且处于物体模式。
2. `checkpoint.create`（`label`）：记录检查点。
3. `geometry.add_primitive`：`shape` 取 box、sphere、cylinder、cone、torus，配合 `size_*` 与 `pos_*`。
4. `geometry.add_modifier`：`kind` 取 MIRROR、BEVEL、SOLIDIFY、ARRAY、BOOLEAN。布尔的刀具需先选中。每次只添加一个修改器。
5. 需要排成一组时用 `geometry.layout`（`mode` 取 GRID、ROW、COLUMN）。

## 验收
- `observe.scene` 中对象的 `bbox_min` 与 `bbox_max` 与预期尺寸一致，修改器已生效。
- 对象需要立在地面上时，`verify.grounded`（`objects`，`tolerance`）通过。
- 有布尔或阵列时，`observe.render`（`camera`）确认轮廓。

## 边界
- 修改在沙盒场景中完成（`sandbox.open`）。合并进工作场景需人工确认（`sandbox.merge`）。
- 失败时用 `checkpoint.restore`（`checkpoint`）回退。
