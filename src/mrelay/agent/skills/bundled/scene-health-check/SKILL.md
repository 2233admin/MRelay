---
name: scene-health-check
description: "只读体检场景的命名、落地、重叠、可见性、相机与曝光，并按阻断、警告、提示分级。使用 observe.scene、verify.naming、verify.grounded、verify.no_overlap，不修改场景。"
license: GPL-3.0-only
metadata:
  display_name: "场景体检"
---

<!-- 改写自 Tripo InfHeartOS 同名技能（GPL-3.0-only）；MRelay M7b 按注册操作与 M7 接口约定重写。 -->

# 场景体检

## 何时使用
- 交付前检查，或接手他人的场景。

## 步骤
1. `observe.scene`（`scope` 为 ALL）：读取对象、类型、父级、包围盒、材质、可见性、相机、灯光、帧范围与 `unit_scale`。
2. `verify.naming`（`pattern`，取项目约定的正则）：列出命名不合规的对象。
3. `verify.grounded`（`objects` 留空，`tolerance`）：列出悬空或穿入地面的对象。
4. `verify.no_overlap`（`objects`）：列出互相穿插的对象。
5. 有活动相机时，`observe.render`（`camera`）后用 `verify.exposure` 检查曝光。
6. 对照 `references/checklist.md` 中与目标相关的部分即可，不必全部检查。

## 分级
- 阻断：没有活动相机，或单位不一致，可能导致出图或导出失败。
- 警告：命名不合规、悬空、穿插，或可见性与意图不符。
- 提示：未使用的数据、过多的修改器等可以清理的项。

## 输出
- 每项写明对象名、观察到的值与原因。证据与判断分开写。

## 边界
- 只读。修复需用户明确要求，并在沙盒中由对应操作完成（`sandbox.open`）。
