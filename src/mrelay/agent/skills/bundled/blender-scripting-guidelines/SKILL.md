---
name: blender-scripting-guidelines
description: "Blender 场景数据约定：对象与数据块、激活与选中、三种隐藏方式、旋转模式、单位与坐标。用于判断 MRelay 操作结果和观察数据是否可信。MRelay 不执行任意 Python。"
license: GPL-3.0-only
metadata:
  display_name: "Blender 场景约定"
---

<!-- 改写自 Tripo InfHeartOS 同名技能（GPL-3.0-only）；MRelay M7b 按注册操作与 M7 接口约定重写。 -->

# Blender 场景约定

## 何时使用
- 解释 `observe.scene` 的数值，或判断为什么某个操作没有生效。

## 读数据前先看
1. 对象与数据：对象是场景中的一次放置，网格等数据可以被多个对象共用。修改共用数据会影响所有使用者。
2. 名称只在同类数据块内唯一。网格和对象可以同名，按名称引用时要指明类型。
3. 激活与选中不同：激活对象只有一个，选中是一组对象。`observe.scene` 的 `visible` 表示视图层中的可见性。
4. 三种隐藏互不替代：视口隐藏、渲染隐藏、排除出视图层。不要用一种隐藏去修复另一种问题。
5. 旋转以弧度计。按对象自己的旋转模式读取数值。
6. Blender 为 Z 轴向上、右手坐标系。相机朝本地 -Z 方向看。
7. 内部数值是 Blender 单位，`unit_scale` 只影响显示。按米核对尺寸前先看 `unit_scale`。

## 验收
- `verify.naming` 的结果与 `observe.scene` 中的名称一致。
- 报告中写明使用的单位与坐标。

## 边界
- MRelay 不通过脚本修改隐藏标记或单位。需要改动时使用对应的 MRelay 操作，并在沙盒中完成（`sandbox.open`）。
