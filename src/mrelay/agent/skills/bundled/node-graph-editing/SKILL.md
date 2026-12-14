---
name: node-graph-editing
description: "核对材质与世界环境的节点连接，并给出手工修改步骤。MRelay 当前没有节点编辑操作，本技能不写入节点树，只能通过环境操作生成 HDRI。"
license: GPL-3.0-only
metadata:
  display_name: "节点核对"
---

<!-- 改写自 Tripo InfHeartOS 同名技能（GPL-3.0-only）；MRelay M7b 按注册操作与 M7 接口约定重写。 -->

# 节点核对

## 何时使用
- 节点连接出错，或需要说明材质与环境节点应当如何连接。

## 做法
1. `observe.scene`：读取对象的材质名称与世界摘要。
2. 节点名称与端口以 Blender 节点编辑器中显示的为准。同名端口用序号区分。
3. 世界环境：`lookdev.make_environment`（`source`，`apply_world`）把 2:1 全景图修复接缝后设为世界环境。这是本技能唯一可以写入世界环境的操作，结果保存在项目 textures 下。
4. 其它节点改动只列出手工步骤，由用户执行。

## 验收
- `observe.render`（`camera`）对比改动前后的预览。
- `verify.exposure`（`path`，`low`，`high`）确认明暗范围正常。

## 边界
- 世界环境会影响整个场景的反射，先在沙盒中试（`sandbox.open`）。
