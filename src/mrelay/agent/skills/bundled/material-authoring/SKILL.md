---
name: material-authoring
description: "检查 Blender 材质的 PBR 参数与贴图通道。用 lookdev.make_texture 导出无缝底色或 PBR 贴图，再用 observe.render 与 verify.exposure 验收。写实材质的参数与节点没有写入操作；三渲二角色用技能 toon-rendering。"
license: GPL-3.0-only
metadata:
  display_name: "材质制作"
---

<!-- 改写自 Tripo InfHeartOS 同名技能（GPL-3.0-only）；MRelay M7b 按注册操作与 M7 接口约定重写。 -->

# 材质制作

## 何时使用
- 检查或安排物体的材质外观，或为材质准备贴图。

## MRelay 能做的
1. `observe.scene`：读取各对象的 `materials`，确认材质名称与数量。
2. `lookdev.make_texture`（`source`，`kind`）：`tile` 导出无缝底色，`pbr` 估算五张 PBR 图。忽略透明通道，结果保存在项目 textures 下。

## 人工完成的部分
- 金属度、粗糙度、法线强度、颜色空间与节点连接没有注册操作。给出手工步骤，由用户在材质面板中修改。
- 参数起点参见 `references/pbr-guide.md`。非金属的金属度通常接近 0。

## 验收
- `observe.render`（`camera`）在中性光照下出图。
- `verify.exposure`（`path`，`low`，`high`）确认没有大面积过曝或欠曝。

## 诊断顺序
1. 法线方向、缩放与 UV。
2. 贴图缺失与颜色空间。
3. 节点连接与通道打包。
4. 参数数值与法线强度。
5. 光照、曝光与色彩管理。

## 边界
- 共享或链接的材质不直接覆盖，先确认所有使用者都应改变。
