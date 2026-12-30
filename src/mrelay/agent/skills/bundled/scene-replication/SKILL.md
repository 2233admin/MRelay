---
name: scene-replication
description: "根据已获授权使用的参考图，拆分前中后景与比例关系。在独立沙盒场景中用参考画板和基础几何搭建可编辑的布景，再用同机位渲染对比。"
license: GPL-3.0-only
metadata:
  display_name: "参考场景重建"
---

<!-- 改写自 Tripo InfHeartOS 同名技能（GPL-3.0-only）；MRelay M7b 按注册操作与 M7 接口约定重写。 -->

# 参考场景重建

## 何时使用
- 用户提供了已获授权使用的参考图，要求搭出相近的场景。

## 步骤
1. 记录参考：主体、空间层次、机位、镜头感觉、光照方向，以及必须对齐的关系。无法确定的尺寸与遮挡写为假设。
2. `sandbox.open`（`name`）：所有改动只在沙盒场景中完成。
3. `sheet.new` 或 `sheet.add_image`：把参考图放进画板作为对照，再用 `sheet.arrange` 排列。
4. 搭建：`geometry.add_primitive` 做体块；项目已有的资产用 `project.place_asset`（`job`，`align`）放入。
5. 参考图里有房子、台阶这类直边时，先用 `scene.match_camera`（`image`，`x_lines`、`y_lines`、`z_lines`，`measure`，`length`）反推机位；每条边从负端画到正端，返回的 `worst` 是最大误差（像素）。再用 `scene.picture_points` 把图上的点落到地面，照落点摆东西。
6. 同机位对比：没有直边时`shots.create_shot`（`mode` 为 static）设置相机，`observe.render`（`camera`）与参考图比较比例与轮廓。

## 验收
- `verify.in_frame`（`camera`，`objects`，`margin`）通过。
- 主要轮廓与比例和参考图一致，偏差写入报告。

## 边界
- 只使用获授权的素材。不把看不见的几何当作事实。
- 三维素材以生成结果为准，预览图不能代替模型。
- 合并进工作场景需人工确认（`sandbox.merge`）。
