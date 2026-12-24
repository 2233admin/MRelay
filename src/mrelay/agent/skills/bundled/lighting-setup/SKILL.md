---
name: lighting-setup
description: "按主体与相机布置三点光、单独灯光或 HDRI 环境，并用曝光检查验收。使用 lighting.three_point、lighting.add_light、lookdev.make_environment，验收用 observe.render 与 verify.exposure。"
license: GPL-3.0-only
metadata:
  display_name: "灯光布置"
---

# 灯光布置

按主体与相机布置灯光，再检查曝光。先用操作生成灯光，再观察和验证，不手工改每盏灯的参数。

## 操作

| 操作 | 用途 |
|---|---|
| `lighting.three_point` | 主光、补光、轮廓光一次生成，放入 MRelay Lights 集合并朝向主体中心；同前缀旧布光会被替换 |
| `lighting.add_light` | 单盏灯：`type`（POINT、SUN、SPOT、AREA）、位置、`aim_at`、功率、颜色、`shadow_soft_size` |
| `lighting.set_world_strength` | 调整环境背景强度 |
| `lighting.list` | 列出场景中的灯光，检查数量与功率 |
| `lookdev.make_environment` | HDRI 环境：`source` 为 2:1 全景图，`apply_world` 为真；修复接缝后设为世界环境 |

## 流程

1. 确定主体与相机：主体用 `subject` 填名称，留空则用所选物体；相机留空即当前相机。
2. 先用 `lighting.list` 看现有灯光，避免与已有布光重复。
3. 用 `lighting.three_point` 布置主光、补光、轮廓光。`key_angle` 默认 45 度、`key_elevation` 默认 35 度，补光为主光的 `1/key_to_fill_ratio`，轮廓光在主体背后，方位与相机相差 `rim_angle` 度（须大于 90），仰角为 `rim_elevation`（默认 30 度）。需要特定效果时改参数，不手工移动灯光。
4. 需要补充单灯（窗光、补灯、背景灯）时用 `lighting.add_light`，用 `aim_at` 朝向目标物体。
5. 需要环境光时用 `lookdev.make_environment` 设 HDRI；只改亮度时用 `lighting.set_world_strength`，不改灯光。
6. 验收：
   - `observe.render`：用相机渲染低分辨率预览。
   - `verify.exposure`：对预览图检查 `clipped_low`、`clipped_high` 与 `mean`，高光溢出或暗部过多时调整主光功率或环境亮度，再重新渲染。
7. 报告：列出灯光名称、类型、功率、位置与曝光检查结果。未做的验收要说明原因。

## 注意

- 三点布光的功率按主体距离自动估算，是起点而非最终值。以曝光检查结果为准。
- `SUN` 的功率是强度，不随距离变化。
- 轮廓光的仰角会自动降低，保证它仍在主体背后：相机仰角越高，轮廓光越低。实际位置见返回结果的 `lights[].location`。它用来勾出背部轮廓，不负责正面照明。
- 三点布光的颜色用 `color_temperature`（K）；单灯用 `color`（#RRGGBB）。
- 更换世界环境会影响整个场景的反射。先在沙盒中试（`sandbox.open`），确认后再合并（`sandbox.merge`）。
