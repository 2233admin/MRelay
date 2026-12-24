---
name: render-troubleshooting
description: "排查渲染为空、黑屏、错位、过曝、噪点和过慢的问题。先用 observe.scene 核对相机、可见性与灯光，再用低成本预览逐项验证，每次只改一类原因。"
license: GPL-3.0-only
metadata:
  display_name: "渲染排错"
---

<!-- 改写自 Tripo InfHeartOS 同名技能（GPL-3.0-only）；MRelay M7b 按注册操作与 M7 接口约定重写。 -->

# 渲染排错

## 何时使用
- 渲染结果与预期不符，或出图失败。

## 顺序
1. 记录症状：相机、帧、分辨率、报错文本。
2. `observe.scene`：检查活动相机是否存在，对象是否 `visible`，灯光、世界、单位与帧范围。
3. `observe.render`（`camera`，`size` 取 256）复现问题。需要对比时用 `observe.diff`（`checkpoint`）查看最近检查点之后的改动。
4. 按症状分支（参见 `references/diagnostic-playbook.md`）：
   - 为空或黑屏：检查相机、可见性与曝光。
   - 错位：检查相机与单位。
   - 过曝或欠曝：用 `verify.exposure` 量化。
   - 噪点：先找出主要的光源与间接光来源，不盲目增加采样数。
   - 过慢：用低采样与小分辨率测试，正式出图前恢复设置。
5. 每次只改一类原因。失败时用 `checkpoint.restore` 回退。

## 验收
- `verify.exposure` 通过，`observe.render` 与期望一致。
- 正式设置下用 `shots.still`（`samples`）复核一次。

## 边界
- 不通过切换渲染器、清除缓存或覆盖输出文件来掩盖症状。
