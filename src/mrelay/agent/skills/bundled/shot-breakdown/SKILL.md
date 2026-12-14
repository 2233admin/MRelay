---
name: shot-breakdown
description: "把一段叙述拆成镜头表：定机、推拉、横移、环绕。设置各镜头区间与切镜点，并用画框检查主体是否始终在画面内。"
license: GPL-3.0-only
metadata:
  display_name: "镜头拆解"
---

<!-- MRelay M7b 新增，按注册操作与 M7 接口约定编写。 -->

# 镜头拆解

## 何时使用
- 要把一段镜头拆成若干镜头，并排好切换顺序。

## 镜头表
每一行写明：机位、运镜（static 定机，dolly 推拉，truck 横移，orbit 环绕）、时长（帧）、主体。

## 操作顺序
1. `checkpoint.create`（`label`）：记录检查点。
2. 逐条用 `shots.create_shot`（`mode`，`frames`，`travel`，`reverse`，`arc`，`focus`，`fstop`）新建镜头。每次新建后用 `observe.scene`（`scope` 为 ALL）读取 `cameras` 核对名称。
3. 时间线：`shots.preview_range`（`camera`）设置各镜头区间。`shots.jump_to_frame`（`frame`）跳到切点，再用 `shots.cut`（`camera`）在当前帧切镜。同一帧只能有一个相机。
4. 镜头参数：`shots.set_lens`（`camera`，`lens` 单位为毫米）。景深用 `shots.set_dof`（`camera`，`enabled`，`fstop`）。

## 验收
- 每个镜头的首帧与末帧通过 `verify.in_frame`（`camera`，`objects`，`margin`）。
- 每个镜头用 `observe.render`（`camera`）出一张预览。
- `observe.diff`（`checkpoint`）只包含预期新增的相机与切镜标记。

## 边界
- 删除镜头需人工确认。失败时用 `checkpoint.restore` 回退。
