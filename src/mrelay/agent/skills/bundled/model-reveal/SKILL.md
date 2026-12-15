---
name: model-reveal
description: "把台账中的模型放进场景并落地入场，配合演示标注逐步说明，并用落地检查确认最终位置。"
license: GPL-3.0-only
metadata:
  display_name: "模型落地展示"
---

<!-- MRelay M7b 新增，按注册操作与 M7 接口约定编写。 -->

# 模型落地展示

## 何时使用
- 要把生成或导入的模型做成逐步展示。

## 操作顺序
1. `project.list_jobs`：找到任务编号。
2. 放入场景：`project.place_asset`（`job`，`align`，`drop_in`）把网格放在光标下的表面并接入落地。需要整个结果时用 `project.import_result`（`job`，`separate`，`drop_in`）。
3. 若未设置 `drop_in`，用 `interaction.drop_in`（`focus` 为真）让对象落下。
4. 标注：`interaction.cue_object`（`object`，`role`，`message`）逐个说明。`role` 取 建模、摄影、灯光、复核、导出 之一。
5. 播放：`interaction.play`（`speed`，`duration`）检查节奏。

## 验收
- 落地动画结束后，`verify.grounded`（`objects`，`tolerance`）通过。
- `observe.scene` 中新对象的 `visible` 为真，名称通过 `verify.naming`。

## 边界
- 演示只改动视口标注，不改动选区。
- 导入到当前场景前，确认目标场景正确。
