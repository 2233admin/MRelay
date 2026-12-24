---
name: delivery-check
description: "交付前的只读检查：命名、落地、场景结构，以及导出的 USD 文件能否被正确读回。给出可交付或不可交付的结论。导出只写入新批次，不覆盖旧文件。"
license: GPL-3.0-only
metadata:
  display_name: "交付检查"
---

<!-- MRelay M7b 新增，按注册操作与 M7 接口约定编写。 -->

# 交付检查

## 何时使用
- 交付前的检查，或确认某个 USD 文件是否合格。

## 步骤
1. `observe.scene`（`scope` 为 ALL）：读取对象、相机、灯光、帧范围与 `unit_scale`。
2. `verify.naming`（`pattern`）：检查命名。需要时用 `verify.grounded` 检查落地。
3. 导出：`delivery.usd_export`（`format` 取 usdc，`selection`，`animation`，`materials`，`cameras`，`lights`，`instances`），写入项目 exchange 下的新批次。跨软件交换用 `delivery.exchange_export`（`target` 取 UE、Maya、Houdini、Live2D）。
4. 回读：`delivery.usd_describe`（`path`）核对默认图元、轴向、单位、时间范围与组合错误。

## 结论格式
- 可交付：每项检查通过，并列出导出路径与回读结果。
- 不可交付：列出未通过的项，写明对象名与观察到的值。

## 边界
- 只检查与导出，不修改场景。需要修复时先说明改动，等待用户确认。
