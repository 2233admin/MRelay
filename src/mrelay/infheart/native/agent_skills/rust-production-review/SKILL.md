---
name: rust-production-review
description: "用于 Blender 当前选区的制作计划审批、Rust 批量检测、四视图复核和场景验收。Use for read-only Rust production plan review of the current selection."
argument-hint: "[需要核对的项目]"
allowed-tools: [mrelay_production, verify_scene_contract]
metadata:
  display_name: "Rust 制作计划复核"
---

# 当前选区只读复核

核对项目为 $ARGUMENTS。没有额外要求时，核对选中对象、变换、尺寸、相机和灯光。

1. 使用 `mrelay_production` 提交选区计划，参数为 `{"action":"stage","source":"selection","wait_for_result":true}`。保留相机和灯光，不创建或编辑对象。仅需草稿时省略等待参数。
2. 等用户审批。遇到待审批、拒绝、超时或执行失败时报告实际状态，禁止自动批准或重提。
3. 检查返回的 Rust 结果和四视图。缺少图像时说明未完成视觉复核，不推测图像内容。
4. 用 `verify_scene_contract` 对照审批前快照核验。已有四视图时无需重复截图。快照只列出部分对象时，报告实际覆盖范围。
5. 简述结果、失败项和未核验项。
