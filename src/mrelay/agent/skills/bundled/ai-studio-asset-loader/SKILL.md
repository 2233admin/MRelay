---
name: ai-studio-asset-loader
description: "按项目台账任务编号导入或放置素材。先用 project.list_jobs 核对状态与结果，再选择导入当前场景、导入新场景，或贴到光标下的表面。"
license: GPL-3.0-only
metadata:
  display_name: "资产入库与导回"
---

<!-- 改写自 Tripo InfHeartOS 同名技能（GPL-3.0-only）；MRelay M7b 按注册操作与 M7 接口约定重写。 -->

# 资产入库与导回

## 何时使用
- 用户给出任务编号，或要把已完成任务的结果放进场景。

## 操作顺序
1. `project.list_jobs`：找到任务，核对状态、类型和结果文件。
2. 按结果选择导入方式：
   - 网格结果导入当前场景或新场景：`project.import_result`（`job`，`separate` 为真时新建场景，`drop_in` 为真时落下入场）。
   - 需要贴到光标下的表面：`project.place_asset`（`job`，`align`，`drop_in`）。
   - 本地文件：`project.import_file`（`source`，必须在项目目录内）。
3. 导入前后用 `observe.scene` 核对：同名对象是否已存在，避免重复导入。

## 验收
- `observe.scene` 中出现新对象，类型与任务一致，`visible` 为真。

## 逐项报告
- 编号不在台账中：报告为未找到。
- 任务未完成且没有结果文件：报告为未就绪。
- 台账存在但结果文件已被清理：报告为文件缺失。
- 音频、文本或未知类型：不自动放入场景。
- 导入操作失败：原样报告失败信息。
- 场景中有疑似旧模型但证据不足：不自动关联，交由用户判断。

不要用预览图代替模型或视频的主输出。
