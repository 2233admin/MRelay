---
name: mrelay-3d-rsi-modeling
description: "纯 CPU 实证驱动的 3D 建模自检、拟合与修复技能：统一调度鲁棒相机反求、正/侧视图对极共享 Z 轴对齐、PSOR 贴合、BFS 绕序与零漂移 PUCT-MCTS 拓扑修复。做三视图建形纠偏、离群参考点反求或网格自检修复时使用。"
license: GPL-3.0-only
metadata:
  display_name: "实证拟合与自检修复"
---

# 实证拟合与自检修复（MRelay-HS v2.2）

## 1 适用场景与核心原则
- **先测后改、零漂移红线**：任何网格、轮廓或相机参数改动前，必须先用定量指标审计；已通过审计的合法网格严禁被修复流程引入顶点漂移。
- **纯 NumPy 确定性求解**：核心拟合与拓扑求解位于 mrelay/fitting 模块，无外部重依赖，可直接复用于单元测试与自动化验证。

## 2 标准工作流
1. **参考图相机反求与对齐**：先用 `lookdev.picture_camera` 反推机位；当手绘参考存在透视偏差或误点角点时，依赖内置 Huber-IRLS 鲁棒 Levenberg-Marquardt 抑制离群点拉偏，再用 `lookdev.picture_compare` 逐格核对轮廓与细节空白。
2. **正/侧视图对极一致审计**：在根据多视图建模前，调用 turnaround 模块的对极审计接口 检查正视图与侧视图在共享 Z 轴上的尺度与特征对齐误差；若 `consistent` 为假，调用 `reconcile_turnaround_irls` 生成加权对齐剖面，避免朴素平均造成比例塌陷。
3. **曲面贴合与角色素体优化**：
   - 睫毛/眉毛薄片贴合使用 PSOR 障碍求解，保证 `y <= limit - gap` 零穿模；
   - 头部曲面 RBF 拟合具备近重合点合并与 SVD 条件数兜底，眼球球心采用阻尼 Gauss-Newton 收敛；
   - 轮廓描线优先使用可采纳 A* 路径追踪，遇尖角特征开启 `preserve_corners=True` 非收缩平滑。
4. **离散拓扑自检与零漂移修复**：使用 `verify.grounded` 与 topology 模块的离散修复规划器 完成非流形/重面去重、边邻接 BFS 绕序统一与 X 轴 1 对 1 镜像对称对齐；最后按流程执行 `asset.publish`。

## 3 防退化护盾约定
- 不得擅自简化或回退 mrelay/fitting 模块 中的鲁棒求解器，不得放宽 `tests/unit/test_fitting_guard.py` 数值红线，也不得自动重签黄金哈希。
