# HairCraft-Harness v3：面向 3D 二次元头发建模的雕塑内核、防 Hack 诊断器与极简可插拔 RLVR 接口技术报告

## 1. 执行摘要与范式迁移

前序研究（`HairCard-IR v1 / v2 / v2.5`）在 6 套去头 VRM 标准角色上实证揭示了一个根本性的表征瓶颈：即使将点云切条拟合的中心线优化到 $C^2$ 级平滑（`v2.5` 将锯齿率 `zigzag_rate` 从 `0.449 ± 0.038` 压低至 `0.013 ± 0.005`，副法线扭转 `binorm_twist_deg` 从 `13.989 ± 1.789°` 压低至 `5.057 ± 0.778°`），**自底向上的点云切片拟合依然只能产出 `85–205` 条匿名扁平薄片（均值 `129.83 ± 44.13` 片）**。这类表征缺乏发际分缝、功能分区与层级叠压语义，既无法在 Blender 中由美术人员二次编辑，也无法让多模态大模型（VLM）理解“先定大型、再分缕、最后加碎发与法线代理”的真实 3D 造型逻辑。

针对这一根因，本项目构建了 **`HairCraft-Harness v3`**——一套 **100% 聚焦于 3D 建模内核、3D/2D 防 Hack 自动检测器与极简可插拔 RLVR 接口** 的开源框架（严格剥离外部 SFT/DPO 训练脚本与通用 RSI 飞轮调度器，以便直接接入任何本地/外部 VLM 或现成 RLVR 飞轮）。其核心设计吸收了控制点级二次元发型语言 [cite: 78(344,614)]、头皮锚定几何评测基准 [cite: 36(135)] 与程序化 Blender 代码智能体闭环 [cite: 18(119), 12(213), 13(214), 14(117)] 的实证结论，并在 6 套去头 VRM 角色上完成了 **零 3D GT 泄漏** 的端到端验证：

- **100% 拓扑、物理与 Blender 可编辑性达标（`6/6` VRM）**：全套生成结果均实现 `0` 非流形边、`0` 退化面、`0.00%` 颅骨穿模率、`0.00%` 发束互穿率，且 `6/6` 导出的原生 Blender `CURVE + Bevel + Normal Proxy` 脚本通过 Python AST 语法校验。
- **结构碎片化降低 85.5%，副法线扭转降低 92.2%**：从 `v2.5` 的 `129.83 ± 44.13` 条匿名薄片收敛至 `18.83 ± 6.79` 条语义命名体积发束（完成全部 4 阶段的 3 个角色为 `25` 束主体 + `5` 缕轮廓碎发）；副法线扭转从 `5.057 ± 0.778°` 降至 `0.3930 ± 0.1211°`（`zigzag_rate = 0.0310 ± 0.0167`）。
- **零 3D GT 下的端到端收敛与诚实基线边界**：仅凭 2D 四视图参考掩码与标准颅骨椭球，无 VLM 的确定性启发式基线在 `3/6` 角色（`Anima_SampleA`、`Anima_SampleC`、`TwistSample_VRM1`）上全部通过 `8/8` 门禁，达到 `0.7741–0.7938` 四视图加权 IoU，且在完全未见 3D GT 顶点的情况下离线 3D 倒角距离（Chamfer Distance）低至 `5.992 mm`（`Anima_SampleA`，`F10 = 0.8735`）与 `7.271 mm`（`Anima_SampleC`，`F10 = 0.7620`）；其余 `3/6` 复杂/不对称发型（`Anima_SampleB`、`SeedSan_VRM1`、`Sharp_Moonlight`）通过 `7/8` 门禁（仅 `macro` 四视图 IoU 为 `0.5788–0.6158`，距 `0.62` 阈值差 `0.0042–0.0412`），精准暴露了固定对称模板在非对称刘海、硬表面头饰过滤与单马尾识别上的语义瓶颈，为外部 VLM 策略介入提供了清晰的红/蓝定位信号。

---

## 2. 极简 7 模块架构与职责边界

`HairCraft-Harness v3` 位于 `mrelay_research/haircraft_harness/`（同步归档至 MRelay 仓库 `research/haircraft_harness/`），仅包含 7 个核心模块及 1 套验证与防 Hack 单元测试套件：

| 模块 | 核心职责 | 关键产物/接口 |
| :--- | :--- | :--- |
| `schema.py` | 4 阶段状态机、归一化 Blender Z-up 头皮坐标系、11 个语义 DSL 动词、状态哈希与校验器 | `HairCraftProgram`, `ClumpSpec`, `ToolAction`, `validate_action`, `apply_action` |
| `geometry_engine.py` | 纯 NumPy/SciPy 闭合流形体积发束扫掠内核、自动颅骨避让、Bishop RMF、自定义法线代理 | `compile_program_to_mesh`, `get_bevel_profile_uv`, `export_compiled_obj` |
| `blender_compiler.py` | 1:1 确定性原生 Blender Python 脚本编译器（无损 `CURVE` + `bevel_object` + `DATA_TRANSFER`） | `compile_to_blender_py`, `verify_blender_script_ast` |
| `som_renderer.py` | 正交深度缓冲光栅化、解析颅骨椭球遮挡（无 3D GT）、3×4 Set-of-Marks 视觉诊断拼图 | `rasterize_model_view`, `render_som_diagnostic_panel`, `encode_rgb_to_png_b64` |
| `verifier.py` | 4 维度 8 门禁 3D/2D 防 Hack 诊断器（零 3D GT 泄漏）+ 严格事后离线 3D GT 审计 | `verify_program_stage`, `DiagnosticReport`, `audit_against_gt_3d_offline` |
| `env.py` | 事务型 Gym/Agent 交互环境（支持 `rollback` 与 JSONL 日志）+ 模型无关 VLM 适配器 | `HairCraftEnv`, `BaseHairPolicy`, `OpenAICompatVLMPolicy` |
| `tasks.py` | 6 套 VRM 2D 参考数据加载器（严格零 3D GT 传入环境）+ 确定性启发式对照基线策略 | `load_vrm_2d_task`, `HeuristicBlueprintSearchPolicy` |
| `tests/test_haircraft_harness.py` | 5 项核心单元与对抗防 Hack 测试（全量通过，耗时 `3.81 s`） | 零泄漏、防胖头盔、防碎条爆炸、事务回滚确定性、Blender AST 校验 |

---

## 3. 3D 雕塑建模内核设计（对齐 `@kensyouen_Y` 美术工作流）

现有 3D 生成大模型难以稳定产出可编辑动漫头发，根本原因在于直接预测无序网格或点云缺乏强结构先验；而将几何封装为紧凑、可逆的参数化语言与可执行 Blender 脚本，已被实证证明能显著提升结构可控性并降低模型门槛 [cite: 78(344), 12(1248), 13(214,116)]。`HairCraft-Harness v3` 将日系动漫头发美术制作流程固化为 4 阶段语义状态机与 11 个原子动词：

```mermaid
%% caption: Figure 1: Four-stage HairCraftDSL authoring state machine and closed-loop 3D/2D verification flow.
flowchart LR
  S0["Stage 0: Blueprint\n(set_blueprint: 分缝/分区/排除头饰)"] --> S1["Stage 1: Macro\n(set_base_volume + 4..18 粗大型发束)"]
  S1 -->|"8 门禁校验 (IoU >= 0.62)"| S2["Stage 2: Primary\n(split_clump / mirror_clump / edit_clump\n12..45 分层主体发束)"]
  S2 -->|"8 门禁校验 (IoU >= 0.70)"| S3["Stage 3: Detail\n(add_wisp + set_normal_proxy\n<=65 束 + 赛璐璐法线代理)"]
  S3 -->|"8 门禁校验 (IoU >= 0.72)"| S4["Done\n导出 watertight .obj +\n原生 Blender .py"]
  S1 -.->|"rollback / SoM 红蓝定位"| S1
  S2 -.->|"rollback / SoM 红蓝定位"| S2
  S3 -.->|"rollback / SoM 红蓝定位"| S3
```

### 3.1 归一化头皮坐标系与 11 个语义 DSL 动词
所有发束均锚定在标准 Blender Z-up 颅骨椭球坐标系中（`azimuth_deg = 0°` 为正前额 `-Y`，`±90°` 为左右侧，`±180°` 为后脑 `+Y`；`elevation_deg = +90°` 为头顶发旋，`0°` 为眼耳赤道，`-30°` 为后颈），通过 11 个高语义动词驱动状态迁移：
- **架构与基底**：`set_blueprint`（设定发型原型、分缝类型、功能区与需剔除硬表面配饰 `excluded_props`）、`set_base_volume`（生成头皮内衬基底帽，消除发缝露头皮问题）。
- **发束塑形**：`add_clump`、`mirror_clump`、`split_clump`（按大束分裂为次级子束，自动错开叠压层级）、`edit_clump`、`remove_clump`。
- **细节与渲染法线**：`add_wisp`（添加打破剪影的细碎发丝/呆毛）、`set_normal_proxy`（将球面或大型包络法线平滑迁移到发束表面，生成统一二次元赛璐璐天使环高光）。
- **事务与流控**：`advance_stage`（仅在当前阶段零阻塞缺陷时放行）、`rollback`（O(1) 快照回滚并恢复精确 `state_hash`）。

### 3.2 闭合流形体积截面、平台式宽幅渐变与自动物理防穿模
`geometry_engine.py` 在编译阶段从几何构造上杜绝了传统发片模型的三大顽疾：
1. **5 种闭环雕塑截面（Bevel Profiles）**：提供 `diamond_ridge`（7 点菱形高光脊）、`m_ridge`（9 点 M 形双脊宽刘海）、`crescent_arch`（9 点贴颅新月弧）、`thick_prism`（8 点厚棱柱后发帘/双马尾）与 `flat_wisp`（4 点细碎发丝），两端闭合封口，天然满足闭合水密流形（`0` 非流形边、`0` 绕序冲突）。
2. **动漫雕塑平台式渐细曲线（Sculptural Plateau Taper）**：实证调试表明，早期二次衰减（`s^2`）会导致发束中段过早变尖、在发束间留下锯齿状红色三角形空隙；升级后内核强制 `root_t >= 0.45` 并在 `s ≈ 0.72` 之前维持饱满雕塑宽度，仅在末端 ~28% 区间按 `tip_pow = max(2.2, 2.2 * tip_sharpness)` 快速收拢至单顶点锐利发梢，并在 `blender_compiler.py` 中 1:1 映射为 Blender `CURVE` 逐控制点 `radius`。
3. **自动颅骨避让 + 双反射 Bishop RMF**：三层径向间隙（`LAYER_CLEARANCE_MM`: `inner = 2.0 mm`, `mid = 5.5 mm`, `outer = 9.0 mm`）配合解析椭球外推投影，在构造上确保 `0.00%` 颅骨穿模；同时用颅骨外法线约束双反射 Bishop 旋转最小化标架（RMF），消除扭曲翻转（实测 6 角色平均副法线扭转仅 `0.3930 ± 0.1211°`）。
4. **1:1 原生 Blender 编译器**：`blender_compiler.py` 将最终 `HairCraftProgram` 编译为可直接在 Blender 3.6+/4.x 中执行的 Python 脚本（保留无损 Bézier/Poly Curve、截面 Bevel Object、层级集合与 `DATA_TRANSFER` 自定义法线修改器），美术师可直接拖拽控制点微调 [cite: 12(213,1248)]。

---

## 4. 3D/2D 防 Hack 诊断器与 Set-of-Marks 视觉反馈

针对多模态大模型在 3D 空间建模中普遍存在的“缺乏精确空间状态跟踪”和“容易通过投机方式刷高 2D 指标（如用单一胖头盔或数百条薄片糊弄轮廓 IoU）”两大痛点 [cite: 36(135), 18(218), 21(208)]，`verifier.py` 与 `som_renderer.py` 设计了严格零 3D GT 泄漏的 4 维度 8 门禁校验与 3×4 Set-of-Marks 视觉诊断板。

### 4.1 解析颅骨遮挡与 2D 前景人体掩码对齐（零 3D GT 泄漏）
在 2D 角色三视图对齐中，若不考虑头部与颈肩遮挡，后脑勺长发会在正视图中“透视穿脸”，造成刘海轮廓相关系数变负与下巴区域虚假过冲。`som_renderer.py` 在不读取任何 3D GT 网格的前提下，用 **正交射线—标准颅骨椭球解析求交（`scale = 0.985`，`pid = -2`）** 预填充深度缓冲（同时在 SoM 面板中渲染为浅灰白人台素模头），并结合 2D 参考图中已知的非头发角色前景区域 `occluder_mask = (part_mask > 0) & (part_mask != 3)` 遮挡位于颅骨中面之后的背部长发，使 2D 正/侧/背视图的可见发片掩码与参考立绘严格对齐。

### 4.2 四维度 8 门禁防 Hack 规格与复合 RLVR 奖励
`verify_program_stage` 在每一步输出结构化 `DiagnosticReport`（`schema = "haircraft.v3"`，向下兼容 `mrelay.rsi.v2`），其 8 项硬门禁阈值如下：

| 维度 | 门禁名称 | 精确判定阈值 | 防范的典型退化/Hack 行为 |
| :--- | :--- | :--- | :--- |
| **1. 3D 拓扑与物理** | `topology_valid` | `n_non_manifold = 0`, `n_degenerate = 0`, `n_winding_conflicts = 0` | 破面、自翻转、非流形废模 |
| **1. 3D 拓扑与物理** | `zero_skull_penetration` | `skull_penetration_pct <= 0.5%` | 发根/刘海陷入颅骨内部 |
| **1. 3D 拓扑与物理** | `smooth_curves` | `zigzag_rate <= 0.12` 且 `binorm_twist_deg <= 7.5°` | 高频锯齿抖动与麻花翻转 |
| **2. 雕塑结构防 Hack** | `clump_count_in_stage_bounds` | `macro: 4..18`, `primary: 12..45`, `detail/done: 12..65` | 空模（`TOO_FEW_CLUMPS`）或点云碎条刷分（`STRIP_EXPLOSION_HACK`） |
| **2. 雕塑结构防 Hack** | `anti_helmet` | 单束最大面积占比 `<= 34%`（`macro`）/ `<= 24%`（`primary+`）且基底帽占比 `<= 38%` | 胖头盔/大铁帽作弊（`MONOLITHIC_HELMET_CLUMP` / `BASE_HELMET_DOMINANCE`） |
| **2. 雕塑结构防 Hack** | `anti_strip_patch` | 主体发束中位宽度 `median_primary_width_mm >= 12.0 mm` | 细面条/碎布条拼凑（`THIN_STRIP_DEGENERATION`） |
| **3. 多视图几何对齐** | `silhouette_aligned` | 四视图加权 IoU（`0.34*Front + 0.22*Left + 0.22*Right + 0.22*Back`）`>= 0.62 / 0.70 / 0.72` | 轮廓未收敛即强行跳阶段 |
| **4. 渲染法线质量** | `normal_proxy_ready` | `detail/done` 阶段法线代理融合权重 `>= 0.25`（附加 `<2` 碎发警告） | 丢失二次元统一高光、碎片化明暗交界线 |

每一步同时计算有界平滑 RLVR 奖励 $R \in [0, 1]$，结合四视图加权 IoU、距离变换内部吸引项 $L_{\text{DT}}$（$\lambda_{\text{in}} = 4.0$）、前额刘海轮廓相关性（`bangs_r` 与 `bangs_mae_px`）、曲线平滑度以及阻塞/警告惩罚：
$$R = \text{clip}\Big(0.44 \cdot \text{IoU}_{4v} + 0.22 \cdot e^{-18 L_{\text{DT}}} + 0.16 \cdot \big(0.5 \max(0, r_{\text{bangs}}) + 0.5 e^{-\text{MAE}_{\text{bangs}}/18}\big) + 0.18 \cdot S_{\text{smooth}} - 0.12 N_{\text{block}} - 0.03 N_{\text{warn}},\; 0,\; 1\Big)$$

---

## 5. 极简可插拔接口与 10 行外部 VLM 接入示例

`HairCraftEnv` 暴露标准事务接口（`reset` / `step` / `rollback` / `export_blender_script` / `export_obj`），每步自动写入标准 JSONL 轨迹日志（含 `character_id`, `step`, `stage`, `state_hash`, `action`, `action_applied`, `reward`, `passed`, `blocking_count`, `metrics`, `som_image_path`），可直接接入任何现成的 GRPO/RLVR/RSI 飞轮。以下为使用内置零依赖适配器 `OpenAICompatVLMPolicy` 接入任意本地（vLLM / SGLang / Ollama）或云端 OpenAI 兼容多模态模型的完整 10 行示例：

```python
from pathlib import Path
from haircraft_harness import HairCraftEnv, OpenAICompatVLMPolicy, load_vrm_2d_task

task = load_vrm_2d_task("Anima_SampleA", Path("data/vrm_sheets"))
env = HairCraftEnv(max_steps=80, work_dir=Path("out/som"), log_jsonl_path=Path("out/traj.jsonl"))
policy = OpenAICompatVLMPolicy(base_url="http://localhost:8000/v1", model="Qwen/Qwen2.5-VL-7B-Instruct")

obs = env.reset(task.character_id, task.skull, task.views_obs)
done = False
while not done:
    obs, reward, done, info = env.step(policy.select_action(obs))
env.export_blender_script(Path("out/Anima_SampleA_blender.py"))
env.export_obj(Path("out/Anima_SampleA.obj"))
```

---

## 6. 6 套去头 VRM 角色实证验证与跨版本对比

### 6.1 单元测试与防 Hack 对抗验证
在 `mrelay_research/` 下运行 `PYTHONPATH=. pytest -v haircraft_harness/tests/test_haircraft_harness.py`，**5/5 项测试全部通过（耗时 `3.81 s`）**：
1. 零 3D GT 泄漏与 `HairCraftProgram` 状态哈希一致性校验；
2. 对抗性“胖头盔”作弊触发 `MONOLITHIC_HELMET_CLUMP` 阻塞拦截；
3. 对抗性“薄片数量爆炸”作弊触发 `STRIP_EXPLOSION_HACK` / `THIN_STRIP_DEGENERATION` 阻塞拦截；
4. `HairCraftEnv.rollback(steps=k)` 精确恢复历史拓扑与 `state_hash`；
5. `compile_to_blender_py` 导出脚本通过严格 Python AST 编译校验与原生 Blender Curve/Bevel 节点完整性检查。

### 6.2 6 角色端到端基准测试明细（`GT` vs `HairCard-IR v2.5` vs `HairCraft-Harness v3`）

在 6 套去头 VRM 角色上执行 `haircraft_harness/run_v3_validation.py`（总计 `198.87 s`，单角色 `28.49–42.17 s`，记录 `437` 步 JSONL 轨迹）。下表所有数值均直接读取自磁盘验证文件 `data/haircraft_v3_benchmark.csv`、`data/hair_ir_v25_ablation.csv` 与 `data/hair_only_forensic_audit.csv`（注意：`v2.5` 为依赖 3D 点云切片拟合的旧基线，而 `v3` 在推演期间 **严格零 3D GT 输入**，表中 `Offline CD / F10` 仅在回合结束后离线评测）：

| 角色 (`character_id`) | 最终阶段 / 门禁 (`v3`) | 4-View IoU (`v3`) | Front / Back IoU (`v3`) | Bangs `r` / MAE (px, `v3`) | 部件数 (`GT` / `v2.5` / `v3`+Wisp) | 副法线扭转 (°) (`v2.5` -> `v3`) | 非流形边 / 穿模% (`v3`) | 离线 3D CD (mm) / `F10` (`v3`, 零3D输入) | Blender AST |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Anima_SampleA` | `done` (`8/8`) | **0.7741** | 0.7795 / 0.8548 | 0.0640 / 12.94 | 75 / 102 / **25** (+5) | 4.764 -> **0.471** | **0 / 0.00%** | **5.992 / 0.8735** | Pass |
| `Anima_SampleB` | `macro` (`7/8`) | 0.6158 | 0.5529 / 0.7119 | 0.0031 / 14.20 | 76 / 205 / **14** (+0) | 6.079 -> **0.526** | **0 / 0.00%** | 48.421 / 0.3906 | Pass |
| `Anima_SampleC` | `done` (`8/8`) | **0.7938** | 0.7718 / 0.8599 | 0.0171 / 12.42 | 118 / 85 / **25** (+5) | 4.543 -> **0.473** | **0 / 0.00%** | **7.271 / 0.7620** | Pass |
| `SeedSan_VRM1` | `macro` (`7/8`) | 0.5923 | 0.5776 / 0.6724 | 0.3328 / 15.79 | 23 / 119 / **12** (+0) | 5.455 -> **0.256** | **0 / 0.00%** | 16.395 / 0.6165 | Pass |
| `Sharp_Moonlight` | `macro` (`7/8`) | 0.5788 | 0.6359 / 0.7776 | 0.2695 / 14.81 | 56 / 110 / **12** (+0) | 5.552 -> **0.237** | **0 / 0.00%** | 18.603 / 0.5022 | Pass |
| `TwistSample_VRM1` | `done` (`8/8`) | **0.7938** | 0.7842 / 0.8959 | **0.5810 / 9.32** | 26 / 158 / **25** (+5) | 3.950 -> **0.395** | **0 / 0.00%** | 16.551 / 0.5778 | Pass |
| **6 角色均值 ± SD** | **3/6 全通 (8/8)** | **0.6914 ± 0.1059** | **0.6836 ± 0.1074 / 0.7954 ± 0.0897** | **0.2113 ± 0.2270 / 13.25 ± 2.28** | **62.3 / 129.83 ± 44.13 / 18.83 ± 6.79** | **5.057 ± 0.778 -> 0.3930 ± 0.1211** | **0 / 0.00%** | **18.8722 ± 15.3962 / 0.6204 ± 0.1748** | **6/6** |

*补充结构与几何聚合统计（`n = 6`，mean ± SD，min–max）*：
- 三角面数 `n_tris`：`4932.0 ± 1369.6`（`3532–6172`，高度轻量化，直接适用于实时引擎）；
- 主体发束中位宽度 `median_primary_width_mm`：`44.90 ± 14.80 mm`（`30.04–59.00 mm`，全员远高于 `12.0 mm` 防碎条下限）；
- 最大单束面积占比 `max_clump_area_pct`：`10.50 ± 2.12%`（`8.77–13.70%`），基底帽占比 `base_volume_area_pct`：`11.84 ± 2.69%`（`8.62–14.48%`），全员远低于胖头盔上限；
- 锯齿率 `zigzag_rate`：`0.0310 ± 0.0167`（`0.0000–0.0449`），平均法线跳变角 `mean_edge_normal_jump_deg`：`17.30 ± 0.64°`（`normal_proxy_blend = 0.65`）；
- RLVR 复合奖励 `reward`：`0.6754 ± 0.1230`（`0.5555–0.8144`），`dt_loss`：`0.0013 ± 0.0008`（`0.0005–0.0026`）。

### 6.3 视觉诊断与跨范式形态对比

![Figure 2: HairCraft-Harness v3 progressive 4-stage Set-of-Marks visual progression on Anima_SampleA and TwistSample_VRM1.](assets/haircraft_v3_som_stages.png)

如图 2 所示，`Anima_SampleA` 与 `TwistSample_VRM1` 完整呈现了 `Macro -> Primary -> Detail` 的递进雕塑过程：发束在解析浅灰白颅骨人台上清晰分束、带有明显菱形/棱柱高光脊，且底行红/蓝误差图直接将少量残留刘海缺口与发尾偏差精准定位到具体发束编号。

![Figure 3: Six-character comparison across 2D reference sheets, HairCard-IR v2.5 point-cloud strip fitting, HairCraft-Harness v3 sculpted clumps, and v3 Red/Blue diagnostic error overlays.](assets/haircraft_v3_vs_v25_gallery.png)

如图 3 的 6 角色横向画廊所示，对比 `v2.5` 的百余条细碎薄片，`v3` 在 `Anima_SampleA`、`Anima_SampleC` 与 `TwistSample_VRM1` 上呈现出了清晰的动漫立体雕塑块面与饱满轮廓；同时，后 3 个角色的底行红/蓝误差图清晰暴露了无 VLM 启发式策略的精确失效位置。

---

## 7. 诚实的失败模式分析与外部 VLM 策略介入路径

需要明确指出：`run_v3_validation.py` 中的 `HeuristicBlueprintSearchPolicy` 仅是一个 **不含任何视觉语言理解能力的确定性 2D 对称启发式基线**，用于在无 GPU/无外部 API 环境下验证建模内核与检测器链路是否闭环。它在 3 个更复杂的角色上卡在 `macro` 阶段（`7/8` 门禁通过，仅差 `0.0042–0.0412` 达到 `0.62` 四视图 IoU），其原因对后续接入 VLM 策略具有直接的工程指导价值：

1. **`Anima_SampleB`（`weighted_4v_iou = 0.6158`，离线 3D CD `48.421 mm` 异常高值）**：该 VRoid 模型将头部两侧巨大的硬表面缎带尖角直接打包进了头发材质（`PART_HAIR == 3`），同时具有宽幅外展的低双马尾。确定性基线没有把头饰硬捏成头发（图 3 顶部角落的显著红色区域），且对宽幅双马尾外展角度估计不足；一旦接入外部 VLM，可在 Stage 0 将尖角明确写入 `excluded_props` 并在 Stage 1 调大 `tail_L / tail_R` 的 `flare_deg` 与 `width_mm`。
2. **`SeedSan_VRM1`（`weighted_4v_iou = 0.5923`，离线 3D CD `16.395 mm`）**：该角色为“短波波头 + 单根细长低垂马尾”复合结构。纯 2D 掩码高度启发式将其误判为对称 `long_straight`，导致两侧发束过度下拉（蓝色过冲），而正后方单束低马尾覆盖不足（红色漏检）。VLM 只需看一眼 SoM 诊断图即可在 Stage 0 选定 `ponytail` 原型并保留短侧发 + 单根 `tail_C`。
3. **`Sharp_Moonlight`（`weighted_4v_iou = 0.5788`，左右侧视图 IoU 仅 `0.4391 / 0.4312`）**：该角色具有明显的非对称斜刘海与不对称侧发层次，对称预设蓝图天然无法贴合。VLM 策略可根据红/蓝定位提示，直接调用 `edit_clump` 非对称调整单侧刘海偏角与长度。

**总结**：`HairCraft-Harness v3` 已经彻底打通了 **“艺术家级体积雕塑内核 + 零泄漏 3D/2D 防 Hack 门禁 + 红蓝 SoM 空间反馈 + 原生 Blender 导出”** 的底层基础设施。下一步只需通过第 5 节的 10 行接口接入本地开源或云端强多模态 VLM 策略模型，并结合现成的 RLVR 飞轮做多步试错迭代，即可直接攻克上述非对称与复合发型难题。

---

## References
<!-- citation_style: ieee; numbering: sequential -->

[1] Y. He et al., [**CHARM: Control-point-based 3D Anime Hairstyle Auto-Regressive Modeling**](https://doi.org/10.1145/3757377.3763912), *SIGGRAPH Asia Conference Papers*, 2025. 10.1145/3757377.3763912

[2] Y. Wang, Z. Wang, Y. Wu, Y. Ma, and D. Xu, [**SAFE-Hair: Scalp-Anchored Fields for Exportable Single-View Hair Reconstruction**](https://doi.org/10.48550/arxiv.2611.12037), *arXiv*, 2026. 10.48550/arxiv.2611.12037

[3] S. Zhang, C. Jiang, Z. Li, and J. Deng, [**ShapeCraft: LLM Agents for Structured, Textured and Interactive 3D Modeling**](https://doi.org/10.52202/085713-2181), *neural information processing systems*, 2025. 10.52202/085713-2181

[4] S. Lu, C. Guan, N. A. Dinh, I. Lang, A. Holtzman, and R. Hanocka, [**LL3M: Large Language 3D Modelers**](https://doi.org/10.48550/arxiv.2508.08228), *arXiv*, 2025. 10.48550/arxiv.2508.08228

[5] R. K. Luu and M. J. Buehler, [**Bioinspired123D: Generative 3D Modeling System for Bioinspired Structures**](https://openalex.org/W7148178880), *AI for Science*, 2026.

[6] H. Ji, K. Aditya, S. Escalante, and Y. Qiu, [**CodeGen-3D: A Benchmark for Evaluating LLMs in Zero-Shot and Iterative 3D Modeling in Blender**](https://doi.org/10.1109/access.2026.3654948), *IEEE Access*, 2026. 10.1109/access.2026.3654948

[7] K. Alrashedy, P. Tambwekar, Z. Zaidi, M. Langwasser, W. Xu, and M. C. Gombolay, [**Generating CAD Code with Vision-Language Models for 3D Designs**](https://doi.org/10.48550/arxiv.2410.05340), *International Conference on Learning Representations*, 2025. 10.48550/arxiv.2410.05340
