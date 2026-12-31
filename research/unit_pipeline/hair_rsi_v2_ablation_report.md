# 为什么“量化了特征仍做不出二次元头发”？——面向 Data RSI / Env RSI 的 HairCard-IR v2 与 Per-Lock RLVR 三组对照消融报告

## 1. 核心结论与根因诊断

前序实验暴露了一个尖锐问题：即使已经完成去头（head-removed）的真实二次元 VRM 发片量化、特征工程与第一版 `HairCard-RLVR-Env v1` 闭环，AI 依然只能生成“不塌成胖头盔、但明显没学到参考图真实发簇走向与层次”的近似模型。对比形式化数学（如 Lean 4 定理证明）与二次元 3D 头发建卡，AI 在数学难题上的突破与在 3D 头发上的受挫，本质上不是“缺乏算法或特征工程”，而是 **Data RSI / Env RSI 四个结构要素的错配**：

1. **表征与动作空间不可逆（Representation Bottleneck）**：数学证明的语法树与目标完全同构；而 `v1` 用 15 个全局旋钮驱动预设扇区发片，无法表达任意空间弯曲、交叉分层与多尺度非对称发簇。近期 3D 二次元发型建模研究表明，将每张发片编码为紧凑、可逆的控制点序列（如 CHARM 的 5 参数控制点“发型语言”[cite: 78(344,614)] 或 HairDeck 的发片集合表示[cite: 665(939,941)]）才是同时捕获局部几何与全局拓扑的前提。
2. **观测信号严重欠定（Observation Deficit）**：`v1` 仅输入 5 视角二值轮廓掩码（binary silhouette），从数学上无法区分凸包深度、表面法线朝向与重叠分层，导致优化器在大量几何错误解上同样拿到高剪影 IoU。3D 头发重建文献一致指出，必须引入方向场/切线图、深度图与多视角几何先验（如 HairStep 的发丝-深度中间表征[cite: 162(620,686)]、HairOrbit 的多视角深度感知[cite: 9(542)]、Auto Hair Card Extraction 的切线-深度-覆盖联合约束[cite: 669(878)]）才能消除深度与朝向歧义。
3. **验证器缺少逐发簇归因与可微梯度（Credit Assignment Gap）**：`v1` 只能对整头模型打全局标量分，VLM 策略不知道具体哪一绺发片浮空、穿模或法线翻转。受 ReCAD 分层图元接口 + SFT/RL 两阶段训练[cite: 68(952,953,954)]、CADDesigner 符号与视觉双反馈[cite: 66(955)]、IR3D-Bench 代理逆渲染[cite: 104(956)] 及 CADCodeVerify 迭代校验[cite: 21(193,191)] 启发，必须把动作空间升级为 **逐发簇控制点 DSL（Per-Lock Control-Point DSL）**，并辅以本地 GPU 可微光栅化连续精修。
4. **Data RSI 语料闭环断裂**：没有可逆 IR，就无法把高质量艺术家 VRM 资产无损转译为 VLM 的 SFT 示范语料，也无法把环境试错轨迹蒸馏成可复用的 RLVR 偏好对。

为严格验证以上因果论断，我们在 **6 个去头真实二次元 VRM 角色**上执行了三组对照消融实验（`v1` vs `v2` vs `IR-v2 Ceiling`），其中 **`v2` 严格零 3D GT 泄露**（推理与 RLVR 环境仅接收 9 视角 2D 深度/世界法线/掩码与标准颅骨椭球参数，绝不读取 GT 网格顶点、面片或发片 ID）。实验结果表明：

- **世界坐标 3D Chamfer Distance（W-CD）均值大幅下降 58.1%**：由 `v1` 的 `11.337 ± 5.473 mm` 降至 `v2` 的 `4.745 ± 1.250 mm`，关闭了至可逆表征上限 `IR-v2 Ceiling`（`4.470 ± 1.563 mm`）之间 **96.0%** 的差距。
- **世界坐标高精度覆盖与法线对齐**：`v2` 的 `World F-Score@10mm` 达到 `0.936 ± 0.052`（逼近 `IR-v2 Ceiling` 的 `0.946 ± 0.046`），`World Normal Error` 达到 `21.812 ± 4.885°`（甚至低于 `IR-v2` 直接拟合离散 GT 片的 `26.100 ± 10.015°`），5 视角轮廓 IoU 由 `0.788` 跃升至 `0.941`，正面刘海半区 IoU 由 `0.664` 提升至 `0.829`。
- **彻底解决跨角色特征坍缩**：跨角色 Rank-1 几何检索命中率由 `v1` 的 `5/6` 提升至 `v2` 的 **`6/6`**（多样性比 `1.278`），刘海发梢相关性 `r` 由 `0.306`（含负相关 `-0.359`）提升至 `0.494`（全部 6 个角色均为正相关 `[0.216, 0.804]`），刘海发梢 MAE 由 `15.210 px` 降至 `11.203 px`。
- **RSI 象限全线迁入 Q1**：`v1` 仅有 `4/6` 维度位于第一象限（`Front_Bangs` 与 `Silhouette_5View` 卡在 `Q2_ActivationNeeded`）；`v2` 在全部 **`6/6`** 维度（9 视角轮廓、深度对齐、法线对齐、顶面防头盔、多尺度发片拓扑、颅骨防穿模）均实现 `6/6`（100%）通过，全部迁入 `Q1_HighAI_LowHuman`。

---

## 2. 系统架构与核心技术升级

### 2.1 `HairCard-IR v2`：数值稳健的可逆控制点发片表征
参考 CHARM 的控制点参数化思想[cite: 78(344)] 与 `@kensyouen_Y` 的二次元低面/曲线发片规范，`unit_pipeline/hair_control_point_ir.py` 定义了统一的可逆数据结构 `HairCardToken` 与 `HairstyleIR`：

- **每条发片（Lock / Card）的参数化**：沿发根到发梢采样 `K` 个控制站（`IR-v2` 编码取 `K=12`，`v2` 流线追踪取 `K=10`），每个站编码中心点坐标 `(x, y, z)`、表面法线 `n`、发片宽度 `w`、截面弧度/卷曲 `arch` 及侧向扭转 `roll`，并采用 **PCHIP 保形分段三次插值**（替代传统三次样条）防止控制点间龙格振荡，同时在站点高斯加权中采用偏移距离（shifted-distance）数值稳定化消除下溢导致的原点尖刺。
- **双通道消费**：同一份 `HairstyleIR` 既可毫秒级解码为三角网格送入 RLVR 渲染验证器，也可通过 `unit_pipeline/blender_exports/import_haircard_ir_blender.py` 无头导入 Blender 生成 **Curve + Bevel** 曲线发片并执行 `@kensyouen_Y` 风格的 **NPR 球面法线传递（Normal Transfer）**，直接兼容人工微调与游戏/VRM 管线。

### 2.2 `HairCard-RLVR-Env v2`：纯 2D 多视角深度/法线观测 + 流线追踪 + Per-Lock DSL
`unit_pipeline/hair_rlvr_v2_pipeline.py` 彻底重构了无 3D GT 泄露的逆渲染环境：

1. **向量化精确 9 视角深度/法线光栅化器**：对 9 个标定相机视角（正/左/右/背/斜前/斜后/俯仰角）执行分块精确重心坐标 Z-Buffer 光栅化，输出 `(mask, depth_m, normal_world)` 观测张量，6 角色完整消融耗时由 >600 s 压缩至 `226.6 s`。
2. **定向表面融合与流线（Streamline）发根-发梢追踪**：摒弃早期会导致“鱼鳞状过度切碎”（139–334 块碎瓦片）的各向同性 BFS 区域生长，改用 **11 mm 步长双向流线追踪**：允许沿头顶曲率平滑过渡（单步法线点积 `dot(N_next, N_cur) >= 0.70`，支持 `>100°` 整体包覆），但在发簇锐利折痕与 `9.5 mm` 深度跳变处自动切断，随后沿横向走廊（前/侧/后半宽上限 `13/16/19 mm`）汇聚发片宽度，并对末端施加二次元尖梢收窄（`0.68x -> 0.22x`）。该升级使发片数由 `139–334` 碎块收敛为 `101–174` 条连续飘逸发带（Top-1 发片面积占比由 `2.0%` 恢复至 `4.5%`，贴合 `IR-v2` 艺术家水平 `3.9%`）。
3. **5 步逐发簇 RLVR DSL 闭环**：环境对外暴露确定性 7 门控校验（9 视角 IoU、深度 MAE、法线角误差、最大单片面积占比、多尺度发片计数、颅骨穿模率、综合奖励 `R`），策略每步执行结构化 DSL 操作（`spawn_missing_locks` 补全漏检发簇、`refine_lock_ctrl` 精修单绺控制点坐标/法线、`adjust_lock_width` 调整单绺宽度），仅在验证器奖励严格提升且不破坏硬约束时接收提交。6 角色共产生 `30` 步 RLVR 轨迹（`16` 步接收、`14` 步打回）。

### 2.3 本地开源 VLM 策略接口与 GPU 可微发片精修器（Data RSI 闭环）
`unit_pipeline/diffcard_gpu_trainer.py` 提供完全可本地部署（零闭源 API）的生产组件：
- **`LocalOpenVLMPerLockDSLPolicy`**：基于标准 OpenAI 兼容协议对接本地 vLLM / Ollama / SGLang / llama.cpp 开源视觉语言模型（如 Qwen2.5-VL / InternVL），读取多视角误差热力图与逐发簇诊断 JSON，输出可执行 Per-Lock DSL 动作。
- **`DifferentiableHairCardOptimizer`**：基于 PyTorch（已在当前环境通过 `torch_available=True` 编译与烟雾测试）的本地 GPU 可微渲染优化器，参考 Auto Hair Card Extraction[cite: 669(878)] 联合优化控制点位置、宽度与法线，以弥合真实单图上游多视角扩散（如 Era3D / Wonder3D / Hunyuan3D）带来的视角间几何微差。
- **Data RSI 语料自动导出**：已导出 `data/hair_rsi_v2_sft_corpus.jsonl`（6 条艺术家 `IR-v2` 示范语料，共 728 条发片 Token）与 `data/hair_rsi_v2_rlvr_dsl.jsonl`（30 条带奖励差分与接收/拒绝标签的 RLVR 轨迹）。

---

## 3. 三组对照消融实验结果（`n = 6` 去头真实 VRM）

### 3.1 总体定量对比（均值 ± 标准差 `[最小值, 最大值]`）

所有指标均直接由 `data/hair_rsi_v2_ablation.csv` 与 `data/hair_rsi_v2_ablation.json` 程序化汇总输出。为保证与 `v1` 严格可比，表内同时保留与 `v1` 口径完全一致的**头顶对齐指标（Crown-Aligned）**以及无对齐偏移干扰的**世界坐标指标（World）**：

| Metric | v1 (15-Knob + Mask) | v2 (MVDN + IR-v2 + Per-Lock RLVR) | IR-v2 Ceiling (GT Encoded) |
|:---|:---|:---|:---|
| World 3D CD (mm) | 11.337 ± 5.473 [6.680, 20.330] | 4.745 ± 1.250 [3.130, 5.830] | 4.470 ± 1.563 [2.330, 6.640] |
| World F-Score@5mm | — | 0.641 ± 0.189 [0.483, 0.883] | 0.725 ± 0.205 [0.462, 0.973] |
| World F-Score@10mm | — | 0.936 ± 0.052 [0.874, 0.994] | 0.946 ± 0.046 [0.867, 0.999] |
| World Normal Err (deg) | — | 21.812 ± 4.885 [13.990, 28.620] | 26.100 ± 10.015 [14.460, 37.690] |
| Crown-Aligned 3D CD (mm) | 13.517 ± 5.679 [7.080, 21.070] | 7.672 ± 3.922 [3.520, 14.030] | 5.595 ± 1.668 [2.980, 7.580] |
| Crown-Aligned F-Score@5mm | 0.306 ± 0.168 [0.123, 0.559] | 0.433 ± 0.265 [0.168, 0.830] | 0.576 ± 0.218 [0.347, 0.924] |
| Crown-Aligned F-Score@10mm | 0.545 ± 0.200 [0.297, 0.815] | 0.756 ± 0.244 [0.405, 0.993] | 0.905 ± 0.080 [0.801, 0.999] |
| Crown-Aligned Normal Err (deg) | 29.622 ± 6.328 [20.470, 35.630] | 24.613 ± 7.185 [13.990, 34.490] | 28.280 ± 9.609 [17.410, 39.910] |
| Front-Zone CD (mm) | 11.347 ± 5.620 [5.630, 18.280] | 8.103 ± 3.961 [3.990, 14.650] | — |
| 5-View Hair IoU | 0.788 ± 0.065 [0.680, 0.854] | 0.941 ± 0.019 [0.917, 0.966] | 0.946 ± 0.028 [0.909, 0.980] |
| Front-Half IoU (Bangs Cutout) | 0.664 ± 0.131 [0.459, 0.787] | 0.829 ± 0.034 [0.795, 0.880] | 0.825 ± 0.058 [0.754, 0.908] |
| Bangs Tip Corr r | 0.306 ± 0.461 [-0.359, 0.893] | 0.494 ± 0.239 [0.216, 0.804] | 0.470 ± 0.219 [0.175, 0.700] |
| Bangs Tip MAE (px) | 15.210 ± 10.796 [6.370, 35.850] | 11.203 ± 4.227 [5.920, 16.030] | 12.972 ± 9.098 [5.750, 30.320] |
| Top-1 Card Share (%) | 6.917 ± 4.023 [2.500, 11.700] | 4.500 ± 1.432 [3.200, 6.700] | 3.867 ± 1.786 [1.800, 7.000] |
| Card Count | GT: 62.333 ± 35.646 [23.000, 118.000] | 127.500 ± 30.898 [101.000, 174.000] | 120.500 ± 19.170 [99.000, 151.000] |

- **跨角色几何识别率（Anti-Collapse Retrieval）**：`v1 = 5/6`（diversity ratio `1.207`）-> `v2 = 6/6`（diversity ratio `1.278`）| `IR-v2 = 6/6`（diversity ratio `1.053`）；GT 角色间几何差异均值 `38.89 mm`。
- **`v2` 9 视角推理遥测（零 3D GT）**：9 视角 IoU `0.9329 ± 0.0198 [0.9061, 0.9559]`、9 视角深度 MAE `1.977 ± 0.755 mm [1.120, 2.940]`、9 视角法线角误差 `13.412 ± 2.582° [9.830, 17.230]`、颅骨穿模率 `0.118 ± 0.290%`（5/6 角色为 `0.00%`，`SeedSan_VRM1` 为 `0.71%`）、RLVR 综合奖励 `0.8892 ± 0.0259 [0.8573, 0.9232]`。

### 3.2 逐角色对照明细

| Character | GT Cards | v1 W-CD (mm) | v2 W-CD (mm) | IR-v2 W-CD (mm) | v2 W-F10 | v1->v2 5v-IoU | v1->v2 Front-IoU | v1->v2 Bangs r | v2 Cards (Fine) | v2 Reward |
|:---|---:|---:|---:|---:|---:|:---|:---|:---|:---|---:|
| Anima_SampleA | 75 | 6.89 | 3.13 | 3.11 | 0.994 | 0.846 -> 0.956 | 0.766 -> 0.862 | 0.893 -> 0.804 | 119 (56) | 0.9232 |
| Anima_SampleB | 76 | 20.33 | 5.40 | 6.64 | 0.956 | 0.680 -> 0.921 | 0.459 -> 0.808 | 0.013 -> 0.252 | 174 (83) | 0.8665 |
| Anima_SampleC | 118 | 8.17 | 3.16 | 2.33 | 0.991 | 0.791 -> 0.938 | 0.787 -> 0.880 | 0.636 -> 0.601 | 103 (43) | 0.9040 |
| SeedSan_VRM1 | 23 | 6.68 | 5.38 | 4.75 | 0.883 | 0.806 -> 0.945 | 0.740 -> 0.814 | 0.127 -> 0.216 | 101 (39) | 0.9067 |
| Sharp_Moonlight | 56 | 15.43 | 5.83 | 4.52 | 0.874 | 0.754 -> 0.917 | 0.551 -> 0.812 | -0.359 -> 0.683 | 110 (39) | 0.8573 |
| TwistSample_VRM1 | 26 | 10.52 | 5.57 | 5.47 | 0.921 | 0.854 -> 0.966 | 0.679 -> 0.795 | 0.529 -> 0.410 | 158 (59) | 0.8775 |

**关键个案观察**：
- **`Anima_SampleB` 与 `Sharp_Moonlight`（长发/厚分层困难样本）**：`v1` 的世界坐标 CD 高达 `20.33 mm` 与 `15.43 mm`（刘海相关性低至 `0.013` 和 `-0.359`）；升级到 `v2` 后，世界坐标 CD 骤降至 `5.40 mm` 与 `5.83 mm`，`Sharp_Moonlight` 的刘海相关性由负值 `-0.359` 翻正至 `+0.683`，正面半区 IoU 由 `0.551` 提升至 `0.812`。
- **`Anima_SampleA` 与 `Anima_SampleC`（精细中短发/高密度发片）**：`v2` 世界坐标 CD 达到 `3.13 mm` 与 `3.16 mm`、`World F-Score@10mm` 达 `0.994` 与 `0.991`，与 `IR-v2 Ceiling`（`3.11 mm` / `2.33 mm`）几乎重合，接近同期单图/发根锚定头发建模前沿方法 SAFE-Hair 的 `3.28 mm` 量级[cite: 36(537)]。

### 3.3 Data RSI 四象限迁移（`v1` -> `v2`）

| 评估维度 | v1 通过率 & 象限 | v2 通过率 & 象限 | 迁移驱动机制 |
|:---|:---|:---|:---|
| 多视角轮廓一致性 | `4/6` (`0.667`, `Q2_ActivationNeeded`) | `6/6` (`1.000`, `Q1_HighAI_LowHuman`) | 9 视角精确 Z-Buffer + 缺失发簇 `spawn_missing_locks` |
| 深度几何对齐 | 未观测（盲区） | `6/6` (`1.000`, `Q1_HighAI_LowHuman`) | 2D 多视角深度反投影融合（9 视角 MAE `1.98 mm`） |
| 表面法线对齐 | `5/6` (`0.833`, `Q1_HighAI_LowHuman`) | `6/6` (`1.000`, `Q1_HighAI_LowHuman`) | 2D 世界法线场指导流线追踪与切线/法线站拟合（误差 `13.41°`） |
| 正面刘海 / 防头盔 | 刘海 `4/6` (`Q2`) / 防头盔 `6/6` (`Q1`) | `6/6` (`1.000`, `Q1_HighAI_LowHuman`) | 逐发簇控制点替代全局旋钮，Top-1 占比 `4.5%` |
| 多尺度发片拓扑 | `6/6` (`1.000`, `Q1_HighAI_LowHuman`) | `6/6` (`1.000`, `Q1_HighAI_LowHuman`) | 流线宽/细发带分离（均值 `127.5` 片，含 `53.2` 细发片） |
| 颅骨穿模约束 | `6/6` (`1.000`, `Q1_HighAI_LowHuman`) | `6/6` (`1.000`, `Q1_HighAI_LowHuman`) | 5/6 角色 `0.00%` 穿模，最大值仅 `0.71%` |

---

## 4. 坦诚的科学局限与端到端部署路径

实证数据证明“表征 + 观测 + 逐发簇验证闭环”确实攻破了 `v1` 的核心天花板，但在投入真实单张二次元立绘到生产级 VRM 资产时，仍有三项必须直面的科学边界：

1. **可见表层与被遮挡内层的物理边界**：纯 2D 多视角深度/法线观测只能重建相机可见外层发片，无法直接“看穿”厚双马尾或厚重后发帘背后的内层暗发——这与 Auto Hair Card Extraction 指出的“基于可见切线、深度与掩码的损失函数无法显式约束致密分层头发内部结构”完全一致[cite: 669(879)]。这正是 `Sharp_Moonlight`（世界坐标 CD 仅 `5.83 mm`，但因 GT 含大量深层内发面片导致头顶中位数 Y 对齐偏移，Crown-Aligned CD 仍为 `14.03 mm`）和 `Anima_SampleB`（世界坐标 CD `5.40 mm`，对齐 CD `10.39 mm`）出现双口径差异的物理原因。
2. **标定多视角观测 vs. 单图扩散先验噪声**：本次消融输入的是无视角冲突的标定 9 视角深度/法线图；真实单图场景需串联本地开源多视角扩散模型（如 Era3D / Wonder3D / Hunyuan3D）生成伪多视角图，不可避免存在跨视角几何漂移。因此本地 GPU 部署阶段必须启用 `diffcard_gpu_trainer.py` 中的 `DifferentiableHairCardOptimizer` 与 `LocalOpenVLMPerLockDSLPolicy` 联合做跨视角一致性折衷，并参考 SAFE-Hair 的头皮锚定不可见区域先验[cite: 36(499)] 与 Neural Haircut 的头-发分离遮挡处理[cite: 381(923)] 补全背侧与内层。
3. **跨角色艺术风格泛化仍依赖 Data RSI 规模化**：与 HairStep 在稀有复杂发型上受限于合成数据规模和多样性的现象类似[cite: 162(620)]，当前语料仅有 6 个高质量 VRM 角色（728 条发片 Token）。接下来应利用已打通的 `hair_control_point_ir.py` + `hair_rlvr_v2_pipeline.py` 自动化流水线，对数百至数千套开源/授权 VRM 资产批量执行“IR-v2 编码 + RLVR 轨迹采样”，持续扩充 `SFT + RLVR` 双语料库，将本地开源 VLM 策略与 HairDeck 风格发片集合扩散模型[cite: 665(939)] 推进至真正高泛化的第一象限。

---

## 5. 可复现产物清单与本地运行命令

- **核心模块**：
  - `mrelay_research/unit_pipeline/hair_control_point_ir.py`：`HairCard-IR v2` 可逆控制点编码/PCHIP 解码与 Blender Curve+Bevel 导出器。
  - `mrelay_research/unit_pipeline/hair_rlvr_v2_pipeline.py`：向量化 9 视角深度/法线光栅化、流线追踪、`HairCard-RLVR-Env v2` 与三组对照消融主程序。
  - `mrelay_research/unit_pipeline/diffcard_gpu_trainer.py`：PyTorch 本地 GPU 可微发片精修器、OpenAI 兼容本地开源 VLM Per-Lock DSL 策略接口及 Data RSI 语料导出器。
  - `mrelay_research/unit_pipeline/blender_exports/import_haircard_ir_blender.py`：Blender 无头导入脚本（Curve+Bevel + `@kensyouen_Y` 风格球面法线传递）。
- **数据与可视化产物**：
  - `mrelay_research/data/hair_rsi_v2_ablation.csv` & `mrelay_research/data/hair_rsi_v2_ablation.json`
  - `mrelay_research/data/vrm_hair_ir_v2_corpus.json`（6 角色 728 条发片）
  - `mrelay_research/data/hair_rlvr_v2_trajectories.jsonl`（30 步 RLVR 轨迹：16 接收 / 14 打回）
  - `mrelay_research/data/hair_rsi_v2_sft_corpus.jsonl` & `mrelay_research/data/hair_rsi_v2_rlvr_dsl.jsonl`
  - `mrelay_research/assets/hair_rsi_v2_ablation_gallery.png` / `.svg`
  - `mrelay_research/assets/hair_rsi_v2_ablation_metrics.png` / `.svg`
- **复现命令**：
  ```bash
  cd mrelay_research
  python3 -u unit_pipeline/hair_rlvr_v2_pipeline.py
  python3 -m unit_pipeline.diffcard_gpu_trainer
  blender --background --python unit_pipeline/blender_exports/import_haircard_ir_blender.py -- assets/hair_rlvr_v2_meshes/Anima_SampleA_v2_ir.json output.blend
  ```

## References
<!-- citation_style: ieee; numbering: sequential -->

[1] Y. He et al., [**CHARM: Control-point-based 3D Anime Hairstyle Auto-Regressive Modeling**](https://doi.org/10.1145/3757377.3763912), *SIGGRAPH Asia Conference Papers*, 2025. 10.1145/3757377.3763912

[2] Y. He, Y. Wei, W. Zhao, C. Chen, Y. Zhou, and Y.-J. Liu, [**HairDeck: Animation-Ready Stylized Hair Cards from a Single Image - arXiv**](https://arxiv.org/html/2610.40599v1), *arxiv.org*, 2026. 10.48550/arxiv.2610.40599

[3] Y. Zheng et al., [**HairStep: Transfer Synthetic to Real Using Strand and Depth Maps for Single-View 3D Hair Modeling**](https://doi.org/10.48550/arxiv.2303.02700), *IEEE Computer Society Conference on Computer Vision and Pattern Recognition/Proceedings - IEEE Computer Society Conference on Computer Vision and Pattern Recognition/Proceedings*, 2023. 10.48550/arxiv.2303.02700

[4] L. Jin, Y. Zheng, B. Tong, Y. Qiu, Z. Xie, and H. Li, [**HairOrbit: Multi-view Aware 3D Hair Modeling from Single Portraits**](https://openalex.org/W7151673564), *Lecture Notes in Computer Science*, 2026.

[5] Z. Zheng et al., [**Auto Hair Card Extraction for Smooth Hair with Differentiable Rendering**](https://doi.org/10.48550/arxiv.2505.18805), *ACM Transactions on Graphics*, 2025. 10.48550/arxiv.2505.18805

[6] J. Li, Y. Luo, Y. Lou, and X. Zhou, [**ReCAD: Reinforcement Learning Enhanced Parametric CAD Model Generation with Vision-Language Models**](https://openalex.org/W7113915832), *arXiv*, 2025.

[7] F. Fan et al., [**CADDesigner: Conceptual CAD model generation with a general-purpose agent**](https://doi.org/10.1016/j.cad.2026.104087), *Computer-Aided Design*, 2026. 10.1016/j.cad.2026.104087

[8] H. Liu et al., [**IR3D-Bench: Evaluating Vision-Language Model Scene Understanding as Agentic Inverse Rendering**](https://doi.org/10.52202/085713-0249), *neural information processing systems*, 2025. 10.52202/085713-0249

[9] K. Alrashedy, P. Tambwekar, Z. Zaidi, M. Langwasser, W. Xu, and M. C. Gombolay, [**Generating CAD Code with Vision-Language Models for 3D Designs**](https://doi.org/10.48550/arxiv.2410.05340), *International Conference on Learning Representations*, 2025. 10.48550/arxiv.2410.05340

[10] Y. Wang, Z. Wang, Y. Wu, Y. Ma, and D. Xu, [**SAFE-Hair: Scalp-Anchored Fields for Exportable Single-View Hair Reconstruction**](https://doi.org/10.48550/arxiv.2611.12037), *arXiv*, 2026. 10.48550/arxiv.2611.12037

[11] V. Sklyarova, J. Chelishev, A. Dogaru, I. Medvedev, V. Lempitsky, and E. Zakharov, [**Neural Haircut: Prior-Guided Strand-Based Hair Reconstruction - arXiv**](https://arxiv.org/html/2306.05872v2), *arxiv.org*, 2023. 10.48550/arxiv.2306.05872
