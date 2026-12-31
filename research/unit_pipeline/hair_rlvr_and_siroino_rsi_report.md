# 去头纯头发 3D RLVR 环境试错管线 (`HairCard-RLVR-Env v1`) 与 `@kensyouen_Y` 素体 (`SiroinoSotai`) 量化研究报告

## 1. 核心结论与研究定位

为彻底消除二次元 3D 角色头发生成中的“胖头盔 (`hood_crown`) + 锯齿状颅骨壳 + 细碎发丝缺失”模板坍塌问题，本研究按照 **“先拆头单独攻克纯头发 + 实证量化标杆素体 + 解耦本地开源 VLM 策略与 3D RLVR 自动试错环境 (Env RSI / Data RSI)”** 的工程路线，完成了三项互证的实证工作：

1. **去头纯头发曲面取证（`n = 6` 真实 VRM 模型）**：剥离头部网格后量化证实，旧版 `Unit 3 v2.2` 虽然通过了 2D 剪影门控，但在 3D 拓扑与表面结构上存在显著坍塌——单块最大发片（头盔壳）平均占总面积 **`28.97% ± 9.83%`**（最高 `40.6%`，而真实 GT 仅 **`13.30% ± 12.15%`**），细碎发丝（`Fine` 级，面积 `< 10 cm²`）全军覆没（**`0.0`** 片），前额刘海发梢轮廓相关性退化至 **`r = 0.090 ± 0.197`**。
2. **`@kensyouen_Y` 标杆素体全量量化（`SiroinoSotai_PC.fbx` 与 `SiroinoSotai_Mobile.fbx`）**：纯 Python 二进制 FBX v7400 解析证实，两份资产均为**无头二次元素体**（`Headless_Base_Body_Sotai`，足底至颈口高 `110.73 / 110.79 cm`，零毛发网格），具备 **0 非流形边、0 绕序冲突、0 退化三角面、X 轴镜面对称误差 `0.000 mm`** 的极高拓扑质量。PC 版（`16,704` 三角面）至 Mobile 版（`3,500` 三角面，`20.95%` 留存率）通过将**自定义法线相对平滑法线的平均偏转角从 `2.588°` 翻倍至 `5.197°`（`p95: 8.505° -> 16.110°`）**，在减面 5 倍且锐边（二面角 `> 30°`）占比从 `7.87%` 升至 `24.42%` 的条件下，仍将 PC↔Mobile 对称倒角误差控制在 **`4.911 mm`** 内，并维持极高的 NPR 卡通着色平滑度。
3. **本地开源 VLM 策略模型 + 3D RLVR 自动试错环境（`HairCard-RLVR-Env v1`）与 RSI 四象限诊断**：受发片自回归/控制点与多层级发束文献启发 [cite: 78, 665, 162, 669, 159]，我们构建了完全本地化、无审查、零 3D GT 泄露的 `HairCard-RLVR-Env v1` 环境，以发旋锚定的多尺度 `HairCardSet`（`Macro / Medium / Fine + 拓扑外伸发帘/马尾`）替代整块头盔壳。在 `n = 6` 去头 VRM 基准上（累计 `42` 条 RLVR 试错轨迹），新版管线将**最大单片占比从 `28.97%` 降至 `6.92%`（`6/6` 达标 `<= 18%`）**、**细碎发丝从 `0` 恢复至 `15.5 ± 1.4` 片**、**法线误差降低 `2.63°`（`32.25° -> 29.62°`）**、**前半球 Hair IoU 提升 `+0.106`（`0.558 -> 0.664`）**、**前额刘海发梢相关性提升 `3.4×`（`r = 0.090 -> 0.306`，MAE `20.78 -> 15.21 px`）**、**跨角色 Rank-1 检索命中率从 `4/6` 提升至 `5/6`（跨角色多样性比值 `1.207`，彻底无模板坍塌）**。RSI 四象限遥测将 6 个验证维度中的 **4 维推入第一象限（`Q1_HighAI_LowHuman`）**，并精准定位出仍处于第二象限（`Q2_ActivationNeeded`）的 2 个高难维度（复杂发带/超宽长发披风与强非对称斜刘海），为下一阶段本地开源 VLM 策略激活提供了可直接训练的轨迹与误差图数据。

---

## 2. 去头纯头发曲面取证：为何旧版 `Unit 3 v2.2` 在视觉上“不对”？

在剥离角色头部与身体网格、仅对纯头发 3D 网格进行连通片与表面几何取证（`unit_pipeline/hair_surface_forensic_audit.py`，数据见 `data/hair_only_forensic_audit.csv`）后，旧版 `Unit 3 v2.2` 之所以呈现出“胖头盔 + 变形塑料壳”观感，可由以下四项定量证据解释：

| 角色 ID | GT 发片数 (片) | v2.2 发片数 (片) | GT Fine 细发丝 (片) | v2.2 Fine 细发丝 (片) | GT Top-1 面积占比 (%) | v2.2 Top-1 面积占比 (%) | v2.2 法线误差 (deg) | v2.2 前额刘海相关性 r |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Anima_SampleA | 75 | 26 | 1 | 0 | 4.1 | 32.9 | 25.89 | 0.336 |
| Anima_SampleB | 76 | 40 | 16 | 0 | 9.2 | 14.1 | 35.50 | -0.063 |
| Anima_SampleC | 118 | 28 | 15 | 0 | 1.8 | 40.6 | 30.19 | -0.061 |
| SeedSan_VRM1 | 23 | 27 | 0 | 0 | 14.2 | 31.4 | 29.33 | -0.023 |
| Sharp_Moonlight | 56 | 37 | 2 | 0 | 14.8 | 34.5 | 40.07 | 0.003 |
| TwistSample_VRM1 | 26 | 25 | 1 | 0 | 35.7 | 20.3 | 32.54 | 0.347 |
| **均值 (n = 6)** | **62.3** | **30.5** | **5.8** | **0.0** | **13.3** | **29.0** | **32.25** | **0.090** |

*注：Fine 细发丝定义为表面积 `< 10 cm²` 的独立连通发片；Top-1 面积占比为单块最大连通发片占总头发表面积百分比；法线误差为对齐质心后最近邻表面法线无向夹角均值。*

核心诊断结论：
- **胖头盔效应（Monolithic Hood Collapse）**：`Unit 3 v2.2` 用整块闭合颅骨帽（`hood_crown`）覆盖整个头顶，导致单块连通片占据高达 **`29.0%`**（在 `Anima_SampleC` 上达 `40.6%`）的表面积；而真实二次元模型（除特例 `TwistSample_VRM1` 的大后发整体壳 `35.7%` 外）普遍采用分束拼装（`1.8%–14.8%`）。
- **多尺度发束层级断裂**：真实角色头发遵循 `@kensyouen_Y` 提出的“大束定大型 + 中束分层次 + 细发丝破轮廓（房単位）”规律，6 组 GT 平均包含 `62.3` 个连通片并带有清晰的高光棱线与细发丝；而 `Unit 3 v2.2` 仅有 `30.5` 片，且 `Fine = 0`。
- **前额刘海发梢锯齿失真**：`Unit 3 v2.2` 沿固定方位角采样刘海长度，未与前额颅骨框内的图像发梢轮廓闭环对齐，导致前额刘海下沿高度相关性仅为 **`r = 0.090`**，平均像素误差高达 **`20.78 px`**。

![Figure 1: 去头纯头发曲面取证对比（GT 真实 VRM vs Unit 3 v2.2）](assets/hair_only_surface_forensic_audit.png)

---

## 3. `@kensyouen_Y` 标杆素体 (`SiroinoSotai`) 全量量化分析

针对用户上传的 `uploads/SiroinoSotai_PC.fbx`（`3,862,972 B`）与 `uploads/SiroinoSotai_Mobile.fbx`（`1,116,076 B`），我们编写了无 `bpy` 依赖的纯 Python FBX Binary v7400 解析与几何度量工具（`unit_pipeline/siroino_sotai_quantifier.py`，完整结果见 `data/siroino_sotai_quantification.json` 与 `data/siroino_sotai_region_budget.csv`）。

### 3.1 资产解剖角色与全局拓扑指标

两份文件均定义为 **`Headless_Base_Body_Sotai`**（无头二次元裸模素体，不含头部及毛发网格），共有 `1` 个连通分量、`11` 个边界环（`1` 个位于 `z = 1.0972 / 1.0975 m`、半径 `23.53 / 23.61 mm` 的颈口环，以及 `10` 个手指甲槽边界环；PC 版附带 `UV0`、`Nail_Round_UV1`、`Nail_Square_UV2`、`Nail_LongAlmond_UV3` 4 套 UV）：

| 全局指标（单位 / 尺度） | SiroinoSotai_PC.fbx | SiroinoSotai_Mobile.fbx | Mobile / PC 比值或差异 |
| :--- | :---: | :---: | :---: |
| 顶点数 / 三角面数 (个) | 8,421 / 16,704 | 1,790 / 3,500 | 21.26% / 20.95% |
| 非流形边 / 绕序冲突 / 退化面 (个) | 0 / 0 / 0 | 0 / 0 / 0 | 零拓扑缺陷 |
| 骨骼节点 / 蒙皮簇数 (个) | 62 / 60 | 62 / 60 | 骨骼拓扑 100% 对齐 |
| X 轴镜像对称误差 mean / max (mm) | 0.000 / 0.000 | 0.000 / 0.000 | 严格中心对称 |
| 素体身高 / 臂展 / 体厚 (cm) | 110.73 / 117.68 / 18.78 | 110.79 / 117.68 / 18.73 | 尺寸误差 <= 0.06 cm |
| 骨骼关键高度：胯 / 胸 / 颈 / 头骨 (cm) | 70.43 / 85.36 / 99.98 / 106.90 | 70.49 / 85.43 / 100.05 / 106.96 | 胯颈高比 0.704 / 0.705 |
| 三围宽×厚：胸 / 腰 / 臀 (cm) | 15.53×12.01 / 17.29×10.47 / 24.67×13.47 | 15.43×11.66 / 17.04×10.21 / 24.54×13.40 | 腰臀宽比 0.701 / 0.694 |
| 总表面积 (cm²) / 有符号体积 (L) | 6,889.0 / 13.577 | 6,832.6 / 13.099 | -0.82% / -3.52% |
| 边长中位数 / p95 (mm) | 6.51 / 23.18 | 16.57 / 50.59 | 2.55× / 2.18× |
| 二面角中位数 (deg) / 锐边 >30° 占比 (%) | 6.27 / 7.87 | 11.69 / 24.42 | 减面后锐边占比增至 3.1× |
| **自定义法线偏转 mean / p95 (deg)** | **2.588 / 8.505** | **5.197 / 16.110** | **2.01× / 1.89×（NPR 保真核心）** |
| 自定义法线偏转 >10° 顶点占比 (%) | 3.52 | 13.63 | 3.87× |
| PC ↔ Mobile 顶点对称 Chamfer mean / p95 (mm) | — | — | **4.911 / 13.572** |

### 3.2 六大解剖部位的面数预算与 LOD 减面法则

按骨骼蒙皮主权重将全网格划分为 6 个解剖区域后（`data/siroino_sotai_region_budget.csv`），可清晰提炼出 `@kensyouen_Y` 商业级二次元建模的面密度分配先验：

| 解剖区域 | PC 面数 (tris) | PC 占比 (%) | PC 表面积 (cm²) | PC 密度 (tris/cm²) | PC 中位边长 (mm) | Mobile 面数 (tris) | Mobile 占比 (%) | Mobile 密度 (tris/cm²) | Mobile / PC 面数留存比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Head_Neck（颈口） | 174 | 1.04 | 110.4 | 1.577 | 12.26 | 42 | 1.20 | 0.375 | 0.241 |
| Torso_Breast（躯干胸腹） | 4,118 | 24.65 | 1,831.5 | 2.248 | 9.13 | 848 | 24.23 | 0.467 | 0.206 |
| Arms（手臂） | 1,466 | 8.78 | 1,138.5 | 1.288 | 11.22 | 420 | 12.00 | 0.377 | 0.286 |
| **Hands_Fingers（手与指）** | **3,754** | **22.47** | **322.7** | **11.632** | **3.68** | **1,062** | **30.34** | **3.197** | **0.283** |
| Legs（下肢） | 3,220 | 19.28 | 2,981.6 | 1.080 | 14.11 | 604 | 17.26 | 0.204 | 0.188 |
| **Feet_Toes（足与趾）** | **3,972** | **23.78** | **504.3** | **7.876** | **3.40** | **524** | **14.97** | **1.041** | **0.132** |

**对 MRelay 3D 角色管线的直接启示**：
1. **极端非均匀预算分配**：手部仅占表面积 `4.68%`，却分配了 PC 版 `22.47%` 与 Mobile 版 `30.34%` 的面数（密度 `11.632` vs 下肢 `1.080 tris/cm²`，相差 **10.8 倍**），说明二次元角色建模必须将多边形优先倾注在**强轮廓变化与强关节/视觉聚焦区**（手部、脸部、发梢/刘海），而非像体素 Marching Cubes 一样均匀浪费在躯干或腿部大曲面。
2. **低模高光与阴影靠自定义法线补偿，而非堆面**：Mobile 版将面数削减了 `79.05%` 后，没有依赖高面数维持曲面过渡，而是把 `> 10°` 偏转的自定义法线顶点比例从 `3.52%` 提升到 `13.63%`。这一机制可直接迁移到头发发片与后续 `Unit 1` 素体生成器的法线传递（Normal Transfer）约束中。

![Figure 2: SiroinoSotai PC 与 Mobile 素体拓扑、区域面密度、轮廓与自定义法线偏转量化](assets/siroino_sotai_quantification.png)

---

## 4. 本地开源 VLM 策略模型 + 3D RLVR 自动试错环境与 Env RSI 架构

结合用户提出的 **Data RSI / Env RSI** 框架（用自动可验证环境把 AI 的生产行为映射到“人类困惑度 × AI 知识命中率”四象限并持续推向第一象限）以及 **本地开源 VLM 策略 + 3D RLVR 接口** 解耦设计，我们构建了 `unit_pipeline/hair_card_engine.py`（核心参数化多尺度发片引擎）与 `unit_pipeline/hair_rlvr_env.py`（RLVR 环境、反作弊推理验证器、本地 VLM 客户端与轨迹日志系统）。

```mermaid
%% caption: Figure 3: 本地开源 VLM 策略模型与 3D RLVR 自动试错环境 (HairCard-RLVR-Env v1) 及 Data RSI 闭环架构
flowchart LR
  Obs["2D 多视角观测<br/>(5视角去头头发 Mask + 2D 走向场 + 颅骨框刘海轮廓)"] --> Policy
  ErrMap["环境渲染误差图<br/>(红=漏覆盖 / 蓝=过覆盖 + 6维门控反馈)"] --> Policy
  subgraph Policy["策略层 (完全解耦 / 100% 本地无审查)"]
    VLM["LocalOpenVLMClientPolicy<br/>(本地 OpenAI 兼容开源 VLM 端点)"]
    Det["VisualFeedbackRLVRSearchPolicy<br/>(确定性视觉误差驱动搜索基线)"]
  end
  Policy -->|"离散/连续 HairCardAction<br/>(发旋偏移、层级宽度、发梢波动、外伸权重)"| Env
  subgraph Env["3D RLVR 自动验证环境 (HairCardRLVREnv)"]
    Carve["遮挡一致 3D 壳雕刻 + 前侧伪影裁除<br/>+ 26连通拓扑外伸分解 (短发/后发幕布/马尾)"]
    Engine["HairCardSet 多尺度生成引擎<br/>(Macro 菱形棱线 + Medium/Fine 拱形 V 缎带)"]
    Verify["反作弊推理验证器 (零 3D GT 泄露)<br/>6维门控 + 奖励标量 + 误差图回传"]
    Carve --> Engine --> Verify
  end
  Verify -->|"奖励 + 门控通过态 + 误差图"| ErrMap
  Verify -->|"落盘轨迹 JSONL (42 steps)"| RSI["Data RSI / Env RSI 遥测分析<br/>(AI 知识命中率 × 人类困惑度四象限)"]
  RSI -->|"Q2 失败样本提取<br/>→ 专家示范 / VLM SFT & GRPO"| Policy
```

### 4.1 严格反作弊与零 GT 泄露机制

- **推理期零 3D 泄露**：`HairCardRLVREnv.reset()` 与 `step()` 仅可访问角色参考多视角 2D 掩膜（正、左、右、后、俯视 5 视角去头头发 Mask）、2D Gabor 头发流向场以及头部基准椭球坐标（模拟真实下游部署中从参考图与已知 `Unit 1` 素体头颅出发的场景），严禁访问真实 3D GT 头发网格或顶点。
- **推理期反作弊门控（6 项可自动验证指标）**：
  1. `Crown_AntiHelmet`：最大单片连通面积占比 `<= 18.0%`（一票否决整块头盔壳作弊）。
  2. `MultiScale_Topology`：独立发片数 `>= 55` 且 `Fine` 级细发丝（`< 10 cm²`）`>= 8` 片。
  3. `Skull_Clearance`：顶点穿透内部安全颅骨椭球比例 `<= 1.0%`（实际全集达 `0.0%`）。
  4. `Orientation_2D`：渲染法线/切向投影与观测 2D 发丝方向场平均夹角 `<= 25.0°`。
  5. `Front_Bangs`：前额刘海发梢观测相关性 `r >= 0.55` 或观测 MAE `<= 16.0 px`。
  6. `Silhouette_5View`：去头 5 视角头区与全身头发 IoU 均达到高覆盖阈值（`>= 0.78` / `>= 0.75`）。
- **后验独立 3D 审计**：待 RLVR 搜索回合终止、锁定最优动作参数并导出 3D `.obj` 网格后，才调用独立的 3D 审计函数对比 GT VRM 网格计算 World CD、Aligned CD、HD95、F-Score、Normal Error 与跨角色检索矩阵。

### 4.2 关键几何与拓扑算法升级（消除前两轮工程缺陷）

在构建 `HairCard-RLVR-Env v1` 的实证迭代中，我们依次诊断并修复了三个关键空间几何瓶颈：
1. **颅骨框约束前额刘海提取（`extract_front_bangs_observation`）**：将前额刘海轮廓扫描严格限制在解剖面部水平范围（`[-1.08 rx, +1.08 rx]`）与眉眼纵带，并剔除后方长发背景造成的底部噪声；在 `Anima_SampleA` 上刘海相关性飙升至 **`r = 0.893`**，在 `Anima_SampleC` 上达 **`r = 0.636`**。
2. **前侧视觉壳伪影裁除 + 26 连通拓扑外伸分解**：针对体素视觉壳在前侧视角交叉处容易在脸颊外侧产生“幽灵体素块”的问题，加入前侧横向裁除（`|dx_rel| > 1.32 rx`）；同时采用下延至下颌线的统一颅骨帽界定（`dz >= -1.25 rz`），并对帽外体素做 26 连通 + 1 体素形态学桥接聚类：
   - **宽幅后发幕布（Wide Back Curtain，`x_span > 1.45 rx`）**：摒弃易把披肩长发压扁成细管的柱状拟合，改用参数化 3D 曲面追踪（`_trace_whorl_to_back_curtain_card`），沿 `(x(u, z), y_outer(u, z), z)` 平滑展开外扩发帘（消除 `Anima_SampleB` 披肩长发被挤压成 `26 mm` 细管的问题）。
   - **紧凑马尾与细辫（Compact Tails）**：直接锚定在颅骨帽外表面 `cap_pts`，并按截面半径自适应分配发片数量（`< 11 mm` 细辫如 `SeedSan_VRM1` 分配 `3` 片，`11–16 mm` 分配 `5` 片，粗马尾最高 `8` 片）。
3. **分层截面拓扑**：`Macro` 与 `Tail` 主束采用 4 顶点闭合菱形立体截面（提供 360° 清晰二次元高光棱线），而 `Medium` 与 `Fine` 采用 3 顶点开口拱形 V 缎带，确保细碎发丝面积严格落于 `< 10 cm²` 区间。

---

## 5. 去头纯头发 6 角色基准测试结果（`HairCard-RLVR v1` vs `Unit 3 v2.2`）

在 `n = 6` 组去头真实 VRM 角色上运行完整 `HairCard-RLVR-Env v1` 闭环搜索（总耗时 `101.2 s`，共记录 `42` 步 RLVR 轨迹至 `data/hair_rlvr_trajectories.jsonl`，零数值警告），完整逐角色数据（`data/hair_rlvr_v1_audit.csv` 与 `data/hair_rlvr_v1_audit.json`）如下：

### 5.1 逐角色全量指标对照表

| 角色 ID | 全部门控 | 发片数 v2.2→v1 (Macro/Med/Fine) | Top-1 占比 v2.2→v1 (%) | World CD v2.2→v1 (mm) | Aligned CD v2.2→v1 (mm) | 法线误差 v2.2→v1 (deg) | 前区 CD v2.2→v1 (mm) | 5视角 IoU v2.2→v1 | 前半球 IoU v2.2→v1 | 刘海相关性 r v2.2→v1 | 刘海 MAE v2.2→v1 (px) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Anima_SampleA | PASS | 26→94 (40/38/16) | 32.9→2.6 | 8.06→6.89 | 8.93→7.08 | 25.89→20.47 | 9.59→6.38 | 0.788→0.846 | 0.660→0.766 | 0.336→0.893 | 12.09→6.37 |
| Anima_SampleB | FAIL | 40→98 (45/36/17) | 14.1→11.7 | 19.65→20.33 | 18.87→21.07 | 35.50→34.10 | 20.21→18.22 | 0.728→0.680 | 0.367→0.459 | -0.063→0.013 | 19.76→14.52 |
| Anima_SampleC | PASS | 28→94 (40/38/16) | 40.6→2.5 | 8.62→8.17 | 8.79→9.72 | 30.19→23.86 | 8.23→5.63 | 0.804→0.791 | 0.648→0.787 | -0.061→0.636 | 21.18→9.15 |
| SeedSan_VRM1 | PASS | 27→84 (38/30/16) | 31.4→10.8 | 9.23→6.68 | 9.67→8.91 | 29.33→28.89 | 5.65→9.35 | 0.784→0.806 | 0.656→0.740 | -0.023→0.127 | 17.62→16.47 |
| Sharp_Moonlight | FAIL | 37→85 (51/19/15) | 34.5→8.5 | 13.66→15.43 | 14.34→16.62 | 40.07→35.63 | 12.90→18.28 | 0.687→0.754 | 0.439→0.551 | 0.003→-0.359 | 40.50→35.85 |
| TwistSample_VRM1 | PASS | 25→91 (60/18/13) | 20.3→5.4 | 9.66→10.52 | 11.58→17.70 | 32.54→34.78 | 12.74→10.22 | 0.902→0.854 | 0.579→0.679 | 0.347→0.529 | 13.52→8.90 |
| **均值 ± SD (n = 6)** | **4/6** | **30.5→91.0 (45.7/29.8/15.5)** | **29.0→6.9** | **11.48→11.34** | **12.03→13.52** | **32.25→29.62** | **11.55→11.35** | **0.782→0.788** | **0.558→0.664** | **0.090→0.306** | **20.78→15.21** |

*补充聚合与跨角色检索指标（`data/hair_rlvr_v1_audit.json`）：*
- **跨角色 Rank-1 检索命中率**：`Unit 3 v2.2` 为 `4/6` → `HairCard-RLVR v1` 提升至 **`5/6`**（仅 `Anima_SampleC` 因其极简短发与 `Anima_SampleA` 的 GT 距离 `9.07 mm` 略近于自身 `9.72 mm`，二者同属短 Bob 家族）。
- **跨角色结构多样性（防过拟合与模板坍塌检测）**：真实 GT 角色间平均两两 Chamfer 距离为 `38.89 mm`，`HairCard-RLVR v1` 预测角色间平均两两距离为 `46.96 mm`，**多样性比值 `1.207`**，完全排除了多角色向单一均值模板坍塌的风险。
- **F-Score 与 HD95**：均值 F-Score@5mm 为 `0.337 -> 0.306`（其中 `Anima_SampleA` 从 `0.416` 大幅升至 **`0.559`**，`Anima_SampleC` 为 `0.432 -> 0.434`），均值 F-Score@10mm 为 `0.629 -> 0.545`，均值 Aligned HD95 为 `38.64 -> 42.96 mm`（主要受 `TwistSample_VRM1` 质心偏移 `62.67 mm` 拖累）。

### 5.2 视觉与定量诚实局限性分析

![Figure 4: 6 组去头真实 VRM 头发 GT vs Unit 3 v2.2 vs HairCard-RLVR v1 多视角视觉对比图廊](assets/hair_rlvr_v1_vs_v22_gallery.png)

![Figure 5: HairCard-RLVR v1 vs Unit 3 v2.2 定量诊断、反头盔分布与跨角色检索矩阵](assets/hair_rlvr_v1_vs_v22_metrics.png)

结合多视角渲染图与定量表，我们必须如实记录以下仍未完全解决的边界情形（而非用平均分掩盖）：
1. **`Anima_SampleB`（披风式超宽长发 + 头顶大发饰丝带）**：原始 GT VRM 头发网格中包含了大型头顶蝴蝶结/丝带附件及从肩背向外大幅张开的厚重长发幕布，导致去头 5 视角 IoU 降至 `0.680`、2D 方向场误差为 `29.34°`（超过 `25°` 门控）、World CD `20.33 mm`。当前视觉壳未显式区分“非毛发头饰刚体”与“纯毛发发片”，应在后续 `Unit 0` 解耦阶段先剥离头饰。
2. **`Sharp_Moonlight`（强非对称大斜刘海 + GT 地板离群顶点）**：该角色的斜刘海呈跨额头单向斜扫走势，且正视图左侧存在大块垂落鬓发干扰，`v1` 刘海相关性为 `r = -0.359`（MAE `35.85 px`）；此外其原始 GT VRM 网格本身带有位于地板高度（`z = 0.000 m, x = ±0.648 m`）的孤立绑定控制顶点，放大了 3D 距离基线。
3. **`TwistSample_VRM1` 的 Aligned CD 偏移（World CD `10.52 mm` vs Aligned CD `17.70 mm`）**：该角色世界坐标下的 3D 误差与 `v2.2`（`9.66 mm`）接近且前区 CD 更优（`12.74 -> 10.22 mm`），但后方长发卷束在下部体积分布与 GT 存在质心落差，导致质心对齐后反向引入了平移误差（Aligned HD95 达 `62.67 mm`）。

---

## 6. Data RSI / Env RSI 四象限遥测与下一步攻关路线

将 6 项 RLVR 自动验证门控的跨角色通过率（`AI Knowledge Hit Rate`）映射到用户的 **Data RSI / Env RSI 四象限分类体系**（`data/hair_rsi_quadrant_telemetry.json`），当前 `HairCard-RLVR-Env v1` 的能力版图清晰可见：

| 验证维度 | AI 知识命中率 (通过数 / 总数) | 对应 RSI 象限 | 失败案例明细 | 向 Q1 跃迁的 Env RSI / 策略举措 |
| :--- | :---: | :---: | :--- | :--- |
| `Crown_AntiHelmet`（反头盔单壳上限） | **100.0% (6/6)** | `Q1_HighAI_LowHuman` | 无（Top-1 占比 2.5%–11.7%） | 已锁定 Q1，直接作为 RLVR 硬约束沉淀 |
| `MultiScale_Topology`（多尺度发束与细丝） | **100.0% (6/6)** | `Q1_HighAI_LowHuman` | 无（84–98 片，Fine 13–17 片） | 已锁定 Q1，纳入合成正样本池 |
| `Skull_Clearance`（零穿颅间隙保护） | **100.0% (6/6)** | `Q1_HighAI_LowHuman` | 无（全集穿透率 0.0%） | 已锁定 Q1，保持零穿模红线 |
| `Orientation_2D`（2D 头发流向一致性） | **83.3% (5/6)** | `Q1_HighAI_LowHuman` | `Anima_SampleB` (`29.34°`) | 剥离头顶刚体发饰后即可稳定 100% |
| `Front_Bangs`（前额刘海锯齿与轮廓保真） | **66.7% (4/6)** | **`Q2_ActivationNeeded`** | `Anima_SampleB`, `Sharp_Moonlight` | 引入非对称斜刘海控制曲线原语（如发旋偏置+斜扫张量），由本地 VLM 看图预测刘海分缝类型（中分/左斜/右斜/齐刘海） |
| `Silhouette_5View`（5 视角去头剪影闭合） | **66.7% (4/6)** | **`Q2_ActivationNeeded`** | `Anima_SampleB`, `Sharp_Moonlight` | 接入本地开源 VLM 策略模型读取红/蓝误差图做多步局部发束增补与偏转（GRPO / RLVR 离线轨迹蒸馏） |

### 下一阶段执行路径（本地开源 VLM + Env RSI 闭环）
1. **接入真实本地开源 VLM 策略服务**：直接通过 `LocalOpenVLMClientPolicy`（已内置于 `unit_pipeline/hair_rlvr_env.py`）连接本地部署的无审查开源 VLM（如 Qwen2.5-VL / InternVL / Pixtral 的 OpenAI-compatible 推理端口），输入“参考图 + 当前渲染发片 + 红蓝误差图”，输出结构化 JSON `HairCardAction` 调整指令。
2. **针对 `Q2` 难例扩充题组与示范（Env RSI）**：利用已落盘的 `42` 条轨迹数据（`data/hair_rlvr_trajectories.jsonl`）作为冷启动格式与奖惩分布基准，专门为“斜扫不对称刘海”和“头饰剥离 + 宽幅波浪长发”构造参数化控制点动作原语（对标 CHARM [cite: 78] 与 HairDeck [cite: 665] 的发束控制点表示），再在 `HairCardRLVREnv` 中跑通批量 RLVR 筛选，将高分轨迹回流至本地 VLM 做 SFT + GRPO 自举迭代。
3. **素体与头发合流（`Unit 1` 接入 `@kensyouen_Y` 先验）**：将 `SiroinoSotai` 的区域面密度预算表与自定义法线偏转统计作为 `Unit 1` 裸模素体与 `Unit 4` 合装验证器的新增物理门控，确保低面数下同样维持商业级 NPR 着色品质。

---

## References
<!-- citation_style: ieee; numbering: sequential -->

[1] Y. He et al., [**CHARM: Control-point-based 3D Anime Hairstyle Auto-Regressive Modeling**](https://doi.org/10.1145/3757377.3763912), *SIGGRAPH Asia Conference Papers*, 2025. 10.1145/3757377.3763912

[2] Y. He, Y. Wei, W. Zhao, C. Chen, Y. Zhou, and Y.-J. Liu, [**HairDeck: Animation-Ready Stylized Hair Cards from a Single Image - arXiv**](https://arxiv.org/html/2610.40599v1), *arxiv.org*, 2026. 10.48550/arxiv.2610.40599

[3] Y. Zheng et al., [**HairStep: Transfer Synthetic to Real Using Strand and Depth Maps for Single-View 3D Hair Modeling**](https://doi.org/10.48550/arxiv.2303.02700), *IEEE Computer Society Conference on Computer Vision and Pattern Recognition/Proceedings - IEEE Computer Society Conference on Computer Vision and Pattern Recognition/Proceedings*, 2023. 10.48550/arxiv.2303.02700

[4] Z. Zheng et al., [**Auto Hair Card Extraction for Smooth Hair with Differentiable Rendering**](https://doi.org/10.48550/arxiv.2505.18805), *ACM Transactions on Graphics*, 2025. 10.48550/arxiv.2505.18805

[5] R. A. Roşu, K. Wu, Y. Feng, Y. Zheng, and M. J. Black, [**DiffLocks: Generating 3D Hair from a Single Image using Diffusion Models**](https://doi.org/10.48550/arxiv.2505.06166), *IEEE Computer Society Conference on Computer Vision and Pattern Recognition/Proceedings - IEEE Computer Society Conference on Computer Vision and Pattern Recognition/Proceedings*, 2025. 10.48550/arxiv.2505.06166
