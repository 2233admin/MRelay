# MRelay

让 Agent 在 Blender 5.3 里建模、布光、出图和交付资产的管线。人说要什么，Agent 动手做，工具负责量尺寸、查错误、存版本。

| 手机（光滑塑料、玻璃、毛绒） | 井盖（铸铁浮雕、积水、石板） |
|---|---|
| ![手机](evals/lookdev/phone.webp) | ![井盖](evals/lookdev/manhole.webp) |

两张都由仓库里的脚本从零搭建，用 EEVEE 和 Blender 合成器出图，没有人工修图，一条命令就能重出。

- **工作台**：原版 InfHeartOS 界面（GPL-3.0-only，整体移植），人在里面对话、审批和看结果。
- **制作后端**：建模管线、网格验收、参考图比对、制作计划与 Rust 批量建模，在工作台的 Agent 对话里调用。
- **操作层**：通过 MCP 供 Claude Code 等外部 Agent 调用，可在无界面的 Blender 里运行。

默认离线，每次外发先确认并留记录。

## 模型更新以后，它还有什么用

模型会越来越会画、会写脚本，但下面这些事不会因为模型变强就消失，MRelay 只做这一类：

- **尺子**：成品合不合格由程序量，不听模型自己说。网格有没有破洞、布线对不对、渲染比上一版差在哪，都有数字和位置。
- **标准件**：素体、头型、配方、材质和基准场景能重复使用，今天做的角色明天换个模型接着做。
- **手**：每个操作有固定的参数和结果，能撤销，能重放，同样的输入得到同样的画面。
- **交付**：FBX、USD、GLB、DNA、分层 PSD 和 EXR，下游软件认的是格式。
- **安全**：审批、检查点、出网白名单和记录。Agent 越能干，越需要这些。

加新功能前先问一句：模型强十倍，这个还需要吗？只是替模型想步骤的，不做成功能，写进技能说明，随时能删。工具有没有用靠消融说话：同一件事，有工具做一遍，没工具做一遍，见 [evals/ablation](evals/ablation/README.md)。

## 能做什么

| 方面 | 能力 | 主要操作 |
|---|---|---|
| 看图 | 从参考图反推相机，把平面摊平描线，比出渲染差在哪 | `lookdev.picture_camera` `picture_flatten` `picture_compare` |
| 建模 | 分步建模，每步检查；布尔、阵列、散布、对齐 | `model.step` `model.gate` `geometry.*` |
| 角色 | 素体、头、头发、衣服、绑定；对照原画检查 | `character.*` |
| 程序化 | 带参数的配方，一次出一批 | `recipe.build` `recipe.variants` |
| 衣服 | 看图写二维板片（JSON），出版图、缝合上身、用 ZOZO 解算器显卡解算、查穿插和没合拢的缝；用 Newton 让衣服跟着动作飘 | `tailor.sheet` `dress` `solve` `status` `check`，[做法](research/garment/README.md) |
| 渲染 | 三渲二两套风格（带真实光照的、赛璐璐的）、描边、动画电影画面 | `lookdev.toon_apply` `toon_film` |
| 贴图 | 无缝贴图、环境全景、浮雕网格 | `lookdev.make_texture` `make_environment` `relief_mesh` |
| 镜头 | 相机、景深、切镜、出视频 | `shots.*` |
| 交付 | 跨软件格式，附检查报告 | `delivery.*` |

共约 300 个操作，28 个技能说明。

**现在还做不到的**：通用关键帧动画（转头、表情、变焦）；没有主光的室内的卡通打光；雾；把积水这类画面效果只给某一个物体。进度见 [issue 76](https://github.com/2233admin/MRelay/issues/76)。

## 自带的资产

| 资产 | 数量 | 用途 |
|---|---|---|
| 体型 | 7 种 | 女孩、男孩、小孩，和 6、7 头身的少女、少年、成女、成男 |
| 头型、长发、素体 | 各 1 | 角色的起点 |
| 配方 | 3 个 | 台灯、人偶、穿裙装的 Q 版角色 |
| 渲染基准 | 2 个场景 | 改了渲染以后，自动查有没有变坏 |

每一件的来历、许可、参数和用法见 [docs/资产.md](docs/资产.md)。别人的模型和参考图不进仓库。

## 安装

1. 生成扩展包：`blender --command extension build --source-dir src/mrelay`。
2. Blender 5.3：编辑 → 偏好设置 → 获取扩展 → 右上角菜单 → 从磁盘安装，选中生成的 zip，启用 MRelay。
3. 在 3D 视图用 InfHeartOS 面板或 **Alt+`** 打开工作台。
4. 偏好设置的 **MRelay** 页：项目目录、本机服务端口、外网白名单、Agent 权限、MCP 接入。

平台：Windows x64、macOS 11+ Apple Silicon。Linux 可以打开工作台查看和截图，文字输入回调、多选与着色器特效不可用。

装过旧版 `MRelay` 或 `MRelayStudio` 插件的，请先停用，两边的操作名相同。

## 缺失的素材

`git` 里还缺 3 个原版 `.blend`（环境球预设、Colorista 调色节点），曾被 `.gitignore` 误排除。从装有原版的目录或旧扩展包恢复，按 SHA256 核验后写入：

```
python tools/restore_assets.py <MRelayStudio 目录或 MRelay-0.2.0.zip>
```

没有它们时，环境球预设和 Colorista 调色会报错，其余功能不受影响。

## 建模管线

在工作台对话里输入 `/mesh-workflow 为 Body 建模，三角面少于 12000，要求封闭、UV 和材质`。Agent 用 `mrelay_model_step` 逐步建模，用只读的 `mrelay_pipeline_gate` 检查，失败时按对象和位置修复。细节见 [mesh-workflow](src/mrelay/infheart/native/skills/bundled/mesh-workflow/SKILL.md)。

Agent 通道用 Rust 写成，源码在 [rust/](rust/README.md)，随扩展附带 Windows x64、Apple 芯片 Mac 和 Linux x64 的编译结果。

## 程序化资产

模型存成带参数的配方，一次生成一批不同的版本：`recipe.save`、`recipe.build`、`recipe.variants`。分道具、角色、场景三类，自带 `desk_lamp`、`doll`、`doll_dress`。做法见技能 [procedural-assets](src/mrelay/agent/skills/bundled/procedural-assets/SKILL.md) 和 [character-modeling](src/mrelay/agent/skills/bundled/character-modeling/SKILL.md)。

## 卡通渲染

`lookdev.toon_apply` 把角色按部位换成三渲二材质，配套主光、粗细有变化的描边、笔触勾线、材质球测试图、眼睛透刘海、短毛、脸部阴影图、反射图、材质包、明暗色带、阴影配色表、头发双层高光、按颜色认金属、暗部跟随环境色、明暗跟头骨转、ACES 色彩管理和整帧后处理，随时能还原。`lookdev.toon_export` 把材质写成 MaterialX，另附同一套公式的网页 GLSL、虚幻 HLSL 和预览网页，`lookdev.toon_import` 读回来。`lookdev.toon_film` 一步把当前镜头做成动画电影的画面；`lookdev.picture_camera`、`picture_flatten`、`picture_compare` 照参考图反推相机、摊平描线、报出渲染差在哪。`lookdev.toon_tool` 提供距离形状和运算、坐标变换、噪声、OKLab 色带、六边形、旋涡、水波和分凹凸的曲率，其中能当蒙版的（形状、运算、噪声、六边形、水波、曲率）写 `into` 就能直接叠到材质的某个输入上，色带、坐标变换和旋涡放进材质后自己接线（形状、六边形、旋涡的着色器取自 [Goo Engine](https://github.com/dillongoostudios/goo-engine)，GPL）。`lookdev.shader_nodes` 把 GLSL 或 HLSL 代码变成 Blender 节点组。`lookdev.pencil_lines` 画线：外轮廓、内轮廓、相交、硬边、材质分界各有粗细，有笔压、远近变细、铅笔毛笔蜡笔、虚线和多个线集；`lookdev.pencil_render` 单独出线或存 SVG；`lookdev.pencil_zones` 是多级平涂、排线和笔触铺色的材质；`lookdev.pencil_paint` 把画面变成水彩或水粉。与 Pencil+ 4 的逐项对照见 [线条对照](docs/线条对照.md)。做法见技能 [toon-rendering](src/mrelay/agent/skills/bundled/toon-rendering/SKILL.md)。

效果清单参考 [TalosShader](https://github.com/nekochan1122/TalosShader_koikatsu)（nekochan1122）和 [Character Material Bridge](https://github.com/X-I-Y-A-G/character-material-bridge-blender)（开发者：新杨XIYAG、死夢めぐり）的功能说明。明暗色带、阴影配色、头发高光、金属反光和暗部天光的算法是看它的终末地材质节点图学的，影调曲线是照它的调色结果拟合的，数值对着它的渲染调过。都供研究学习；节点和代码自己写，不含它们的着色器、贴图和游戏素材。

脸部阴影图的五官识别和 SDF 合成直接用了 [Anime Face SDF Baker](https://github.com/Timeless0720/Anime-Face-SDF-Baker) 1.2.0（作者 Timeless0720，GPL-3.0-or-later）的源码，在 `src/mrelay/lookdev/afsb/`，改动写在各文件开头。

线条的功能划分参照 [PSOFT Pencil+ 4](https://docs.psoft.co.jp/plb400w/en/latest/index.html) 的公开手册，没有用它的代码和素材。水彩参照公开论文：颜料浓淡公式来自 Bousseau 等 2006 年的 *Interactive watercolor rendering with temporal coherence and abstraction*，边缘积色、渗色和纸纹的拆法来自 Montesdeoca 等 2016、2017 年的论文，节点自己写。

## 联网与数据

- 默认不联网：不检查更新、不拉公告、不上传设备信息、不在云端保留生成图片，问题反馈默认不附带提示词与日志。
- 外网请求须在 Blender 中开启“允许联网”，主机在 MRelay 页的白名单中，且只走 HTTPS。
- 带内容的外网请求（上传图片、提交生成、远程模型对话）须逐次确认，或在 MRelay 页为该主机开启长期许可。
- 所有外发记录在项目的 `.mrelay/egress.jsonl`，可在 MRelay 面板的出网记录里查看。
- Agent 没有 shell、Blender 内 Python、桌面控制和网页工具；它读写文件只限项目目录。

## 外部 Agent

MRelay 在 Blender 内提供只监听本机、带令牌的 MCP 服务。偏好设置 MRelay 页启用后，用面板里的“复制客户端配置”把配置粘贴到 Claude Code 等客户端。说明见 [docs/MCP.md](docs/MCP.md) 与 [docs/Agent模式方案.md](docs/Agent模式方案.md)。

### 做一个角色

`asset.start` 建一个资产，之后按固定顺序做：拆件描线、素体、眼睛和嘴、头发、衣服、鞋和配饰、绑定、上色。每一步再拆成部件（素体 25 个部位，衣服头发一件一个），按大形、结构、布线、细节四遍做，先整体后局部。每一步过了检查才能发布成一个不再变的版本，后一步只用已发布的版本。版本、检查结果和你的意见都在项目的 `assets/<名字>/` 里。

### 不开 Blender 直接用

客户端配置指向扩展里的 `bin/<平台>/rust-blender-mcp`，环境变量 `MRELAY_PROJECT` 指向项目目录。Agent 自己启动一个没有窗口的 Blender，做完给你一张图。源码在 [rust/](rust/README.md)，耗时见 [evals/latency](evals/latency/README.md)。

想在视窗里看它做：让 Agent 启动时开窗口（`session launch`，`headless=false`）。窗口里只有灰模，没有面板，镜头跟着模型走。

想看着光标一步步点：

```
blender --enable-event-simulate --python tools/headless.py -- --project <目录> --allow-edits --show
```

## 文档

- [架构与安全规则](docs/架构.md)
- [功能清单与出网审计](docs/功能完整性对照.md)（明细见 `docs/inventory/`）
- [设计规范](docs/设计规范.md)
- [线条和手绘材质：与 Pencil+ 4 的对照](docs/线条对照.md)
- [手绘背景：反推机位、花田小屋和逐项消融](docs/手绘背景.md)
- [自带的资产](docs/资产.md)
- 原版文件出处：`docs/provenance/原包文件索引.csv`

## 开发

```
uv run --python 3.13 --with numpy --with pytest --with pytest-timeout pytest          # 单元测试与边界门
python -m pytest tests/blender                                                          # 需要 bpy 5.3 和 OpenImageIO
python tests/native/test_pipeline_tool.py                                               # 制作后端，每个脚本单独运行
uvx ruff check . && uvx ruff format --check .
python evals/lookdev/run.py all --out D:/tmp/look --check                               # 渲染有没有变坏，约 2 分钟，需要 bpy 5.3
```

改了材质、灯光或画面效果，先跑最后一条。没过会说是哪一块的颜色或细节变了；变化是有意的，就用 `--accept` 存成新基准，和代码一起提交。

绑定按 MetaHuman 的标准做，见 [绑定规范](docs/绑定规范.md)。绑好的角色可以交付成 FBX、USD、GLB 和 DNA。DNA 读写和表情求解来自 Epic Games 的 [OpenRigLogic](https://github.com/EpicGames/OpenRigLogic)（MIT），感谢开源。

许可：GPL-3.0-only，见 `LICENSE` 与 `src/mrelay/infheart/THIRD_PARTY_NOTICES.md`。

## 致谢

- [qinglong-CPP3Dmodeling-skills](https://github.com/sdbds/qinglong-CPP3Dmodeling-skills)，青龙（@sdbds），AGPL-3.0。头发流程里的露脸重合标准、逐关验收、局部不许倒退和独立评审学自这个项目；它的脸部检查原样放在 `src/mrelay/character/groom/qinglong/`，带着自己的许可证，`groom.second` 用独立进程调用。
- 头发工具用了谁的东西、学了谁的做法，见[借物表](docs/借物表.md)。
