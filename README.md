# MRelay 0.1 · Blender 本地工作台

MRelay 把场景管理、建模、图像处理、镜头、Agent 协作和文件交付放在 Blender 的 3D 视口侧栏。常用建模、渲染、局部替换和文件交换可断网使用，无需账号或模型权重。

## 从参考图搭建角色

已加载正面图时，用 F3 搜索「MRelay · 参考图生成 Q 版女仆」。也可以在 Studio 调用 reference_character 或直接运行 tools/build_character.py。使用同一份网格渲染五个角度，保存可编辑工程，回读 GLB 核对面数与绑定。[输入格式、推断边界与命令行](MRelay/skills/bundled/mesh-workflow/references/character.md)。

统一版沿用 Studio 组件。重新打开 Blender 时重新应用已保存的动效偏好。需要恢复组件布局时，使用工作台菜单里的「恢复工作台组件与动效」。

## LLM 建模管线

在 Studio 中选择 `mesh-workflow`，或输入 `/mesh-workflow 为 Body 建模，三角面少于 12000，要求封闭、UV 和材质`。先核对交付网格清单，用 `mrelay_model_step` 查询参数并按授权逐步建模，使用只读工具 `mrelay_pipeline_gate` 检查当前帧。失败时按对象、阶段和问题位置修复，保留相同条件复检。动画、渲染与引擎验收需要另做。

检查地板与饰面时，请把两者放在同一检查范围。若同向、近乎平行的面局部重叠且间距约 1 毫米以内，报告会列出 `z_fighting_risk` 和对应的对象名、面号。这是导出后可能闪烁的提示，不拦截交付。装饰叠层也可能触发，需在目标引擎复核。若 `surface_scan` 为 `incomplete` 或 `skipped_budget`，请缩小范围，保留需要对照的两侧再查。

制作计划选用该 Skill 时自动启用几何门禁，复核、预览或导出前检查网格。额外的 UV、材质和蒙皮要求需在只读检查时指定。详见 [工作流程](MRelay/skills/bundled/mesh-workflow/SKILL.md)、[工具选择](MRelay/skills/bundled/mesh-workflow/references/modeling-tools.md)和[功能对照](MRelay-Coverage.csv)。

## 安装与项目

1. 在 Blender 5.3 打开「编辑 → 偏好设置 → 插件」，从右上角菜单选择「从磁盘安装」，选中 `MRelay-Blender-0.1.zip` 并启用 MRelay。
2. 在 3D 视口按 N，打开「MRelay」，指定项目目录。默认使用 `~/MRelayProjects/default`。修改已有作品前建议保存工程副本。
3. 在物体模式选择工作对象。需要独立编辑时使用独立副本，跨场景链接会共享对象数据。保存工程时请一并保留外部素材和动画缓存。

## 视口浮窗

启用插件后，在 3D 视口的 Gizmo 开关开启时显示 MRelay。拖动标题栏可移动，点击百分比调整浮窗缩放，点击减号收起。关闭后可在 N 面板的 MRelay 标题旁点击窗口图标重新打开。工作台提供制作规划、对话、技能和定时任务。制作工具菜单可打开建模、镜头、图片转模型、参考画板、图像与视频、分层交付、USD 和场景检查。启动制作前请核对计划中的对象、步骤与交付设置。

技能页可搜索或翻页，选中后可关联规划、填入对话或调用对应的具体操作。19 个内置技能中有 17 个提供直接操作，具体范围以按钮为准。插件开发和桌面操作提供指引。基础几何规划支持五种形状和线性阵列，展开上限 256 件。

## 工作台

在 3D 视口的 MRelay 页顶部选择「规划」「定时」「技能」或「对话」。UI Scale 调整整个 Blender 界面，右上角齿轮可单独调整工作台行高。「项目与场景」可切换项目目录和场景。

## 发送任务

在 MRelay 0.1 面板输入目标。默认单人处理，可分别开启「组队」和「演示」。点「生成计划」后检查计划，再批准执行。执行中可暂停、提问或接管。开启演示的任务结束后可在独立窗口全程回放。

[组队与演示操作](Agent功能对照.md) · [Skills 清单](Skills对照.md) · [MCP 接入](MCP.md)

## 选择工作方式

| 目标 | 入口与操作 |
|---|---|
| 从几何开始 | 在「建模」设置基础几何的尺寸、颜色和位置，按需要添加镜像、倒角、实体化、线性阵列或布尔修改器。布尔操作先选刀具，再选目标。 |
| 处理现有场景 | 在「场景与资产」切换场景、收取文件、保存所选网格或从历史导回结果。用「空间地图」整理场景位置、来源关系和规划连线。规划线只作标记。 |
| 图片或视频参考 | 在「参考画板」选取图片或视频，创建画板场景。在材质预览或渲染视图检查画面。视频随时间线循环播放，画板不导入声音。 |
| 输出图片与短片 | 在「图像与视频」选择相机出图或时间线短片。从当前帧按场景分辨率、帧率和动画渲染。MP4 无声，宽高须为偶数。 |
| 局部替换 | 在「图像与视频」选择原图，设置圆形笔刷或同尺寸黑白蒙版。白色区域用指定颜色或同尺寸图像替换，保留原透明度。结果入库，可继续作为原图。 |
| 编辑贴图 | 用「贴图与环境」处理 8 位 PNG 或 JPEG，生成无缝底色及由图像估算的高度、法线、粗糙度和环境遮蔽。输入透明度会忽略。2∶1 全景可修缝并设为世界环境。 |
| 编排镜头 | 以选区构图，调整焦距、景深、运镜方向和帧区间。可切换相机、设置时间线切镜并渲染预览。 |
| 讲解与复核 | 在「演示与标注」录制选区变化，添加物体或空间标注，按速度或逐步回放指针。回放默认不改变选区。 |

## Agent 协作

在「持续对话 · ACP」提问，可附引用文本和当前场景摘要。对话按项目保存，支持搜索、恢复、引用和取消。用「整理需求」生成需求文本，再点「转到规划」，核对后启动协作。

制作计划可组合三维基础几何，或使用当前选区。按需选择灯光、相机和交付项。执行前检查对象、参数及复核意见，可修订、放弃或按步骤执行。在新场景制作有助于保留原场景。暂停或停止只影响后续步骤，已生成的内容需要自行保留或撤销。

「定时」可按单次、间隔、每日或每周提交需求。到点只发起规划，制作仍需确认。请保持 Blender 打开、项目一致并启用调度。对话、权限、计划历史和执行条件见 [Agent 功能对照](Agent功能对照.md)。外部客户端可按 [MCP 接入说明](MCP.md)读取已导出的报告、提交待审核的操作建议。

## 可选本机服务

| 地址 | 用途 | 所需条件 |
|---|---|---|
| `127.0.0.1:8917` | 内置 ACP 对话、多角色制作规划 | 提供模型列表与对话接口的本地语言模型服务 |
| `127.0.0.1:8192` | 文生图、图生图、蒙版重绘、图生视频与图片转 GLB | ComfyUI、对应工作流所需的节点和兼容权重 |

在「图像与视频」中读取本机模型列表，选择与模式匹配的检查点，提交后按任务编号查询并入库。列表仅表示文件可见。不同模式对模型结构和节点有各自要求。图片转模型使用独立入口，选本地参考图后生成 GLB，在历史中选择导入。偏好设置可指定检查点或可信的 API 工作流文件。自定义图生模型流程需要一个 `LoadImage` 和一个 `SaveGLB` 节点。

权重和推理程序不随插件分发。Windows 服务启停及路径见 [本机服务](local_services/README.md)。服务会保留其输入输出。设置外部 ACP 程序或自定义工作流前请核查来源、文件权限和联网行为。

## 文件交付

- **USD 场景交换**支持 USD、USDA、USDC、USDZ。导出选区或全场景时可选择材质、集合实例、动画、相机和灯光。每批生成独立目录，回读后的图元、动画属性和文件校验值写入 `manifest.json`。导入会新建场景。
- **USD 场景组合**支持引用、载荷、子层与 A/B 变体。切换变体只写镜头层。源资产应统一上轴、单位和时间码速率。请保留文件夹结构，Blender 导入后可能继续读取源文件。
- **分层输出**按选中对象名称升序从底到顶分别渲染，生成 PSD、透明 PNG 和图层清单。多通道 EXR 输出当前视图层的合成、深度、法线和漫反射色。选择 16 位时，深度与法线仍为 32 位。
- **跨软件交换**提供 Houdini OBJ、UE 与 Maya 静态 FBX、Live2D Cubism 分层 PSD 和透明 PNG。Live2D 绑定、变形器和动作需在目标软件制作。详见 [跨软件操作](bridges/README.md)和 [USD 桥接](bridges/USD/README.md)。

## 数据与外部服务

项目内的 `jobs` 保存资产副本，`sessions` 保存生成或规划记录，`conversations` 保存对话，`automation` 保存调度规则，`runs` 保存制作记录。`generation`、`textures`、`passes` 和 `exchange` 分别保存图像视频、贴图、分层文件和跨软件交付物。历史中可能含原图、提示词、对象名和绝对路径。共享前请检查内容。

可选云端 3D 客户端位于源码包的 `optional`，与本地制作分开。使用 Python 3.11 或更高版本，在源码根目录运行 `python -m optional list` 查看任务。执行 `python -m optional run ID --region global` 时将 ID 替换为实际编号，中国站使用 `cn`。自定义项目可在子命令前加 `--root` 和目录。请核对区域、将发送的原图或文字、供应商价格，再确认任务编号。密钥通过隐藏输入或 `TRIPO_API_KEY` 提供。任务处于 `remote` 时重复运行只查询并下载，`uncertain` 或 `submitting` 时先核对供应商记录，避免重复计费。

## 支持范围与许可

Windows、Blender 5.3 后台已验证主要文件交换、相机图片与短片、蒙版替换及指针回放逻辑。目标软件内导入、完整视口交互、不同模型的实际推理和云端付费流程需按部署环境验收。详见 [功能对照](功能对照.md)。

MRelay 以 GPL-3.0-only 分发。许可见 [LICENSE](MRelay/LICENSE)

## Rust 制作计划（Windows x64 和 Apple 芯片 Mac）

Windows x64 使用随包组件。Apple 芯片 Mac 复用已启用的 [Blender MCP (Rust) 0.5.7](https://github.com/EL4CTEO/rust-blender-mcp/releases/tag/v0.5.7) 扩展。将 `rust-blender-mcp-aarch64-apple-darwin.tar.gz` 解压到 `~/Library/Application Support/rust-blender-mcp/bin/`，保留 `rust-blender-mcp` 和 `libbmcp_bridge.dylib` 在同一目录。也可在启动 Blender 前用 `MRELAY_RUST_BIN` 指定可执行文件的绝对路径。请直接指向二进制文件，连接时会校验它和扩展中的桥接文件。断开 MRelay 后独立扩展继续运行。

在 Blender 5.3 单窗口中选择项目，审批计划时勾选「批准时启动本机 Rust（允许编辑）」。可选智能 UV、逐件 AO 与 GLB。填写 Poly Haven 纹理 ID 会联网下载纹理。只读检查可从 MCP 面板启动，使用结束后在该面板断开。

Python 负责审批、灯光、运镜和 USD。Rust 批量创建几何与材质。超过 200 步、局部视图或至少 8 件且形状尺寸组合数不超过总件数一半时，改用 Blender 本地建模，同形同尺寸部件复用模板并保留独立网格。四视图、曝光检查、后台预览与工具记录位于项目 runs 目录。停止任务会保留已完成的修改和文件。

原生组件来自 [rust-blender-mcp 0.5.7](https://github.com/EL4CTEO/rust-blender-mcp/releases/tag/v0.5.7)，许可见 MRelay/mcp/native/LICENSE。用独立进程运行 `blender --factory-startup --python tests/approval_rust.py` 验证制作计划，成功输出 `DONE` 并退出。Mac 上请在 `--python` 前加 `--addons bl_ext.user_default.rust_blender_mcp`，让测试窗口加载该扩展。单独测试 Mac 连接可运行 `python3 tests/mac_rust.py /path/to/Blender.app/Contents/MacOS/Blender`。

## 浮动工作台

**已安装统一版 MRelayStudio 的用户**可保留原版 Studio 界面。关闭 Blender 后在仓库根目录用 PowerShell 运行

```powershell
python tools/update_studio.py "$env:APPDATA/Blender Foundation/Blender/5.3/scripts/addons/MRelayStudio"
```

脚本更新 Studio 的 `native` 后端以及原版 Agent、面板和偏好设置的连接代码。原文件备份在 Studio 内的 `.native-backup-时间戳` 和 `.studio-backup-时间戳`。只启用 MRelayStudio，重启后自动打开原工作台。首次升级默认使用最高档动效，之后保留手动设置。

原版 Agent 普通聊天按当前任务发送工具说明。缺少工具时，Agent 可以用 `mrelay_find_tools` 按名称、关键词或分组查询，结果只在本轮追加。技能先用 `skill_search` 搜索，再用 `skill_load` 读取选中的内容。加载技能只展示已有权限内的相关工具。选区制作计划仍需审批，完成后可直接复用 Rust 四视图，另用 `verify_scene_contract` 核对场景。

在 Studio 的 Agent 聊天输入 `/rust-production-review 核对选区尺寸、相机和灯光` 即可使用内置只读复核技能。审批前后的本地对比覆盖对象数量、活动相机、前 8 盏灯和前 8 个选中对象的记录字段，超出时标记为部分覆盖。

### 导入 Claude Code 技能

将技能所在的父目录加入 Studio 技能目录，例如 `~/.claude/skills`。每个技能使用独立目录和 `SKILL.md`。支持 [Claude Code Skills](https://code.claude.com/docs/en/skills) 的以下约定。

- 省略 `name` 时使用目录名，省略 `description` 时读取正文首段。显式名称须匹配目录名。
- `disable-model-invocation: true` 限制为手动调用。`user-invocable: false` 从斜杠菜单隐藏并禁止手动调用。
- 支持 `$ARGUMENTS`、`$ARGUMENTS[0]`、`$0` 和 `${CLAUDE_SKILL_DIR}`。正文中的命令不会自动执行。
- `allowed-tools` 和 `disallowed-tools` 可写成空格或逗号分隔的名称、行内列表或分行列表。Studio 以本机工具名匹配，保留已有审批，禁用规则在技能激活期间生效。Claude 专属工具和权限表达式不会自动转换成 Blender 操作。

在原版 Agent 的执行模式里直接聊天即可。例如「检查当前场景，把时间轴切到第 7 帧，再发四视图」。`mrelay_rust` 连接当前 Blender，支持场景查询、批量编辑、测量和视觉检查。编辑沿用对话的 MCP 权限，禁用 Blender 工具后这两个入口都会关闭。不会开放任意脚本、文件操作或会话切换。

说「用当前选区做一份制作计划，先给我审核」，Agent 可通过 `mrelay_production` 暂存方案和查询状态。聊天里的「审阅制作计划」、视口顶栏和 N 侧栏共用同一份方案。确认 Rust 选项并批准后执行。只读规划模式仍使用原版的计划流程。

如果希望在同一轮聊天收到执行结果，可以说“使用当前选区提交制作计划，等我批准后做 Rust 复核，把四视图和结果发回这里”。Agent 在提交时使用 `wait_for_result=true`，你仍需点击「审阅制作计划」并批准。完成后，工具向当前对话返回执行摘要和本次复核图（如有，最大 8 MiB），在线视觉模型会收到该图。放弃或切换计划时不会返回其他任务的图片。超过工具等待时间会先返回进度，不会自动批准或重复提交。

右侧默认打开资源分组，保留生成记录。视口顶栏 MRelay 旁的下拉菜单可切换左侧工作台、底部输入栏、空白提示和资源优先。输入栏隐藏时，待确认的问题仍能显示。

**未安装 Studio 的用户**可使用独立版。在 Blender 5.3 的插件列表启用 MRelay。若安装过独立的 MRelayStudio，请先停用它，避免同时显示两套界面。打开 3D 视口 Gizmo，浮窗默认显示。关闭后可从侧栏窗口图标重新打开。工作台包含团队分工、资产浏览、技能与对话。团队分件制作沿用每个角色的交接流程，完成后再执行 Rust 复核。

快速预览默认让后台 Blender 跳过用户插件，前台工作台保持不变。依赖第三方插件的工程，请先断开 Rust，在 MCP 面板取消「快速预览」后重新连接。制作完成后可直接打开交付目录。编辑模式还会把四视图、GLB 和相机预览作为独立副本登记到项目资产库。
