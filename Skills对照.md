# MRelay 0.1 · Skills 与协作内容

内置 19 个技能和 11 份 Markdown 参考资料。原有 18 个技能及技能清单解析、注册、同名消歧和显式调用模块来自 InfHeartOS。技能用于提供任务说明和操作规范。实际可执行的功能取决于当前 Blender 版本、工具接口、模型和权限。

## 使用与配置

在 Blender 的 3D 视口打开「N → MRelay → 技能」。按中文名或英文 ID 搜索，选中后可点「用于规划」，也可展开「技能全文」阅读，带参考资料的条目可单独查看对应文件。「复制全文」复制当前查阅内容。「填入对话」将其放在已有提问之前，核对后手动发送。技能不会自动发问或操作场景。

自定义技能放在本机独立目录。每个技能占用一个文件夹，文件夹名与 `SKILL.md` 的 `name` 一致。文件使用 UTF-8，开头用独占一行的 `---` 包围元数据，至少填写 `name` 和 `description`，结束标记之后写正文。名称仅使用小写字母、数字和分隔词语的单个连字符。可在 `references` 下放置 Markdown 参考资料。

将各技能文件夹的**上级目录**加入项目根目录 `agent_config.json` 中的 `skills.roots` 字符串数组。相对路径以项目根目录为基准，保留文件中的其他设置。单击搜索框右侧的刷新图标更新配置和技能目录。未设置额外目录时只加载内置技能。重复名称按来源区分，请选用列表中的完整标识。切换项目后请重载。

| 配置项 | 作用 |
|---|---|
| `skills.roots` | 指定额外的本机技能根目录。只查找根目录的直接子文件夹。 |
| `skills.enabled` | 全局启用或停用技能，默认启用。 |
| `skills.overrides` | 以技能目录的绝对路径为键，对指定技能设置启用状态。 |
| `agent` | 由 Agent 配置模块读取。 |
| `mcpServers` | 更新外部 MCP 服务配置。已连接且配置未变的服务可能重连，新服务需手动连接。 |

重载前请检查配置来源及 MCP 启动命令。技能发现只读取清单和参考资料，不导入原包的脚本、驱动或依赖安装器。外部程序的权限与技能描述无关。

## 可以直接执行的操作

在浮窗或侧栏切换到技能页。选定条目后，使用具体操作按钮。体检、渲染排查和上下文检查会生成报告。UV、材质、关键帧、修改器和节点操作在副本上进行。产品渲染需要场景相机。场景复刻只创建参考画板，资产导入使用已选资产。创建协作内容、角色、团队、工作流和指令集时，请先审核对话返回的 JSON。插件开发和桌面操作目前只提供说明。每个按钮只完成所标注的操作，例如展开 UV 不包含自动烘焙。

## 内置技能

| 标识 | 用途 | 配套资料 |
|---|---|---|
| `scene-health-check` | 核对场景结构、变换、几何、材质和交付风险 | 场景检查清单 |
| `uv-and-texture-baking` | 规划 UV 展开、像素密度、贴图通道与烘焙检查 | 烘焙指南 |
| `animation-keyframes` | 检查动作、插值、关键帧和时间范围 | — |
| `material-authoring` | 组织材质和贴图节点，排查表面效果 | PBR 指南 |
| `mesh-workflow` | 按交付清单规划建模，检查预算、拓扑和可选资产条件，按失败项修复并复检 | [建模工具](MRelay/skills/bundled/mesh-workflow/references/modeling-tools.md) |
| `mesh-editing` | 明确网格目标、修改器顺序和验证方式 | — |
| `node-graph-editing` | 规划材质、合成、几何和环境节点连接 | — |
| `product-rendering` | 安排构图、灯光、材质和预览 | 棚拍指南 |
| `render-troubleshooting` | 排查曝光、材质、可见性、噪声和渲染异常 | 诊断手册 |
| `scene-replication` | 根据已获授权的参考素材拆分主体、空间和镜头关系 | — |
| `ai-studio-asset-loader` | 按项目任务 ID 核对历史、结果类型与导入位置 | — |
| `blender-scripting-guidelines` | 检查 Blender 脚本的上下文、坐标、数据和模式 | — |
| `addon-development` | 规划插件结构、注册、卸载、打包和验收 | 插件结构、API 注意事项、验证指南 |
| `computer-use` | 根据已提供的截图或界面状态整理操作与核验步骤。未附桌面控制驱动 | Blender 界面参考 |
| `create-agent-content` | 选择适合的协作内容类型 | — |
| `create-role` | 定义职责和职责边界 | — |
| `create-command-set` | 组合可复用指令并关联技能 | — |
| `create-workflow` | 拆分有顺序、有验收要求的阶段 | — |
| `create-team` | 按岗位组合已保存的角色 | — |

## 保存并使用协作内容

1. 通过对应技能整理需求，在「持续对话 · ACP」取得一份 JSON 定义。检查职责、指令、引用和阶段顺序。
2. 在技能面板选择「保存当前回复中的 JSON」。内容按项目保存到 `agent_content`。同 ID 不覆盖。依赖项应先保存。
3. 选中已保存的内容，可复制完整定义，或将角色任务、团队分工、指定指令或工作流阶段填入对话。序号从 1 开始。发送前仍可修改。

四类内容均需 `kind`、`id` 和 `name`。ID 最长 64 位，使用小写字母、数字和单连字符。单份定义上限 64 KiB。

| 类型 | 关键字段与引用 |
|---|---|
| `command_set` | `commands` 含 1 至 10 项。每项有 `id`、`name`、`prompt`，可用 `skill_ref` 引用已启用的技能。 |
| `role` | `mission` 描述长期职责；`command_sets` 可引用已登记指令集。 |
| `team` | 包含 `goal` 和 `members`。每位成员通过 `role_id` 指向已有角色，`slot` 取 `lead`、`worker`、`reviewer` 或 `specialist`。 |
| `workflow` | 包含 `goal` 和有序 `stages`。各阶段需 `id`、`name`、`goal`，可引用 `role_id`。`default_team_id` 指向已保存的团队。 |

内容库用于复用经过审阅的文字指令。工作流按所选阶段展开，团队按成员展开岗位和职责。保存定义不会启动多个进程或自动执行全部阶段。涉及删除、覆盖、外发和计费时，需从相应工具另行确认。

## 实现和验证范围

代码位于 `MRelay/skills/`，内置技能位于 `MRelay/skills/bundled/`。`models.py`、`parser.py`、`registry.py`、`invocation.py` 取自 Tripo InfHeartOS 的 `src/studio/agent/skills/`，清单与参考资料来自 `src/studio/agent/bundled_skills/`。各文件保留来源和 GPL-3.0-only 标记。MRelay 适配了项目根目录、文字查阅、角色内容保存和对话输入。上游文档中的专用工具名保留为操作说明，未接入的工具需改用宿主已有能力。

Python 与 Blender 5.3 后台已验证内置清单、资料读取、额外目录、重载、非法配置回退、同 ID 防覆盖、角色引用和对话填入。尚未逐项验证所有技能在外部 Agent 和实际项目里的执行效果。
