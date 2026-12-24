# InfHeartOS 用户可见能力清单（GUI / 面板 / 组件 / 右键菜单 / Blender 面板）

范围：`src/studio/component/`、`src/studio/gui/`、`src/studio/panels/`、`src/studio/context_menu/`、`src/ui/`、`src/gizmo/`、`src/property/`、`src/notification/`。
原版位置相对于 `原版 `。只列用户能做的事，不列内部控件骨架。

外发口径：无 = 不发起网络请求；本机 = 仅在本机读写；云端 = 调用账户、模型、反馈、公告、更新或 Webhook 等远端接口。
MRelay 状态：✅ 有对应的可绘制入口（catalog 中有按钮，或 Blender 原生面板/控件）；🟡 仅部分覆盖、op 只给 agent 调用或未绘制；❌ 无对应。
判断依据：`（当时的注册表导出）` 的 op 清单与 `src/mrelay/ui/catalog.py` 的按钮清单。


### 一、工作台外壳与导航

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 左侧模式导航（图像/视频/模型/Splat/材质/环境/主题切换） | 左栏按钮切换各生成工作区与设置 | src/studio/panels/studio_shell.py:57 | 无 | 🟡 | Blender 原生侧栏分组代替，无独立导航 |
| 设置中心 | 分组设置页（外观、音效、Agent、生成、网络、安全、工具等） | src/studio/panels/settings_panel.py:526 | 本机 | 🟡 | 仅服务与白名单、MCP 开关，无通用设置页；`mcp.start` (catalog.py:160) |
| 设置项：外观与主题 | 圆角、字号、界面语言、欢迎页等外观偏好 | src/studio/panels/settings_catalog.py:108 | 本机 | ❌ | 无 |
| 设置项：音效与角色语音 | 完成音效、音量、角色语音与试听 | src/studio/panels/settings_catalog.py:176 | 本机 | ❌ | 无 |
| 设置项：效果与动效降级 | 卡片动效、灵动岛动效、占位效果的减弱选项 | src/studio/panels/settings_catalog.py:236 | 本机 | ❌ | 无 |
| 设置项：生成服务与模型 | 服务商、官方模型、外部备选、OCR 等生成相关偏好 | src/studio/panels/settings_catalog.py:272 | 云端 | 🟡 | 仅读取本机模型列表，无服务商设置；`generation.list_models` (catalog.py:84) |
| 设置项：Agent 配置 | Agent 模型、推理深度、Web 工具、请求重试与 token 上限 | src/studio/panels/settings_catalog.py:58 | 云端 | ❌ | 无 |
| 设置项：网络代理与消息 Webhook | 代理开关与地址、Webhook 提供商与签名 | src/studio/panels/settings_catalog.py:477 | 云端 | 🟡 | 仅外网白名单（services.py:43），无代理与 Webhook 设置；`mcp.start` (catalog.py:160) |
| 设置项：安全与积分上限 | 自动批准生成、每日/单次/单会话积分上限、权限审计 | src/studio/panels/settings_catalog.py:528 | 云端 | 🟡 | 仅权限层级（services.py 接入面板），无积分上限 |
| 设置项：工具（内置 MCP） | 内置 MCP 服务开关、端口、客户端配置复制 | src/studio/panels/settings_catalog.py:548 | 本机 | ✅ | 启停 MCP 与复制客户端配置（services.py）；`mcp.start` (catalog.py:160)、`mcp.stop` (catalog.py:161) |
| 设置项：媒体与资产库路径 | 资产库路径、缓存目录、生成图存云端开关、分享硬件数据 | src/studio/panels/settings_catalog.py:458 | 本机（存云端或分享数据时外发） | 🟡 | 仅设置项目目录；`project.set_root` (catalog.py:29) |
| 设置项：识别引擎与深度 | 部件识别引擎、空闲发现、自定义识别模型 | src/studio/panels/settings_catalog.py:317 | 云端 | ❌ | 无 |
| 设置项：开发者与高级选项 | 开发环境 URL、开发用 Tripo 密钥、性能叠加层、实验功能 | src/studio/panels/settings_catalog.py:2 | 本机 | ❌ | 无 |
| 设置项：欢迎页与首次自定义 | 重新自定义、欢迎页图片或视频、启动时显示欢迎页 | src/studio/panels/settings_catalog.py:490 | 本机 | ❌ | 无 |
| 设置项：更新检查 | 启动时检查更新、显示新版本介绍 | src/studio/panels/settings_catalog.py:588 | 云端 | ❌ | 无 |
| 账户中心 | 登录后的账户页：账户、积分、会员入口 | src/studio/component/account_center.py:272 | 云端 | ❌ | 无账户体系 |
| 登录面板 | 未登录时的登录界面 | src/studio/panels/store.py:31 | 云端 | ❌ | 无账户体系 |
| 本地资料编辑 | 服务端账户资料的编辑与后台保存 | src/studio/component/local_profile_editor.py:20 | 云端 | ❌ | 无 |
| 国服 / 国际服选择 | 以服务器卡片选择区域并显示信号 | src/studio/gui/components/server_cards.py:57 | 云端 | ❌ | 无 |
| 会员与兑换 | 会员状态、兑换码等会员对话框 | src/studio/component/vip_membership.py:24 | 云端 | ❌ | 无 |
| PRO 购买确认与订单状态 | 购买确认与订单进度展示 | src/studio/component/vip_purchase.py:36 | 云端 | ❌ | 无 |
| 积分余额与用量明细 | 刷新余额，记录用量历史，展示预算与消耗去向 | src/studio/component/wallet_watcher.py:29 | 云端 | ❌ | 无 |
| 顶栏账户、收件箱与设置入口 | 账户身份、本地收件箱与设置导航 | src/studio/component/user_status_bar.py:170 | 云端 | ❌ | 无 |
| Aurora 钱包伴侣 | 视口中的角色，提示积分与 CP 变化，可点开对话 | src/studio/component/wallet_companion.py:139 | 本机 | ❌ | 无 |

### 二、反馈、公告与更新

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 公告窗口 | 后端公告的列表窗口 | src/studio/component/announcements_window.py:44 | 云端 | ❌ | 无 |
| 反馈撰写 | 草稿、附件、粘贴截图与诊断信息后提交反馈 | src/studio/component/feedback_form.py:64 | 云端 | ❌ | 无 |
| 反馈 AI 润色 | 由文本模型改写反馈草稿，结果由用户决定是否采用 | src/studio/component/feedback_polish.py:108 | 云端 | ❌ | 无 |
| 反馈预检 | 提交前本地检查是否写明关键事实 | src/studio/component/feedback_preflight.py:106 | 本机 | ❌ | 无 |
| 反馈邮件 | 反馈会话的同步、归档与管理员已读回执 | src/studio/component/feedback_mail.py:162 | 云端 | ❌ | 无 |
| 收件箱 | 本地邮件与账户反馈共用的邮箱窗口 | src/studio/component/inbox_window.py:153 | 云端 | ❌ | 无 |
| 工单浏览与回复 | 账户工单列表与回复 | src/studio/component/feedback_tickets.py:59 | 云端 | ❌ | 无 |
| 版本更新窗口与安装 | 展示新版本并执行安装任务 | src/studio/component/update_window.py:95 | 云端 | ❌ | 无（MRelay 无自更新） |

### 三、学习与引导

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 培训中心（离线课程） | 宿主托管的离线课程与练习 | src/studio/component/training_center.py:53 | 本机 | ❌ | 无 |
| 渐进式课程 Journey | 按真实操作推进的课程，以任务证据判定完成 | src/studio/component/training_journey.py:76 | 本机 | ❌ | 无 |
| 原生 Blender 练习 | 观察学习者在原生编辑器中的操作，不替学习者完成 | src/studio/component/training_journey_native.py:25 | 本机 | ❌ | 无 |
| 课程资料来源 | 教程来源的后台抓取与引用保存 | src/studio/component/training_journey_sources.py:63 | 云端 | ❌ | 无 |
| 课程中的 Tripo 模型草稿 | 可选的图生模型草稿，依赖所选 Tripo 服务 | src/studio/component/training_journey_models.py:32 | 云端 | ❌ | 无 |
| 引导卡与指向 | 引导步骤的卡片、指向标记与焦点框 | src/studio/gui/components/guide_card.py:3 | 本机 | ❌ | 无 |

### 四、任务进度与通知

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 任务追踪卡 | 视口右上角的进度环、任务标题与多任务标签 | src/studio/component/quest_tracker.py:232 | 本机 | 🟡 | 计划进度条与运行记录，无实时追踪卡；`plan.pause` (catalog.py:121)、`plan.resume` (catalog.py:122) |
| 活动灵动岛 | 只读展示已有任务的活动流与最近足迹 | src/studio/component/activity_island.py:33 | 本机 | 🟡 | 计划步骤状态列表，无灵动岛；`plan.run_next` (catalog.py:120) |
| 任务完成窗口 | 完成后的作品胶片，入口可看回放 | src/studio/component/finish_window.py:71 | 本机 | 🟡 | 仅回放入口，无完成窗口；`plan.replay` (catalog.py:124) |
| 任务中断窗口 | 中断原因与时间线，按原因着色 | src/studio/component/stop_window.py:66 | 本机 | 🟡 | 暂停与接管按钮，无中断窗口；`plan.pause` (catalog.py:121)、`plan.takeover` (catalog.py:123) |
| 运行开始仪式 | 新任务开始时的启动卡片与覆盖层 | src/studio/component/ceremony_overlay.py:151 | 本机 | ❌ | 无 |
| 视口通知栈 | 常驻直到用户关闭的通知卡，带进度更新 | src/studio/panels/notifications.py:237 | 本机 | ❌ | 无 |
| Agent 回合与审批提醒 | Agent 回合结束、等待审批、定时投递失败时推送通知 | src/notification/__init__.py:121 | 本机 | ❌ | 无 |
| 外部消息推送（Webhook） | 向飞书、企微、钉钉、Slack、Discord 或通用地址发送通知 | src/notification/webhook_providers.py:28 | 云端 | ❌ | 无 |
| 撤销最近一次操作 | 通知条上的撤销按钮，仅对最近一次操作有效 | src/studio/gui/undo_action.py:29 | 本机 | ✅ | 人工操作均为 undoable，Blender 原生撤销（mrelay_ops.tsv 标记列） |

### 五、资产库与历史

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 历史面板 | 生成结果的浏览、筛选与网格预览 | src/studio/panels/history_panel.py:819 | 本机 | 🟡 | library.history 版本列表；生成任务列表未变 |
| 资产库浏览 | 卡片网格、搜索与筛选的资产库 | src/studio/component/asset_browser.py:182 | 本机 | ✅ | 资产库面板（UIList，缩略图、筛选、最近移除） |
| 资产检查器 | 单个或批量编辑名称与信息，并执行操作 | src/studio/component/asset_inspector.py:92 | 本机 | ❌ | 未移植：批量编辑走 library.rename / library.tag 对话框，无检查器窗口 |
| 资产快速预览（Quick Look） | 临时的工作台预览 | src/studio/component/asset_quick_look.py:26 | 本机 | ❌ | 未移植：没有临时预览窗口 |
| 资产详情视图 | 居中展示资产详情，不弹模态 | src/studio/component/asset_viewer.py:61 | 本机 | ❌ | 未移植：没有详情视图 |
| 资产标签管理 | 标签选择与集中管理 | src/studio/component/asset_tags.py:19 | 本机 | ✅ | library.tag；标签显示在资产行上 |
| 资产 AI 视觉打标 | 调用视觉模型生成标签，经确认后逐项审阅 | src/studio/component/asset_tagging.py:33 | 云端 | ❌ | 无 |
| 资产 AI 命名审核 | 调用模型生成名称，冻结批次后可整批撤销 | src/studio/component/asset_naming.py:36 | 云端 | ❌ | 无 |
| 资产批量导入 | 经事务化导入器批量导入文件 | src/studio/component/asset_import.py:54 | 本机 | ✅ | 导入文件与收取 inbox；`project.import_file` (catalog.py:42)、`project.ingest_inbox` (catalog.py:41) |
| 资产导出 | 将所选资产导出到文件夹或 ZIP | src/studio/component/asset_export.py:29 | 本机 | ✅ | library.export：文件夹或 zip |
| 资产回收与清除确认 | 资产库内的回收与彻底清除确认 | src/studio/component/asset_lifecycle.py:32 | 本机 | ✅ | library.remove / restore；library.purge 需勾选确认 |
| 资产移动到其他库 | 移动资产时的进度对话框 | src/studio/component/asset_library_move_dialog.py:21 | 本机 | 🟡 | library.export（zip）与 library.bundle_import；无进度对话框，不原地移动 |
| 参考图选取器 | 在共享资产库窗口中挑选参考 | src/studio/component/asset_picker.py:18 | 本机 | ❌ | 无 |
| 资产筛选条件 | 顶部条件条与锚定菜单的筛选 | src/studio/component/asset_filters.py:47 | 本机 | ✅ | 资产库面板的搜索与类型筛选 |
| 颜色标签 | 按颜色标记、筛选与分配卡片 | src/studio/gui/components/color_tags.py:1 | 本机 | ❌ | 无 |
| 在线生成历史 | 云端生成记录的浏览与下载 | src/studio/component/online_history_window.py:32 | 云端 | 🟡 | 仅查询云端任务，无历史浏览窗口；`generation.cloud_fetch` (catalog.py:93) |
| 卡片库（提示词卡与个人卡组） | 新建、发送、移除卡牌 | src/studio/component/card_library.py:72 | 本机 | ✅ | 卡牌面板；`cards.save` (catalog.py:143)、`cards.send` (catalog.py:144)、`cards.remove` (catalog.py:145) |
| 卡片结果比较与继续 | 并排比较结果，在原处继续 | src/studio/component/card_results.py:21 | 本机 | ❌ | 无 |
| 提示词文本动作 | 改写、翻译、存为卡片（调用模型） | src/studio/component/card_text_actions.py:45 | 云端 | ❌ | 无 |
| 卡牌执行计费确认 | 按次计费的卡牌运行前显式确认 | src/studio/component/card_agent_charge.py:9 | 云端 | ❌ | 无 |
| 翻译校对工作台 | 译文逐行校对，定位界面文字 | src/studio/component/translation_workbench.py:44 | 本机 | ❌ | 无 |
| 主题库 | 主题集合浏览，独立于生成 | src/studio/component/theme_library.py:17 | 本机 | 🟡 | 资产库面板的集合列表（含主题集合）；主题生成面板未移植 |
| 主题生成 | 左侧生成器，产出主题 | src/studio/component/theme_generation.py:40 | 云端 | ❌ | 无 |
| 材质生成 | 为一个模型生成新材质，支持版本与对比 | src/studio/component/material_generation_panel.py:127 | 云端 | 🟡 | 仅导出无缝底色与 PBR 贴图（本地），无材质生成；`lookdev.make_texture` (catalog.py:96) |
| 无缝贴图生成 | 提示词生成可平铺的 PBR 贴图 | src/studio/component/seamless_texture_form.py:115 | 云端 | 🟡 | 仅导出本地贴图；`lookdev.make_texture` (catalog.py:96) |
| 全景环境生成 | 提示词生成可无缝的全景世界环境 | src/studio/component/environment_generation.py:131 | 云端 | 🟡 | 修缝并设为环境已绘制；全景生成仅 agent 可调用；`lookdev.make_environment` (catalog.py:98)、`generation.panorama` (mrelay_ops.tsv:37，未绘制) |
| 点云（Splat）预览 | 资产查看器中的点云预览与封面 | src/studio/gui/splat_preview.py:1 | 本机 | ❌ | 无 |

### 六、拖放与参考输入

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 资产拖拽 | 在参考区、场景与资产库之间拖拽资产 | src/studio/gui/asset_drag.py:230 | 本机 | 🟡 | 视口拖入（library.drop）；参考区与资产库之间拖拽未做 |
| 提示词拖拽 | 文字卡片拖入输入框 | src/studio/gui/prompt_drag.py:189 | 本机 | ❌ | 无 |
| 历史结果吸附到参考格 | 拖拽历史结果到参考格，带吸附与落点动画 | src/studio/gui/drag_snap.py:174 | 本机 | ❌ | 无 |
| 拖入场景落地 | 释放时按表面对齐放置，并显示落点预览 | src/studio/gui/scene_drop_placement.py:1 | 本机 | 🟡 | library.drop 沿指针射线落到命中表面或 z=0 地面；没有释放位置预览 |
| 多视图参考分发 | 一组资产按顺序分发到多个空参考位 | src/studio/gui/multiview_reference_drop.py:27 | 本机 | ❌ | 无 |
| 参考图列表 | 缩略图网格，悬停预览，末格添加 | src/studio/component/reference_image_strip.py:108 | 本机 | 🟡 | 参考画板可添加图片，无按生成分组的参考列表；`sheet.add_image` (catalog.py:50) |
| 局部参考（点与区域） | 在场景中拾取点或区域作为参考 | src/studio/component/local_reference_ui.py:60 | 本机 | ❌ | 无 |
| @ 引用选择器 | 在提示词或 Agent 模式中 @ 选择参考 | src/studio/gui/mention_picker.py:116 | 本机 | 🟡 | library.prompt_refs 解析 @ 引用；没有选择弹窗 |

### 七、生成面板

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 图像生成 | 文生图的生成面板与提交 | src/studio/panels/generation_panel.py:147 | 云端 | ✅ | 文生图（按所选服务本机或云端）；`generation.image` (catalog.py:85) |
| 视频生成 | 图生视频的生成面板 | src/studio/panels/generation_panel.py:147 | 云端 | ✅ | 图生视频已绘制；首尾帧视频仅 agent 可调用；`generation.image_to_video` (catalog.py:87) |
| 模型生成（图生 3D） | 由图片生成三维模型 | src/studio/panels/generation_panel.py:147 | 云端 | ✅ | 图片转模型；`generation.image_to_glb` (catalog.py:88) |
| Splat 生成 | 生成点云（Splat）资产 | src/studio/panels/generation_panel.py:147 | 云端 | ❌ | 无 |
| 生成提交与模型选择 | 模型选择、批量数、预估价的提交按钮 | src/studio/gui/generation_controls.py:298 | 云端 | 🟡 | 仅读取本机模型列表，无模型选择与价格；`generation.list_models` (catalog.py:84) |
| 生成占位 | 生成中的箱体或画板占位，显示进度状态 | src/studio/component/generation_placeholder_view.py:247 | 本机 | 🟡 | 运行记录与服务检查，无场景内占位；`generation.check_services` (catalog.py:100) |
| 生成结果落地 | 结果落入占位位置并对齐 | src/studio/gui/generation_landing.py:131 | 本机 | ✅ | 查询并入库；`generation.fetch` (catalog.py:90) |
| 生成审批开关 | 是否自动批准生成请求的设置项 | src/studio/panels/settings_catalog.py:534 | 云端 | 🟡 | 有发送前预览与确认，无自动批准开关；`generation.cloud_preview` (catalog.py:91)、`generation.cloud_send` (catalog.py:92) |
| 提示词优化 | 打开提示词优化器改写生成提示词 | src/studio/panels/widget_hooks.py:236 | 云端 | 🟡 | 仅 agent 可调用，无人工入口；`generation.optimize_prompt` (mrelay_ops.tsv:36，未绘制) |
| 生成费用提示 | 菜单项悬停显示提交任务的价格 | src/studio/context_menu/providers/pricing_hints.py:31 | 云端 | ❌ | 无 |

### 八、Agent 对话、角色与演示

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| Agent 模式菜单 | 执行、规划、团队、演示等模式切换 | src/studio/gui/components/mode_menu.py:160 | 云端 | 🟡 | 对话发送与新建会话，无模式菜单；`conversation.new` (catalog.py:127)、`conversation.send` (catalog.py:128) |
| 对话、会话搜索与恢复 | Agent 对话面板：发送消息、取消、搜索与恢复会话 | src/studio/agent/ui/agent_panel.py:546 | 云端 | ✅ | 对话面板；`conversation.send` (catalog.py:128)、`conversation.cancel` (catalog.py:129)、`conversation.search` (catalog.py:130)、`conversation.resume` (catalog.py:131) |
| 角色指令栏 | 当前角色的命令条 | src/studio/component/role_command_bar.py:139 | 本机 | ❌ | 无 |
| 角色小队栏 | Genesis 旁的伙伴在场状态（缓存摘要） | src/studio/component/hero_squad_rail.py:195 | 本机 | ❌ | 无 |
| 动作卡 | 悬停时列出可执行的推荐动作，不触发执行 | src/studio/component/action_cards.py:73 | 云端 | ❌ | 无 |
| 计划控制（批准、修改、暂停、继续、接管） | 多步任务的计划视图，批准、修改、暂停、接管 | src/studio/agent/ui/hero_plan_view.py:33 | 云端 | ✅ | 计划面板（agent.py）；`plan.approve` (catalog.py:117)、`plan.revise` (catalog.py:118)、`plan.pause` (catalog.py:121)、`plan.resume` (catalog.py:122)、`plan.takeover` (catalog.py:123)、`plan.reject` (catalog.py:119) |
| 角色档案 | 角色集合与个人档案的原生页面 | src/studio/agent/ui/hero_profile_view.py:47 | 本机 | ❌ | 无 |
| 整段任务回放 | 把完成的任务在临时场景中按角色回放 | src/studio/component/demo_replay.py:136 | 本机 | ✅ | 回放演示；`plan.replay` (catalog.py:124) |
| Agent 演示播放 | 角色指针在视口中演示步骤，带字幕与进度 | src/studio/component/demo_player.py:245 | 本机 | ✅ | 演示与标注面板；`interaction.play` (catalog.py:177)、`interaction.pause` (catalog.py:178)、`interaction.stop` (catalog.py:180) |
| 演示时间线 | 分段章节与多轨时间线的回放条 | src/studio/gui/components/replay_timeline_bar.py:1 | 本机 | ✅ | 上一步、下一步；`interaction.step` (catalog.py:181) |
| 撤回某角色本轮改动 | 只还原该角色在任务中改过的对象 | src/studio/component/demo_rollback.py:27 | 本机 | 🟡 | 恢复全局检查点，无按角色撤回；`checkpoint.restore` (catalog.py:168) |
| Agent 视口指针与标记 | 显示 Agent 正在看、读、改的位置 | src/studio/component/agent_presence.py:122 | 本机 | ❌ | 无 |
| Agent 编辑器外标记 | 在 Studio 之外的 Blender 编辑器中指向对象 | src/studio/component/agent_editor_marks.py:252 | 本机 | ❌ | 无 |
| 大师运镜（自动镜头） | 视口相机按镜头风格跟随英雄或物体 | src/studio/gui/camera_director.py:285 | 本机 | 🟡 | 手动定机、环绕、推拉、横移，无自动导演；`shots.create_shot` (catalog.py:62)、`shots.activate_camera` (catalog.py:68) |
| 大师运镜画面与快门 | 取景框、片名板与拍照效果 | src/studio/component/director_overlay.py:164 | 本机 | ❌ | 无 |
| 一键成片 | 把回放按运镜拍成 MP4 | src/studio/gui/director_film.py:107 | 本机 | ✅ | 输出短片；`shots.render_mp4` (catalog.py:80) |
| 角色语音播放 | 旁白与角色语音的单路播放 | src/studio/component/character_speech_player.py:185 | 本机 | ❌ | 无 |
| 实时解说气泡 | 任务运行中的解说字幕气泡 | src/studio/component/live_commentary.py:58 | 本机 | ❌ | 无 |
| 角色语音设置与试听 | 为角色选择声音并试听 | src/studio/component/character_voice_settings.py:1 | 本机 | ❌ | 无 |
| 任务庆祝仪式 | 任务完成时的覆盖层提示 | src/studio/component/ceremony_overlay.py:151 | 本机 | ❌ | 无 |

### 九、视口工具与场景

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 视口顶部/侧边工具栏 | Studio 的工具按钮条 | src/studio/component/tool_bar.py:81 | 本机 | ✅ | 左侧工具栏 `mrelay.transform`、`mrelay.scatter`；侧栏 制作 › 视口工具（ui/viewport.py MRELAY_PT_production_viewport） |
| 视口可见性菜单 | 显示空物体、关系线等开关 | src/studio/component/viewport_display.py:20 | 本机 | ✅ | MRELAY_PT_viewport_display（关系线、空物体、骨骼、选中轮廓、图片平面标注、变换手柄） |
| 快捷键提示条 | 视口中当前工具可用的按键提示 | src/studio/gui/components/shortcut_strip.py:1 | 本机 | ✅ | 拖动与笔刷期间状态栏按键提示（geometry/modal.py hud_show、scatter_brush.py publish） |
| 对象浮动动作（Master Move） | 选中对象旁的八个快捷移动与 AI 建议 | src/studio/component/master_move.py:131 | 云端 | 🟡 | 快捷移动由 `mrelay.transform` 的环/箭头/拉伸手柄与 `geometry.move|rotate|scale|stretch|place_on_surface` 覆盖；AI 建议（云端）不在本模块 |
| 选择工具栏 | 选中对象旁的浮动工具条 | src/studio/gui/selection_toolbar.py:10 | 本机 | 🟡 | 工具头设置栏（对齐菜单、锁定、复制方式等）代替浮动工具条；无贴在选区旁的浮动条 |
| 空间地图与画板门户 | 空间与画板之间的入口，刷新地图 | src/studio/component/space_map.py:54 | 本机 | ✅ | 空间地图已绘制；`scene.open_map` (catalog.py:37)、`scene.sync_map` (catalog.py:38) |
| 空间导航小地图 | 画板模式下的小地图与视口框 | src/studio/component/board_navigation.py:481 | 本机 | ❌ | 无 |
| 聚焦发现 | 一次性扫描，结果标在源图上 | src/studio/component/focus_discovery.py:47 | 云端 | ❌ | 无 |
| 部件详情面板 | 单个标记的裁剪图、识别结果与动作 | src/studio/component/focus_detail.py:184 | 本机 | ❌ | 无 |
| 局部参考审阅 | 单层局部参考的检查面板 | src/studio/component/local_reference_review.py:32 | 本机 | ❌ | 无 |
| 场景构建进度 | 场景构建的顶部状态行与各路线计数 | src/studio/gui/scene_build_hud.py:169 | 本机 | ❌ | 无 |
| 锁定对象悬停提示 | 悬停被锁定的对象或组时显示虚线框 | src/studio/gui/scene_lock_hover.py:1 | 本机 | ✅ | MRELAY_GGT_hover：悬停锁定物体/组时虚线框与说明（geometry/gizmos.py） |
| 世界环境面板 | 环境亮度与世界环境设置 | src/studio/component/world_env_panel.py:65 | 本机 | ✅ | 环境亮度；修缝并设为环境；`lighting.set_world_strength` (catalog.py:76)、`lookdev.make_environment` (catalog.py:98) |
| 视口场景聚焦 | 框选与定位到选择，不改变场景对象 | src/studio/gui/scene_focus.py:274 | 本机 | ✅ | Blender 原生 视图 › 框显所选（小键盘 .）与框显全部（Home） |
| 浮动面板 | 可拖拽、停靠、记忆位置的面板 | src/studio/gui/components/floating_panel.py:1 | 本机 | ✅ | Blender 原生面板可停靠与拖动（ui/ 原生面板） |
| 窗口最大化与焦点模式 | 最大化浮动窗口并进入焦点模式 | src/studio/panels/window_focus.py:24 | 本机 | ✅ | Blender 原生区域最大化 |

### 十、预览与媒体

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 3D 模型预览视口 | 独立的 PBR 预览，导入数据只属于预览 | src/studio/gui/model_viewport.py:103 | 本机 | ❌ | 无 |
| 预览控件 | 预览质量、相机、网格与浮动控件 | src/studio/gui/model_view_controls.py:1 | 本机 | ❌ | 无 |
| 场景视频播放 | 场景中的视频平面与播放控件 | src/studio/gui/scene_video_player.py:50 | 本机 | ❌ | 无 |
| 悬停大图预览 | 缩略图与引用的悬停放大预览 | src/studio/gui/hover_media.py:87 | 本机 | ❌ | 无 |
| 封面图保存 | 把预览截图保存为 PNG 封面 | src/studio/gui/cover_image.py:37 | 本机 | 🟡 | 渲染当前相机并保存，无预览封面；`project.snapshot` (catalog.py:43) |
| 图层列表 | 类 Photoshop 的图层行与操作 | src/studio/gui/components/layer_list.py:93 | 本机 | 🟡 | 图层合成仅 agent 可调用，无人工图层面板；`lookdev.layer_stack` (mrelay_ops.tsv:63，未绘制) |
| 图像局部替换蒙版 | Blender 侧栏中的蒙版编辑面板 | src/ui/panel.py:292 | 本机 | 🟡 | 局部替换已绘制，无蒙版编辑面板；`lookdev.replace_region` (catalog.py:83) |
| 颜色选择器与吸管 | 弹出式颜色选择器与吸管取色 | src/studio/gui/color_picker.py:113 | 本机 | ✅ | Blender 原生颜色拾取 |
| 胶片条导航 | 预览的虚拟化胶片条 | src/studio/gui/components/filmstrip.py:14 | 本机 | ❌ | 无 |

### 十一、右键菜单

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 历史结果右键菜单 | 图、视频、音频、Splat、模型结果的菜单动作 | src/studio/context_menu/providers/history.py:1065 | 本机 | 🟡 | 以按钮代替右键菜单，部分动作缺失；`generation.fetch` (catalog.py:90)、`project.import_result` (catalog.py:45) |
| 图像工具右键菜单 | 由工具注册表构建的图像处理菜单 | src/studio/context_menu/providers/image_tool.py:296 | 本机 | 🟡 | 处理图像与导出贴图已绘制，无右键入口；`lookdev.grade_image` (catalog.py:81)、`lookdev.make_texture` (catalog.py:96) |
| 资产库右键菜单 | 资产库的库动作菜单 | src/studio/context_menu/providers/bench_asset.py:42 | 本机 | ❌ | 无 |

### 十二、Blender 原生面板与菜单（ui/）

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| Blender 侧栏：图像生成 | 图像生成的侧栏面板 | src/ui/panel.py:59 | 本机（按服务外发） | ✅ | MRelay 图像与视频面板；`generation.image` (catalog.py:85) |
| Blender 侧栏：场景 | 场景与切换入口的侧栏面板 | src/ui/panel.py:343 | 本机 | ✅ | 项目与场景面板；`scene.switch` (catalog.py:35)、`scene.link_selected` (catalog.py:36) |
| Blender 侧栏：历史 | 历史结果的侧栏面板 | src/ui/panel.py:368 | 本机 | ✅ | 资产与历史面板；`project.import_result` (catalog.py:45) |
| Blender 侧栏：序列器 | 镜头与序列的侧栏面板 | src/ui/panel.py:516 | 本机 | 🟡 | 镜头面板，无序列器时间线；`shots.create_shot` (catalog.py:62)、`shots.cut` (catalog.py:67) |
| Blender 侧栏：调试模式 | 调试模式的诊断面板 | src/ui/panel.py:413 | 本机 | 🟡 | 运行记录与进程记录面板 |
| 选区遮罩菜单 | 选区相关的遮罩菜单 | src/ui/menu.py:8 | 本机 | ❌ | 无 |
| 渲染按钮菜单 | 渲染入口的下拉菜单 | src/ui/menu.py:23 | 本机 | ✅ | 渲染当前相机；`project.snapshot` (catalog.py:43) |
| 白板菜单 | 画板相关的菜单动作 | src/ui/menu.py:40 | 本机 | 🟡 | 画板面板，无菜单；`sheet.new` (catalog.py:49)、`sheet.arrange` (catalog.py:51) |
| 发送当前帧菜单 | 把当前帧发送到其他目标 | src/ui/menu.py:61 | 本机 | 🟡 | 相机出图，无发送目标；`shots.still` (catalog.py:79) |
| Transform Pro 场景属性 | 变换工具的场景级属性 | src/property/transform_tool_props.py:31 | 本机 | ✅ | Scene.mrelay_place（geometry/props.py） |
| 图片平面 HUD | 物体顶边上的文字与图标标注 | src/gizmo/__init__.py:2 | 本机 | ✅ | geometry/hud.py：图片平面与白板顶边的名称与像素尺寸 |

### 十三、输入与交互基础

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 数字框快捷键 | Backspace 恢复默认值，Ctrl+滚轮步进 | src/studio/gui/number_field_input.py:22 | 本机 | ✅ | Blender 原生数字框 |
| Ctrl/Alt+数字快速插入 | 数字键快速插入条目 | src/studio/gui/number_shortcuts.py:1 | 本机 | ❌ | 无 |
| 中文拼音输入 | 输入法组字在输入框内即时显示 | src/studio/gui/ime_text_input.py:82 | 本机 | ✅ | Blender 原生文本输入 |
| 确认弹窗（可不再询问） | 清除类操作的锚定确认，可记住选择 | src/studio/gui/confirm_popover.py:130 | 本机 | 🟡 | 计划放弃有按钮，无不再询问；`plan.reject` (catalog.py:119) |
| 模态确认与审批对话框 | 确认、审批的统一对话框外壳 | src/studio/gui/dialog.py:86 | 本机 | 🟡 | 计划批准与审核应用提案；无权限审批弹层；`plan.approve` (catalog.py:117)、`mcp.apply_proposal` (catalog.py:157) |
| 权限审批弹层 | Agent 权限审批与自动托管设置 | src/studio/agent/ui/approval_overlay.py:206 | 本机 | 🟡 | 权限层级选择，无审批弹层 |
| 界面缩放 | 按系统与界面偏好计算的显示缩放 | src/studio/gui/display_scale.py:48 | 本机 | ✅ | Blender 原生界面缩放 |

合计 158 行。

- ✅ 33
- 🟡 40
- ❌ 85

（M9 视口交互工具移植后；移植前 ✅ 26 / 🟡 39 / ❌ 93。）
