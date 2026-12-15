# 杂项区域盘点：能力表与外发审计

原版根目录：`/home/claude/untrusted/infheart/InfHeartOS/`（下表路径相对此根，行号为原版文件行号）。
只读检查：只用 grep / 读文件，未执行、未导入、未安装任何原版代码。
MRelay 对照依据：`/home/claude/inventory/mrelay_ops.tsv`、`/home/claude/mrelay/src/mrelay`、`/home/claude/mrelay/docs/功能完整性对照.md`、`/home/claude/mrelay/docs/原版对照与取舍.md`、`/home/claude/mrelay/docs/功能对照.md`。

图例：✅ 已有　🟡 部分　❌ 未做　➖ 取舍不做（账号、积分、充值、陪伴；另有遥测、云备份、训练场、音效，按 MRelay 文档不做）

---

## 第一部分：能力表

### 1A. 账号、计费、陪伴、遥测（MRelay 不做）

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 设备统计 | 首启弹窗默认勾选，上报插件版本、Blender 版本、CPU/GPU 名、内存分档、OS | src/preferences/privacy.py:22-64 | 云端：addon 后端 `/v1/sys/device-statistics` | ➖ | 遥测不实现（重写方案.md:65） |
| Tripo 设备授权登录 | 打开授权网页，授权成功后把 key 存到本机 | src/studio/account/auth_providers/tripo_web.py:140,176; src/studio/account/core.py:823 | 云端：Tripo 授权与 addon 后端 | ➖ | 账号不做（原版对照与取舍.md:3） |
| 账号资料与 LLM key | 读取 auth/state，更新资料、上传头像、轮换官方 LLM key | src/studio/account/auth_session.py:137-139,174-185,212-232,256-266 | 云端：addon 后端 | ➖ | 账号不做 |
| 积分与余额 | 拉取余额，按活动折扣估价 | src/studio/account/core.py:1469；src/studio/account/tripo_campaigns.py:114-120,153-186 | 云端：Tripo DCC 适配器 | ➖ | 积分不做（功能完整性对照.md:64 计费账本 ❌，取舍见 功能对照.md:80） |
| 会员、兑换、充值 | 兑换码、会员套餐、购买订单 | src/studio/account/vip_api.py:79,96,142,152 | 云端：addon 后端 | ➖ | 取消兑换、会员、充值（功能对照.md:80） |
| 自有 CP 兑换与账本 | 用积分兑换 CP，查询流水 | src/studio/account/genesis_cp.py:176,191,243 | 云端：addon 后端 | ➖ | 取消自有 CP（功能对照.md:80） |
| 陪伴模式 | 效率、简洁、标准、陪伴四档，决定声音、解说、英雄显示 | src/studio/customization/presence.py:1-20；src/studio/customization/model.py:131 | 无 | ➖ | 伙伴阿萝拉不做（原版对照与取舍.md:49） |
| 云端图像保留开关 | 设置项“稳定模式图像存云端”，默认开；全仓 src 无读取它的发送代码 | src/preferences/privacy.py:86-89；src/studio/panels/settings_panel.py:4940 | 无实际发送（见第二部分 P12） | ➖ | 云备份停用（功能对照.md:77） |
| 训练场 | 本地课程、练习、进度；另可读取 B 站课程源 | src/studio/training/canvas_course.py:1-57；src/studio/training/source_reader.py:161-176,363-460 | 本机为主；B 站源见第二部分 P19 | ➖ | 训练场（功能完整性对照.md:55；原版对照与取舍.md:48） |
| 音效系统 | 本地音效主题、Agent 运行结束和等待时播放 | src/studio/audio/sound_manager.py:49-81；src/studio/audio/agent_sounds.py:42-58 | 无 | ➖ | 音效（原版对照与取舍.md:46） |

### 1B. 生成、Agent、模型接入

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| Tripo 云端生成 | 文生与图生 3D、多视图；输入图先预上传，再提交任务 | src/studio/providers/builders/v2_image_builder.py:170,186,200；src/studio/providers/builders/tripo_v3_model_builder.py:184,223；src/studio/providers/oss_uploader.py:64-66 | 云端：Tripo 与阿里云 OSS 桶（见第二部分 P13） | ✅ | generation.cloud_preview / cloud_send（src/mrelay/generation/ops.py:554-565；cloud.py:153-179 预览后确认） |
| 云端任务查询与结果下载 | 轮询已提交任务，下载 GLB、rig、splat 结果 | src/studio/account/task_sync.py:195,66-76,324-364 | 云端：任务接口与结果地址（见 P6） | 🟡 | generation.cloud_fetch（src/mrelay/generation/ops.py:582-585）；功能完整性对照.md:65 中断恢复 🟡 |
| 提示词优化 | 调用 OpenAI 兼容接口改写提示词，默认端点为 DeepSeek | src/preferences/debug.py:413-416 | 云端：用户配置的端点（见 P15） | 🟡 | generation.optimize_prompt（src/mrelay/generation/ops.py:542） |
| 第三方模型接入 | 用户填 base_url 与 key 后调用对话接口 | src/preferences/agent_providers.py:78,508-513 | 云端或本机，由用户配置（见 P16） | 🟡 | generation/llm.py:148-149 远程白名单与长期许可；功能完整性对照.md:50 模型选择 🟡 |
| 官方搜索与模型列表 | 登录后调用 addon 后端搜索与模型列表（属 Agent 区，此处仅记录） | src/studio/agent/web/official_search.py:26；src/studio/account/core.py:1425,1582 | 云端 | ➖ | 账号依附功能，不做 |
| 审批与权限 | 审批单、三档安全配置、效果标注 | src/studio/approvals.py:43-61；src/studio/permissions.py:42-51 | 无 | ✅ | 三档权限（src/mrelay/core/tiers.py:14 decide）；功能完整性对照.md:48 权限 ✅ |
| 任务状态显示 | 把任务状态映射为活动状态文字 | src/studio/task_status.py:83-89 | 无 | 🟡 | project.list_jobs（src/mrelay/ui/catalog.py:237）；功能完整性对照.md:54 任务中心 🟡 |
| 选区工具 | 选区控制器，判断是否有其他模态操作 | src/studio/selection_tools.py:30-43 | 无 | 🟡 | 神之一手右键菜单：功能完整性对照.md:53 记为 ✅，但 src/mrelay 中未搜到 context_menu，以文档为准待核 |
| 输入法 | 通过宿主钩子接入系统输入法（Windows、macOS、Linux 分平台） | src/studio/ime.py:17；src/studio/ime.py 引用 External/input_method_hook（见 P24） | 无 | ❌ | Blender 原生输入法，MRelay 未单独实现 |
| 性能分析器 | 记录函数耗时，输出日志、JSON 与 cProfile，并有叠加层 | src/studio/profiler/core.py:40；src/studio/profiler/exporters.py:21-101；src/studio/profiler/overlay.py:41 | 本机（JSON 写本地文件，exporters.py:68） | ❌ | 功能完整性对照.md:54 性能统计 列为缺口 |
| 渲染输入处理器 | 把 Blender 渲染结果作为输入处理器注册 | src/studio/input_processors/blender_render.py:9-212；src/studio/input_processors/registry.py:5-102 | 无 | ❌ | 无对应 |

### 1C. 资产、画板、几何、图像工具（src/utils、src/config）

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 资产库快照与导入 | 按资产拖放数据做库快照，资产传输与校验 | src/utils/asset_library_snapshot.py:20-64；src/utils/asset_transfer.py:33-49 | 无 | 🟡 | project.import_file、project.ingest_inbox（src/mrelay/ui/catalog.py:42；ui/project.py:62）；拖进场景未做（功能完整性对照.md:13 缺拖放） |
| 放入场景并贴到表面 | 资产按法线或高度贴到表面，并约束到地面 | src/utils/placement_alignment.py:29-47；src/utils/ground_place.py:28 | 无 | 🟡 | project.place_asset（src/mrelay/agent/skills/actions.py:19）；geometry.place_on_surface（src/mrelay/geometry/ops.py:408）功能完整性对照.md:17 🟡 |
| 点云与笔画拾取 | 对点云和蜡笔数据做最近点命中 | src/utils/point_pick.py:36-84 | 无 | ❌ | 功能完整性对照.md:20 点云 ❌ |
| 剪贴板图片 | 读取剪贴板图片并存为文件 | src/utils/clipboard.py:64-127 | 无 | ❌ | 剪贴板入库未做（功能完整性对照.md:13 缺剪贴板）；src/mrelay/ui/common.py:154 只复制 MCP 配置 |
| 图片上传前处理 | 检查图片 MIME、生成上传对象 | src/utils/image_processor.py:54-69 | 无（上传由生成模块发起） | 🟡 | 图像处理 lookdev.grade_image（功能完整性对照.md:29 🟡） |
| 画板比例预设 | 21:9、16:9、9:16、4:3、3:4 等像素与实物尺寸 | src/config/whiteboard_presets.py:1-32 | 无 | 🟡 | sheet.new（src/mrelay/ui/project.py:87）；功能完整性对照.md:16 画板 🟡 |
| 电脑操作组件 | 用 pip 在 Blender 私有目录安装 cua-driver 组件 | src/utils/computer_use_deps.py:478-482；src/ops/agent_computer_use.py:25 | 云端：pip 索引（见 P20） | ❌ | 无对应 |
| 依赖安装器 | 对 PyPI 镜像测速并选最快源（类未被调用） | src/utils/pkg_installer.py:20-47 | 云端：镜像源（见 P20） | ❌ | 无对应；MRelay 外部进程走 procenv |
| 其余几何、灯光、渲染、布局工具 | 约 60 个 utils 模块，多数为 Blender 内部几何与布局辅助 | src/utils/（目录） | 无 | 🟡 | 对应 geometry.*、lighting.*、shots.*（功能完整性对照.md:33-37） |

### 1D. 设置、界面、通知、语言、资源

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 界面语言 | 支持 English、中文（简体）、日本語、한국어四种语言 | src/i18n/locales.py:10-11 | 无 | ❌ | 功能对照.md:69 列为设计目标，grep src/mrelay 未见语言切换 |
| 代理设置 | 代理开关与地址，全局生效 | src/preferences/__init__.py:1489；src/network.py:30 | 无 | 🟡 | 出网白名单 core/egress.py:26-31；代理未见（功能完整性对照.md:62 凭证与出网） |
| 代理测试 | 向 gstatic 发 204 请求测试代理（手动按钮） | src/network.py:32,127-131；src/ops/network_proxy.py:27 | 云端（见 P17） | ❌ | 无对应 |
| 外部消息 Webhook | 把通知转发到飞书、钉钉、企微、Slack、Discord、通用 Webhook | src/preferences/__init__.py:1503-1506；src/notification/webhook.py:218-221；src/notification/webhook_providers.py:28-33 | 云端：用户配置的 HTTPS 端点（见 P18） | ❌ | 推送到手机默认不做，需用户配 webhook（原版对照与取舍.md:17，待定） |
| 启动检查更新 | 启动后查询发布历史，默认开 | src/timer.py:147-153,170；src/preferences/online_update.py:12-17 | 云端（见 P2） | ❌ | 自动更新检查停用，更新由用户触发（功能对照.md:77,83） |
| 公告 | 面板显示平台公告 | src/studio/account/announcements.py:105-110；src/studio/component/announcements_window.py:79,106-108 | 云端（见 P3） | ❌ | 公告由用户触发（功能对照.md:83） |
| 反馈与收件箱 | 提交问题与建议，可附诊断快照、附件，收取回复 | src/studio/account/feedback.py:143-146,169,207,250；src/studio/component/inbox_window.py:422,488-492 | 云端（见 P8） | ❌ | 外部反馈由用户触发（功能对照.md:83）；收件箱未做 |
| 诊断包 | 收集 prompt、历史、控制台、崩溃日志并上传 | src/studio/account/error_report.py:127,237-255；src/studio/account/error_report_data.py:95-101；src/ops/error_report.py:24-44 | 云端（见 P9） | ❌ | 本地预览、脱敏、手动导出（功能完整性对照.md:67） |
| 任务历史同步 | 账号历史的拉取与同步 | src/studio/account/task_backends/legacy_history.py:155 | 云端（见 P6） | ➖ | 云同步不做（重写方案.md:65） |

### 1E. 外部包（External/）

| 包或二进制 | 用途 | 原版位置 | 外发 | MRelay 对应 |
|---|---|---|---|---|
| forma 0.4.6（macOS arm64 与 Windows x64 二进制，附源码包） | Rust 编写的独立 CLI，作为子进程运行（Agent 相关） | External/forma/README.md:1-10；src/studio/agent/forma_runtime.py:38,91-95,135-136 | 无网络（见 P21） | 无对应 |
| fragfx 0.1.1 | 渲染器无关的 fragment 特效组合框架（纯 Python wheel） | External/fragfx_wheels/fragfx-0.1.1-py3-none-any.whl；src/utils/wheel_vendor.py:61 | 无网络（见 P22） | 无对应 |
| pypinyin 0.55.0 | 中文转拼音 | External/pypinyin_wheels/pypinyin-0.55.0-py2.py3-none-any.whl；src/utils/wheel_vendor.py:66 | 无 | 无对应 |
| vtracer 0.6.15 | 位图转矢量（Rust 扩展，mac 与 Windows 各 Python 版本） | External/vtracer_wheels/（README 与 wheel）；src/utils/wheel_vendor.py:71 | 无 | 无对应 |
| slimgui 0.7.9 | 立即模式 GUI 库（mac arm64 与 Windows x64 wheel） | External/slimgui_wheels/（4 个 wheel）；src/utils/wheel_vendor.py:56 | 无（见 P22） | 无对应 |
| input_method_hook | 各平台输入法桥接（Windows、macOS、Linux、ObjC 桥） | External/input_method_hook/__init__.py:1-20；External/input_method_hook/macosx.py；External/input_method_hook/_objc_bridge.py | 无（见 P24） | 无对应 |
| websockets（vendored） | 第三方 WebSocket 库的整包副本 | External/websockets/__init__.py:1；External/websockets/asyncio/client.py:186 | 无：src 中无 import（见 P23） | 无对应 |

### 1F. 资源（assets/）

| 类别 | 数量 | 内容 | 原版位置 |
|---|---|---|---|
| icons | 670 | 子目录 blender、studio、tools | assets/icons/ |
| sounds | 63 | 音效文件 | assets/sounds/ |
| training | 18 | 训练素材 | assets/training/ |
| illustrations | 6 | 插图 | assets/illustrations/ |
| blend | 1 | 示例 .blend | assets/blend/ |
| fonts | 1 | 字体 | assets/fonts/ |
| videos | 1 | 视频 | assets/videos/ |

（数量为文件数，`find ... -type f` 统计。）

### 1G. 语言（src/i18n/locales.py:10）

支持的界面语言：`en_US`（默认）、`zh_HANS`、`ja_JP`、`ko_KR`。

---

## 第二部分：外发审计

图例：⚠ 默认开启或自动发生。

| # | 出网点 | 端点或目标 | 发送内容 | 默认 | 触发 | 同意界面 | 证据 |
|---|---|---|---|---|---|---|---|
| P1 | 设备统计 ⚠ | addon 后端 `{base}/v1/sys/device-statistics`；base 默认 `https://api-addon.acggit.com`（src/studio/config/url_config.py:22） | Blender 与插件版本、CPU/GPU 设备名（`;` 拼接）、内存分档（偶数 GB）、`platform.system;version;machine`；附带 Tripo 签名凭证头 | 默认开（collect_version_data 默认 True） | 自动：有签名会话后，启动与登录完成时（src/preferences/privacy.py:31,38-41,60；src/studio/account/core.py:181-185,816,868） | 首启弹窗，复选框默认勾选；点取消视为不上报（src/ops/privacy_tips.py:42-44,55-58；src/timer.py:141-145,169） | src/preferences/privacy.py:12-19,43-49,82-85 |
| P2 | 更新检查 ⚠ | `{base}/v2/sys/version/history?page=1&pageSize=20`（src/update_config.py:20-21） | 无业务字段，仅 GET | 默认开（auto_check_updates 默认 True） | 自动：启动 1 秒后（src/timer.py:170,147-153；src/online_update_addon.py:336-343） | 偏好设置复选框“Check for updates on startup”（src/studio/panels/settings_panel.py:5084） | src/preferences/online_update.py:12-17 |
| P3 | 公告 ⚠ | `{base}/v1/sys/announcements`（src/studio/account/announcements.py:108） | 不发送凭证（文件头注明） | 无开关，常开 | 自动：每次启动读一次；窗口可见时每 300 秒刷新（src/studio/component/announcements_window.py:79,106-108；src/studio/component/announcements.py:17,55-73） | 无 | src/studio/account/announcements.py:105-110 |
| P4 | 区域探测 ⚠ | `{cn 或 ov origin}/v2/sys/region`（src/studio/account/region_bootstrap.py:184-188） | 无业务字段，仅 GET | 无开关 | 自动：启动时仅当区域来源为 pending 或 fallback（src/studio/account/region_bootstrap.py:103-107；src/studio/account/core.py:427）；账户中心“测速”手动再发（src/studio/account/core.py:358-361；src/studio/component/account_center.py:452-461） | 账户中心服务器卡片 | src/studio/account/region_bootstrap.py:113-118 |
| P5 | 登录态、资料、模型列表 ⚠ | `/v1/auth/state`（src/studio/account/auth_session.py:137-139）；`/v1/model/list`（src/studio/account/core.py:1425,1582）；`/v2/billing/ledger`（src/studio/account/genesis_cp.py:243） | 签名凭证；读取账户信息 | 有已保存 key 时开 | 自动：启动时 `restore_tripo_session` 调用 fetch_credits 与 verify_login_state（src/studio/account/core.py:803-816） | 无 | src/studio/account/core.py:969,1469 |
| P6 | 任务轮询与结果下载 ⚠ | `/v2/history`（src/studio/account/task_backends/legacy_history.py:155）；结果文件地址直接 GET（src/studio/account/task_sync.py:66-76,324-364） | 任务编号、签名；无本机内容 | 只要有待处理任务即自动 | 自动（src/studio/account/task_sync.py:195） | 无（任务已由用户提交） | src/studio/account/task_sync.py:66,195,324 |
| P7 | 价格估算与活动 ⚠ | Tripo DCC 适配器 campaigns 接口（src/studio/account/tripo_campaigns.py:114-120） | 区域、环境、应用凭证；模型类别 | 估价时自动拉取，有刷新间隔 | 自动：估价时触发 `_snapshot` 与 `_refresh`（src/studio/account/tripo_campaigns.py:153-186） | 无 | src/studio/account/tripo_campaigns.py:171-186 |
| P8 | 反馈提交、回复、附件 | `/v1/sys/feedback` 提交与列表（src/studio/account/feedback.py:143-146,169）；`/replies`（feedback.py:250）；附件预上传（src/studio/account/feedback_attachment_upload.py:125）；附件访问地址（src/studio/account/feedback_attachments.py:152） | 工单正文、附件、诊断快照（src/studio/component/inbox_window.py:422,492；src/studio/component/feedback_diagnostics.py:310-316） | 手动 | 用户在收件箱点提交（src/studio/component/inbox_window.py:488-489） | 收件箱编辑界面，提交前可见内容 | src/studio/account/feedback.py:143-146 |
| P9 | 错误报告（诊断包）⚠ | `{origin}/v1/sys/error-report`（src/studio/account/error_report_data.py:95-101） | 反馈路径：`ReportOptions(True, True, True, True)`，即 prompt、最近 10 条场景历史与 studio 历史、logger 与控制台尾部（500 与 800 条）、Blender 崩溃日志尾部（src/studio/account/error_report.py:237-251）；版本与系统类型总是包含（src/ops/error_report.py:39）；URL 查询值与密钥等经 `redact_text` 脱敏（src/studio/account/error_report_data.py:119） | 反馈页“Send error report”默认开（src/studio/component/inbox_window.py:191,1185）；操作符路径默认四项全选（src/ops/error_report.py:24-27,29-34） | 随 ISSUE 类工单提交时自动上传；操作符路径需点“准备预览”后再勾选同意上传（src/ops/error_report.py:74,125,151） | 反馈路径只有一个开关，无逐次预览与同意框；操作符路径有预览与同意（src/ops/error_report.py:37-59） | src/studio/account/error_report.py:127,237-255 |
| P10 | 收件箱诊断快照 | 随 P8 工单发送 | 仅白名单事实：环境、网络、缓存状态（src/studio/component/inbox_window.py:422-440,492-500；src/studio/component/feedback_diagnostics.py:310-316） | 点“收集当前状态”后才生成 | 手动 | 收件箱“诊断”按钮 | src/studio/component/inbox_window.py:492-498 |
| P11 | 生成上传（Tripo 与 OSS）| 预上传后上传到 `https://acggit-addon.oss-cn-beijing.aliyuncs.com`（src/studio/providers/oss_uploader.py:64-66）；生成请求发往 `{backend}/v1`（src/studio/providers/builders/v2_image_builder.py:186；tripo_v3_model_builder.py:184） | 用户选中的输入图片或模型 | 手动 | 用户点生成 | 生成面板，无逐次预览 | src/studio/providers/oss_uploader.py:64-66 |
| P12 | 云端图像保留 ⚠（名义开关） | 无发送代码 | 无 | 设置项默认 True | 不发生（全仓 src 中只有 UI 与设置目录引用） | 设置项“Save generated images to cloud”（src/studio/panels/settings_panel.py:4940） | src/preferences/privacy.py:86-89 |
| P13 | Tripo 设备授权页 | 浏览器打开授权或充值页（src/studio/account/auth_providers/tripo_web.py:21,291） | 授权页地址（带本地化参数，tripo_web.py:71-80） | 手动 | 用户点登录（tripo_web.py:140） | 登录面板 | src/studio/account/auth_providers/tripo_web.py:140,176 |
| P14 | 外部 DCC 适配器 | `tripo_dcc` 客户端（src/studio/account/tripo_dcc/client.py:310） | 签名请求 | 随账号功能 | 登录后自动 | 无 | src/studio/account/tripo_dcc/client.py:162 |
| P15 | 提示词优化端点 | 默认 `https://api.deepseek.com`（src/preferences/debug.py:415），用户可改 | 用户提示词；API key 字段默认空（debug.py:418-421） | 端点默认外部；使用时才发 | 手动，启用优化后 | 偏好设置“Prompt optimizer” | src/preferences/debug.py:413-421 |
| P16 | 第三方模型接入 | 用户配置的 base_url（src/preferences/agent_providers.py:78,508-513） | 用户对话内容 | 默认值未核实 | 手动配置后 | 模型服务设置 | src/preferences/agent_providers.py:78,508-513 |
| P17 | 代理测试 | `https://www.gstatic.com/generate_204`（src/network.py:32） | 无业务数据，请求会暴露本机出口 IP | 手动 | 点测试按钮（src/ops/network_proxy.py:27） | 网络设置面板 | src/network.py:127-131 |
| P18 | 外部消息 Webhook | 用户配置的 HTTPS 端点（src/notification/webhook.py:218-221） | 通知标题、正文、来源、时间（src/notification/__init__.py:92-101） | 默认关（webhook_enabled 默认 False） | 开启后自动转发带 forward_webhook 的通知（src/notification/__init__.py:53,92） | 设置“Network & Privacy”分区（src/studio/panels/settings_panel.py:495） | src/preferences/__init__.py:1503-1506 |
| P19 | B 站课程源 | `api.bilibili.com` 的 view、player、playurl 接口（src/studio/training/source_reader.py:369,397,454,460）；可下载 MP4（source_reader.py:440） | 视频编号、分 P 号；请求头 `User-Agent: InfHeartOS lesson reader`（source_reader.py:175-176） | 手动 | 用户粘贴 B 站链接后（source_reader.py:363） | 训练面板输入框 | src/studio/training/source_reader.py:135,363 |
| P20 | pip 安装 | PyPI 镜像（src/utils/pkg_installer.py:20-24，类未被调用）；cua-driver 组件经 pip 安装（src/utils/computer_use_deps.py:478-482） | 包名、版本、索引请求 | 手动 | 点安装电脑操作组件（src/ops/agent_computer_use.py:25） | 操作符面板 | src/utils/computer_use_deps.py:478-482 |
| P21 | Forma CLI | 本机子进程；源码包 Cargo.lock 共 22 个包，包名中未见 reqwest、ureq、hyper、curl 等网络库；运行时只把二进制拷到缓存目录（src/studio/agent/forma_runtime.py:135-136） | 无 | 不适用 | 不适用 | 不适用 | External/forma/README.md:1-10 |
| P22 | 其他 wheel | fragfx、pypinyin、vtracer 与 slimgui 的 wheel 中未见 urllib、socket、http.client 调用（只读 grep；slimgui 文本中出现 "requests" 13 次，未进一步确认用途） | 无 | 不适用 | 不适用 | 不适用 | External/fragfx_wheels/fragfx-0.1.1-py3-none-any.whl |
| P23 | 内置 websockets | src 中无 `import websockets`，仅 External/websockets 自带文档示例（External/websockets/asyncio/client.py:186） | 无 | 不适用 | 不适用 | 不适用 | External/websockets/__init__.py:1 |
| P24 | 输入法钩子 | 系统输入法桥接，本机调用 OS API（External/input_method_hook/__init__.py:1-20）；_objc_bridge.py:284 仅为 Apple 文档链接注释 | 无 | 不适用 | 不适用 | 不适用 | src/studio/ime.py:17 |
| P25 | 本地写入（参考） | 首启确认后写 Blender 偏好设置（src/ops/privacy_tips.py:15-31）；性能分析 JSON（src/studio/profiler/exporters.py:68）；剪贴板图片存本地（src/utils/clipboard.py:127） | 本机文件 | 不适用 | 不适用 | 不适用 | src/ops/privacy_tips.py:15-31 |

### 2A. 标记为 ⚠ 的重点

1. **设备统计默认开启且自动发送**（P1）。首启弹窗默认勾选（src/ops/privacy_tips.py:42-44），拒绝需要手动取消勾选；发送需要已签名的 Tripo 会话，发送内容包括硬件名和内存分档（src/preferences/privacy.py:43-49）。
2. **更新检查默认开启，启动自动请求**（P2，src/preferences/online_update.py:12-17；src/timer.py:170）。
3. **公告无开关，启动即拉取，窗口打开时每 5 分钟刷新**（P3，src/studio/component/announcements.py:17）。
4. **区域探测在区域未确定时启动自动发送**（P4，src/studio/account/region_bootstrap.py:103-107）。
5. **错误报告随反馈默认上传，内容最多，且无逐次预览**（P9，src/studio/component/inbox_window.py:191；src/studio/account/error_report.py:245）。这与 MRelay 设计“诊断包本地预览、脱敏、手动导出”（功能完整性对照.md:67）相反。
6. **云端图像保留开关默认 True 但无代码读取**（P12，src/preferences/privacy.py:86-89）。界面上显示为已开启，实际不产生上传；如果将来接入，需要重新审计。
7. **任务轮询与价格估算自动发生**（P6、P7）。它们只在已有任务或估价时才发请求，但不需要用户再次确认。

### 2B. 观察（超出本区域）

- `src/studio/agent/web/official_search.py:26` 的 `/v1/search/web` 属于 Agent 区，本次未审计。
- `src/utils/async_request.py:58,85` 的 `VERSION_URL` 位于文档字符串示例中，不是实际调用。
- `src/studio/gui/texture.py:1045-1047` 导入 `External/animated_image_decoder`，但 External/ 下不存在该模块；失败后回退到 `from decoder import WebPDecoder`，该回退路径未核实是否存在。
- `src/notification/webhook.py` 与 `src/studio/account/*` 的其他端点没有逐条验证响应处理，只核对了请求地址和触发条件。

---

## 第三部分：汇总

- 第一部分：1A 至 1D 共 39 个带 MRelay 状态的能力行；1E 外部包 7 行；1F 资源 7 类；1G 语言 4 种。
- MRelay 状态统计（1A 至 1D，39 行）：✅ 2、🟡 11、❌ 14、➖ 12。
- 第二部分外发：P1 至 P25 共 25 行；标 ⚠ 的有 9 行（P1、P2、P3、P4、P5、P6、P7、P9、P12）。
- 需要优先处理的默认开启或自动外发：P1、P2、P3、P4、P9。
