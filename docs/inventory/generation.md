# 原版生成能力清单（src/studio 生成链路）

范围：generation/、providers/（含 builders/）、model_services/、clients/、refinement/、tasks/、core/、config/。
原版根目录：/home/claude/untrusted/infheart/InfHeartOS/src/studio（只读）。
MRelay：/home/claude/mrelay/src/mrelay/generation；操作表 /home/claude/inventory/mrelay_ops.tsv。
行号以原版文件为准；MRelay 行号以 MRelay 文件为准。

## 一、3D 生成（Tripo，经 DCC 中转）

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 单图→3D | 单张参考图提交 P1/P2/H3.x；参考图先经我方后端 OSS 预上传，Tripo 收到 URL | providers/builders/tripo_v3_model_builder.py:94-118；config/models_config.yaml:1326 | DCC 中转 generation/image-to-model；图片走 {api-addon}/v1/resource/upload-ticket 与阿里云 OSS | 🟡 | generation.cloud_send（image3d）：cloud.py:234 直连 /v3/files + /v3/generation/image-to-model，固定模型 |
| 文生 3D | 只给提示词，input_mode=Text，不带参考图 | providers/builders/tripo_v3_model_builder.py:127-143；core/tripo_multiview.py:20 | DCC 中转 generation/text-to-model | 🟡 | generation.cloud_send（text3d）：cloud.py:110 |
| 多视图→3D | 正/左/后/右视图各传 OSS，inputs 为 [{视图: URL}] | providers/builders/tripo_v3_model_builder.py:145-179；providers/builders/tripo_v3_model_builder.py:150（视图循环） | DCC 中转 generation/multiview-to-model | 🟡 | generation.cloud_send（multiview，2–4 张 file_token）：logic.py:453-456；cloud.py:266 |
| 单图→四视图（TRIPO-Multiview） | 单图生成前/左/后/右四视图，供多视图 3D 使用 | config/models_config.yaml:363-405（entry 在 372）；providers/builders/tripo_v3_multiview_image_builder.py:14-49 | DCC 中转 generation/image-to-multiview | ❌ | 无 |
| 图→高斯泼溅（Splat） | 单图生成 3D Gaussian Splat，可选 model_seed | config/models_config.yaml:1124-1163（entry 1133，seed 1150）；providers/builders/tripo_v3_multiview_image_builder.py:51-60 | DCC 中转 generation/image-to-splat | ❌ | 无 |
| 自动骨骼绑定（rig） | 对已生成 GLB 按骨架类型绑定，输出 GLB，固定 25 积分 | core/rig_request.py:9，85-90；providers/builders/tripo_rig_builder.py:8-22；generation/service.py:1639 | DCC 中转 animations/rig | ❌ | 无 |
| 骨架类型选择（8 种） | biped、quadruped、hexapod、octopod、avian、serpentine、aquatic、others | core/rig_request.py:91-100 | 无（参数，随 rig 请求发出） | ❌ | 无 |
| 可绑定性检查（rig-check） | 提交前检查模型可否绑定，并给出推荐骨架；轮询任务结果 | providers/tripo_rig_check.py:70-98（提交在 74，轮询在 82） | DCC 中转 animations/rig-check 与 tasks/{task_id} | ❌ | 无 |
| 贴图重绘（retexture） | 对已有 GLB 重新生成 PBR 贴图；来源为原任务或上传的 GLB | core/retexture_request.py:12-15，186-200；providers/builders/tripo_texture_builder.py:40-79；generation/service.py:1659-1689 | DCC 中转 models/texture | ❌ | 无 |
| 贴图引导（文字 / 单图 / 多视图） | TextureGuidance 三种模式互斥；多视图可用 view-key 或 positional 格式 | core/retexture_request.py:24-25，103-131；providers/builders/tripo_texture_builder.py:66-75 | 参考图经 OSS 预上传后以 URL 交给 Tripo | ❌ | 无 |
| 贴图质量档位（retexture） | fast、standard、detailed、extreme，积分分别为 10、10、20、30 | core/retexture_request.py:39-44 | 同 retexture | ❌ | 无 |
| 贴图与几何对齐 | original_image（原图颜色优先）或 geometry（几何优先） | core/retexture_request.py:18-21；providers/builders/tripo_v3_model_builder.py:28 | 同 retexture | ❌ | 无 |
| GLB 源模型上传 | 150 MB 上限；先取 presign 再 PUT 到预签名地址，返回 file_token | providers/tripo_model_upload.py:30-70（presign 在 47，PUT 在 61）；core/retexture_request.py:22 | DCC 中转 files/presign；Tripo 预签名存储（PUT 不带 DCC 头） | ❌ | 无（MRelay 只上传图片） |
| 输入模式 input_mode | Single、Multiview、Text 三种互斥 | config/models_config.yaml:1365；providers/builders/tripo_v3_model_builder.py:89-92 | 同上三个端点 | 🟡 | generation.cloud_send 三种 kind（image3d、multiview、text3d）：cloud.py:104-160 |
| 文字提示与负向词 | Text 模式必填 prompt，negative_prompt 可选 | providers/builders/tripo_v3_model_builder.py:127-133；config/models_config.yaml:1390 | 同文生 3D | 🟡 | logic.py:460-464 只带 prompt，无负向词 |
| 模型版本（Tripo 侧） | P1-20260311、P2-20260801、v3.0-20250812（H3）、v3.1-20260211（H3.1）、v3.5-20261108（H3.5） | config/models_config.yaml:1328、1294、1231、1221、1169 | 随请求体 model 字段发出 | 🟡 | logic.py:53 固定 TRIPO_MODEL=v3.1-20260211 |
| 面数 face_limit | P1 默认 5000、范围 48–20000；H3.5 上限 200 万；H3.1 上限 150 万；P2 默认 10 万、上限 100 万；越界按 dynamic_bounds 截断 | config/models_config.yaml:1427（P1）、1176（H3.5）、1223（H3.1）、1302（P2）；providers/builders/tripo_v3_model_builder.py:292-311 | 随请求体发出 | ❌ | 无（请求体只含 model 与 input，logic.py:460-464） |
| 几何质量 geometry_quality | standard 或 detailed（H3、P2 系列） | config/models_config.yaml:1263（H3）；providers/builders/tripo_v3_model_builder.py:28 | 随请求体发出 | ❌ | 无 |
| 四边面 quad | 四边面拓扑开关（H3、P2；与 generate_parts 互斥） | config/models_config.yaml:1272（H3）、1309（P2）；providers/builders/tripo_v3_model_builder.py:30，284-287 | 随请求体发出 | ❌ | 无 |
| 智能减面 smart_low_poly | 智能低面开关（H3；与 generate_parts 互斥） | config/models_config.yaml:1277（H3）；providers/builders/tripo_v3_model_builder.py:30，50-53 | 随请求体发出 | ❌ | 无 |
| 部件分割 generate_parts | 生成可分部件的模型（Parts）；要求关闭贴图，且与 quad、smart_low_poly 互斥 | config/models_config.yaml:1282（H3）、1190（H3.5）；providers/builders/tripo_v3_model_builder.py:42-53 | 随请求体发出 | ❌ | 无 |
| 纹理类型 texture_type | Disable、Default、PBR（PBR 隐含开贴图） | config/models_config.yaml:1440（P1）、1182（H3.5）；providers/builders/tripo_v3_model_builder.py:36-39 | 随请求体发出 | ❌ | 无 |
| 纹理质量 texture_quality | P1 为 standard、detailed；H3.5 为 fast、standard、detailed、extreme | config/models_config.yaml:1449（P1）、1191（H3.5）；providers/builders/tripo_v3_model_builder.py:273-275 | 随请求体发出 | ❌ | 无 |
| 超分 upscale | H3.5 对输入图超分（布尔） | config/models_config.yaml:1203；providers/builders/tripo_v3_model_builder.py:288-289 | 随请求体发出 | ❌ | 无 |
| 朝向 orientation | default 或 align_image（单图与多视图） | config/models_config.yaml:1468；providers/builders/tripo_v3_model_builder.py:27-28，277-282 | 随请求体发出 | ❌ | 无 |
| 自动尺寸 auto_size | Enable、Disable | config/models_config.yaml:1458；providers/builders/tripo_v3_model_builder.py:276 | 随请求体发出 | ❌ | 无 |
| 站点与测试环境 | 国内站 tripo3d.com、全球站 tripo3d.ai；测试环境仅在开发开关全开时启用 | config/service_profiles.py:18-35；config/url_config.py:142-169；config/tripo_endpoints.py:31-34 | 生产：openapi-partner.tripo3d.com / .ai；测试：openapi-partner-staging.tripo3d.com / connect-staging.tripo3d.ai | ✅ | ops.py:459 REGION（global、cn）；cloud.py:15 HOSTS。无测试环境 |
| 3D 积分估价 | 本地积分表，不接受目录价覆盖；P1 基础价 40 | config/models_config.yaml:1497-1506；core/pricing.py:1 | 无（本地计价） | ❌ | 无 |
| Tripo 任务 ID 与状态查询 | 提交返回 task_id；状态由插件后端 /v2/history 代查 | providers/parsers/tripo_v3_task_parser.py:27-37；account/task_sync.py:529 | {api-addon}/v2/history（代查） | 🟡 | cloud.py:283 GET /v3/tasks/{id}（直查） |

## 二、图像生成

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 云端图像模型组（17 个） | Midjourney v8.2（含 Fast、Turbo）、GPT-Image-2.6 / 2.5（Flare、Sunburst）、GPT-Image2、Nano Banana 3 / 2.1 / 2 / Pro、Seedream 5.5、Grok Imagine 2.0、Muse Image、MAI Image 2.7、MiniMax-H3-Image | config/models_config.yaml:20、47、71、114、136、152、273、278、283、288、313、320、346、405、447、463、480；config/model_templates.py:30-39 | {api-addon}/v2/service/image | ❌ | 无云端图像模型（generation.image 为本机 ComfyUI） |
| 文生图（V2 通道） | 无参考图时提交；按模型收比例、分辨率或像素尺寸 | providers/builders/v2_image_builder.py:57，168-170；providers/builders/tripo_v3_image_builder.py:95 | {api-addon}/v2/service/image；官方渠道为 DCC 中转 generation/text-to-image | 🟡 | generation.image（本机 ComfyUI 文生图，非同源）：ops.py:484；logic.py:173 |
| 图生图 / 多参考图 | reference_images 经 OSS 预上传，后端按 resourceSetId 拼装；官方渠道为 image-to-image | providers/builders/v2_image_builder.py:174-192，278-317；providers/builders/tripo_v3_image_builder.py:163-170；config/models_config.yaml:12 | {api-addon}/v1/resource/upload-ticket → OSS；DCC 中转 generation/image-to-image | ❌ | generation.inpaint 为本机遮罩重绘（ops.py:491），不是参考图生图 |
| 风格参考图 | 单张风格图，附带风格权重 | config/models_config.yaml:166-188，261；providers/builders/v2_image_builder.py:194-206 | {api-addon}/v1/resource/upload-ticket → OSS | ❌ | 无 |
| 分辨率与比例 | V2 按模型列出比例（1:1 至 21:9）与 1K、2K、4K；官方渠道按像素预算换算宽高 | config/models_config.yaml:32-37；providers/builders/v2_image_builder.py:262-276；providers/builders/tripo_v3_image_builder.py:36-55 | 同文生图 | 🟡 | ops.py:436-437 width、height（512–2048），无比例选项 |
| 输出格式与透明背景 | output_format（如 jpeg）；background 为 auto 或透明 | config/models_config.yaml:61-65，86-90 | 同文生图 | ❌ | 无 |
| Midjourney 参数组 | stylize、chaos、weird、raw、tile、hd、seed、iw、sw 等 | config/models_config.yaml:199-260（块 152-272）；core/midjourney_prompt.py:155 | 同文生图 | ❌ | 无 |
| 种子 seed | Midjourney 的 seed（yaml:241）；Splat 的 model_seed（yaml:1150） | config/models_config.yaml:241、1150；providers/builders/tripo_v3_multiview_image_builder.py:55-60 | 随请求体发出 | 🟡 | ops.py:438 SEED（默认 42，0 至 2^31-1） |
| 批量张数 batch_count | 一次提交 N 个相同任务（默认 1） | clients/universal_client.py:414-416；clients/task_submission.py:150-161 | 逐个提交任务 | ❌ | 无 |
| 线稿提取 | 参考图或视口渲染（FastRender）提取线稿，分辨率 1K；按渠道报价 | clients/universal_client.py:797-817；clients/task_payloads.py:10 | 图像模型，经 {api-addon}/v2/service/image | ❌ | 无 |
| 文字编辑（图内文字改写） | 参考图加提示词，可设比例与分辨率 | clients/universal_client.py:819-828；clients/task_payloads.py:42 | 同文生图 | ❌ | 无 |
| 背景移除 | 用声明为图像输出的模型做 edit，背景设为透明，结果经本地 alpha 校正 | model_services/background_removal.py:69-107（旧路由已退役：clients/universal_client.py:830-837） | 用户配置的 Responses 服务：model_services/requests.py:709 | ❌ | 无（MRelay 无抠图操作） |
| 图生提示词（反推） | 图片或视口转文字提示词，走视觉模型 | providers/builders/prompt_reverse_builder.py:11-40；clients/task_payloads.py:81；model_services/reverse.py:292，351（旧路由已退役：clients/universal_client.py:886-893） | 用户配置的视觉模型：model_services/requests.py:554 | ❌ | 无 |
| 提示词优化 | 短提示词扩写，使用可配置的优化模型（地址、模型名、密钥） | model_services/settings_ui.py:116-117；model_services/migration.py:13（旧版默认地址） | 用户配置的 OpenAI 兼容服务 | 🟡 | generation.optimize_prompt：ops.py:541，远程调用见 ops.py:402-410；llm.py:91-121 |
| 用户自配模型服务 | chat_completions 与 responses 两种 API 模式；地址由用户填写 | model_services/provider_editor.py:55-59，468；model_services/requests.py:554-686 | 用户填写的 base_url | 🟡 | llm.py:91 remote_chat（白名单加环境变量密钥） |

## 三、视频生成

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 云端视频模型组（18 个） | Seedance 2.5、2.5 Flash、2.0、2.0-Face；Veo 3.1 Fast、Quality、Lite；MAGI 2；HappyWan、HappyWan Prime；Gemini Omni 1.2 Flash；Kling V4、V4 Flash；Muse Video；Midjourney Video；MiniMax-H3、H3-Max、H3 Lite | config/models_config.yaml:499、519、539、554、569、616、668、676、709、743、778、819、873、899、917、956、979、996、1119 | {api-addon}/v2/service/video（providers/builders/sd2_builder.py:124-125；子类复用） | ❌ | 无云端视频（generation.image_to_video 为本机 ComfyUI） |
| 图生视频（单图） | 单参考图生成视频；图经 OSS 预上传 | providers/builders/sd2_builder.py:105-125，192-220 | {api-addon}/v2/service/video | 🟡 | generation.image_to_video（本机 ComfyUI）：ops.py:498，frames 2–25、fps 1–30（ops.py:441-442） |
| 首尾帧视频 | 首帧与尾帧两张图，reference_strategy 为 StartEndFrame | providers/builders/sd2_builder.py:233-270；config/models_config.yaml:531-533 | 同上 | 🟡 | generation.first_last_video（本机 ComfyUI）：ops.py:512；frames 为 4n+1（ops.py:456） |
| 多参考图视频 | multi_source_media 最多 3 张图作参考 | config/models_config.yaml:524-528；providers/builders/sd2_builder.py:241-257 | 同上 | ❌ | 无 |
| 视频时长 duration | 按模型区间；Veo 固定 8 秒 | config/models_config.yaml:512-515、604；providers/builders/sd2_builder.py:210-220 | 同上 | 🟡 | ops.py:441-442（frames、fps 代替时长） |
| 视频分辨率与比例 | 比例与分辨率按模型归一化 | providers/builders/sd2_builder.py:192-209 | 同上 | 🟡 | ops.py:436-437（width、height，本机） |
| 生成音频 generate_audio | 布尔开关，默认开 | config/models_config.yaml:608-612、644 | 同上 | ❌ | 无 |
| 动作强度 motion | Midjourney Video：high 或 low | config/models_config.yaml:856-860；providers/builders/midjourney_video_builder.py:20 | 同上 | ❌ | 无 |

## 四、上传、下载与外发主机

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 参考图预上传（OSS） | 我方后端签发 upload-ticket，再 PUT 到阿里云 OSS；bucket 为 acggit-addon | providers/oss_uploader.py:64-66，145；providers/upload_ticket.py:1-116 | {api-addon}/v1/resource/upload-ticket；acggit-addon.oss-{region}.aliyuncs.com | 🟡 | cloud.py:89-100（POST /v3/files）；comfy.py:89-99（本机 /upload/image） |
| 结果下载 | 只下载任务返回的 URL 结果，并检查大小与类型 | core/result_download.py:18-40；account/task_sync.py:66 | 结果 URL（各厂商地址） | ✅ | cloud.py:297 download；comfy.py:140 fetch |

## 五、任务生命周期

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 任务状态机 | none、pending、preparing、running、processing、submitted、completed、failed、cancelled 共 9 个 | tasks/task.py:44-56；tasks/task.py:271（set_state） | 无 | 🟡 | cloud.py:19 FAILED 集合；ops.py:232 _done |
| 提交与并发 | 线程池：TaskManager 默认 10，首次实例化取 6 | tasks/task.py:510、525、541 | 无 | ❌ | 无队列（同步执行，ops.py:96） |
| 进度显示 | 按阶段与预计耗时估算进度；占位符显示进度 | core/generation_placeholders.py:212-229；clients/progress_estimator.py:16-30；tasks/task.py:86-110 | 无 | ❌ | 无 |
| 远端状态轮询 | 后台每 10 秒分批查询；单任务走 /v2/history | account/task_sync.py:529、195、301；clients/history/online.py:265-300 | {api-addon}/v2/history/list；{api-addon}/v2/history | 🟡 | cloud.py:272-296 poll（单次 GET /v3/tasks/{id}，无后台轮询） |
| 取消 | 取消本地任务与限流等待；已发出的远端任务不撤销（本范围未见远端取消接口） | tasks/task.py:253-265；tasks/universal_task.py:75；providers/universal_provider.py:81-83；clients/task_submission.py:172-174 | 无远端调用 | ❌ | 无取消操作 |
| 限流退避重试 | 最多 8 次，从 5 秒起翻倍，上限 60 秒；有 Retry-After 时优先采用 | providers/universal_provider.py:15-16，157-178 | 同请求目标 | ❌ | 无 |
| 连接失败按同一 reqId 重放 | 仅对标记 replay_safe 的端点，在连接层失败时重放；读超时不重放 | providers/universal_provider.py:189-201；providers/builders/base.py:31 | 同请求目标 | ❌ | 无 |
| 顺序子任务链 | 多步任务，上一步结果作为下一步输入 | tasks/sequence_task.py:38，143-221，250-272 | 视子任务而定 | ❌ | 无 |
| 提交审批（预算与权限） | 提交前请求审批（含场景构建审批）；之后执行提交、释放、结算 | generation/approval.py:209-263，353，452-458 | 无 | 🟡 | mrelay_ops.tsv:25-27（cloud_fetch、cloud_preview、cloud_send 标为 human 且 undoable） |
| 积分与额度闸门 | 提交前检查可用积分 | generation/service.py:722，1048-1057 | 账户后端 | ❌ | 无 |
| 凭证冻结 | 提交前在主线程冻结凭证与地址（TaskAuth） | generation/service.py:689-718 | 无 | 🟡 | cloud.py:163-166（环境变量 TRIPO_API_KEY，非冻结） |
| 本地历史记录 | 全局索引与每任务参数快照；媒体缓存 | clients/history/history.py:1-15；clients/history/storage.py:1-12；clients/history/generation_store.py:1-12 | 无（本地） | 🟡 | ops.py:46-80（任务目录：_new_task、_write_task、_read_task） |
| 云端历史 | 账户侧生成列表，按类型分页并拉取结果 | clients/history/online.py:265-300；clients/history/online.py:320（fetch_model_history_rows） | {api-addon}/v2/history/list | ❌ | 无 |
| 从历史重新生成 | 按历史项参数直接重新提交；retexture 进入精修版本 | clients/history_regeneration.py:123-140 | 同原请求 | ❌ | 无 |
| 恢复（重启后保留） | 模型参数按模型持久化，启动时恢复 | clients/universal_client.py:191-206，261；core/generation_state.py:149，226 | 无（本地 JSON） | 🟡 | ops.py:237 _fetch（按任务目录恢复结果）；ops.py:552 generation.fetch |
| 修复中间态（贴图修复） | 标记修复中，完成或失败时回写 | generation/service.py:1327-1356 | 无 | ❌ | 无 |
| 丢弃任务 | 从注册表移除任务 | generation/service.py:1302-1313 | 无 | ❌ | 无 |
| 导入结果 | 把模型结果导入场景，或替换目标材质 | generation/service.py:1399-1426；refinement/material_transfer.py:257-302 | 无 | 🟡 | ops.py:232-234 _done（结果存入任务目录） |

## 六、精修与场景

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 模型精修（refine_model） | 4 种预设：提升细节、保持原结构、游戏资产优化、材质增强 | refinement/preferences.py:23-30；refinement/service.py:436-449 | 按所选模型路由（云端或本地） | ❌ | 无 |
| 图生场景（image_to_scene） | 5 种预设：完整场景、关键物体、建筑、室内、自然环境；通过 Genesis 运行时创建 | refinement/preferences.py:30-37；refinement/image_scene.py:339-360 | 视路由而定 | ❌ | 无 |
| 槽位批量生成 | 按批次提交槽位生成；失败槽位跳过；预算按批结算 | refinement/slot_generation.py:69-123 | 云端 generate 路由 | ❌ | 无 |
| 生成路由 | generate（云端）、forma、blender、keep 四选一，不可用则回落到下一个本地路由 | refinement/scene_build.py:148-166（default_route）；167-177（fallback_route）；179-196（resolve_routes） | generate 走云端，其余本机 | ❌ | 无 |
| 材质回写 | 把 GLB 材质应用到目标对象，校验 UV 与材质签名 | refinement/material_transfer.py:257-302 | 无 | ❌ | 无 |
| 高斯泼溅本地导入 | .splat 扩展名与 MIME 校验，本地导入 | core/splat.py:8-9 | 无 | ❌ | 无 |

## 七、MRelay 独有（本范围原版未见对应实现）

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 本机图生 3D（image_to_glb） | 单图经 ComfyUI 生成 GLB，分辨率 64–512 | 无（本范围 grep 未命中；原版 3D 全部经 Tripo 中转） | 本机 ComfyUI 127.0.0.1（comfy.py:47） | — | ops.py:505；logic.py:270 |
| 全景天空 | 经 ComfyUI 生成全景图，宽为高的两倍 | 无（本范围 grep 未命中） | 本机 ComfyUI | — | ops.py:534；logic.py:367 |
| 局部重绘（inpaint） | 图加遮罩，按强度重绘 | 无（本范围 grep 未命中） | 本机 ComfyUI | — | ops.py:491；logic.py:198 |
| 自定义工作流 | 提交 JSON 工作流，节点受白名单约束，最多 300 节点 | 无（本范围 grep 未命中） | 本机 ComfyUI | — | ops.py:589；logic.py:14-50（ALLOWED_NODES）；logic.py:47 |
| 本机模型与服务检查 | 列出 ComfyUI 检查点与本机 LLM 模型名，只读 | 无（本范围 grep 未命中） | 本机端口 | — | ops.py:597、603；ops.py:373-398 |

## 八、Tripo 端点路径（原版，精确路径）

原版全部经 DCC 中转。中转把 `/provider/dcc/v1/api/<entry>` 转发为 apiv3 的 `/v3/<entry>`（config/tripo_endpoints.py:4-5，26-27，49-51）。完整地址为 `<主机>/provider/dcc/v1/api/<entry>`。

| entry（相对路径） | 用途 | 出处 |
|---|---|---|
| generation/text-to-model | 文生 3D | providers/builders/tripo_v3_model_builder.py:127-143；core/tripo_multiview.py:20 |
| generation/image-to-model | 单图 3D | config/models_config.yaml:1326 |
| generation/multiview-to-model | 多视图 3D | providers/builders/tripo_v3_model_builder.py:146 |
| generation/image-to-multiview | 单图四视图 | config/models_config.yaml:372 |
| generation/image-to-splat | 高斯泼溅 | config/models_config.yaml:1133 |
| generation/text-to-image | 文生图（官方渠道） | config/models_config.yaml:11 |
| generation/image-to-image | 图生图（官方渠道） | config/models_config.yaml:12 |
| models/texture | 贴图重绘 | generation/service.py:1669；providers/builders/tripo_texture_builder.py:43 |
| animations/rig | 骨骼绑定 | core/rig_request.py:9；providers/builders/tripo_rig_builder.py:11 |
| animations/rig-check | 可绑定性检查 | providers/tripo_rig_check.py:74 |
| tasks/{task_id} | 轮询 rig-check 结果 | providers/tripo_rig_check.py:82 |
| files/presign | GLB 上传票据（再 PUT 到返回的预签名地址） | providers/tripo_model_upload.py:47，61 |

主机（由 config/service_profiles.py:18-35 决定）：
- 国内生产：https://openapi-partner.tripo3d.com/provider/dcc/v1/api/
- 全球生产：https://openapi-partner.tripo3d.ai/provider/dcc/v1/api/
- 国内测试：https://openapi-partner-staging.tripo3d.com/provider/dcc/v1/api/
- 全球测试：https://connect-staging.tripo3d.ai/provider/dcc/v1/api/

我方后端：国内 https://api-addon.acggit.com，全球 https://api-addon-ovs.acggit.com（config/service_profiles.py:21、29）。端点：v1/resource/upload-ticket、v2/service/image、v2/service/video、v2/history、v2/history/list。

MRelay 直连（cloud.py:15、65-68）：https://openapi.tripo3d.ai/v3 与 https://openapi.tripo3d.com/v3，路径为 /files、/generation/text-to-model、/generation/image-to-model、/generation/multiview-to-model、/tasks/{id}。apiv3 路径与原版相同，差别在于：原版经中转并由我方后端预上传、签名，MRelay 直连并用自己的 TRIPO_API_KEY。

## 九、统计

计数规则：一行计一个能力；🟡 为部分对应；— 为 MRelay 独有行（不计入 ✅/🟡/❌）。

COUNTS

| 分组 | 行数 | ✅ | 🟡 | ❌ | — |
|---|---|---|---|---|---|
| 一、3D 生成（Tripo） | 29 | 1 | 7 | 21 | 0 |
| 二、图像生成 | 15 | 0 | 5 | 10 | 0 |
| 三、视频生成 | 8 | 0 | 4 | 4 | 0 |
| 四、上传、下载与外发主机 | 2 | 1 | 1 | 0 | 0 |
| 五、任务生命周期 | 18 | 0 | 7 | 11 | 0 |
| 六、精修与场景 | 6 | 0 | 0 | 6 | 0 |
| 七、MRelay 独有 | 5 | 0 | 0 | 0 | 5 |
| 合计 | 83 | 2 | 24 | 52 | 5 |

原版有对应的能力共 78 行：✅ 2、🟡 24、❌ 52。MRelay 独有 5 行。