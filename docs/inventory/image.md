# 图像能力清单（InfHeartOS 原版 vs MRelay）

原版路径相对于 `/home/claude/untrusted/infheart/InfHeartOS/src/`，MRelay 路径相对于 `/home/claude/mrelay/src/mrelay/`。MRelay 状态以 `/home/claude/inventory/mrelay_ops.tsv` 的 op 为准（括号内为 tsv 行号）。

## 一、编辑器工具轨（image_edit）

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| AI 编辑（区域与整图） | 用文字描述改动，涂出区域后提交云端图像编辑，区域上限 128 | studio/image_edit/submit.py:219,322; studio/image_edit/editor_ui.py:5740,5759,5784 | 云端，账户后端的编辑模型 | 🟡 | generation/ops.py:492 `generation.inpaint`（本机 ComfyUI，tsv:34） |
| 选择与变换（V） | 选中图层后移动、缩放、旋转 | studio/image_edit/workspace_tools.py:19; studio/image_edit/geometry_transform.py:17 | 无 | ❌ | 无对应 op |
| 矩形、椭圆、对象选区（M） | 框选，Shift 加选、Alt 减选，对象模式按颜色给出候选 | studio/image_edit/workspace_tools.py:21; studio/image_edit/assisted_selection.py:31 | 无 | ❌ | 无对应 op |
| 套索（L） | 自由或多边形选区 | studio/image_edit/workspace_tools.py:23; studio/image_edit/selection_tool.py:1 | 无 | ❌ | 无对应 op |
| 魔棒（W） | 按 Lab 色差选连通的相近颜色 | studio/image_edit/workspace_tools.py:39; studio/image_edit/magic_wand.py:372,480 | 无 | ❌ | 无对应 op |
| 钢笔路径（P） | 贝塞尔路径，转选区或矢量图层 | studio/image_edit/workspace_tools.py:37; studio/image_edit/vector_path.py:1 | 无 | ❌ | 无对应 op |
| 文字图层（T） | 用 Blender 字体引擎渲染文字图层 | studio/image_edit/workspace_tools.py:25; studio/image_edit/text_layer.py:94 | 无 | ❌ | 无对应 op |
| 形状图层（U） | 矩形、椭圆、线、多边形、星形，可重新编辑 | studio/image_edit/workspace_tools.py:35; studio/image_edit/shape_layer.py:139,383 | 无 | ❌ | 无对应 op |
| 画笔（B） | 压感、气笔、平滑、拉弦、补偿、对称 | studio/image_edit/workspace_tools.py:27; studio/image_edit/editor_ui.py:4060,4072,4099,4117,4135,4138; studio/image_edit/brush_smoothing.py:21 | 无 | ❌ | 无对应 op |
| 橡皮擦（E） | 擦除为透明 | studio/image_edit/workspace_tools.py:29; studio/image_edit/stroke_rasterizer.py:1 | 无 | ❌ | 无对应 op |
| 油漆桶（G） | 相近颜色填充，容差、连续、抗锯齿、采样全部图层 | studio/image_edit/workspace_tools.py:31; studio/image_edit/pixel_tools_ui.py:1588,1591,1593,1595 | 无 | ❌ | 无对应 op |
| 渐变 | 前景到背景的渐变，可反向，支持 45° 吸附 | studio/image_edit/workspace_tools.py:33; studio/image_edit/pixel_tools_ui.py:86,1607 | 无 | ❌ | 无对应 op |
| 裁剪画布 | 按框或比例裁剪，并处理自由变换 | studio/image_edit/workspace_tools.py:45; studio/image_edit/crop_math.py:1; studio/image_edit/geometry_transform.py:243 | 无 | ❌ | 无对应 op |
| 画布尺寸调整 | 改画布尺寸，可选重采样（双三次、最近邻），背景透明或着色，上限 8192 px | studio/image_edit/geometry_transform.py:133; studio/image_edit/editor_ui.py:1817,1976 | 无 | ❌ | 无对应 op |
| 图像切片 | 按网格、单元格尺寸、参考线或透明区域切分（C） | studio/image_edit/workspace_tools.py:43; studio/image_edit/slicing.py:123,136,168,192 | 无 | ❌ | 无对应 op |
| 基础调整：亮度、对比、饱和、高光、阴影 | 滑杆式色调调整 | studio/image_edit/pixel_tools_ui.py:63; studio/image_edit/tone_adjust.py:1 | 无 | 🟡 | lookdev/ops.py:239 `lookdev.grade_image`，只有曝光与饱和（tsv:62） |
| 色阶 | 输入黑白、中间调、输出黑白 | studio/image_edit/pixel_tools_ui.py:1914,1930; studio/image_edit/tone_adjust.py:147 | 无 | ❌ | 无对应 op |
| 曲线 | 曲线编辑，含 Lighter、Darker 等预设 | studio/image_edit/pixel_tools_ui.py:76; studio/image_edit/tone_adjust.py:97,151 | 无 | ❌ | 无对应 op |
| 色相、饱和、明度（HSL） | 按色相、饱和、明度调整 | studio/image_edit/pixel_tools_ui.py:1963,1968,1972; studio/image_edit/tone_adjust.py:72,180 | 无 | 🟡 | lookdev/ops.py:239 `lookdev.grade_image`，只有饱和（tsv:62） |
| 模糊：高斯与运动 | 高斯模糊，或按距离与角度的运动模糊，保持透明度正确 | studio/image_edit/pixel_tools_ui.py:1994; studio/image_edit/blur.py:66,85,113 | 无 | ❌ | 无对应 op |
| 色键抠图（编辑器内） | 吸管取色，容差与羽化，预览后应用 | studio/image_edit/chroma_key_ui.py:1; studio/image_edit/pixel_tools_ui.py:1868,2028,2036,2041; chroma_key/matting.py:24,66 | 无 | 🟡 | lookdev/logic.py:111-113 `key` 模式（按绿色优势生成 alpha，tsv:62） |
| 图层、蒙版与合并 | 新建、复制、剪切、下移合并、图层蒙版、反转、重置 | studio/image_edit/editor_ui.py:2152,2172,2174,2180,2186; studio/image_edit/layers.py:1; studio/image_edit/pixel_layers.py:1; studio/image_edit/pixel_tools_ui.py:1821,1830,1833 | 无 | 🟡 | lookdev/logic.py:251 `stack` 与 lookdev/ops.py:296 `lookdev.layer_stack`（有混合模式，无图层 UI，tsv:63） |
| 标尺、参考线与吸附 | 画布标尺，可拖拽参考线，点与框吸附到参考线 | studio/image_edit/rulers.py:31; studio/image_edit/snapping.py:38 | 无 | ❌ | 无对应 op |
| 剪贴板复制与粘贴 | 系统剪贴板图像与图层复制粘贴 | studio/image_edit/layer_clipboard.py:1; studio/image_edit/editor_ui.py:2154,2156,2158 | 无 | ❌ | 无对应 op |
| 背景孔洞离线修复 | 预览抠图后的孔洞，导出修复包（zip）再回填 | studio/image_edit/background_repair.py:1,125,213 | 本机（修复包为本地文件） | ❌ | 无对应 op |

## 二、本机与云端 AI 模型

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 云端抠图 | 用编辑模型 GPT-Image-2.5-Sunburst 做透明背景，结果按原分辨率还原 | studio/image_edit/model_matting.py:1,145; studio/image_edit/matting_pixels.py:22 | 云端，账户后端 | ❌ | 无对应 op |
| 本机抠图：BiRefNet Lite | ONNX 本机推理，首次下载后离线，MIT 许可 | studio/image_edit/local_ai/catalog.py:92; studio/image_edit/local_ai/inference.py:86; studio/image_edit/local_matte_dialog.py:1 | 本机（首次下载模型） | ❌ | 无对应 op |
| 本机抠图：BEN2 | ONNX 本机推理，fp16 模型 | studio/image_edit/local_ai/catalog.py:96 | 本机（首次下载模型） | ❌ | 无对应 op |
| 本机边缘精修 | 对比度、偏移、羽化，保留与去除笔刷修正 alpha | studio/image_edit/local_ai/matte_refine.py:30,43,203 | 本机 | ❌ | 无对应 op |
| 本机 2× 超分 | Real-ESRGAN WDN x4v3 推理后缩至 2 倍 | studio/image_edit/local_ai/catalog.py:101; studio/image_edit/local_ai/inference.py:103; studio/image_edit/local_ai_ui.py:107,278 | 本机 | ❌ | 无对应 op |
| 本机 AI 运行时安装 | 下载 onnxruntime 轮子与模型，有 PyPI 与 HF 镜像回退 | studio/image_edit/local_ai/downloads.py:1; studio/image_edit/local_ai/catalog.py:50-55; studio/image_edit/local_ai/inference.py:62,70 | 外发：下载源（模型主机、PyPI 镜像、HF 镜像），只下载，不上传图像 | ❌ | 无对应 op |
| 图像反推提示词（Prompt Reverse） | 把图片发给用户配置的视觉模型，结果追加到原提示词 | studio/image_tools/prompt_reverse_tool.py:26; studio/model_services/reverse.py:222,235,292 | 云端，发给用户配置的视觉模型服务（发送图片） | ❌ | generation/ops.py:542 `generation.optimize_prompt` 只处理文字（tsv:36） |
| OCR 识别文字并逐行编辑 | 用所选视觉模型识别图中文字，按行编辑后替换 | studio/image_tools/edit_text_panel.py:181,193; studio/image_edit/text_replacement_ui.py:159 | 云端（用户所选视觉模型服务，按服务计费） | ❌ | 无对应 op |
| 文字替换指令 | 把识别结果转成替换提示词，交给编辑提交 | studio/image_edit/text_replacement.py:7; studio/image_edit/text_replacement_ui.py:36 | 云端（随 AI 编辑提交） | ❌ | 无对应 op |
| 线稿、颜色、深度提取 | 从参考图提取线稿、颜色与深度，加入当前图片列表 | studio/image_tools/extract_lineart_tool.py:21,62,99 | 云端，账户后端 | ❌ | 无对应 op |
| 参考蒙版图（颜色标注） | 把区域与图层导出成纯颜色标注图，给只认参考图的供应商 | studio/image_edit/guide_image.py:42,70 | 本机生成，随 AI 编辑一起上传 | ❌ | 无对应 op |
| 区域位置描述 | 把蒙版区域换成“左上、中央”等文字，写进提示词 | studio/image_edit/region_location.py:31,55 | 无（文字随提示词发送） | ❌ | 无对应 op |

## 三、参考图工具菜单（image_tools）

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 应用为世界环境（HDRI） | 把当前图片设为 Blender 世界着色器的环境贴图 | studio/image_tools/apply_to_world_environment_tool.py:20,53 | 本机 | 🟡 | lookdev/ops.py:225 `lookdev.make_environment`，要求 2:1 全景，修缝后设为环境（tsv:64） |
| 本机色键去背 | 免费，本机运行，选取纯色背景去背 | studio/image_tools/remove_background_by_chroma_key.py:19,53 | 本机 | 🟡 | lookdev/logic.py:111-113 `key` 模式（tsv:62） |
| 云端去背（计积分） | 去背任务交给云端，结果在编辑器中审核后应用 | studio/image_tools/remove_background_tool.py:26,56,63 | 云端，账户后端 | ❌ | 无对应 op |
| 参考图的蒙版图层编辑 | 把参考图打开为蒙版图层编辑器 | studio/image_tools/mask_layer_edit_tool.py:13,32 | 无 | ❌ | 无对应 op |

## 四、导出、导入与交付

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 导出 PNG | 把当前编辑结果导出为 PNG | studio/image_edit/publishing.py:13; studio/image_edit/editor_ui.py:4378,4695 | 本机 | 🟡 | 各 lookdev 操作另存 PNG，没有通用导出（lookdev/ops.py:239） |
| 工程文件 .ihoedit 保存与打开 | 保存带图层与历史的工程，可打开 | studio/image_edit/editor_ui.py:4369,4375,4708; studio/image_edit/document.py:1 | 本机 | ❌ | 无对应 op |
| 分层 PSD 导出 | 写出 PSD，图层组会被拍平并提示 | studio/image_edit/psd.py:98; studio/image_edit/editor_ui.py:4760 | 本机 | 🟡 | delivery.psd_export 面向镜头合成，不是图像编辑器图层（tsv:18） |
| PSD 导入 | 读取 PSD 的图层子集，不支持的混合模式按普通处理 | studio/image_edit/psd.py:301; studio/image_edit/editor_ui.py:4942 | 本机 | ❌ | 无对应 op |
| 元素与蒙版单独导出 PNG | 导出当前元素或蒙版为 PNG | studio/image_edit/elements_panel.py:1511,1978,2020 | 本机 | ❌ | 无对应 op |
| 切片批量导出 | 把选中切片导出为多个文件 | studio/image_edit/elements_panel.py:2304; studio/image_edit/slice_outputs.py:1 | 本机 | ❌ | 无对应 op |
| 图集（atlas）导出 | 按切片生成 RGBA 图集 | studio/image_edit/document_elements.py:1; studio/image_edit/slicing.py:21 | 本机 | ❌ | 无对应 op |
| 写回 Blender 对象 | 把编辑结果写回选中对象的材质槽位 | studio/image_edit/blender_target.py:1; studio/image_edit/target_writeback.py:1 | 本机 | ❌ | 无对应 op |
| 发到生成面板作参考 | 把结果或提示词送到图像、视频、3D 生成面板的参考 | studio/image_edit/destinations.py:21,71; studio/image_edit/handoff.py:1 | 本机 | ❌ | 无对应 op |
| 结果另存为新图 | 把云端结果作为独立新图打开，不覆盖源图 | studio/image_edit/result_binding.py:1; studio/image_edit/editor_ui.py:1762 | 本机 | ❌ | 无对应 op |
| 超大图编辑前缩小副本 | 超过编辑器上限时询问，再编辑缩小后的副本 | studio/image_edit/oversized_source.py:1; studio/image_edit/editor_ui.py:244 | 本机 | ❌ | 无对应 op |
| 草稿保存与恢复 | 保存未提交的编辑草稿与恢复工程 | studio/image_edit/editor_ui.py:4822; studio/image_edit/session_codec.py:1 | 本机 | ❌ | 无对应 op |

## 五、色彩分级与键控（Blender 合成器）

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 色彩分级窗口 | 基于 Colorista 节点：Lift/Gamma/Gain、ASC-CDL、白点色温与色调 | color_grade/operators.py:72,75,112; color_grade/panels.py:11,12; color_grade/socket_visibility.py:4-13; color_grade/native_bindings.py:1 | 本机 | 🟡 | lookdev/ops.py:239 `lookdev.grade_image`，只有曝光与饱和（tsv:62） |
| 分级渲染并回写历史 | 点击 Apply & Render 渲染合成结果并回写历史项 | color_grade/operators.py:254,255,279,310 | 本机 | ❌ | 无对应 op |
| 色键窗口（Color Key、Distance Matte） | 独立合成器窗口，吸管取色，应用时渲染透明 PNG | chroma_key/operators.py:245,281,283,489,490; chroma_key/panels.py:122,134 | 本机 | 🟡 | lookdev/logic.py:111-113 `key` 模式，只有绿色优势一种（tsv:62） |
| 自动估算键色 | 从图像中估算主色作为键色 | chroma_key/dominant_color.py:9; chroma_key/matting.py:24 | 本机 | ❌ | 无对应 op |

## 六、无缝纹理与贴图（seamless）

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 生成无缝纹理 | 先经生成服务出图，再闭合两条接缝并做成正方形平铺 | studio/seamless/pipeline.py:121,134; studio/seamless/tiling.py:76,92 | 云端，账户生成后端（studio/generation/service.py:805） | 🟡 | lookdev/ops.py:211 `lookdev.make_texture`，只闭合接缝，不生成（tsv:65；lookdev/logic.py:55） |
| AI 十字接缝修复 | 在接缝带上挖空后再交给模型重画，再与原图融合 | studio/seamless/pipeline.py:168,172,182; studio/seamless/tiling.py:103,134,138 | 云端，同一生成后端 | 🟡 | lookdev/tiling.py:105,138 有挖空与融合，但没有模型调用（tsv:65） |
| PBR 贴图推导 | 输出 base color、法线、高度、粗糙度、AO 与材质球预览 | studio/seamless/pipeline.py:101; studio/seamless/tiling.py:229,248,268,297,330 | 本机 | ✅ | lookdev/logic.py:52-67 `texture_maps` 的 pbr 分支，同样五张图（tsv:65） |
| 去光照（烘焙光照消除） | 在推导贴图前去掉生成图里的大面积光照 | studio/seamless/pipeline.py:105; studio/seamless/tiling.py:191 | 本机 | ✅ | lookdev/tiling.py:203 `delight`（tsv:65） |
| 材质赋给对象 | 用贴图建立 Principled 材质并赋给选中对象 | studio/seamless/material.py:60,169,182 | 本机 | ❌ | 无对应 op |

## 七、提示词优化器（prompt_optimizer）

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 三种模式优化 | 图像、视频、3D 模型三种模式，各有专门的指导语 | studio/prompt_optimizer/models.py:24; studio/prompt_optimizer/client.py:148,173,348 | 云端，用户配置的 OpenAI 兼容服务，默认 api.deepseek.com（models.py:37） | 🟡 | generation/ops.py:400,542 `generation.optimize_prompt`，只做文字扩写，可走本机或白名单远程（tsv:36） |
| 写作参考库（6 类 × 8 项） | 图像与视频的 6 类指导要点，内置 JSON | studio/prompt_optimizer/catalogs/image.json:6; studio/prompt_optimizer/models.py:220; studio/prompt_optimizer/catalog.py:1 | 无 | ❌ | 无对应 op |
| 用户自定义分类与要点 | 在 Writing Reference 中增删分类与要点 | studio/prompt_optimizer/point_editor.py:1 | 无 | ❌ | 无对应 op |
| 预设库 | 预设分组、搜索、拖拽排序、参考图管理 | studio/prompt_optimizer/preset_page.py:1; studio/prompt_optimizer/preset_editor.py:1; studio/prompt_optimizer/preset_references.py:1; studio/prompt_optimizer/store.py:372,451 | 无 | ❌ | 无对应 op |
| 内置分组 | 角色、场景、道具、Agent 模式（Agent 预设默认关闭） | studio/prompt_optimizer/models.py:57; studio/prompt_optimizer/agent_presets.py:10 | 无 | ❌ | 无对应 op |
| 预设与要点导入导出 | JSON 加配图资产打包导出，导入时检查引用 | studio/prompt_optimizer/preset_transfer.py:1; studio/prompt_optimizer/store.py:595 | 无 | ❌ | 无对应 op |
| 优化历史与应用标记 | 记录每次优化，标记已应用的结果，JSON 存储 | studio/prompt_optimizer/store.py:256,349; studio/prompt_optimizer/models.py:333,365 | 无 | ❌ | 无对应 op |
| 占位符保护 | 发送前把标记替换成占位符，返回后还原 | studio/prompt_optimizer/client.py:82,118 | 云端（占位符随请求发送） | ❌ | 无对应 op |
| 自定义优化规则 | 用户为某模式追加规则，附加在内置规则之后 | studio/prompt_optimizer/models.py:322; studio/prompt_optimizer/client.py:233 | 云端（随请求发送） | ❌ | 无对应 op |
| 拉取服务端模型列表 | 请求服务的 /models 列表供选择 | studio/prompt_optimizer/client.py:268; studio/prompt_optimizer/service.py:74 | 云端（GET 用户配置的服务地址） | ❌ | 无对应 op |
| 独立窗口与忙碌、取消保护 | 独立优化窗口，同一拥有者只允许一个任务，可取消 | studio/prompt_optimizer/ui.py:1; studio/prompt_optimizer/service.py:26,123,183 | 无 | ❌ | 无对应 op |
| 卡片拖拽、颜色筛选、图片槽 | 拖拽卡片、按颜色筛选、方形预览图选取 | studio/prompt_optimizer/drag_payload.py:1; studio/prompt_optimizer/color_filter.py:1; studio/prompt_optimizer/reorder.py:1; studio/prompt_optimizer/image_slot.py:1 | 无 | ❌ | 无对应 op |
| 应用结果替换当前提示词 | 优化结果需人工确认后才替换当前提示词 | studio/prompt_optimizer/service.py:205 | 无 | ❌ | 无对应 op |

## 八、视频解码（video_decoder）

| 能力 | 说明 | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 视频流信息探测 | 用 Blender 自带的 FFmpeg 库读取视频容器的流信息 | studio/video_decoder/stream_info.py:19 | 本机 | ❌ | 无对应 op |
| FFmpeg 逐帧解码 | 基于 ctypes 的跨平台逐帧解码，输出帧与视频信息 | studio/video_decoder/decoder.py:44,54,69 | 本机 | ❌ | 无对应 op |

备注：`studio/video_decoder` 在 `src` 内没有其他调用方（已用 grep 核对），属于未接入的模块。

## 计数

- 原版能力总行数：77（编辑器 25、本机与云端模型 12、参考图工具 4、导出交付 12、色彩与键控 4、无缝纹理 5、提示词优化器 13、视频解码 2）
- ✅：2
- 🟡：14
- ❌：61

备注（MRelay 有、原版没有的，不计入）：`lookdev.replace_region`（局部替换，lookdev/ops.py:256）、`lookdev.relief_mesh`（浮雕网格，lookdev/ops.py:282）。
