# 场景区能力清单（原版 InfHeartOS）

原版路径基准：`原版 src/`（表中 `file:line` 相对此目录）。
MRelay 路径基准：`src/mrelay/`。

口径：
- 外发：`无` = 只改 Blender 场景数据，不写外部文件；`本机` = 写剪贴板、本地文件、本地服务或本地 Agent；`云端` = 调用远程模型、上传或付费生成。
- MRelay 状态：`✅` 同一用户能力已有对应；`🟡` 只有部分或概念相近；`❌` 无对应。
- MRelay 对应：优先给 TSV 中的 op id，否则给 MRelay 文件:行。
- 覆盖范围：`src/ops` 全部操作符逐个成行；`place_tool`、`transform_tool`、`scatter_tool`、`align_object` 按模式与选项成行；studio 子目录按模块成行（未逐函数展开，以模块 docstring 与公开类为准）。

---

## 1. 放置工具 place_tool

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 放置工具入口 | 注册 BAS Place 工作区工具，设置项在工具头展示 | place_tool/tool.py:110 | 无 | ✅ | 工作区工具 `mrelay.transform`（左侧工具栏，ui/viewport.py MRELAY_TL_transform）；`geometry.place_on_surface` |
| bas.move_object 移动（滑动） | 按当前高度拖动选中物体，Shift 复制，Alt 设置轴，Ctrl 落到指针下表面 | place_tool/op.py:600 | 无 | ✅ | `mrelay.tool_move`（geometry/modal.py MoveDrag：滑动/Ctrl 放置、Shift/Alt 复制、Alt 点选设轴）；`geometry.move` |
| 移动轴向约束 | 移动可选 X/Y/Z 轴，可反向，默认 Z | place_tool/op.py:608-609 | 无 | ✅ | 上轴 X/Y/Z 与反向（Scene.mrelay_place.axis、Object.mrelay_place_axis）；`geometry.set_place_axis` |
| bas.rotate_object 旋转 | 绕轴旋转选中物体，Shift 复制，Alt 设置轴 | place_tool/op.py:998 | 无 | ✅ | 旋转环 → `mrelay.tool_rotate`（Ctrl 吸附、Shift 微调、Alt 加快、Shift 复制）；`geometry.rotate` |
| bas.scale_object 缩放 | 按鼠标缩放选中物体，Shift 复制，Alt 设置轴 | place_tool/op.py:1136 | 无 | ✅ | `mrelay.tool_scale`（离底部中心的径向距离，Ctrl 吸附 0.1）；`geometry.scale` |
| bas.stretch_object 拉伸手柄 | 选中物体包围盒的面、边、角手柄拉伸，角默认等比，Alt 以中心缩放 | place_tool/stretch.py:66 | 无 | ✅ | `mrelay.tool_stretch`（角默认等比、Shift 切换、Alt 以中心、Ctrl 吸附）；`geometry.stretch` |
| 拉伸手柄绘制 | 包围盒与拉伸手柄的 gizmo 组 | place_tool/stretch_gzg.py:50 | 无 | ✅ | gizmo 组 MRELAY_GGT_stretch（geometry/gizmos.py；布局算法 geometry/handles.py） |
| 放置控件 | 放置工具的环形 gizmo 与抬升箭头，在屏幕上可拖 | place_tool/gzg.py:40 | 无 | ✅ | gizmo 组 MRELAY_GGT_place：旋转环、抬升箭头（geometry/gizmos.py） |
| bas.set_place_axis 设置放置轴 | 把放置轴设为 X/Y/Z 并可反向 | place_tool/tool.py:196 | 无 | ✅ | `geometry.set_place_axis`（六向箭头 gizmo 直接调用） |
| bas.show_place_axis 显示放置轴 | 切换放置轴的可见性 | place_tool/tool.py:145 | 无 | ✅ | `mrelay.tool_axis`（Alt+点击，状态栏提示，右键/Esc 取消） |
| BAS_PT_PlaceTool 放置工具面板 | 放置工具的工具头设置面板 | place_tool/tool.py:111 | 无 | ✅ | 工具头弹出面板 MRELAY_PT_place_settings（ui/viewport.py） |
| 放置与拉伸 gizmo | BAS_GT_raise_arrow（抬升箭头）、BAS_GT_stretch_handle（拉伸手柄）、BAS_GT_box_outline（包围盒线框）、BAS_GT_custom_rotate_z_3d（绕 Z 旋转环）；gizmo 组 BAS_GZG_stretch | place_tool/custom_gizmo.py:102、122、158、171；place_tool/stretch_gzg.py:50 | 无 | ✅ | MRELAY_GT_raise_arrow、MRELAY_GT_stretch_handle、MRELAY_GT_box_outline、MRELAY_GT_rotate_ring；组 MRELAY_GGT_stretch（geometry/gizmos.py） |
| 按物体轴对齐 | 使用每个物体自己的上轴而非场景轴 | place_tool/tool.py:58-62 | 无 | ✅ | Scene.mrelay_place.use_object_axis + Object.mrelay_place_axis |
| 落地限制 | 禁止物体穿过地面 Z=0 | place_tool/tool.py:66 | 无 | ✅ | Scene.mrelay_place.ground_place（拖动中 G 切换）；`geometry.move` ground |
| 碰撞停止 | 相交时停止移动 | place_tool/tool.py:65 | 无 | ✅ | Scene.mrelay_place.coll_stop（包围盒 BVH 相交即停，geometry/scene.py overlaps） |
| 复制方式 | 拖动复制为实例或完整副本 | place_tool/tool.py:73-77 | 无 | ✅ | Scene.mrelay_place.duplicate（实例/物体）；`geometry.move|rotate|scale` duplicate |
| 包围盒计算方式 | 当前物体与其他物体分别可选 Final（精确）或 Base（快速） | place_tool/tool.py:83-97 | 无 | ✅ | Scene.mrelay_place.other_bbox_calc_mode（精确/快速；活动物体按原版恒为精确） |
| 几何实例包围盒 | 是否纳入几何节点实例的包围盒 | place_tool/tool.py:102-103 | 无 | ✅ | Scene.mrelay_place.build_other_inst（geometry/scene.py AlignObject） |
| 光线投射排除 | 拾取时排除正在移动的物体 | place_tool/op.py:59 | 无 | ✅ | geometry/scene.py hidden()：拾取时隐藏正在移动的物体 |

## 2. 变换工具 transform_tool

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| bas.transform_pro 统一变换工具 | 工作区唯一的物体工具：拖动在当前高度滑动，Ctrl 放到指针下表面 | transform_tool/tool.py:12 | 无 | ✅ | 工作区工具 `mrelay.transform`（ui/viewport.py） |
| bas.transform_pro_translate 变换平移操作符 | 沿 X/Y/Z 或视图方向平移，可锁定该轴移动 | transform_tool/op.py:15 | 无 | ✅ | `mrelay.tool_translate`（geometry/modal.py） |
| BAS_GZG_transform_pro 变换 gizmo | 平移与轴向 gizmo（工具的可视手柄） | transform_tool/gzg.py:228 | 无 | ✅ | gizmo 组 MRELAY_GGT_transform（工具头开关“显示变换手柄”） |
| BAS_GT_custom_move_plane_3d 移动平面 gizmo | 变换工具的自定义移动平面 | transform_tool/custom_gizmos/__init__.py:20 | 无 | ✅ | MRELAY_GT_move_plane（geometry/gizmos.py） |
| 平移约束轴 | 平移轴可选 X/Y/Z/视图，并可沿上轴 | transform_tool/op.py:19-33 | 无 | ✅ | `mrelay.tool_translate` axis X/Y/Z/VIEW、plane、along_up |
| bas.transform_pro_clear_mesh 清空网格 | 编辑模式下对网格做精确布尔切分，清除自相交 | transform_tool/op.py:155 | 无 | ✅ | `geometry.clear_mesh`（编辑模式，F3 可搜） |
| bas.transform_pro_lmb_click / bas.transform_pro_lmb_drag 左键点击与拖动 | 变换 Pro 的左键点击与拖动，模态处理 | transform_tool/mouse_modal.py:110、124 | 无 | ✅ | `mrelay.tool_click`、`mrelay.tool_drag` |
| bas.transform_pro_mode_watcher 模式监视 | 监视工具模式是否仍生效，不再有模态时退出 | transform_tool/mouse_modal.py:267 | 无 | ✅ | `mrelay.tool_mode_watcher`（双击空白回物体模式） |
| bas.transform_pro_mode_doubleclick 双击进入 | 双击进入编组或画板模式 | transform_tool/mouse_modal.py:324 | 无 | ✅ | `mrelay.tool_double`（进组；编辑/雕刻/纹理绘制；图片平面进纹理绘制） |
| 视口拾取 | 深度加射线拾取，锁定物体可穿透，像 Blender 原生点选 | transform_tool/pick.py:1 | 无 | ✅ | geometry/scene.py sweep()：锁定物体可穿透 |
| 框选键位合并 | 把默认框选键位展开为工具键位，自定义 LMB 绑定前置 | transform_tool/keymap_merge.py:1 | 无 | ✅ | ui/viewport.py transform_keymap()；空白处拖动框选（Shift 加选、Ctrl 减选） |
| bas.board_snap_move 画板移动 | 画板模式下按吸附与参考线拖动画板，指针旁显示说明 | transform_tool/board_drag.py:289 | 无 | ❌ | 未移植：MRelay 没有画板模式（正视正交下的竖立画板）；画板吸附依赖这一模式 |
| bas.board_snap_stretch 画板拉伸 | 按吸附拉伸画板的边与角 | transform_tool/board_drag.py:387 | 无 | ❌ | 未移植：同上，依赖画板模式 |
| bas.board_nudge 画板微移 | 方向键微移画板，Shift 为大步进 | transform_tool/board_drag.py:484 | 无 | ❌ | 未移植：同上，依赖画板模式 |
| BAS_GZG_board_stretch 画板缩放手柄 | 画板选区上的角方块与边条手柄，Alt 可从中心缩放 | transform_tool/board_stretch_gzg.py:43 | 无 | ❌ | 未移植：同上，依赖画板模式 |
| bas.lock_objects 锁定物体 | 锁定后不可点选、框选、移动或删除，但仍可接收拖放与放置 | transform_tool/object_lock.py:66 | 无 | ✅ | `geometry.lock`（LOCK/UNLOCK/UNLOCK_ALL） |
| BAS_PT_locked_objects 锁定列表 | 工具头 🔒 列表与右键菜单，可锁定、解锁、全部解锁 | transform_tool/object_lock.py:72-76、156 | 无 | ✅ | 工具头 🔒 弹出面板 MRELAY_PT_locked；右键菜单（ui/viewport.py draw_context_menu） |
| bas.lock_pointer_probe 锁定探针 | 右键锁定命中测试，供菜单使用 | transform_tool/object_lock.py:46 | 无 | ✅ | `mrelay.lock_probe` |
| bas.group_objects 编组 | 把选中物体组为 Empty（bas_group），放在底部中心，点击选组、双击进入 | transform_tool/object_group.py:128 | 无 | ✅ | `geometry.group`（Ctrl+G） |
| bas.ungroup_objects 解组 | 解组后各部件留在原处并单独选中 | transform_tool/object_group.py:157 | 无 | ✅ | `geometry.ungroup`（Ctrl+Shift+G） |
| bas.group_exit 退出编组 | 离开当前组 | transform_tool/object_group.py:198 | 无 | ✅ | `geometry.group_exit`（Esc） |
| bas.group_rename 重命名编组 | 重命名选中组，组内 F2 仍重命名部件 | transform_tool/object_group.py:223 | 无 | ✅ | `geometry.group_rename`；F2 → `mrelay.tool_group_rename` |
| 视口拾取键位与模态 | 变换工具的键位已在上文 keymap 行覆盖 | transform_tool/keymap_merge.py:18-54 | 无 | ✅ | ui/viewport.py transform_keymap() |

## 3. 散布工具 scatter_tool

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| bas.scatter_tool 散布工具入口 | 工作区散布工具，设置项在工具头 | scatter_tool/tool.py:143 | 无 | ✅ | 工作区工具 `mrelay.scatter`（ui/viewport.py MRELAY_TL_scatter） |
| bas.scatter_brush 散布画笔 | 在表面上按画笔刷入源物体副本 | scatter_tool/op.py:291 | 无 | ✅ | `mrelay.scatter_brush`（geometry/scatter_brush.py）；`geometry.scatter_stamp`、`geometry.scatter_erase`、`geometry.scatter_replace` |
| 散布弹出面板 | BAS_PT_ScatterPressureRadius（压感半径）、BAS_PT_ScatterRandRadius（随机半径）、BAS_PT_ScatterPressure（压感密度）、BAS_PT_ScatterRandDensity（随机密度）、BAS_PT_ScatterRandDist（随机间距）、BAS_PT_ScatterScale（缩放）、BAS_PT_ScatterRandHeight（随机高度）、BAS_PT_ScatterSource（源物体）、BAS_PT_ScatterTool（工具设置）、BAS_PT_Scatter 面板总体 | scatter_tool/tool.py:218、232、245、259、272、286、299、312、335 | 无 | ✅ | MRELAY_PT_scatter_pressure_radius / random_radius / pressure_density / random_density / random_spacing / scale / random_height / sources / settings（ui/viewport.py） |
| 半径与随机半径 | 画笔半径，可随机并设最大半径 | scatter_tool/tool.py:13-19 | 无 | ✅ | Scene.mrelay_scatter（geometry/props.py；计算 geometry/brush.py） |
| 压感半径 | 用压感控制半径区间 | scatter_tool/tool.py:21-29 | 无 | ✅ | Scene.mrelay_scatter（geometry/props.py；计算 geometry/brush.py） |
| 密度与随机密度 | 每单位面积数量，可随机并设上限 | scatter_tool/tool.py:31-40 | 无 | ✅ | Scene.mrelay_scatter（geometry/props.py；计算 geometry/brush.py） |
| 压感密度 | 用压感控制密度区间 | scatter_tool/tool.py:42-51 | 无 | ✅ | Scene.mrelay_scatter（geometry/props.py；计算 geometry/brush.py） |
| 最小间距 | 副本之间的最小距离，可随机 | scatter_tool/tool.py:53-62 | 无 | ✅ | Scene.mrelay_scatter（geometry/props.py；计算 geometry/brush.py） |
| 堆叠 | 允许副本堆叠 | scatter_tool/tool.py:63-68 | 无 | ✅ | Scene.mrelay_scatter（geometry/props.py；计算 geometry/brush.py） |
| 避免重叠 | 按重叠系数保持间距 | scatter_tool/tool.py:69-75 | 无 | ✅ | Scene.mrelay_scatter（geometry/props.py；计算 geometry/brush.py） |
| 缩放范围 | 最小与最大缩放，可随机、可按压感、可按轴随机 | scatter_tool/tool.py:77-89 | 无 | ✅ | Scene.mrelay_scatter（geometry/props.py；计算 geometry/brush.py） |
| 高度与随机高度 | 离表面的偏移，可随机到最大高度 | scatter_tool/tool.py:91-98 | 无 | ✅ | Scene.mrelay_scatter（geometry/props.py；计算 geometry/brush.py） |
| 对齐法线 | 副本朝向表面法线 | scatter_tool/tool.py:100-101 | 无 | ✅ | Scene.mrelay_scatter（geometry/props.py；计算 geometry/brush.py） |
| 随机旋转与倾斜 | 随机绕轴旋转与最大倾斜 | scatter_tool/tool.py:103-108 | 无 | ✅ | Scene.mrelay_scatter（geometry/props.py；计算 geometry/brush.py） |
| 表面限制 | 只在表面上散布 | scatter_tool/tool.py:111-115 | 无 | ✅ | Scene.mrelay_scatter（geometry/props.py；计算 geometry/brush.py） |
| 坡度限制 | 按最大坡度过滤 | scatter_tool/tool.py:116-121 | 无 | ✅ | Scene.mrelay_scatter（geometry/props.py；计算 geometry/brush.py） |
| 高度范围限制 | 限定最小与最大高度 | scatter_tool/tool.py:122-126 | 无 | ✅ | Scene.mrelay_scatter（geometry/props.py；计算 geometry/brush.py） |
| 密度蒙版 | 用图像蒙版控制密度，可反相 | scatter_tool/tool.py:129-135 | 无 | ✅ | Scene.mrelay_scatter（geometry/props.py；计算 geometry/brush.py） |
| 副本方式 | 实例（共享网格）或完整副本 | scatter_tool/tool.py:136-139 | 无 | ✅ | Scene.mrelay_scatter（geometry/props.py；计算 geometry/brush.py） |
| bas.scatter_random_weights 随机权重 | 为选中的源物体随机设置散布权重 | scatter_tool/op.py:1338 | 无 | ✅ | `geometry.scatter_weights` |
| bas.scatter_apply 应用散布 | 把散布集合中的副本移出集合，成为永久物体 | scatter_tool/op.py:1305 | 无 | ✅ | `geometry.scatter_apply` |
| bas.scatter_clear 清除散布 | 删除散布集合中全部副本 | scatter_tool/op.py:1281 | 无 | ✅ | `geometry.scatter_clear`（destructive） |
| bas.scatter_exit 退出散布 | Esc 交还给 Studio 为选区选定的工具 | scatter_tool/op.py:1267 | 无 | ✅ | Esc → `wm.tool_set_by_id`（回到 `mrelay.transform`） |
| 源物体设置面板 | 选择散布源物体的弹出面板 | scatter_tool/tool.py:312 | 无 | ✅ | MRELAY_PT_scatter_sources（每个源的 Object.mrelay_scatter_weight） |

## 4. 对齐与排列 align_object

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| bas.align_object 物体对齐 | 按包围盒对齐位置、旋转或缩放，可选轴，对齐到世界原点、活动物体或游标 | align_object/align_internal.py:24 | 无 | ✅ | `geometry.align`（ALIGN/DISTRIBUTION/ORIGINAL/ACTIVE/CURSOR） |
| 对齐模式 | 对齐 ALIGN 或等距分布 DISTRIBUTION | align_object/align_internal.py:28-35 | 无 | ✅ | `geometry.align` mode |
| 对齐开关与轴 | 位置、旋转、缩放独立开关，逐轴设 Min/Center/Max 方式 | align_object/align_internal.py:41-51 | 无 | ✅ | `geometry.align` location/rotation/scale 与逐轴开关、method_x/y/z |
| 等距分布 | 沿轴均匀间距，可固定总范围或按活动物体间距调整 | align_object/align_internal.py:53-65；align_object/to_distribution.py:1 | 无 | ✅ | `geometry.align` mode=DISTRIBUTION（FIXED/ADJUSTMENT、spacing）；`geometry.distribute_view` |
| bas.object_align_by_view 按视图对齐 | 按屏幕视图方向对齐选中物体的包围盒 | align_object/align_object_by_view.py:12 | 无 | ✅ | `geometry.align_view`（九宫格） |
| 按视图居中与分布预设 | 按视图方向预设居中对齐与分布参数，供工具栏调用 | align_object/center_align_by_view.py:9；align_object/distribute_by_view.py:20 | 无 | ✅ | `geometry.center_view`、`geometry.distribute_view` |
| bas.pack_object 按视图紧凑排布 | 按屏幕水平、竖直或网格无间隔排布，可设跨轴对齐 | align_object/pack_by_view.py:138 | 无 | ✅ | `geometry.pack`（ROW/COLUMN/GRID，跨轴对齐） |
| bas.match_asset_size 同尺寸匹配 | 把选中资产等比缩放到活动资产的长、宽或整体尺寸 | align_object/match_size.py:80 | 无 | ✅ | `geometry.match_size`（LENGTH/WIDTH/OVERALL） |
| bas.arrange_assets 排列选中资产 | 排为网格、行或列，平面可为地面或画板，播放缓动 | align_object/arrange_operator.py:25 | 无 | ✅ | `mrelay.arrange`（缓动到位）→ `geometry.layout`（GRID/ROW/COLUMN，plane=GROUND/WALL） |
| bas.adjust_arrangement 调整排列 | 排列后再调整网格、行、列与平面，撤销为一步 | align_object/arrange_operator.py:119 | 无 | ✅ | `mrelay.arrange` 的“调整上一步操作”面板（列数、间距、方式、平面，撤销为一步） |
| BAS_MT_object_align_more 物体对齐菜单 | 对齐与分布的更多菜单入口 | align_object/align_menu.py:9 | 无 | ✅ | MRELAY_MT_align（工具头与视口工具面板） |
| 排列缓动 | 排列结果以缓出三次曲线动画到位 | align_object/arrangement_motion.py:35 | 无 | ✅ | geometry/arrange.py ease()；geometry/modal.py motion_begin/step/land |
| 对齐菜单 | 物体对齐的更多菜单 | align_object/align_menu.py:9 | 无 | ✅ | MRELAY_MT_align |

## 5. 操作符 src/ops（逐个）

### 5.1 资产拖放与导入

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| bas.drag_image 拖动图像平面 | 在视口拖动图像平面到新位置 | ops/drag_image.py:24 | 无 | ❌ | 未移植：视口内拖动已放置的图像平面需要 modal 操作，M10 不含 |
| bas.import_and_drag_image 导入并放置图像 | 把图像导入为平面并进入拖动 | ops/drag_image.py:61 | 无 | 🟡 | library.drop：拖入视口后放到指针射线命中的表面，无命中时落在 z=0 地面；没有跟随拖动 |
| bas.import_and_drag_model 导入并放置模型 | 导入模型文件后拖动放置 | ops/drag_model.py:25 | 无 | 🟡 | library.drop：网格沿指针射线贴到命中表面（复用 place_on_surface）；没有跟随拖动 |
| bas.import_and_drag_video 导入并放置视频 | 导入视频为平面并拖动放置 | ops/drag_video.py:22 | 无 | 🟡 | library.drop 只入库视频，不放入视口；封面需登记 ffmpeg（library.thumbnail） |
| bas.import_and_drag_splat 放置高斯点云 | 点击放置 Gaussian Splat | ops/drag_splat.py:45 | 无 | ❌ | 未移植：高斯点云不在 M10 范围 |
| bas.drop_asset 放置资产 | 把资产加入场景或替换兼容内容，一步撤销 | ops/asset_drop.py:792 | 无 | ✅ | project.place_asset（mrelay project/ops.py:200） |
| bas.drop_external_assets 外部文件拖入 | 把系统拖入的文件送入资产库、场景、参考或 Agent 附件 | ops/external_asset_drop.py:119 | 无 | ✅ | library.drop（视口拖入）；project.import_file（面板导入） |
| BAS_FH_external_assets 文件处理器 | 原生文件拖放的 Blender 文件处理器入口 | ops/external_asset_drop.py:176 | 无 | ✅ | bpy FileHandler MRELAY_FH_asset_drop（project/drop.py） |
| 外部拖放优先级 | 原生拖放在 Studio 内优先交给 Studio 导入器 | ops/external_drop_priority.py:1 | 无 | ❌ | 未移植：依赖原版 Studio 窗口结构，MRelay 无 Studio 内导入器 |
| bas.replace_model 替换模型 | 用导入的模型替换选中对象 | ops/replace_model.py:32 | 无 | ❌ | 未移植：替换需要选中对象的资产绑定 |
| bas.replace_image 替换图像 | 用选中的图像替换图像 | ops/replace_image.py:9 | 无 | ❌ | 未移植：替换需要选中对象的资产绑定 |
| bas.replace_video 替换视频 | 用导入的视频平面替换选中对象 | ops/replace_video.py:9 | 无 | ❌ | 未移植：替换需要选中对象的资产绑定 |
| bas.canvas_from_clipboard 剪贴板建画布 | 用剪贴板图像新建画布并拖动放置 | ops/canvas_from_clipboard.py:12 | 无 | ❌ | 未移植：剪贴板读取不在 M10 范围 |
| bas.merge_canvases 合并画布 | 按相对位置把选中画布合并成一个 | ops/canvas_merge.py:262 | 无 | ❌ | 未移植：画布合并不在 M10 范围 |
| bas.canvas_to_reference_images 画布送参考 | 把选中画布加入参考图列表 | ops/canvas_to_reference.py:26 | 无 | ❌ | 未移植：画布不在 M10 范围 |
| bas.space_transfer 复制到空间 | 把可编辑资产副本复制到另一个空间，一步撤销 | ops/space_transfer.py:27 | 无 | 🟡 | scene.duplicate（mrelay scene/ops.py:329） |

### 5.2 图像编辑、蒙版与材质

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| bas.image_edit_mode 编辑材质图像 | 打开选中物体材质图像的图像文档，指定物体为目标 | ops/image_edit_mode.py:87 | 无 | ❌ | — |
| bas.edit_object_image 图像编辑（AI） | 打开物体首个图像纹理到 AI 图像编辑器（编辑器内的 AI 步骤另计） | ops/edit_object_image.py:12 | 无 | ❌ | — |
| bas.entry_edit_image 入口编辑图像 | 从入口打开图像编辑 | ops/entry_edit_image.py:10 | 无 | ❌ | — |
| bas.apply_image_document 应用图像文档 | 把图像文档应用到其原始物体材质槽，一步撤销 | ops/apply_image_document.py:14 | 无 | ❌ | — |
| bas.canvas_remove_background 去背景 | 对画布图像去背景，经图像编辑的抠图任务提交 | ops/canvas_image_tools.py:74；ops/image_edit_mode.py:155-165 | 云端 | ❌ | — |
| bas.canvas_apply_to_world_environment 画布作环境 | 把画布图像作为 HDRI 设为世界环境 | ops/canvas_image_tools.py:104 | 无 | 🟡 | lookdev.make_environment（mrelay lookdev/ops.py:225） |
| bas.apply_image_to_world_environment 图像作环境 | 把图像作为 HDRI 设为世界环境 | ops/apply_image_to_world.py:12 | 无 | 🟡 | lookdev.make_environment |
| bas.export_material_image 导出材质图像 | 把物体首个图像纹理导出为文件 | ops/export_material_image.py:17 | 本机 | ❌ | — |
| bas.copy_material_image_to_clipboard 材质图像复制 | 把材质图像复制到系统剪贴板 | ops/copy_material_image_to_clipboard.py:68 | 本机 | ❌ | — |
| bas.copy_media_file_to_clipboard 复制媒体文件 | 把文件以文件剪切板形式复制，可粘贴到聊天或文件管理器 | ops/copy_media_file_to_clipboard.py:10 | 本机 | ❌ | — |
| bas.copy_image_to_clipboard_by_path 按路径复制图像 | 把指定路径图片复制到剪贴板 | ops/copy_image_to_clipboard_by_path.py:9 | 本机 | ❌ | — |
| bas.fill_material_image_solid 纯色填充画板 | 用纯色填充材质首个图像纹理的像素 | ops/fill_material_image_solid.py:17 | 无 | ❌ | — |
| bas.color_calibration 颜色校准 | 对图像做颜色校准，见图像颜色链 | ops/color_calibration.py:7 | 无 | ❌ | — |
| bas.draw_image_flip 绘图图层翻转 | 沿局部轴翻转当前绘图图层像素 | ops/draw_image_flip.py:16 | 无 | ❌ | — |
| bas.draw_image_layer_y_move 绘图层 Y 移动 | 沿世界 Y 在绘图图层间上下移动 | ops/draw_image_layer_y.py:41 | 无 | ❌ | — |
| bas.draw_mask 绘制蒙版 | 为图像绘制蒙版 | ops/mask_image.py:159 | 无 | ❌ | — |
| bas.edit_mask 编辑蒙版 | 编辑已有蒙版 | ops/mask_image.py:203 | 无 | ❌ | — |
| bas.apply_image_mask 应用蒙版 | 应用蒙版到图像 | ops/mask_image.py:221 | 无 | ❌ | — |
| bas.select_mask 选择蒙版 | 选中某个蒙版图像 | ops/mask_image.py:262 | 无 | ❌ | — |
| bas.remove_mask 删除蒙版 | 删除蒙版图像 | ops/mask_image.py:330 | 无 | ❌ | — |
| bas.point_cloud_shading 点云着色 | 点云切换为自发光（自身颜色）或 Principled（受场景光照） | ops/point_cloud_shading.py:17 | 无 | ❌ | — |
| bas.alpha_mesh_from_object 按 alpha 生成网格 | 按 alpha 把带材质物体生成 alpha_mesh 网格 | ops/alpha_png_split.py:310 | 无 | ❌ | — |
| bas.split_by_png_loose_parts PNG 连通域拆分 | 按 PNG 松散连通域拆分 alpha_mesh，绑定子 PNG 并重映射 UV | ops/alpha_png_split.py:384 | 无 | ❌ | — |
| bas.alpha_mesh_split_by_png_loose_parts 提取并拆分 | 先提取 alpha_mesh 再按连通域拆分 | ops/alpha_png_split.py:554 | 无 | ❌ | — |
| bas.apply_retexture_material 采用候选材质 | 把已完成的账户历史记录中的材质采用到物体 | ops/material_retexture.py:21 | 无 | 🟡 | lookdev.make_texture（mrelay lookdev/ops.py:211） |
| bas.smart_fix 智能修复图像 | 用 AI 编辑做智能修复 | ops/ai_edit_image.py:568 | 云端 | 🟡 | generation.inpaint（mrelay generation/ops.py:492） |
| bas.apply_ai_edit_image 应用 AI 编辑 | 把 AI 编辑结果应用到图像文档，提交远程任务 | ops/ai_edit_image.py:366 | 云端 | 🟡 | generation.inpaint |
| bas.rerender_image 重新生成图像 | 用同样的提示词与设置生成新变体 | ops/ai_edit_image.py:587 | 云端 | 🟡 | generation.image（mrelay generation/ops.py:485） |
| bas.prompt_edit 编辑提示词 | 打开提示词编辑文本 | ops/prompt_edit.py:28 | 无 | ❌ | — |
| bas.prompt_save 保存提示词 | 保存提示词脚本 | ops/prompt_edit.py:55 | 本机 | ❌ | — |

### 5.3 参考图

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| bas.select_reference_image_by_file 从文件选参考图 | 从磁盘选文件作为参考图 | ops/references_image.py:27 | 本机 | ❌ | — |
| bas.select_reference_image_by_image 从 Blender 图像选参考 | 把 Blender 图像加为参考 | ops/references_image.py:64 | 无 | ❌ | — |
| bas.replace_reference_image 替换参考图 | 替换某个参考图 | ops/references_image.py:109 | 无 | ❌ | — |
| bas.remove_reference_image 移除参考图 | 从参考列表移除 | ops/references_image.py:159 | 无 | ❌ | — |
| bas.clipboard_paste_reference_image 粘贴参考图 | 从剪贴板粘贴为参考图 | ops/references_image.py:174 | 无 | ❌ | — |

### 5.4 历史、生成结果与模型版本

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| bas.view_image 查看生成图 | 查看历史中的生成图像 | ops/history.py:67 | 无 | 🟡 | library.history 列出版本与缩略图；没有独立查看窗口 |
| bas.restore_history 恢复 AI 编辑历史 | 把历史记录恢复为当前编辑状态 | ops/history.py:91 | 无 | ❌ | 未移植：恢复为当前编辑状态需要图像文档 |
| bas.open_image_in_new_window 新窗口打开 | 在新窗口打开历史图像 | ops/history.py:117 | 无 | ❌ | 未移植：没有新窗口 |
| bas.remove_history 删除历史条目 | 删除一条历史记录 | ops/history.py:257 | 无 | ✅ | library.remove（移入最近移除）；library.purge（彻底删除，需确认） |
| bas.clear_history 清空历史 | 清空全部历史 | ops/history.py:273 | 无 | ❌ | 未移植：不提供一键清空，批量选中后移入最近移除 |
| bas.add_fake_history 添加预览历史 | 为每种生成类型与任务状态添加预览历史（调试） | ops/fake_history.py:9 | 无 | ❌ | 调试操作，不移植 |
| bas.model_refinement_stage 准备精修版本 | 导入并对齐生成模型，保留原版本 | ops/model_refinement.py:16 | 无 | 🟡 | library.save_version 建版本组；导入对齐未移植 |
| bas.model_refinement_version 切换精修版本 | 对比、采用或恢复精修版本 | ops/model_refinement.py:43 | 无 | 🟡 | library.history / library.compare；切换未移植 |
| bas.generate_model_from_object 物体图生 3D | 用物体材质图像按服务默认模型生成 3D，提交云端任务 | ops/generate_model_from_object.py:15 | 云端 | ✅ | generation.image_to_glb（mrelay generation/ops.py:506） |
| bas.asset_focus_mutation 焦点变更 | 文件、资产或会话所属焦点的撤销集成 | ops/local_reference_focus.py:9 | 无 | ❌ | 未移植：焦点机制不在 M10 范围 |

### 5.5 视频与序列

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| bas.open_video_editor 打开视频编辑器 | 打开视频序列编辑窗口 | ops/video_editor.py:243 | 无 | ❌ | — |
| bas.edit_history_in_video_editor 历史视频进编辑器 | 把视频加入序列轨道并打开编辑器 | ops/video_editor.py:260 | 无 | ❌ | — |
| bas.add_history_video_to_track 历史视频上轨 | 把历史视频加到空闲序列轨道 | ops/video_editor.py:330 | 无 | ❌ | — |
| bas.send_video_frame 发送当前帧 | 把视频画布当前帧或图像画布的图片发送为图像 | ops/video_editor.py:395 | 无 | ❌ | — |
| bas.send_video_canvas_to_track 视频画布上轨 | 把选中视频画布加入空闲序列轨道 | ops/video_editor.py:453 | 无 | ❌ | — |
| bas.seq_split 切分序列条 | 在播放头切分选中的序列条 | ops/sequencer.py:18 | 无 | ❌ | — |
| bas.seq_trim 修剪序列条 | 在播放头修剪，可波纹移动相邻条 | ops/sequencer.py:31 | 无 | ❌ | — |
| bas.seq_mirror 翻转序列条 | 水平或垂直翻转选中序列条 | ops/sequencer.py:119 | 无 | ❌ | — |
| bas.seq_match_frame_range 匹配帧范围 | 把场景帧范围设为序列时长 | ops/sequencer.py:154 | 无 | 🟡 | shots.preview_range（mrelay ui/catalog.py:66） |

### 5.6 空间、画布与放置辅助

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| bas.add_whiteboard 添加白板 | 加入预设比例的白板平面 | ops/whiteboard.py:64 | 无 | ✅ | `geometry.add_whiteboard`（六种比例；放在游标处，随后用变换工具拖动） |
| bas.convert_to_rigify 转为 Rigify | 把自动双足绑骨替换为 Rigify 控制绑骨 | ops/rigify_convert.py:20 | 无 | ❌ | 未移植：依赖 Tripo 自动绑骨（云端生成）的骨架命名，不属于视口工具 |
| bas.clear_window_data 清除窗口数据 | 把面板与窗口恢复默认位置（开发设置） | ops/window_data.py:67 | 无 | ❌ | 不适用：MRelay 使用 Blender 原生面板，没有自绘浮窗位置可清除 |

### 5.7 卡牌与场景动作的操作符

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| bas.card_local_action 本地卡牌动作 | 对捕获的物体执行固定本地动作，一步撤销 | ops/card_action.py:17 | 无 | 🟡 | scene.capture_view / geometry.layout |
| bas.agent_scene_changes 应用 Agent 场景改动 | 应用一批已预览的 Agent 场景改动 | ops/agent_scene_action.py:37 | 无 | ❌ | — |
| bas.agent_data_changes 应用 Agent 数据改动 | 应用一批结构化 Agent 数据编辑（节点、关键帧、集合、网格） | ops/agent_data_action.py:51 | 无 | ❌ | — |
| bas.agent_landing_wave 落地结果合并撤销 | 把刚落地的 Agent 结果合为一步撤销 | ops/agent_data_action.py:80 | 无 | ❌ | — |

### 5.8 Agent、账户、更新与调试（ops 中的其余操作符）

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| bas.login_account_auth 登录 | 账户登录（归属 account） | ops/account.py:8 | 云端 | ❌ | — |
| bas.logout_account_auth 退出登录 | 清除本机账户会话（归属 account） | ops/account.py:18 | 本机 | ❌ | — |
| bas.refresh_account_credits 刷新额度 | 刷新账户积分（归属 account） | ops/account.py:28 | 云端 | ❌ | — |
| bas.exchange_genesis_cp 兑换积分 | 把 Tripo 积分兑换为 Genesis CP（归属 account） | ops/account.py:38 | 云端 | ❌ | — |
| bas.confirm_agent_model_generation 确认 AI 生成 | 批准生成请求与积分扣费（归属 generation） | ops/agent_generation_approval.py:29 | 云端 | 🟡 | generation.cloud_send（mrelay generation/ops.py:562） |
| bas.confirm_agent_attachment_transfer 确认附件外发 | 批准把本地附件发送到远程 MCP 服务（归属 agent） | ops/agent_attachment_approval.py:16 | 云端 | ❌ | — |
| bas.edit_agent_provider 配置 Agent 提供方 | 添加或编辑 OpenAI 兼容提供方（归属 agent） | ops/agent_provider_settings.py:180 | 本机 | 🟡 | agent_config.json（mrelay agent/logic.py） |
| bas.remove_agent_provider 移除提供方 | 删除提供方及其模型（归属 agent） | ops/agent_provider_settings.py:283 | 本机 | 🟡 | agent_config.json |
| bas.edit_agent_model 配置 Agent 模型 | 添加或编辑提供方下的模型（归属 agent） | ops/agent_provider_settings.py:306 | 本机 | 🟡 | agent_config.json |
| bas.set_default_agent_model 设默认模型 | 新 Agent 会话默认使用此模型（归属 agent） | ops/agent_provider_settings.py:499 | 本机 | 🟡 | agent_config.json |
| bas.toggle_agent_model_enabled 启用或隐藏模型 | 在 Agent 功能中显示或隐藏模型（归属 agent） | ops/agent_provider_settings.py:520 | 本机 | 🟡 | agent_config.json |
| bas.toggle_official_agent_models 显示官方模型 | 显示或隐藏 Genesis CP 计费的官方模型（归属 agent） | ops/agent_provider_settings.py:544 | 本机 | 🟡 | agent_config.json |
| bas.confirm_shared_prompt_reverse 共享视觉模型确认 | 确认使用共享视觉模型（归属 agent） | ops/agent_provider_settings.py:563 | 本机 | 🟡 | — |
| bas.set_official_agent_api_mode 设官方 API 模式 | 切换官方 Agent 的 API 模式（归属 agent） | ops/agent_provider_settings.py:584 | 云端 | 🟡 | llm.models（mrelay agent/llm）|
| bas.refresh_official_agent_models 刷新官方模型列表 | 用当前登录重新拉取官方模型（归属 agent） | ops/agent_provider_settings.py:618 | 云端 | 🟡 | llm.models |
| bas.remove_agent_model 移除模型 | 从模型选择器移除模型（归属 agent） | ops/agent_provider_settings.py:636 | 本机 | 🟡 | agent_config.json |
| bas.discover_agent_models 拉取 OpenAI 模型列表 | 从 API 地址获取模型列表（归属 agent） | ops/agent_provider_settings.py:667 | 云端 | 🟡 | llm.models |
| bas.send_agent_provider_test 发送测试消息 | 向所选提供方发送测试消息（归属 agent） | ops/agent_provider_settings.py:845 | 云端 | 🟡 | llm.chat |
| bas.test_agent_provider_connection 测试连接 | 测试提供方连接，不改已配置模型（归属 agent） | ops/agent_provider_settings.py:891 | 云端 | 🟡 | service.check |
| bas.install_cua_driver 安装 Computer Use 驱动 | 下载并安装 cua-driver（归属 agent） | ops/agent_computer_use.py:25 | 云端 | 🟡 | skills computer-use（mrelay agent/skills/bundled） |
| bas.cancel_cua_driver_install 取消驱动安装 | 停止正在进行的 cua-driver 下载与安装（归属 agent） | ops/agent_computer_use.py:109 | 本机 | 🟡 | — |
| bas.copy_builtin_mcp_config 复制 MCP 连接 | 把内置 MCP 地址与 Bearer 令牌复制为 JSON（归属 agent） | ops/builtin_mcp.py:16 | 本机 | 🟡 | mcp.export_report（mrelay ui/agent.py:152） |
| bas.restart_builtin_mcp_server 重启 MCP | 重启本机回环 MCP 服务并轮换令牌（归属 agent） | ops/builtin_mcp.py:42 | 本机 | ✅ | mcp.start / mcp.stop（mrelay ui/services.py:71-72） |
| bas.upload_error_report 上传错误报告 | 同意后把错误报告上传到服务（归属 ui） | ops/error_report.py:19 | 云端 | ❌ | — |
| bas.preview_error_report 预览错误报告 | 预览诊断信息，可导出或上传（归属 ui） | ops/error_report.py:62 | 无 | ❌ | — |
| bas.confirm_upload_error_report 确认上传 | 确认上传错误报告（归属 ui） | ops/error_report.py:137 | 无 | ❌ | — |
| bas.export_error_report 导出错误报告 | 把报告导出到本机文件，不上传（归属 ui） | ops/error_report.py:163 | 本机 | ❌ | — |
| bas.test_network_proxy 测试代理 | 经代理发送一次请求以检查（归属 ui） | ops/network_proxy.py:37 | 云端 | ❌ | — |
| bas.test_online_update 测试在线更新 | 打开更新窗口并运行更新，不替换插件文件（归属 ui） | ops/test_online_update.py:10 | 云端 | ❌ | — |
| bas.quit_guard 退出 Blender | 有 Agent 仍在运行时先提醒（归属 ui） | ops/quit_guard.py:38 | 无 | ❌ | — |
| bas.privacy_tips 隐私提示 | 显示隐私提示（归属 ui） | ops/privacy_tips.py:36 | 无 | ❌ | — |
| bas.debug_set_language 切换界面语言 | 开发者用，切换界面语言检查翻译（归属 ui） | ops/language_debug.py:11 | 无 | ❌ | — |
| bas.toast_debug 提示调试 | 显示 Studio 提示状态（归属 ui） | ops/toast_debug.py:28 | 无 | ❌ | — |
| bas.test 测试 | 开发测试入口（归属 ui） | ops/test.py:12 | 无 | ❌ | — |

## 6. 卡牌 cards（studio/cards）

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 个人卡组库 | 个人卡与卡组的存储，装备卡组不会改设置、不提交任务 | studio/cards/library.py:108 | 无 | ✅ | cards.save / cards.remove（mrelay agent/ops.py:352；ui/agent.py:213） |
| 卡牌发送给 Agent | 把卡牌作为上下文发送到 Agent 会话 | studio/cards/workspace.py:761 | 本机 | ✅ | cards.send（mrelay ui/catalog.py:144） |
| 预设卡（生成参数） | 捕获与应用生成参数预设，不含提示词、资产或任务 | studio/cards/presets.py:140, 220 | 无 | ❌ | — |
| 单阶段付费卡 | 单阶段付费卡与本地视频帧捕获 | studio/cards/single.py:15 | 云端 | 🟡 | generation.image_to_video（mrelay generation/ops.py:499） |
| 两阶段精修 | 一张卡串联图像与模型两阶段，需确认合计报价 | studio/cards/service.py:734 | 云端 | 🟡 | generation.image_to_glb（mrelay generation/ops.py:506） |
| 精修卡：保形精修 | 保留原形状地精修细节（模型输入） | studio/cards/definitions.py:25-27 | 云端 | ❌ | — |
| 精修卡：创意变形 | 保持身份，改变结构与材质 | studio/cards/definitions.py:29-31 | 云端 | ❌ | — |
| 冻结帧卡 | 把当前视频帧变为图像 | studio/cards/definitions.py:33-35 | 本机 | ❌ | — |
| 生成模型卡 | 用参考图生成 3D 模型 | studio/cards/definitions.py:36-38 | 云端 | ✅ | generation.image_to_glb（mrelay generation/ops.py:506） |
| 同源复刻卡 | 用视觉参考生成新图像 | studio/cards/definitions.py:39-41 | 云端 | 🟡 | generation.image（mrelay generation/ops.py:485） |
| 微动效卡 | 图像生成轻微自然运动的视频 | studio/cards/definitions.py:42-44 | 云端 | ✅ | generation.image_to_video（mrelay generation/ops.py:499） |
| 参考融合卡 | 把 2 到 6 个视觉参考合成一张新图 | studio/cards/definitions.py:45-48 | 云端 | ❌ | — |
| 本地动作卡白名单 | 固定动作集：加相机、落地、X 对齐、应用缩放、网格/行/列排列 | studio/cards/local_actions.py:22 | 无 | 🟡 | geometry.layout（mrelay geometry/ops.py:251） |
| 加相机（视角） | 从当前 3D 视口视角新建相机 | studio/cards/local_actions.py:337 | 无 | ✅ | scene.capture_view（mrelay scene/ops.py:418） |
| 落地 | 把完整静态资产落到世界地面，用排列几何 | studio/cards/local_geometry.py:74 | 无 | 🟡 | geometry.place_on_surface（mrelay geometry/ops.py:408） |
| 视角快照 | 从发起的 3D 区域捕获可序列化视角，执行时不依赖实时相机 | studio/cards/camera_view.py:26 | 无 | 🟡 | scene.capture_view |
| 结果放置 | 查看任务结果，并以可撤销方式放入场景 | studio/cards/results.py:23 | 无 | 🟡 | project.place_asset（mrelay project/ops.py:200） |
| 卡牌推荐与抑制 | 按目标修订版本给出推荐排序，可抑制单个资产的推荐 | studio/cards/recommendations.py:107 | 无 | ❌ | — |
| 资产拖入卡牌上下文 | 把资产批次冻结为主体、风格、约束、参考四种角色 | studio/cards/asset_roles.py:9；studio/cards/asset_context.py:29 | 无 | ❌ | — |
| 资产目标分派 | 资产与卡牌两个方向的手势统一分派 | studio/cards/asset_targets.py:95 | 无 | ❌ | — |
| 卡牌连续性交接 | 卡牌结果交接给对象、配置与持久草稿，不自动替换提示词 | studio/cards/continuity_host.py:17；studio/cards/continuity_actions.py:64 | 无 | ❌ | — |
| 卡牌价格显示 | 只读展示卡牌价格，不准备或提交请求 | studio/cards/pricing.py:15 | 无 | ❌ | — |
| 会话花费同意 | 会话级花费模式 safe、authorized、unlimited，不持久化 | studio/cards/spending.py:9, 74 | 无 | ❌ | — |
| Agent 花费同意 | 计量型 Agent 运行的同意与计费 | studio/cards/agent_spending.py:56 | 云端 | ❌ | — |
| 卡牌调度与配额 | 本地云端卡槽与共享积分预留 | studio/cards/scheduler.py:125 | 云端 | 🟡 | generation.cloud_send（mrelay generation/ops.py:562） |
| 卡牌任务桥 | 本地投射（cast）复用工作区分派器与结果日志 | studio/cards/task_bridge.py:81 | 本机 | 🟡 | cards.send |
| 图像编辑卡入口 | 卡牌进入已有图像文档流程，只持有执行句柄 | studio/cards/image_edit_actions.py:69 | 无 | ❌ | — |
| 提示词文本菜单 | 提示词右键菜单：剪切、复制、粘贴、全选，及卡牌动作 | studio/cards/text_menu.py:124 | 本机 | ❌ | — |
| 提示词插入 | 把卡牌片段插入提示词，保留令牌并可撤销 | studio/cards/prompt_inputs.py:24 | 无 | ❌ | — |
| 卡牌激活与导航 | 拖动时的卡牌面板导航 | studio/cards/navigation.py:25 | 无 | ❌ | — |
| 卡牌活动面板 | 卡牌任务的缓存活动投影，结果与任务由卡牌自身持有 | studio/cards/activity.py:1 | 无 | ❌ | — |
| 卡牌工作区 | 卡牌库与分派边界，UI 变更排队 | studio/cards/workspace.py:761 | 本机 | ❌ | — |

## 7. 场景动作 scene_actions（studio/scene_actions）

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 主动作面板 Master Move | 对目标列出可用动作（截图、复制、导出、引用、对话、转 3D、转视频、精修、再贴图、绑骨、图生场景、Forge、识别、聚焦、着色） | studio/scene_actions/master_moves.py:47-104 | 无 | ❌ | — |
| 截图 Screenshot | 把当前视角存为图片 | studio/scene_actions/master_moves.py:47 | 本机 | 🟡 | scene.capture_view（mrelay scene/ops.py:418） |
| 复制图像 | 复制到剪贴板 | studio/scene_actions/master_moves.py:49 | 本机 | ❌ | — |
| 导出图像 | 导出图像到文件，需确认 | studio/scene_actions/master_moves.py:51；studio/scene_actions/action_registry.py:31 | 本机 | 🟡 | delivery.exchange_export（mrelay delivery/ops.py:481） |
| 作为图像参考 | 以该对象打开图像生成作为参考 | studio/scene_actions/master_moves.py:53 | 无 | ❌ | — |
| 加入对话 | 把对象附加到当前 Agent 对话 | studio/scene_actions/master_moves.py:56 | 本机 | ✅ | conversation.send / cards.send（mrelay ui/catalog.py:128） |
| 转 3D 模型 | 打开转模型的草稿卡 | studio/scene_actions/master_moves.py:60；studio/scene_actions/action_registry.py:34 | 云端 | ✅ | generation.image_to_glb（mrelay generation/ops.py:506） |
| 转视频 | 打开转视频草稿卡 | studio/scene_actions/master_moves.py:62 | 云端 | ✅ | generation.image_to_video（mrelay generation/ops.py:499） |
| 精修模型 | 保留形状并增加细节 | studio/scene_actions/master_moves.py:64 | 云端 | ❌ | — |
| 再贴图（重新生成材质） | 重新生成材质 | studio/scene_actions/master_moves.py:66 | 云端 | 🟡 | lookdev.make_texture（mrelay lookdev/ops.py:211） |
| 自动绑骨（Auto Rig） | 为模型加骨架与蒙皮权重 | studio/scene_actions/master_moves.py:68 | 本机 | ❌ | — |
| 图生场景 | 把图片搭建成可编辑场景 | studio/scene_actions/master_moves.py:70 | 云端 | 🟡 | sheet.new（mrelay scene/ops.py:427） |
| Forge 锻造 | 本地参考准备加显式报价的图像生成 | studio/scene_actions/forge.py:67 | 云端 | ❌ | — |
| 本地识别（部件） | 点选或框选物体部件加入对话 | studio/scene_actions/master_moves.py:74 | 云端 | ❌ | — |
| 聚焦 Focus | 把视线指向该对象 | studio/scene_actions/master_moves.py:77 | 无 | ❌ | — |
| 着色切换 | 切换 Principled 或自发光着色（点云） | studio/scene_actions/master_moves.py:79-82 | 无 | ❌ | — |
| 动作目录与分组 | 动作按分组、搜索、收藏展示，标签为 msgid | studio/scene_actions/master_moves.py:114-267 | 无 | ❌ | — |
| 动作注册表 | 建议只能引用已注册动作，不能选择任意操作符 | studio/scene_actions/action_registry.py:28-38 | 无 | ❌ | — |
| 对象建议（AI） | 冻结目标与画面后流式返回最多三条建议，只限于面板提供的动作 | studio/scene_actions/advisor.py:245 | 云端 | 🟡 | plan.propose（mrelay ui/catalog.py:252） |
| 确定性建议 | 离线、按选区生成建议 | studio/scene_actions/suggestions.py:168 | 无 | ❌ | — |
| 对话后续建议 | 从回复文本提取后续建议 | studio/scene_actions/suggestions.py:506 | 无 | ❌ | — |
| 建议出现策略 | auto、always、manual 三种出现策略 | studio/scene_actions/suggestion_policy.py:1 | 无 | ❌ | — |
| 视频帧发送 | 把视频画布当前帧作为静态图发送到 Agent 或生成参考 | studio/scene_actions/video_frame_send.py:53 | 本机 | ❌ | — |
| 模型草稿（单输入） | 视频或 3D 单输入草稿，报价后显式提交 | studio/scene_actions/generation_draft.py:83 | 云端 | 🟡 | generation.image_to_glb（mrelay generation/ops.py:506） |
| 草稿转入完整面板 | 独立草稿事务化交接到完整生成面板 | studio/scene_actions/generation_draft_transfer.py:1 | 无 | ❌ | — |
| 绑骨结果放回源位置 | 把绑骨结果对齐到源物体位置并接管视图 | studio/scene_actions/rig_placement.py:93 | 无 | ❌ | — |
| Tripo 双足转 Rigify | 把 Tripo 双足绑骨改为 Rigify 控制绑骨并保留权重 | studio/scene_actions/rigify_convert.py:67 | 无 | ❌ | — |
| 场景动作存储 | 文件型输出与离线图像参考草稿 | studio/scene_actions/storage.py:20 | 本机 | ❌ | — |
| 选区组合 | 在单个资产与资源组之间切换冻结输入 | studio/scene_actions/composition.py:20 | 无 | ❌ | — |
| 拖放会话 | 资产拖动手势的冻结、离线动作选项 | studio/scene_actions/drop_session.py:1 | 无 | ❌ | — |

## 8. 局部参考 local_references（studio/local_references）

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 场景表面点选 | 显式主线程表面拾取，并冻结视口证据 | studio/local_references/scene.py:60, 659 | 无 | ❌ | — |
| 局部参考模型 | 附件与拖放载荷共用的有界局部参考 | studio/local_references/models.py:1 | 无 | ❌ | — |
| 局部参考裁剪与标注 | 裁剪与带标注的上下文截图，离开视口绘制路径 | studio/local_references/imaging.py:435 | 无 | ❌ | — |
| 图像蒙版草稿 | 从冻结的局部参考生成可编辑蒙版草稿 | studio/local_references/editing.py:31 | 无 | ❌ | — |
| 框选与点选规则 | 点击与框选的共享规则，投影到图像平面 | studio/local_references/selection_gesture.py:1 | 无 | ❌ | — |
| 场景选择冻结 | 按下时冻结板的映射或框选对象集 | studio/local_references/scene_selection.py:1 | 无 | ❌ | — |
| 焦点存储 | 所有者作用域的可复用焦点，与草稿、已发送消息分离 | studio/local_references/focus_store.py:246 | 本机 | ❌ | — |
| 焦点服务 | 主线程焦点所有者注册、撤销桥与缓存投影 | studio/local_references/focus_service.py:67 | 无 | ❌ | — |
| 焦点标记投影与卡片 | 焦点标记的部件卡片随视图冻结、停稳后重排 | studio/local_references/focus_cards.py:1；studio/local_references/focus_cards_layout.py:1 | 无 | ❌ | — |
| 焦点悬停与拖出 | 标记部件的悬停卡与资产载荷 | studio/local_references/focus_hover.py:1 | 无 | ❌ | — |
| 焦点撤销边界 | 每次显式焦点动作一次撤销，不逐 worker 结果 | studio/local_references/focus_mutations.py:1 | 无 | ❌ | — |
| 点云锚定 | 点云上的局部参考按点索引与点数锚定 | studio/local_references/cloud_points.py:1 | 无 | ❌ | — |
| 快速识别队列 | 对话持有的有界识别任务，关闭选择器不取消 | studio/local_references/recognition_queue.py:1 | 云端 | ❌ | — |
| 快速识别设置 | 识别模型、推理级别、截止时间与标记显示等设置，不含凭据 | studio/local_references/recognition_settings.py:16, 63 | 无 | ❌ | — |
| 快速识别 HTTP 传输 | 请求级截止时间、零重试 HTTP，发送给视觉模型 | studio/local_references/recognition_transport.py:41 | 云端 | ❌ | — |
| 视觉命名 | 显式、无工具的视觉命名，经上传后由模型返回 | studio/local_references/semantics.py:85, 419 | 云端 | ❌ | — |
| 视觉发现 | 冻结的视觉发现与有界运行授权，显式捕获整源，验证后吸附到表面 | studio/local_references/discovery.py:1；studio/local_references/discovery_scene.py:297 | 云端 | ❌ | — |
| 发现布局 | 响应式发现布局与指针旁预览变换 | studio/local_references/discovery_layout.py:1 | 无 | ❌ | — |
| 焦点投影 | 定时器上的场景投影与拥挤几何 | studio/local_references/focus_projection.py:1 | 无 | ❌ | — |
| 局部目标能力 | 显式局部目标能力与干净的视觉参考交接 | studio/local_references/targets.py:1 | 无 | ❌ | — |
| 局部参考性能诊断 | 可选的有界 CPU 计时 | studio/local_references/performance.py:1 | 无 | ❌ | — |
| 候选重定向 | worker 安全的候选重定向，冻结像素与来源 | studio/local_references/candidates.py:1 | 无 | ❌ | — |
| 证据准备队列 | 独立有界证据准备，关闭选择器不取消 | studio/local_references/capture_queue.py:1 | 无 | ❌ | — |

## 9. 资产库 assets（studio/assets）

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 托管资产库存储 | 原子写入、锁与撤销日志的托管资产库 | studio/assets/store.py:45 | 无 | ✅ | ledger 原子写入与 library.locked 锁；多记录改动在锁内完成，改名可整批撤销 |
| 资产库根目录切换 | 切换资产库目录，支持迁移 | studio/assets/service.py:127, 176 | 本机 | ✅ | project.set_root 切换；库内容迁移见「资产库迁移」 |
| 资产库迁移 | 把资产库搬到另一文件夹且不丢文件，可取消 | studio/assets/library_move.py:157 | 本机 | 🟡 | library.export（zip 含清单）+ library.bundle_import；无进度条，不原地移动 |
| 导入 glTF/OBJ | 解析 glTF 与 OBJ 资源并保留相对布局，批量导入可取消 | studio/assets/import_service.py:166 | 本机 | ✅ | project.import_file（mrelay project/ops.py:243） |
| 导入确认与进度 | 大批量导入需确认，显示进度 | studio/assets/import_service.py:54, 69 | 无 | 🟡 | 未移植：大批量导入的确认与进度对话框 |
| 资产浏览器投影 | 只读的资产浏览器投影，覆盖资产库与生成索引 | studio/assets/browser_model.py:50, 247 | 无 | ✅ | 资产库面板（ui/library.py）：UIList，缩略图、类型与搜索筛选 |
| 资产收藏、隐藏、分类 | 收藏、隐藏、分类与备注 | studio/assets/store.py:315-377 | 无 | ✅ | library.favorite；隐藏为最近移除；分类用集合（library.collection_*） |
| 资产集合与文件夹 | 创建、重命名、删除集合，原子文件夹编辑 | studio/assets/store.py:456-493；studio/assets/folders.py:1 | 无 | ❌ | — |
| 批量命名与撤销 | 可审阅的显示名称与可冲突检测的批量撤销 | studio/assets/naming.py:1 | 无 | ✅ | library.rename（模板或查找替换，冲突不改）；library.rename_undo |
| 导出到文件夹或 ZIP | 把资产复制到文件夹或 ZIP 包 | studio/assets/export.py:85, 103 | 本机 | ✅ | library.export：文件夹或 zip（含 manifest.json） |
| 模型预览封面 | 后台渲染模型与点云封面，绘制时不渲染 | studio/assets/model_previews.py:1；studio/assets/preview_prep.py:1 | 本机 | ✅ | library.thumbnail：Workbench 本地渲染，不依赖 GPU 着色器 |
| 显式模型代理 | 可取消的模型代理，工作进程不触碰打开的文档 | studio/assets/preview_proxy.py:1 | 本机 | ❌ | 未移植：缩略图直接本地渲染，不需要代理进程 |
| AI 视觉标签 | 视觉标签建议，经模型返回，事务式追加与撤销 | studio/assets/tagging.py:91, 126, 147 | 云端 | ❌ | 未移植：云端视觉模型，M10 只做本地标签 |
| 本地标签媒体 | 用 Blender 的图像与视频解码器准备标签媒体 | studio/assets/tagging_media.py:1 | 本机 | ❌ | 未移植：仅服务 AI 视觉标签 |
| 标签编辑 | 显式标签增删，走资产存储事务与撤销 | studio/assets/tag_editing.py:1 | 无 | ✅ | library.tag（添加、移除、整体替换） |
| 焦点快照 | 资产所属焦点快照，先于资产库清单发布 | studio/assets/focuses.py:1 | 本机 | ❌ | 未移植：焦点机制不在 M10 范围 |
| 资产组 | 资产库内的保存组与组成员 | studio/assets/group_ui.py:1；studio/assets/collections.py:1 | 无 | ✅ | 集合（folder）与智能集合（library.collection_*） |
| 资产所有权与绑定 | 返回拥有提示词列表项的最新有效库绑定 | studio/assets/bindings.py:1 | 无 | ❌ | 未移植：提示词列表绑定依赖原版提示词模块 |
| 资产解析器 | 解析托管与外部文件路径 | studio/assets/resolver.py:1；studio/assets/file_locations.py:1 | 本机 | 🟡 | 丢失文件重连（library.relink）；外部引用模式未移植，资产只存在库内 |
| 资产库生命周期 | 外部文件恢复与拥有内容的显式删除 | studio/assets/lifecycle.py:1 | 本机 | ✅ | 丢失文件恢复 library.relink（复制回库内）；显式删除 library.purge |
| 提示词投影 | 提示词列表中的资产行投影 | studio/assets/prompt_projection.py:1 | 无 | 🟡 | library.prompt_refs 解析 @ 引用；列表投影未移植 |
| 资产选择器过滤 | 为所有支持格式的资产库统一选择器过滤 | studio/assets/ui.py:1 | 无 | ✅ | 资产库面板的类型与搜索筛选 |

## 10. 空间 spaces（studio/spaces）

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 空间（一空间一场景） | 每个空间是一个 Blender 场景，宿主负责导航 | studio/spaces/service.py:39 | 无 | ✅ | scene.new / scene.switch（mrelay scene/ops.py:320、347） |
| 空间复制资产 | 把可编辑资产副本原子复制到另一场景 | studio/spaces/transfer.py:32 | 无 | 🟡 | scene.duplicate（mrelay scene/ops.py:329） |
| 空间地图 | 空间地图元数据与只读地图卡 | studio/spaces/store.py:160；studio/spaces/models.py:11 | 无 | ✅ | scene.open_map / scene.sync_map（mrelay ui/catalog.py:37-38） |
| 空间关联与分组 | 空间卡组、关系与门户信息 | studio/spaces/models.py:25-57 | 无 | 🟡 | scene.link_selected（mrelay ui/catalog.py:36） |
| 空间预览封面 | 有界的视口封面，不改场景渲染 | studio/spaces/preview.py:1 | 本机 | ❌ | — |
| 来源导航 | 在活动与历史详情中导航到来源 | studio/spaces/provenance.py:1；studio/spaces/source_ui.py:1 | 无 | ❌ | — |
| 空间任务卡 | 只读的任务卡，显式跳转到任务详情 | studio/spaces/tasks.py:1；studio/spaces/task_store.py:1 | 无 | 🟡 | project.list_jobs（mrelay ui/catalog.py:237） |

## 11. 收件箱 inbox（studio/inbox）

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 本地站内信 | 私有的设备本地引导信，与账户网络无关 | studio/inbox/service.py:43 | 无 | ❌ | 不做：issue 约定收件箱只指本地素材收件箱 |
| 内置信模板 | 欢迎、工具说明、提示与完成通知等版本稳定的模板 | studio/inbox/catalog.py:7 | 无 | ❌ | 不做：欢迎与提示信件不属于素材收件箱 |
| 里程碑投递 | 在提交成功边界投递信件 | studio/inbox/milestones.py:20 | 无 | ❌ | 不做：同上 |
| 反馈缓存与草稿 | 反馈会话缓存与草稿，需要已配置连接 | studio/inbox/feedback_store.py:1 | 云端 | ❌ | 不做：云端反馈 |
| 信箱存储 | 原子写入的所有者隔离 JSON，存于插件与 .blend 之外 | studio/inbox/store.py:41 | 本机 | 🟡 | 素材收件箱：project/inbox + library.inbox_pending；没有 JSON 信箱存储 |

## 12. 主题集 theme_collections（studio/theme_collections）

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 主题集生产计划 | 可编辑的生产计划，路线为复用、参数化、生成或手动 | studio/theme_collections/plan.py:10-11 | 无 | ✅ | project/theme.py parse_plan：路线、依赖、无环校验；存于主题集合 |
| 参数化基础件 | 按计划生成盒子、圆柱、栅栏、工作台、机械臂等参数化资产 | studio/theme_collections/blender_scene.py:56 | 无 | 🟡 | box、cylinder、fence、workbench 完整；mechanical_arm 为叠放的盒子，没有关节 |
| 生成路线 | 计划中的图像、模型、视频生成路线，经资产库提交 | studio/theme_collections/tool_scope.py:16 | 云端 | ❌ | 未移植：生成路线经生成模块提交，M10 不接入 |
| 主题场景装配 | 按计划在主线程装配场景并做差异比较，可灰盒 | studio/theme_collections/blender_scene.py:231 | 无 | 🟡 | library.theme_assemble 逐条装配；场景级差异比较未移植 |
| 主题专用会话 | 专用主题会话只暴露计划工具或一个已批准的资产任务 | studio/theme_collections/tool_scope.py:14-15 | 云端 | ❌ | 未移植：依赖 Agent 会话模块 |
| 主题集服务与回执 | 计划与回执归属资产集合清单，冲突即报错 | studio/theme_collections/service.py:31 | 本机 | 🟡 | 计划存于集合并校验；回执与冲突报告未移植 |

## 13. 描述符与提示词输入 descriptors（studio/descriptors）

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 提示词 @ 资源令牌 | 提示词中的原子引用令牌、@ 选择弹窗与拖放 | studio/descriptors/prompt_token.py:681 | 无 | 🟡 | project/tokens.py 解析与解析到资产；没有 @ 选择弹窗与原子令牌编辑 |
| 参考图格子与限制提示 | 参考图格子外观，超出限制时显示红色感叹号与说明 | studio/descriptors/reference_cell.py:1；studio/descriptors/reference_limits.py:38 | 无 | 🟡 | project/tokens.check_limit 数量上限；格子外观与提示未移植 |
| 参考视图（四个命名所有者） | 用原参考图队列与工具呈现四个命名所有者 | studio/descriptors/reference_views.py:1 | 无 | ❌ | 未移植：参考视图依赖生成面板 |
| 生成器工具行 | 生成器的方形工具图标与工具行 | studio/descriptors/media_tool_ui.py:1；studio/descriptors/media_tools.py:1 | 无 | ❌ | 未移植：生成面板 |
| 图像媒体工具 | 工具栏的直接资产列表改动持久化 | studio/descriptors/image_media_tools.py:55 | 无 | ❌ | 未移植：生成面板 |
| 生成模型适配 | 把配置的生成类别适配为生成器 | studio/descriptors/base.py:1；studio/descriptors/factory.py:1 | 云端 | 🟡 | generation.list_models（mrelay generation/ops.py:598） |
| 渲染源配置弹窗 | 渲染源弹窗适配标签、留在安全区 | studio/descriptors/render_source_config.py:290 | 无 | ❌ | 未移植：渲染源配置依赖生成面板 |
| 资产列表卡片 | 资产卡圆角随主题，并有几何上限 | studio/descriptors/asset_list.py:56 | 无 | ✅ | UIList 带缩略图预览（Blender 原生） |
| 媒体悬停预览 | 悬停预览的放置与尺寸 | studio/descriptors/images.py:1 | 无 | 🟡 | 列表预览为缩略图；悬停放大预览未移植 |

## 14. 自动保存 autosave（studio/autosave）

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 崩溃恢复自动保存 | Studio 打开期间定时写入恢复副本，每秒轮询 | studio/autosave/service.py:22, 82 | 本机 | ✅ | project/autosave.py 规则 + library_ops 定时写入 .mrelay/autosave |
| 自动保存时机规则 | 编辑、雕刻、粒子编辑等模式推迟自动保存 | studio/autosave/schedule.py:87-90 | 无 | ✅ | project/autosave.py：编辑、雕刻、粒子编辑推迟保存（原版规则移植） |
| 自动保存文件位置 | 按 .blend 路径与进程号生成恢复文件名，位于临时会话目录 | studio/autosave/schedule.py:103-116 | 本机 | ✅ | 写入项目目录 .mrelay/autosave，文件名含 .blend 名与进程号 |

## 15. 环境 environment（studio/environment）

| 能力 | 说明（一句话） | 原版位置 | 外发 | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 全景天空生成 | 生成无缝等距柱状全景，闭合接缝，写为 SDR 环境图 | studio/environment/pipeline.py:120 | 云端 | ✅ | generation.panorama（mrelay generation/ops.py:535） |
| 全景数学 | 纯数值的全景滚动、接缝与包裹处理 | studio/environment/panorama.py:31-40 | 无 | ✅ | lookdev/panorama.py（mrelay） |
| 全景 @ 参考 | 全景提示词中的 @ 引用指向面板参考图 | studio/environment/references.py:1 | 无 | 🟡 | generation.panorama |

## 16. 归属他区的原版操作符（未在本表行内展开的 id）

以下 id 定义在本区范围之外（preferences、studio/ops.py、studio/component、chroma_key、color_grade、ui、property、keymap、utils、online_update_addon 等），在此列明归属。

| 归属 | 操作符 id | 原版位置 |
|---|---|---|
| 图像（image） | bas.chroma_key_apply、bas.chroma_key_cancel、bas.chroma_key_modal、bas.chroma_key_pick_key_color | chroma_key/operators.py:489、570、281、245 |
| 图像（image） | bas.color_grade_apply、bas.color_grade_cancel、bas.color_grade_modal | color_grade/operators.py:254、327、73 |
| 账户（account） | bas.login_account_auth、bas.logout_account_auth、bas.refresh_account_credits、bas.exchange_genesis_cp | 见第 5.8 节（已在 src/ops 内成行） |
| 生成（generation） | bas.refresh_generation_models | preferences/agent_generation.py:523 |
| Agent | bas.clear_agent_permission_audit、bas.clear_agent_permission_rules、bas.remove_agent_permission_rule、bas.reset_agent_security_defaults | preferences/agent_security.py:352、314、298、333 |
| UI（界面与设置） | bas.toggle_settings、bas.open_ai_studio、bas.file_importer、bas.file_exporter、bas.directory_selector | studio/ops.py:1253、166、1165、1227、1198 |
| UI | bas.demo_step | studio/component/demo_actions.py:763 |
| UI | bas.enter_board_mode | utils/board_mode.py:181 |
| UI | bas.reset_studio_display_layout、bas.restore_clear_confirmations | preferences/__init__.py:2179、2337 |
| UI | bas.change_asset_library_path、bas.asset_library_move_progress、bas.choose_output_cache_dir | preferences/__init__.py:2298、2259、2231 |
| UI（更新） | bas.restart、bas.update_addon_version_info、bas.online_update_addon | online_update_addon.py:657、557、605 |

## 17. 计数

- 能力行合计：330（第 1–15 节，六列行）。
  - MRelay 状态：✅ 92 / 🟡 54 / ❌ 184（M9 视口交互工具移植后；移植前 ✅ 16 / 🟡 64 / ❌ 250）。
  - 外发：无 235 / 本机 47 / 云端 48。
- 各节行数：1 放置 19；2 变换 23；3 散布 24；4 对齐 13；5 操作符 111；6 卡牌 32；7 场景动作 30；8 局部参考 23；9 资产库 22；10 空间 7；11 收件箱 5；12 主题集 6；13 描述符 9；14 自动保存 3；15 环境 3。
- src/ops 内 bl_idname 唯一 110 个（另有文件处理器 BAS_FH_external_assets），全部在第 5 节成行。
- 原版 170 个 bpy 操作符 id：逐个做整词匹配，170 个全部出现。其中 143 个在行内成行（含 account 4 个，行内标注归属），27 个只在第 16 节列明归属（image 7、agent 4、generation 1、ui 15）。
- 本文件引用 `file:line` 共 407 处，已逐一校验：文件存在且行号在范围内。
- 未展开的部分：studio 子目录仅按模块 docstring 与公开类/函数成行，未逐函数成行；MRelay 对应以 TSV op id 或文件:行为准，未运行任何原版代码。
