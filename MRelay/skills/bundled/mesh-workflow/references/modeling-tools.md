# 按建模任务选择操作

Studio 的 mrelay_model_step 仅开放 quad_sphere、cleanup、boolean、fuse、rebuild、profile_band、center_mesh、curve_batch、decal_match、ink_compose 和 punch_contours。用 describe=true 查看签名，把对象名与参数放入 params，不传 ctx。后台建模策略生效时，只有真实符合布局、回退或用户明确要求的情形才能分别指定 scene_route 为 layout、fallback 或 user_asked。拒绝授权时停止该操作。禁止用脚本绕过限制。

下列完整工具集用于已获授权的本地 mp.step。先查 mp.catalog() 获取本机签名。每段末尾列出要读取的实际结果。只在用户指定的可信本地资源上操作。

## 网格与硬表面

- 四边球从 quad_sphere 开始，可指定 steps=8、radius=1.0。其他基础形体可查 thread、patch、pipe、capsule、ribbon。核对包围盒、朝向与三角形增量。
- 可编辑布尔用 live_boolean，集合刀具用 collection_csg，烘焙前保留原件。切槽用 tapered_cut 分别设置槽口与槽底宽度。检查残留碎面、非流形边和切除体积。
- profile_band 调整过渡面，band_edit 可拆除、重建和重采样倒角。corner_batch 重建三角拐角或旋转对角边。stitch_patch 缝合四条连续开边。检查边界连续、法线以及 UV 岛是否按预期延展。
- save_plug 保存嵌件，conform_plug 沿面放置、布尔或桥接。BRIDGE 模式选择相向的单盖面，用 cap 指定底盖。检查相交、桥接边和材质。

## 场景组织与交付副本

- edit_align 直接处理编辑模式选区，align_points 处理物体模式的顶点或 UV 编号。group_members 可保留世界变换改挂父级。focus_level 与 isolate_level 的 push、pop 要配对。检查世界矩阵及可见性。
- weighted_motion 可用变换与数值属性驱动通道，至少检查区间内、边界和越界三个取值。
- game_copy、export_axes 面向静态几何。核对副本比例、朝向、三角化及原件状态。绑定模型另验骨骼和动画。cleanup_plan 不传 apply_names 时仅列候选。

## 贴花和纹理

- decal 创建投射网格与 UV，材质另用 decal_material。decal_match 按参考面匹配材质，reference_faces 限定候选。panel_mesh 可从边链、样条或笔画生成面板，surface_faces 限定接收面。
- 同拓扑用 decal_bake，跨拓扑用 decal_transfer。独立 cage 须与目标求值网格的顶点及面顺序一致。source_faces 排除邻近薄壳。检查覆盖像素、边缘漏色和法线方向。
- decal_atlas 打图集，decal_engine_maps 重排目标引擎通道。分别读取通道值，另验目标引擎的着色效果。

## 曲线

curve_start 创建路径，curve_batch 处理多条样条。round 调圆角，reshape 调半径，restore 恢复。带曲柄的圆角要选择最近一次建立的完整端点组，保留原始曲线作回退。slide_arc 按弧长滑动。检查切线方向和端点位置，curve_swap 可交换快照。

## 冲孔

punch_faces 用面选区，punch_contours 用世界坐标下的共面轮廓，punch_sweep 可按向量扫掠。设 preview=True 后读取 operation.object。确认时调用 mp.step(ctx, "finish_preview", source=工具体名称, action="confirm")，放弃时用 cancel。目标已改变就取消并重新预览。核对孔深、贯穿、体积和封闭性。

## 图层与绘制

ink_layer 创建底图，ink_paint 按左下原点坐标写入，ink_compose 按从下到上的顺序合成。组可含 images、opacity、modes 和 mask。使用同尺寸、直通透明度的 8 位 RGBA 输入，核对透明边缘、遮罩和代表像素。