# 按建模任务选择操作

Studio 的 mrelay_model_step 仅开放 reference_character、quad_sphere、cleanup、boolean、fuse、rebuild、profile_band、center_mesh、curve_batch、decal_match、ink_compose 和 punch_contours。用 describe=true 查看签名，把对象名与参数放入 params，不传 ctx。后台建模策略生效时，只有真实符合布局、回退或用户明确要求的情形才能分别指定 scene_route 为 layout、fallback 或 user_asked。拒绝授权时停止该操作。禁止用脚本绕过限制。

下列为完整工具集，在本仓库里写脚本时可用 mp.step 全部调用。外部 Agent 用 MRelay 操作 model.list_steps 查看能用的工具与签名，用 model.step 执行，没列出的不要调用。每段末尾列出要读取的实际结果。只在用户指定的可信本地资源上操作。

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

punch_faces 用面选区，punch_contours 用世界坐标下的共面轮廓，punch_sweep 可按向量扫掠。设 preview=True 后读取 operation.object。确认时用 finish_preview，source 填工具体名称，action 填 confirm，放弃时填 cancel。目标已改变就取消并重新预览。核对孔深、贯穿、体积和封闭性。

## 图层与绘制

ink_layer 创建底图，ink_paint 按左下原点坐标写入，ink_compose 按从下到上的顺序合成。组可含 images、opacity、modes 和 mask。使用同尺寸、直通透明度的 8 位 RGBA 输入，核对透明边缘、遮罩和代表像素。
## 多视角对图

在 Studio 用 mrelay_model_step 复查当前网格。沿用白模集合保存的参考标注时提交

```json
{"tool":"reference_review","params":{"objects":["Head","Ear.L"],"collection":"Reference volumes"}}
```

任意现有网格也可以直接指定 views。下例只检查侧面局部，像素值需要按实际图像重标。

```json
{"tool":"reference_review","params":{"objects":["Head"],"views":{"left":{"image":"Side.png","origin":"observed","anchor":[256,500],"pixels_per_unit":100,"outline":[[170,50],[320,50],[340,200],[215,225]],"crop":[150,40,360,250]}}}}
```

- objects 只填当前视图层里要比较的网格名。按修改器求值后总量最多 50 万三角面。视口中已停用的网格会被拒绝，先启用。用分件选择隔离遮挡物，检查可见面时须保持遮挡口径一致。
- front / left / right / back 分别投影到 X / -Y / Y / -X，竖轴均为 Z。正面相机位于 -Y，right 相机位于 +X。先核对侧向和非对称细节。每个角度独立标定，不能用镜像伪造缺失侧。
- image 为已载入的 Blender 图像名。以左上为像素原点，anchor 为世界原点的像素位置，pixels_per_unit 为每 Blender 单位的像素数。outline 是一个无自交闭合区域的轮廓点序列。原画用 observed，推断图用 inferred。
- 可选 crop 为左上右下四条像素边界，仅统计框内误差。不填时比较整个几何投影，超出画幅的部分仍计入误差。preview=false 只返回数据。图像预览限制裁切框内 1600 万像素，整张图可以更大。
- 按 image_order 查收三联图。左栏绿色标出目标，中栏为网格投影，右栏灰色重合、红色缺失、青色多出。worst_row 给出偏差最大行的像素高度和总错位宽度。parts 是该高度的候选网格，不能据此自动认定责任。
- 修形后原样重放参数，逐视图比较 iou、underfill、overfill。轮廓重合无法判断内部五官、拓扑或材质。另用 look 观察斜角，并按交付要求运行生产检查。

### 衣物与遮挡分层

分层复查时只传 layers 和可选 preview。每个条目独立指定目标对象、参考图和实际遮挡网格。层名不决定深度。以下示例的内裙完整轮廓是推断，穿搭图只标注可见区域。

```json
{"tool":"reference_review","params":{"layers":{
  "主裙单件":{"objects":["Skirt"],"views":{"front":{"image":"Front.png","origin":"inferred","anchor":[256,500],"pixels_per_unit":100,"outline":[[200,230],[312,230],[400,420],[112,420]]}}},
  "主裙穿搭":{"objects":["Skirt"],"occluders":["Apron","Ribbon"],"views":{"front":{"image":"Front.png","origin":"observed","anchor":[256,500],"pixels_per_unit":100,"mask":"Exposed.png","crop":[100,220,410,440]}}}
}}}
```

- 依次检查撑裙、主裙、衬片、罩片、腰封、飘带、花结。左右片有不同遮挡时分开列。头发与脸、袖口与手也适用。
- 每个视角提供 outline 或与原图等尺寸的黑白蒙版（目标为白，背景为黑或透明），二选一。遮挡后的轮廓有洞或分成多块时用 mask。
- 以裁切框为统计范围，最长边最多 512 采样点，最多 16 组层与角度组合。hidden_fraction 表示框内该层投影被指定遮挡物遮住的比例。深度检测按不透明三角面处理，同深度优先目标件。透纱和贴图透明度须另行检查。不要直接比较不同裁剪框、不同遮挡集合或不同采样方法的得分。

### 斜角观察与衣片交叉复验

当轮廓看似吻合，仍需检查裙底、腋下、背面等盲区。使用独立的观察调用，内部按同一中心和缩放投影求值后的网格，无需补画参考。

```json
{"tool":"reference_review","params":{"objects":["Skirt","Apron","Petticoat"],"inspect_angles":[[35,18],[-50,-18],[145,20],[0,-65]]}}
```

每对数为水平旋转与相机仰角（度），0 从 -Y 朝原点，90 从 +X，正仰角从上往下看。最多 8 角度、32 个网格。每件颜色在一次调用中固定，visible_fraction 为本件可见投影像素占单独投影的比例。斜角没有原画对照分数。

先看 scan_complete，再查 findings 中的 coincident、self_crossing 和 part_crossing。count 是检测到的三角面对数，examples 是求值后网格面索引样例。贴面、布料厚度与动作中的穿插仍须另外复查。不要拿高轮廓重合度抵消穿插。

分层对图的每个 views 条目可选 elevation，按相同角度约定围绕世界原点俯仰，默认 0。只按参考图的相机证据设定，同组修形前后保持不变。更改视角后重新建立基线。

### 预制件选型与标志点

用 reference_landmarks 先对齐原画和资产。站姿必须一致，不能把衣服外缘当成肩关节，也不能把发顶当成裸头顶。

```json
{"tool":"reference_landmarks","params":{"views":{"front":{"anchor":[50,100],"pixels_per_unit":10,"origin":"observed","points":{"chin":[50,80],"eye":[70,60],"ear":[90,60]}},"right":{"anchor":[90,200],"pixels_per_unit":20,"origin":"inferred","points":{"chin":[70,160],"eye":[90,120],"ear":[110,120]}}},"candidates":{"headA":{"chin":[1,0,0],"eye":[2,0.5,1],"ear":[3,1,1]}}}}
```

只适用无俯仰正交视图，right 表示相机在 +X。points 使用同名点，来自不同视角的同一轴等权平均。没有依据的轴保留 null。error_px 是该视角与分歧最大的另一视角之间的像素距离，超过 tolerance_px（默认 3 像素）的点列入 conflicts。重复使用同一张推断图不会提供独立证据。

可选 candidates 提供每个候选的同名三维点，坐标轴应已对齐。只求全局正等比缩放和位移，按已知坐标的均方根残差排序。镜像、颠倒或对应点不足的候选列入 rejected 并写明原因，不影响其他候选。候选仍需检查拓扑、变形和授权。布料模拟需先确定真实尺寸、姿势与碰撞素体，再定纸样和缝合关系。只有外观参考时不推定真实尺寸。

### 沿用同一套拓扑换角色

先读完整参考图，分清正侧视角、角色自身左右和遮挡。用 `reference_crop` 看局部，返回的 `frames` 可直接补上同名 `points` 交给 `reference_landmarks`。裁框采用原图左上角为原点的 [左, 上, 右, 下]，右、下界不计入。裁后标点使用返回图像的实际像素，`anchor` 与 `pixels_per_unit` 始终沿用原图。保留 `sample_size` 以便还原缩放。对图复核的 `outline` 仍用原图坐标。

```json
{"tool":"reference_crop","params":{"views":{"front":{"image":"Front.png","origin":"observed","crop":[60,100,860,500],"anchor":[260,300],"pixels_per_unit":100}}}}
```

先在场景中定好独立的目标曲线。每条曲线使用一条 Bezier 或 POLY 样条。按解剖位置给极点和边环建立对应，`positions` 的整数部分表示从 0 开始的控制点序号，小数部分是到下一点的段内参数。省略时从第 0 点依次对应。例中 3 个点对应曲线起点、首段中间和首段终点。

```json
{"tool":"reference_curve_fit","params":{"target":"Head","index_attribute":"ref_index","bindings":[{"curve":"UpperLid","vertices":[1071,1072,1073],"positions":[0,0.5,1]}],"rings":5,"apply":false}}
```

省略 `index_attribute` 时使用控制笼顶点序号。还可传入标定过的 `views`，以 `{"landmarks":["chin"],"vertices":[571]}` 绑定多视图已解出的三维点。预览返回的 `topology` 要随对应表保存，换角色时传回校验。保持曲线名、方向、控制点顺序与对应表一致。求解限制在控制点外的 `rings` 圈内，固定局部 X 镜像中缝，保持网格连线。

检查预览后以 `apply=true` 写入。翻面或新增自交会阻止写入。`after_world` 只计绑定点的世界坐标误差。用 `reference_review` 再比对实际投影、斜侧与仰视，分层检查眼白、眉睫、头发和衣物间的穿插。
