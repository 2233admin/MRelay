---
name: toon-rendering
description: "给角色做日式三渲二：按部位换卡通材质、描边、主光与自阴影、眼睛透刘海、短毛、整帧后处理，并导出 MaterialX 供其他软件使用。用户要赛璐璐、三渲二、NPR、卡通渲染、二次元上色、描边，或要把材质带去别的引擎时使用。"
license: GPL-3.0-only
metadata:
  display_name: "卡通渲染"
---

# 卡通渲染

线条和排线的分类参考 PSOFT Pencil+，真实金属的分层参考皮克斯 RenderMan 的 PxrSurface，逐灯着色的思路参考 [Goo Engine](https://github.com/dillongoostudios/goo-engine)，`lookdev/goo` 里的距离形状、六边形、旋涡着色器直接取自它（GPL；公式出自 Inigo Quilez 和 Mercury，MIT），都用原版 Blender 自带的节点实现。早期效果清单参考 [TalosShader](https://github.com/nekochan1122/TalosShader_koikatsu)（nekochan1122，Koikatsu Sunshine 用），供研究学习。眉眼侧看淡出、暗部跟环境色、明暗跟头骨转这几项参考 [Character Material Bridge](https://github.com/X-I-Y-A-G/character-material-bridge-blender)（新杨XIYAG）的功能说明；明暗色带、阴影配色、头发高光、金属反光和暗部天光的算法是看它的终末地材质节点图学的，影调曲线是照它的调色结果拟合的，数值对着它的渲染调过。节点和代码是 MRelay 自己写的，不含它们的着色器、贴图和游戏素材。脸部阴影图的五官识别和 SDF 合成直接用了 [Anime Face SDF Baker](https://github.com/Timeless0720/Anime-Face-SDF-Baker)（Timeless0720，GPL-3.0-or-later）的源码。

## 顺序
1. 结构先确认。上色不能补救形状。
   - 导入的角色先跑 `lookdev.toon_character`：一次做完换材质、布光、去掉脸上的脏影、烘焙脸部阴影图（脸已经接了图就不动）、眼睛透过刘海、暗部跟环境色。布光是斜前方的低主光加背后一盏轮廓光，`pbr` 再接上影调；场景里已有卡通主光时灯光不动，不想要就写 `studio=false`。返回的 `todo` 是还要手动处理的地方，再用下面的操作细调。
2. `lookdev.toon_apply`（`objects`）：跑过 `toon_character` 就不要对整个角色再跑，只对部位认错的物体单独跑；对脸重跑会把 `Cast Shadow` 恢复成 1，要再调回 0。没跑过 `toon_character` 才对全部物体跑。按物体名和材质名认部位，保留原来的底色、贴图、法线和透明。看返回的 `parts` 和 `guessed`，认错的用 `part` 单独重跑。
   - 风格 `style`：`cel` 是赛璐璐，硬边分色；`pbr` 是 NPR+PBR（《明日方舟：终末地》一类），过渡柔和，沿用原材质的金属度、粗糙度和它们的贴图，反射真实环境。用户没说就先问要哪一套，整个角色用同一套。
   - 部位：`skin`、`face`、`hair`、`cloth`、`metal`、`eye`、`brow`。
   - 眼睛、眉毛要是单独的物体，它们不描边。
3. `lookdev.toon_light`：角色正面朝 -Y。主光放斜前上方；`from_light` 可照抄已有的灯。`background` 默认换成纯色背景；跑过 `toon_character` 或场景里有 HDRI、天空时写 `background=""` 保留原来的 World，只有要纯色背景才填颜色。之后直接转这盏灯，材质会跟着变。
4. `lookdev.toon_outline`：调描边，不动材质参数。整个角色选中也可以，眼睛和眉毛会自动跳过。
   - `color` 留空时，描边跟着各处贴图的颜色走（粉发描深玫红，不是死黑）；写了颜色就全身一个色。`pbr` 风格用细线，`width` 1.2 左右。
   - `width` 是占角色总高的千分比；`taper` 让发梢、指尖收细；`light` 让受光面细、背光面粗；`distance` 让镜头拉远拉近时画面上的粗细不变（角色特写和全身来回切时开到 1）。
   - `paint=true` 建顶点组“描边粗细”，用户在权重绘制里画：1 全宽，0 没有线。嘴角、鼻底、关节这些要断线的地方用它。
   - 出成片用 `lookdev.toon_lines` 代替描边壳：外轮廓、内轮廓、结构线各一支笔，两端有笔压；`hidden=true` 画隐藏线，`wobble` 手抖，`overshoot` 出头。它按相机算，先摆好相机；每帧重算，预览动画时用描边壳更快。
   - 要三渲二的线用 `lookdev.pencil_lines`：外轮廓、内轮廓、相交、硬边、材质分界、选定边各有粗细（像素），有笔压、远近变细、铅笔和毛笔笔刷、随表面取色。换 `name` 再调一次就多一个线集，点名 `objects` 或 `materials` 的线集优先。`lookdev.pencil_render` 单独出线或存 SVG，`lookdev.pencil_zones` 换成多级平涂加排线的材质，`lookdev.pencil_paint` 把整张画面变成水彩或水粉（吉卜力式的背景用水粉，材质用 `pencil_zones` 的 `dabs` 一笔笔铺色、`ragged` 把树冠轮廓碎成叶片），`lookdev.pencil_remove` 去掉。
   - 每种线要不同的笔：先 `lookdev.pencil_pen` 做笔，再在线集的 `pens` 写 `外轮廓=粗笔,硬边=棕笔`；换材质的线色就再加一个写了 `materials` 的线集。
   - 要像 Pencil+ 那样把明暗切成几级：`lookdev.pencil_material`，`positions` 写每级起止（留空就是过渡），`colors` 写每级颜色；几个材质要一起改就写同一个 `position_group`、`color_group`。分通道出图再加 `lookdev.pencil_elements`。
   - 要赛璐璐的平涂：`lookdev.cel_paint`。软边、更多级影、贴图、窗格高光、手绘金属用 `lookdev.cel_surface`，没写的项会回到默认，要一次写全。
   - 要 80、90 年代或吉卜力的味道、胶片显色：先把材质做好，再用 `lookdev.material_post` 接在后面，哪种材质都行，`remove` 去掉。要颗粒、光晕、分层 EXR 再加 `lookdev.cel_stand` 和 `lookdev.cel_layers`。
   - 线要像笔刷盖出来的（点、排线、开槽、散点）：线集或笔的 `stamp`，间隔、拉长、转角、散开都能调；隐藏线要单独的笔就在 `pens` 写 `隐藏线=笔名`。
   - 要吉卜力式的手绘背景：`lookdev.painted_surface` 一类一类画（地面先画“草地”），再用 `lookdev.painted_meadow` 铺草花，最后 `lookdev.pencil_paint` 水粉收尾。先拉开明暗、保住 `edges` 的结构线，再谈笔痕；有参考图时先 `scene.match_camera` 对机位。
   - `lookdev.toon_balls`：渲染一张材质球对照图。调完参数先看球，再看角色；写 `objects` 就用这些物体上的材质。
5. `lookdev.toon_through`：只选眼睛、眼白、睫毛、眉毛。刘海贴图的透明通道画了透光区时会自动照它来（返回里的 `hair` 写着用了哪个物体），不想用就写 `hair=none`。没透出来就加大 `distance`，不该透的地方透了就减小。
6. `lookdev.toon_fur`：只给毛领、耳朵、尾巴，默认不加。
7. `lookdev.toon_face_sdf`：给脸烘焙阴影图（SDF），自动找眼睛、鼻子、嘴；灯转动时眼下三角光、鼻影、唇影和脸颊的明暗交界连续移动，左右对称，跟着头转。
   - `triangle`、`nose`、`lip` 是三处的大小，写 0 就去掉那一块；位置不准用 `triangle_move`、`nose_move`、`lip_move` 上下挪；`edge` 是额头和脸颊的交界弯多少，0 为直线。
   - 默认另建一层 UV，原有的 UV 不动。`uv=original` 烘焙到脸原有的 UV，给别的引擎用；原 UV 左右重叠时会报错。
   - 图片红通道是灯在 +X 侧，绿通道是另一侧，蓝通道是覆盖范围。`format=exr` 存 32 位浮点；`supersample` 是超采样，出 4K 成品时用 `resolution=4096`、`supersample=4`，较慢：阴影场画细 4 倍；`uv=original` 用 Cycles 烘焙，有显卡就用显卡，每个像素采 16 次，相当于从 16K 缩到 4K。
   - `remove=true` 去掉图和它的 UV 层，脸回到公式画的明暗。半边脸加镜像修改器时要先应用镜像。
   - `lookdev.toon_maps`：有现成的脸部阴影图（SDF）或反射图（MatCap）时贴上。脸部阴影图是一张灰度图，灯在 +X 侧时用原图，另一侧自动左右翻转；脸要有 UV，左右对称展开。
8. `lookdev.toon_metal`：一张贴图里又有布又有金时，从贴图上取金属的颜色填 `color`，接近的地方按金属渲染。皮肤也变亮了就减小 `range`，或者只选衣服。`pbr` 的金属底子暗，每盏灯各有一道反光，反光多锐利看材质节点上的 `Roughness`，强弱调 `Metal Shine`。
   - `lookdev.toon_film`：场景、道具、空镜要动画电影的画面时用这一个就够，先摆好相机再调用。没换过材质的物体会自动换上；`mood` 选 `sunset`（夕照）、`spring`（逆光）、`dream`（彩光）。它压深阴影、给投影加一条过渡色、给凸边加亮线、接缝加压线、表面加手绘色块和窗光倒影。光束、星芒、漏光、光点、远处的空气、分色、柔光这些叠加层默认关，先把物体本身看准，再开 `overlay=true`，或者只写要的那一项，例如 `beams=0.5`。光滑的塑料把 `wear` 写 0，石头和铸铁写高；雨后的地面和铸铁写 `wet`，会有映着天空的水洼；`sink` 让近处地面沉进冷色；这几项是整幅画面的，按物体分开要靠各自的材质；花瓣、树叶、窗帘写进 `thin` 才会透光。有自己的主光就写 `light=false`。`mood=remove` 全部拿掉。改了相机角度或分辨率要重新运行。
   - 用户给了一张参考图、要照着做时，按这个顺序，不要凭印象搭：
     1. `lookdev.picture_camera`：在图上量一个方盒子的 6、7 个角，或一个圆的一圈边，反推相机和物体的长宽高比例。用圆时 `across` 必填。`off` 是最远的点差几个像素，大于 5 先重新量点。
     2. `lookdev.picture_flatten`：把图上的一个平面摊成正上方看的样子，照着描轮廓、摆位置。石板、砖、花纹要逐块描，不要随机生成。在参考图上量好的点写进 `points`，返回的 `places` 就是建模用的 X、Y。
     3. 建模，用 `toon_film` 上画面，出一张图。
     4. `lookdev.picture_compare`：返回按严重程度排好的 `problems`，每条带位置和两边的数字，另存一张并排图。先改“轮廓只对上”，再补“细节不够”的地方，然后改颜色，最后改光斑大小、亮线和斑驳。改一处，渲一次，比一次。
     参考图上叠了漏光或字幕时，把那块写进 `ignore`（矩形，或一张白色表示不比的 .png），别照着它调材质。
   - `lookdev.toon_metal_kind`：换一种真实金属（金、银、铜、镀铬、拉丝钢、黑铁、旧青铜、烧蓝钛、金属漆），道具、场景里的物体也能用。`real` 为 1 是完全真实，角色身上想留一点画出来的感觉就写 0.3 到 0.6。
   - `lookdev.toon_pack`：用户有整套贴图（遮蔽图、高光法线、色带、配色表）时，写一份 **pack.json** 放进贴图文件夹，一次换好，格式见下面“材质包”。
   - `lookdev.toon_ramp`：明暗交界处的颜色和暗部配色。`pbr` 的皮肤、头发、布料已自带色带；有自己的色带图就填 `ramp`（左暗右亮），头发高光的色带填 `shine`，每种底色配一种暗部颜色的表填 `table`（横排方块，比如 1024×32）。`keep_hue` 让鲜艳的颜色在暗部保留自己的色相。
   - `lookdev.shade_table`：没有现成的配色表，或一张不够用时用它。`kind` 选 skin、cloth、hair、leather 直接生成，也可以在 `curves` 里自己写参数，或在 `tables` 里给条状图和 `.cube`。能叠多层，`along` 决定层由什么驱动，默认越背光越深；一个材质里有几种料子就写几个区，`across` 填 `attribute:属性名`。
   - `lookdev.toon_tool`：画花纹、贴花、磨损、水面。`kind` 选类，`mode` 选样式。`into` 写卡通材质的输入名就当蒙版叠上去，要同时写 `objects`，例如 `objects=外套`、`kind=curvature`、`into=Base Color`、`color=#FFF2D0` 提亮棱边，加 `output=Concave`、换深色就是缝里积灰；同一个输入再叠一次会换掉上次的，`objects=外套`、`into=Base Color`、`remove=true` 拿掉。曲率的 `Distance` 按模型大小调，EEVEE 里只算画面内看得见的面。色带和坐标变换不能当蒙版，放进材质后自己接线。
   - `lookdev.shader_nodes`：用户给了 GLSL 或 HLSL 源代码（文件或一段函数），把它变成节点组；写 `objects` 就直接做成材质。看返回的 `unconnected`，把空着的输入接上。`language` 不写时按文件后缀和用词判断；HLSL 代码片段看不出来时要写 `hlsl`。`textureLod(图, uv, 层级)` 要改成 `texture(图, uv)`，层级参数一起去掉，由 Blender 自己选。编译过的着色器读不了；数组、struct、条件编译不支持，报错会说第几行。
   - `lookdev.toon_shadows`：鼻子在脸上投出大块脏影时，对脸写 `self_shadow=0`，头发投在脸上的影子保留；但同一处若既被脸自己挡住、又被头发挡住，EEVEE 分不开，会一起变淡，Cycles 能分开。眼皮、刘海、领口边缘缺一道窄阴影时加 `near`。近处阴影只算画面里看得见的东西。
   - `lookdev.toon_light_group`：某盏灯只想照头发或衣服时用，`objects=all` 恢复成照所有物体。
9. `lookdev.toon_ambient`：让暗部跟随 World 的颜色，角色才像站在场景里；换了 World 或 HDRI 要重跑。朝上的面取天空的颜色，朝下的面取地面的颜色。
10. 有骨架时，脸、头发、眼睛的明暗会自动跟着头骨转；骨骼不叫 head 或 头 时用 `lookdev.toon_head` 指定。
11. `lookdev.toon_color`：要走 ACES 时设。`view` 选 `aces2` 或 `aces1`；`working=acescg` 把整个文件的计算换到 ACEScg；`output=aces` 出 ACES2065-1 的 EXR 给调色。赛璐璐要颜色和原画一样就用 `standard`，ACES 会压低饱和和亮部。
12. `lookdev.toon_post`：最后做。`tone` 是影调：`pbr` 用 1，压沉暗部、收住高光，材质的层次才显得出来；`cel` 要颜色和原画一样，就写 `tone=0`、`bloom=0`、`exposure=0`、`saturation=1`、`vignette=0`。
13. `lookdev.toon_quality`：出成片前用。`eevee` 是高画质实时渲染；`cycles` 用光线追踪算主光的影子和反射，边缘最干净，但卡通材质在 Cycles 里只算主光，补光、分组灯和近处阴影不起作用。出完用 `restore` 恢复设置。
14. 正面、四分之三、侧面、背面各出一张图，和原画并排看。

重跑 `toon_apply` 会把该部位的参数恢复成预设，手调过的物体不要再跑。

## 哪里不对调哪里
在材质的“MRelay NPR”节点上改：
- 阴影太多或太少：`Threshold`；边太硬：`Softness`；阴影颜色：`Shade Tint`。用了色带时 `Threshold` 也一样移动交界。
- 暗部太黑或太灰：`Shade Gain` 是暗部亮度的倍数；`Sky Shade` 让暗部上亮下暗，衣服和头发更有体积，脸上不要开；`Shade Light` 是暗部天光的颜色。背光时衣服整片发蓝发闷：调高 `Shade Form`，朝镜头的面保留固有色，转开的面才用阴影色；`pbr` 的布料默认 0.6，其他部位和 `cel` 是 0。
- 脸上有脏阴影：`Round` 调高；只是不要鼻梁投影：`Self Shadow` 调低；连刘海的投影也不要：`Cast Shadow` 调低。
- 天使环：`Hair Ring` 是强弱，`Ring Width` 是宽窄。
- 顺着发丝的双层高光：`Strand Shine` 是强弱，`Strand Width` 是宽窄；`Shine Shift`、`Second Shift` 是两道的上下位置，`Shine Color`、`Second Color` 是颜色，`Shine Fade` 让高光到头的侧面淡掉。
- 高光带里的细线：`Strand Lines` 是深浅，`Line Scale` 是疏密。
- 交界处的颜色太重：`Ramp Use` 调低。皮肤不够亮：`Lit Gain` 调高，不会过曝。
- 发丝纹理：`Strand Detail` 是强弱，`Strand Scale` 是疏密，高光会跟着散开。
- 眼睛：`Eye Shade` 是上方眼皮的暗部，`Eye Glow` 是下方的亮光；角膜层 `Clear` 为 1 时只加反光，不盖住虹膜。
- 皮肤明暗交界的红晕：`Scatter` 是宽度，`Edge Glow` 是交界线上的强弱。
- 镭射、珠光：`Iridescence` 是强弱，`Iridescence Scale` 是变色快慢。
- 丝袜、绒面：`Sheen` 让边缘偏向 `Sheen Color`。
- 棱边提亮：`Edge Light`，范围跟 `Contact Distance`。
- 某盏灯只照某些物体：用 Blender 灯光属性里的灯光链接，卡通材质照样生效。
- 二级阴影：`Deep Shade` 是深浅，`Deep Step` 是离明暗分界多远。
- 真实金属：`Metal Real` 是真实程度；`Metal Edge` 是掠射角的颜色，`Metal Wide` 是锐高光底下那层宽高光，`Metal Grain` 把高光沿纹理拉长，`Metal Brushed` 是拉丝，`Metal Flakes` 和 `Metal Coat` 是金属漆的碎片和清漆，`Metal Worn` 是旧化，`Metal Film` 是烧蓝的色膜（纳米，80 到 300），`Metal Scale` 是这些纹理的疏密。`Metal Studio` 是自带的影棚反光，场景里有 HDRI 或很多灯时调低。
- 金属：`Metal`、`Specular`；`Reflection` 反射真实环境和灯，`Roughness` 是模糊程度，布料、漆皮也能用。
- 边缘光：`Rim` 是强弱；`Rim Reach` 是宽度（米），各处等宽，设 0 改回按角度（`Rim Width`）。
- 缝隙、贴合处的暗部：`Contact`，范围是 `Contact Distance`。
- 手绘感：`Wobble` 让明暗边缘起伏；`Hatch` 在暗部画排线，`Hatch Scale` 是疏密。

- `pbr` 整体太亮或太暗：`Lit Gain` 是亮部提亮的倍数。换材质时按贴图画得多亮自动定，贴图越亮提得越少。
- 发丝走向：`Strand UV` 为 1 时顺着 UV 的竖向，-1 为反向，0 为顺着头往下。换材质时按 UV 自动判断。

## 材质包
一个文件夹：贴图加一份 **pack.json**。贴图的尺寸、位深不限，PNG、EXR 都行，不绑定某个游戏的规范。

```json
{
  "format": "mrelay-toon-pack", "version": 1,
  "materials": [
    {
      "match": "*hair*", "part": "hair",
      "maps": {"base": "hair.png", "shine_normal": "hair_n.png:ba", "occlusion": "mask.png:b", "shine_mask": "mask.png:g",
               "lines": "lines.png:r", "ramp": "ramp.png"},
      "tile": {"lines": [7, 1]},
      "linear": ["ramp"],
      "values": {"Lit Gain": 2.2, "Shine Color": "#C8D8FF"}
    }
  ]
}
```
- `match` 对原材质名或物体名，`*` 为任意；`part` 是部位。两个至少写一个，取第一条对得上的。
- `文件:通道`：遮罩写一个通道（`mask.png:b`），前面加 `-` 为反转（`mask.png:-g`）；法线写两个通道（`n.png:rg`），整张法线图不写。
- `maps` 的用途：
  - 颜色 `base`、`emission`；法线 `normal`，高光单独用的 `shine_normal`
  - 遮罩 `metal`、`roughness`、`smoothness`、`occlusion`、`alpha`；头发的 `shine_mask`（哪里有高光）、`strand_uv`（1 顺着 UV，0 顺着头）、`lines`（细线图，亮处是线）
  - 色带 `ramp`、`shine_ramp`，暗部配色表 `table`，反射图 `matcap`
  - 脸部阴影图 `face_map`（两个通道取平均），`face_mask` 是它在哪里生效（1 生效）
- `linear` 列出按数值读、不做 sRGB 转换的色带。`values` 可写材质节点上的任何参数，颜色写 #RRGGBB。
- 先运行 `toon_apply`，再换材质包；重跑 `toon_apply` 会恢复预设参数，要再换一次包。

## 存起来给别的项目用
调满意之后用 `lookdev.toon_store` 存进用户的 Blender 资产库（偏好设置 > 文件路径 > 资产库），别的 .blend 用 `lookdev.toon_take` 取，也能从资产浏览器直接拖。每个资产一个文件，在库里的 `MRelay/` 下，贴图已打包，带缩略图。

- `kind`：`material` 是选中物体上的卡通材质，每个存一份，按部位分类；`object` 是选中的物体，骨架和材质一起；`balls` 是一排光照球，放进场景看灯光打在各部位上的样子；`lights` 是整套布光，含灯、World、色彩管理和后处理。
- 重名默认停下，不覆盖。先告诉用户，由用户选换名字、`conflict=rename` 加编号另存，或 `conflict=replace` 替换（旧的留成 `.blend1`）。不要自己选 `replace`。
- 取材质：`asset` 可以用逗号写几个，各去各的部位，对不上的材质槽不动；`part=all` 才不管部位全换。模型有自己的底色贴图时默认保留，只换质感，要连贴图一起换写 `textures=asset`。头的中心、眼睛高度会按新模型重算；模型还没有描边时，按它的大小加上存的描边，已有的描边不动。
- 从资产浏览器直接拖的材质会跟着这个场景的主光走，但不会按新模型重算；脸、头发、眼睛要用 `toon_take`。
- 取布光：选中或写明被照的角色，灯的距离、大小和亮度按它的个头换算。上次取的灯会被换掉，场景里原有的灯不动，返回的 `others` 是其中渲染时还亮着的，问用户要不要关。例外是卡通主光：存的布光带主光时，场景已有的主光会改成存的方向、颜色和强度，取之前先告诉用户；之后换成不带主光的布光才会恢复。
- 场景没有卡通主光时，用存的时候那盏。眼睛透刘海、毛发、灯光分组、烘焙的脸部阴影图（`toon_face_sdf`）不跟着单个材质走，取完再跑对应的操作；环境不同就重跑 `toon_ambient`。
- 透光（`light_through`）、全息（`hologram`）、前沿（`front`）跟着场景里的灯、窗口或控制器走时，存单个材质和光照球都不带它们，原材质不变。存和取的返回消息会写明是哪几种，告诉用户，要的话在新场景里重新加。
- 链接来的数据、丢了文件的贴图、视频和缓存存不进去，按提示先处理。

## 带去别的软件
`lookdev.toon_export` 写出一个文件夹：
- **look.mtlx**：MaterialX 1.39。卡通着色是用标准节点拼成的 `mrelay_toon`，每个材质另有一份 `_pbr`（OpenPBR）给自己算光照的渲染器用。
- **look.json**：描边、透刘海、毛发、主光、背景、后处理，以及坐标约定（右手、Z 向上、米）和颜色空间。
- **preview.html**：浏览器直接打开，看每个材质的球，拖动可转主光。
- **toon.glsl**、**toon.ush**：同一套公式的网页版（WebGL 2）和虚幻版（HLSL，放进 Custom 节点，材质设为 Unlit）。坐标怎么换写在文件开头。
- **view.cube**：Blender 当前的画面显示（含 ACES 和曝光），65 格，输入为 ACEScct。
- `textures/`：用到的贴图。

三个软件要看起来一样，得同时满足：用同一套公式、同一套颜色空间、同一张 **view.cube**。虚幻默认的色调映射和 Blender 的 ACES 不同，要关掉它，在后处理材质里用 `mrelay_view_point` 查 **view.cube**；显示是 sRGB、视图是 Standard、Look 为 None、曝光 0、伽马 1，五项都满足时可以直接用 `mrelay_standard`，更准；改过任何一项都要查 **view.cube**。

对方软件要自己给 `shadow`（0 为阴影里，1 为照亮）、`light_direction` 、`fill_light`（其他灯照到表面的总和）、`occlusion`（1 为没有遮挡）、`rim_line`（等宽边光的遮罩）和 `ridge`（棱边遮罩），并自己做描边和毛发。天使环的锯齿用的是 MaterialX 自带噪声，边缘形状和 Blender 略有不同。

返回的 `not_exported` 列出没有带出的输入。底色、法线、金属度、粗糙度可以先烘焙成贴图再导出；自发光（`Emission`）和透明（`Alpha`）接了节点就带不出去，烘焙也没用，要在对方软件里重接。

返回的 `split` 列出用了多个材质的物体。MaterialX 里按“/物体/材质”指定，对方软件的模型要有同名的面组，没有就手动指定；Blender 里用 look.json 还原不受影响。

`lookdev.toon_import`（`file` 指向 **look.json**）按物体名在 Blender 里还原。

上面这些只在 Blender 里有的效果（色带、阴影配色、高光带细线、发丝纹理、眼睛深度、红晕、镭射、环境色、按颜色认金属）存在 **look.json** 里，在 Blender 里能还原，不进 MaterialX。

材质包里的遮罩（`lines`、遮蔽、高光蒙版、高光法线等）`toon_import` 不还原，还原后再跑一次 `lookdev.toon_pack`。

## 边界
- EEVEE 才有完整的卡通明暗。Cycles 只算主光；补光、分组灯和近处阴影不起作用。
- 每盏灯各有自己的明暗分界、投影和高光。主光决定亮部颜色，其他灯主要照亮暗部，用 `Fill` 调强弱，0 为不受影响。
- 受光面朝上更亮、朝下更暗，强弱是 `Sky Light`：`pbr` 的头发 0.6，布料 0.4，脸和皮肤 0；`cel` 全部是 0。布料上的扣子默认深底亮边，要亮就用 `lookdev.toon_metal_kind`。
- 眉毛、睫毛、眼睛的背面不画；整片朝后的网格不受影响。脸部阴影图是照左边还是右边的灯画的，程序自己认。
- 旧版做的卡通材质重跑一次 `toon_apply` 就换成新的着色。
- `toon_lines` 只画网格，默认跳过眼睛和眉毛。
- 曲线和文字能换材质；描边、透刘海、毛发要先转成网格。
- 之后再加的修改器（骨骼、细分）会自动排在描边前面。
- `lookdev.toon_remove` 随时换回原材质；不写物体名时连主光、背景、后处理一起还原。
