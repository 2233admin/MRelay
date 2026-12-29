# KKS 资产转到 Blender

`.zipmod` 场景包可以转成带 MRelay 卡通材质的 `.blend`，不需要装游戏。已跑通两个包：

| 包 | 物体 | 材质 | 灯 |
|---|---|---|---|
| 总桩办公室 `EndField.Map.Dg005Office` v1.3.0 | 1239 | 189 | 14 |
| 雪祀木屋 `EndField.Map.Map02Woodhouse` v1.1.0 | 328 | 56 | 20 |

## 怎么用
两步，中间是一个文件夹。换材质、调参数只要重跑第二步。

```bash
# 1. 拆包：普通 Python，装 unitypy、numpy、pillow。约 40 秒
python tools/unity_unpack.py 办公室.zipmod 输出文件夹 --mood scene_dg005.json:hall

# 2. 搭建：Blender 5.3。约 15 秒，每张图另加几秒
blender -b --python tools/unity_build.py -- 输出文件夹 --save 办公室.blend --shot hall 26,-2,5 0,0,5
```

- `--mood` 可省。它是 Talos 主包 zip 里的场景数值。办公室写 `scene_dg005.json:hall`，不给就用默认的天光；木屋写 `scene_woodhouse.json`，里面记着吊灯不投影。
- `--look plain` 出一版原理化材质：同样的贴图、灯和烘焙光，用来和卡通版并排比。
- `--shot 名字 相机 目标` 可以写多次，图存到 `输出文件夹/shots`，已套用场景自带的调色表。在视口里看到的是没调色的颜色。
- 换成自己的图：改输出文件夹里的 `pack.json` 和贴图，重跑第二步。
- `.blend` 里的贴图是链接，不要单独挪走 `textures`。

### 拿去别的文件里用
第二步换成 `--library`，得到的是资产库，不是场景：

```bash
blender -b --python tools/unity_build.py -- 输出文件夹 --library 资产库/办公室.blend
```

- 每种实体材质、每个不同的零件和特效都标成资产，带缩略图，分“材质、零件、特效”三个目录。几个场景放进同一个文件夹，共用一份目录表。
- 贴图打包在文件里，可以整个挪走。
- 不带原场景的灯和烘焙光。暗部换回卡通材质的默认值，拖进新文件后跑一次 `lookdev.toon_light` 就有主光。
- 材质用模型自己当前的 UV，可以给任何展好 UV 的模型。特效靠自己网格的顶点色和 UV，所以连网格一起拖。
- 在场景坐标里建模的零件，原点会移回模型中心。
- 用法：Blender 偏好设置 → 文件路径 → 资产库，添加这个文件夹；之后在资产浏览器里拖。

办公室得到 50 个材质、229 个零件和特效；木屋 55 个材质、101 个零件。

别人的模型、贴图和拆出来的文件只放在 `.tmp` 下，不进仓库。Talos 的声明是“仅供学习使用”，包里写着素材取自游戏数据。Patreon 帖子的条款还没看到，对外使用前要先确认。

## 转了什么

| 内容 | 怎么转 |
|---|---|
| 网格、摆放 | 位置、法线、两套 UV、顶点色、多材质槽、共用网格都保留。坐标 `(x, y, z)` 变 `(−x, −z, y)`，三角面反序 |
| 不透明材质 | `lookdev.toon_apply`（布料、pbr）加 `lookdev.toon_pack`。金属用卡通核心里的真实金属（`Metal Real` 为 1），关掉宽高光和影棚灯 |
| 玻璃 | 原理化材质，透明度取底色贴图的 alpha。没做折射 |
| 特效（光柱、全息、光树） | 按原着色器公式接节点：遮罩、叠加、溶解、菲涅尔、近处淡出、极坐标和屏幕坐标取图。停在第 0 秒 |
| 灯 | 场景没有 Unity 灯，灯写在一张 16×14 的数值图里。转成点光和聚光，灯管用 3 个点光串起来；每盏灯的影响范围盒用灯光链接实现。Blender 只分得清 64 种“哪些灯照我”，超出会随机丢灯；工具会合并照不到的灯，木屋的 80 种并完没有误差，有误差时会报出来 |
| 烘焙光 | 三张立体图（一阶球谐，86×57×56）接成节点组 `MRelay Baked Light`，按位置和法线取光，作为暗部 |
| 天空 | 天光、云、远山合成一张全景图。木屋的天空是一个贴图大球，换算成同样的全景图；原图只有 1024×512，远山有马赛克 |
| 调色 | 1024×32 的表，出图时套用。表按 sRGB 存，要先解码成线性 |

没有转，工具会报出来的：带骨骼的网格只转静止形状；引用包外的资源会列出文件名。办公室包里有 4 个这样的物体，是装着色器的占位方块，不影响画面。

没有转，也还没做的：体积雾、反射探针（用 Blender 的光线追踪代替）、烘焙的灯光可见度（用实时阴影代替）、视差发光、贴图动画、51 个材质的扰动、8 个材质的高度裁切。

### 参数对应：EndField/SceneLit

| 原参数 | 我们 |
|---|---|
| `_BaseColorMap` × `_BaseColor` × `_BaseColorBrighterScale`，再按 `_BaseColorTintCover` 盖色 | `base`，拆包时算进图里 |
| `_NrmMap` 的 RG，乘 `_NormalScale` | `normal` |
| 粗糙度：`_BaseTextureMapCount` ≥ 1 取 `_NrmMap` 的 B，等于 0 取 `_MROMap` 的 G，再映射到 `_RoughnessMin..Max` | `roughness` |
| 遮蔽：`_NrmMap` 的 A 或 `_MROMap` 的 B，按 `_OcclusionStrength` | `occlusion` |
| 金属度：1 时取底色 alpha，2 时取 `_Metallic`，0 时取 `_MROMap` 的 R | `metal` |
| `_EmissiveMap` 或 `_EmissiveMaskChannel` 指的通道，乘 `_EmissiveColor` 和 `_EmissionScale` | `emission`。超过白色的倍数存在 `scene.json`，搭建时乘回去 |
| `_EnableAlphaTest`、`_AlphaClipThreshold` | `alpha` |

### 参数对应：Unity Standard
读 `_MainTex`、`_BumpMap`、`_MetallicGlossMap`、`_OcclusionMap`、`_EmissionMap` 和对应数值。只有单元测试，还没用真实的包验证。

### 参数对应：KKBP 导出的角色
角色还没转过，这是计划。

| KK 的槽 | `pack.json` |
|---|---|
| `_MainTex`（取 KKBP 的 `light` 版） | `base` |
| `_NormalMap` | `normal` |
| `_AlphaMask` | `alpha`，通道要按着色器定 |
| `_LineMask`、`_DetailMask` | 没有直接对应，通道含义要看着色器后再接 |
| `_ColorMask`、`_overtex*` | 不接，KKBP 的 `light` 版已经合成进去 |


## 三条路线

| 资产 | 文件 | 怎么读 | 要不要游戏 |
|---|---|---|---|
| 场景、道具模组 | `.zipmod` 里的 `.unity3d` | 本文的两个工具 | 自包含的包不要；引用了游戏公共资源的包要 |
| 角色卡 | 带数据的 PNG，只有编号、颜色和滑杆，没有网格 | 游戏里装 KKBP 导出器 | 要，还要卡片用到的所有模组 |
| 工作室场景卡 | 带数据的 PNG，只记录摆放和引用 | KK2Blender 在 CharaStudio 里导出 | 要，还要引用的全部模组 |

## 着色能力缺口：场景
来自办公室包的着色器和这次的并排图，对照的是 `d294ffd`。第 1、3 条这次用现有参数绕过了，绕法在 `unity_unpack.py` 的 `BAKED` 和 `unity_build.py` 的 `dress`。

| 顺序 | 能力 | 效果和原理 | 我们现在 | 建议接入 |
|---|---|---|---|---|
| 1 | 没有主光的场景 | 室内只有十几盏灯，没有太阳。每盏灯按真实强度相加 | 核心按“一盏主光加补光”设计。`toon_apply` 会自己加太阳和灰背景；次级灯在朝主光的面上只留两成 | `toon_apply` 加 `light="keep"`，不加主光也不换背景；`_each_light` 在没有主光时把 `room` 当 1 |
| 2 | 金属接次级灯（已补） | 金属只有高光和反射，没有漫反射 | 核心版本 10 有真实金属：`Metal Real`、`lookdev.toon_metal_kind` | 不用再做 |
| 3 | 暗部取自外部光照 | 暗部跟着位置变：离窗近的墙偏蓝，角落暗。取烘焙光乘底色，再乘遮蔽 | 暗部是 `Shade Tint` 一个颜色，没灯也亮 | 核心加颜色输入 `Ambient`，代替 `_floor`；默认沿用现在的暗部 |
| 4 | 场景的部位 | 大平面不需要边缘光、缝隙阴影和描边，反射要满 | 部位只有人物的七种，接触阴影的距离按整个场景高度算，办公室里得到 9.8 米 | `toon.py` 加部位 `scene`；距离改用固定的米数 |
| 5 | 清楚的高光 | 光滑地面上有灯的拉长倒影。GGX，`0.5 / (可见项)`，封顶 2048 | 只有金属有灯的反光；地面这类光滑的非金属只靠环境反射，比参照平 | 和下面第 2 条角色缺口一起做 |
| 6 | 视差发光 | 地面纹路像埋在玻璃下。沿视线在高度图里走几步再取发光图 | 没有 | 单独的节点组，接在贴图的 UV 前 |
| 7 | 高度雾和体积雾 | 远处和低处泛青。沿视线查立体雾图，加指数高度雾 | 没有 | 世界的体积，或合成器用深度算；不进材质核心 |
| 8 | 玻璃折射 | 展柜和窗有轻微错位。按法线偏移背后的画面，再乘 `_RefractTint` | 我们的玻璃只有透明 | 单独的场景玻璃材质 |

## 着色能力缺口：角色
Talos 一侧来自 KK2Blender 的 [endfield-look.md](https://github.com/Juwan-Hwang/KK2Blender/blob/HEAD/docs/endfield-look.md)，它分析的是预览版 v0.1.8，不是 v2.0.0。我们一侧对照的是 `ccf2d0b`；之后加的 `Metal Shine`、按灯分组和近处阴影没有重新核对，第 2、7 条可能已部分解决。公式按说明重写，不抄代码。

| 顺序 | 能力 | 效果和原理 | 我们现在 | 建议接入 |
|---|---|---|---|---|
| 1 | 主光跟相机 | 转镜头时脸和身体的明暗保持好看的角度。水平角是相机朝向加偏移，仰角取“最低值”和相机俯仰里较大的 | 主光固定，要手转 | `lookdev.toon_light` 加 `follow`，给灯加驱动；材质不改 |
| 2 | 金属和布料的高光色带 | 高光有分层的颜色。算出 GGX 高光后查一张图：横向是高光强弱，纵向是粗糙度 ×（1 − 金属度） | `Shine Ramp` 只给头发；`Specular` 是单色硬边 | `_each_light` 的 `gloss` 旁边加一路 |
| 3 | 眼睛反射图 | 眼里有固定的亮斑。按视角法线查图，加在虹膜上 | `Matcap` 只作用于金属，眼睛用不上 | `core_group` 加一路发光，由 `Matcap` 供图 |
| 4 | 成片调色表 | 全部材质统一到一个色调。颜色乘曝光、转 LogC，再查 1024×32 的表 | `toon_post` 只有泛光、曝光、饱和度、暗角 | `post_group` 末端；没查到合成器有现成的查表节点，要先试 |
| 5 | 皮肤单独的主光色和环境色 | 冷光场景里皮肤仍然有血色。皮肤用自己的一组光色 | 所有部位共用主光颜色，亮部只有 `Lit Gain` 一个倍数 | 核心加 `Light Tint` 颜色，默认白 |
| 6 | 有方向的补光 | 暗部不是一片平。按表面朝向补光方向的程度抬亮：`sat(dot(n, fill) + 偏移) × 强度 + 基数` | `World Color` 对整个暗部是一个颜色 | `_surface` 里 `World Tint` 之后 |
| 7 | 灯的分工 | 一盏灯只给高光、只给边缘光，或只当雾光，可以单独补眼神光或轮廓 | 每盏灯都同时给明暗、高光和边光 | `_each_light` 里按灯分类；读取方式要先试 |
| 8 | 脸部遮罩的另外两个通道 | 侧面看脸时边缘偏肤色红。一个通道管染色，一个管强弱 | `face_mask` 只控制阴影图在哪生效；`Sheen` 能近似，但没有遮罩 | 材质包加 `sheen` 用途，接到已有的 `Sheen` |
| 9 | 亮部饱和度 | 亮处不发白。亮度超过 0.5 后，饱和度乘 `1 + (亮度 − 0.5)²`，差值封顶 0.5 | 没有 | `BAND` 之后，默认关 |
| 10 | 头和身体的肤色匹配 | 换头后脖子没有色差。统计两张贴图的肤色，给身体乘一个修正 | 没有 | 单独的操作，改 `Base Color`，不动核心 |

已经有的不列：明暗色带、阴影配色表、脸部阴影图、头发两道高光、眼睛透刘海、毛发壳层、描边、缝隙阴影、自阴影。清漆、丝袜和花式菲涅尔在它的角色材质里默认关着，也不列。第 4 条的公式已在 `unity_build.py` 的 `grade` 里写出来并有测试，可以直接搬。

## 现成工具和参考

| 工具 | 许可 | 用法 |
|---|---|---|
| [UnityPy](https://github.com/K0lb3/UnityPy) 1.25.4 | MIT | 读 `.unity3d`，有 Python 3.13 的 Windows 包 |
| [kkbp-maps](https://github.com/kkbp-dev/kkbp-maps) | MIT | 从游戏目录建地图资产库，支持 KK 和 KKS。读模组里的地图还在它的计划里（第 9 阶段），不能直接用；坐标换算和材质读法可参考 |
| [kkbp](https://github.com/kkbp-dev/kkbp) | MIT | 角色导出器和导入器，支持 KKS 和 Blender 5.2 以上。旧地址 FlailingFog/KK-Blender-Porter-Pack 已失效 |
| [KK2Blender](https://github.com/Juwan-Hwang/KK2Blender) | MIT | 工作室场景导出。说明里写着还没在游戏里跑过 |
| [KKShadersPlus](https://github.com/xukmi/KKShadersPlus) | MIT | KK 着色器的可读源码 |
| [KoikatuCharaLoader](https://github.com/great-majority/KoikatuCharaLoader) | GitHub 没识别出许可 | 读卡片数据。确认许可前只参考，不引入 |

| [TalosShader](https://github.com/nekochan1122/TalosShader_koikatsu)（nekochan1122） | GitHub 没识别出许可 | 通道含义、灯光表和特效公式是对照它的场景包读出来的。代码自己写，不收它的文件 |

## 还缺什么
1. 帖子的预览图。现在的并排图是和“按原公式搭的原理化版本”比，不是和游戏画面比。
2. 帖子的使用条款和署名要求。
3. 转角色要装好 HF Patch 的 KKS 和卡片用到的模组。这台机器的 C、D、E 盘五层目录以内没找到游戏。
