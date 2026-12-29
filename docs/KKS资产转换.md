# KKS 资产转到 Blender

查证日期 2026-12-29。写的是路线、缺的文件和着色能力缺口。转换代码还没写，要先拿到真实文件。

## 帖子是什么
[free KKS scene](https://www.patreon.com/HongShanSoftware/posts/free-kks-scene-178968830) 没能打开：Claude 的浏览器不能访问 patreon.com。
内容是从 [TalosShader](https://github.com/nekochan1122/TalosShader_koikatsu)（nekochan1122）的说明推出来的，它直接链接了这个帖子：

- “可选场景 MOD：总桩办公室与雪祀木屋”，免费下载。
- 两个场景包自包含，不用另装场景着色器。
- 同作者的角色着色器另外发布：主包 `Talos_EndFieldStudio_v2.0.0.zip`（5,485,087 字节，GitHub Release），贴图包约 840 MB（Google Drive）。

帖子的文件名、大小、条款和署名要求都还没看到。TalosShader 自己的声明是“仅供学习使用”，仓库没有许可证文件，所以它的代码、着色器和贴图都不进本仓库。

## 三条路线

| 资产 | 文件 | 怎么读 | 要不要游戏 |
|---|---|---|---|
| 场景、道具模组 | `.zipmod`（就是 zip）里的 `manifest.xml` 和 `abdata/**/*.unity3d` | UnityPy 直接读网格、层级、材质参数、贴图、灯 | 自包含的包不要；引用了游戏公共资源的包要游戏的 `abdata` |
| 角色卡 | 带数据的 PNG。卡里只有编号、颜色和滑杆，没有网格 | 游戏里装 KKBP 导出器，得到一个文件夹（`.glb`、`materials.json`、贴图） | 要，还要卡片用到的所有模组 |
| 工作室场景卡 | 带数据的 PNG。只记录摆放和引用 | KK2Blender 在 CharaStudio 里导出 | 要，还要引用的全部模组 |

帖子若如说明所写是场景包，走第一条，不需要安装游戏。

## 现成工具

| 工具 | 许可 | 用法 |
|---|---|---|
| [UnityPy](https://github.com/K0lb3/UnityPy) 1.25.4 | MIT | 读 `.unity3d`，有 Python 3.13 的 Windows 包 |
| [kkbp-maps](https://github.com/kkbp-dev/kkbp-maps) | MIT | 从游戏目录建地图资产库，支持 KK 和 KKS。读模组里的地图还在它的计划里（第 9 阶段），不能直接用；坐标换算和材质读法可参考 |
| [kkbp](https://github.com/kkbp-dev/kkbp) | MIT | 角色导出器和导入器，支持 KKS 和 Blender 5.2 以上。旧地址 FlailingFog/KK-Blender-Porter-Pack 已失效 |
| [KK2Blender](https://github.com/Juwan-Hwang/KK2Blender) | MIT | 工作室场景导出。说明里写着还没在游戏里跑过 |
| [KKShadersPlus](https://github.com/xukmi/KKShadersPlus) | MIT | KK 着色器的可读源码 |
| [KoikatuCharaLoader](https://github.com/great-majority/KoikatuCharaLoader) | GitHub 没识别出许可 | 读卡片数据。确认许可前只参考，不引入 |

## 要做的转换
两步分开，中间留一个文件夹，换了材质可以只重跑第二步。

1. 拆包（普通 Python）：解开 `.zipmod`，用 UnityPy 读网格、层级、骨骼、权重、UV、材质参数和贴图，坐标换到 Blender（右手、Z 向上、米），写出网格、贴图、`scene.json` 和 `pack.json`。
2. 进 Blender 5.3：建物体和层级，先 `lookdev.toon_apply`，再 `lookdev.toon_pack`。

要留意的地方：
- Unity 是左手坐标，镜像后三角面的顺序也要反过来。
- 法线图可能压成 DXT5nm，X 存在 alpha 里，要先还原。
- 编译过的着色器读不出源码，能读到的是着色器名、参数和贴图槽。
- 引用了包外资源时，报出缺哪个文件，不能悄悄留空。

### 参数对应（KKBP 导出的角色）
| KK 的槽 | `pack.json` |
|---|---|
| `_MainTex`（取 KKBP 的 `light` 版） | `base` |
| `_NormalMap` | `normal` |
| `_AlphaMask` | `alpha`，通道要按着色器定 |
| `_LineMask`、`_DetailMask` | 没有直接对应，通道含义要看着色器后再接 |
| `_ColorMask`、`_overtex*` | 不接，KKBP 的 `light` 版已经合成进去 |

场景包的参数表要看到它的着色器名和参数名后再补。

## 着色能力缺口
Talos 一侧来自 KK2Blender 的 [endfield-look.md](https://github.com/Juwan-Hwang/KK2Blender/blob/HEAD/docs/endfield-look.md)，它分析的是预览版 v0.1.8，不是 v2.0.0。我们一侧对照了 `ccf2d0b` 的 `toon_nodes.py` 和 `toon_ops.py`。公式按说明重写，不抄代码。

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

已经有的不列：明暗色带、阴影配色表、脸部阴影图、头发两道高光、眼睛透刘海、毛发壳层、描边、缝隙阴影、自阴影。清漆、视差、丝袜和花式菲涅尔在它的游戏材质里默认关着，也不列。

## 现在缺什么
1. 帖子的附件，由用户登录 Patreon 后下载，放进 `D:/projects/MRelay/.tmp/kks-scene/dl/`。
2. 帖子正文里的使用条款和署名要求，截图或复制文字。
3. 帖子的预览图，用来做并排对比。
4. 同意安装 UnityPy：PyPI 的 `unitypy-1.25.4-cp313-cp313-win_amd64.whl`，438,393 字节，另有 Pillow、lz4、texture2ddecoder 等依赖。

要转角色时另外需要：装好 HF Patch 的 KKS，以及卡片用到的模组。这台机器的 C、D、E 盘五层目录以内没找到游戏。
