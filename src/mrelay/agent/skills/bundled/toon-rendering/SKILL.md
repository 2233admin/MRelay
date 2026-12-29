---
name: toon-rendering
description: "给角色做日式三渲二：按部位换卡通材质、描边、主光与自阴影、眼睛透刘海、短毛、整帧后处理，并导出 MaterialX 供其他软件使用。用户要赛璐璐、三渲二、NPR、卡通渲染、二次元上色、描边，或要把材质带去别的引擎时使用。"
license: GPL-3.0-only
metadata:
  display_name: "卡通渲染"
---

# 卡通渲染

线条和排线的分类参考 PSOFT Pencil+，逐灯着色的思路参考 [Goo Engine](https://github.com/dillongoostudios/goo-engine)，都用原版 Blender 自带的节点实现。早期效果清单参考 [TalosShader](https://github.com/nekochan1122/TalosShader_koikatsu)（nekochan1122，Koikatsu Sunshine 用），供研究学习。节点和参数是 MRelay 自己写的，不含它的着色器、贴图和游戏素材。

## 顺序
1. 结构先确认。上色不能补救形状。
2. `lookdev.toon_apply`（`objects`）：按物体名和材质名认部位，保留原来的底色、贴图、法线和透明。看返回的 `parts` 和 `guessed`，认错的用 `part` 单独重跑。
   - 风格 `style`：`cel` 是赛璐璐，硬边分色；`pbr` 是 NPR+PBR（《明日方舟：终末地》一类），过渡柔和，沿用原材质的金属度、粗糙度和它们的贴图，反射真实环境。用户没说就先问要哪一套，整个角色用同一套。
   - 部位：`skin`、`face`、`hair`、`cloth`、`metal`、`eye`、`brow`。
   - 眼睛、眉毛要是单独的物体，它们不描边。
3. `lookdev.toon_light`：角色正面朝 -Y。主光放斜前上方；`from_light` 可照抄已有的灯。之后直接转这盏灯，材质会跟着变。
4. `lookdev.toon_outline`：调描边，不动材质参数。整个角色选中也可以，眼睛和眉毛会自动跳过。
   - `width` 是占角色总高的千分比；`taper` 让发梢、指尖收细；`light` 让受光面细、背光面粗；`distance` 让镜头拉远拉近时画面上的粗细不变（角色特写和全身来回切时开到 1）。
   - `paint=true` 建顶点组“描边粗细”，用户在权重绘制里画：1 全宽，0 没有线。嘴角、鼻底、关节这些要断线的地方用它。
   - 出成片用 `lookdev.toon_lines` 代替描边壳：外轮廓、内轮廓、结构线各一支笔，两端有笔压；`hidden=true` 画隐藏线，`wobble` 手抖，`overshoot` 出头。它按相机算，先摆好相机；每帧重算，预览动画时用描边壳更快。
   - `lookdev.toon_balls`：渲染一张材质球对照图。调完参数先看球，再看角色；写 `objects` 就用这些物体上的材质。
5. `lookdev.toon_through`：只选眼睛、眼白、睫毛、眉毛。没透出来就加大 `distance`，不该透的地方透了就减小。
6. `lookdev.toon_fur`：只给毛领、耳朵、尾巴，默认不加。
7. `lookdev.toon_post`：最后做。
8. 正面、四分之三、侧面、背面各出一张图，和原画并排看。

重跑 `toon_apply` 会把该部位的参数恢复成预设，手调过的物体不要再跑。

## 哪里不对调哪里
在材质的“MRelay NPR”节点上改：
- 阴影太多或太少：`Threshold`；边太硬：`Softness`；阴影颜色：`Shade Tint`。
- 脸上有脏阴影：`Round` 调高；鼻梁或刘海投影不要：`Cast Shadow` 调低。
- 天使环：`Hair Ring` 是强弱，`Ring Width` 是宽窄。
- 二级阴影：`Deep Shade` 是深浅，`Deep Step` 是离明暗分界多远。
- 金属：`Metal`、`Specular`；`Reflection` 反射真实环境和灯，`Roughness` 是模糊程度，布料、漆皮也能用。
- 边缘光：`Rim` 是强弱；`Rim Reach` 是宽度（米），各处等宽，设 0 改回按角度（`Rim Width`）。
- 缝隙、贴合处的暗部：`Contact`，范围是 `Contact Distance`。
- 手绘感：`Wobble` 让明暗边缘起伏；`Hatch` 在暗部画排线，`Hatch Scale` 是疏密。

## 带去别的软件
`lookdev.toon_export` 写出一个文件夹：
- **look.mtlx**：MaterialX 1.39。卡通着色是用标准节点拼成的 `mrelay_toon`，每个材质另有一份 `_pbr`（OpenPBR）给自己算光照的渲染器用。
- **look.json**：描边、透刘海、毛发、主光、背景、后处理，以及坐标约定（右手、Z 向上、米、线性 Rec.709）。
- `textures/`：用到的贴图。

对方软件要自己给 `shadow`（0 为阴影里，1 为照亮）、`light_direction` 、`fill_light`（其他灯照到表面的总和）、`occlusion`（1 为没有遮挡）和 `rim_line`（等宽边光的遮罩），并自己做描边和毛发。天使环的锯齿用的是 MaterialX 自带噪声，边缘形状和 Blender 略有不同。

返回的 `not_exported` 列出没有带出的输入。底色、法线、金属度、粗糙度可以先烘焙成贴图再导出；自发光（`Emission`）和透明（`Alpha`）接了节点就带不出去，烘焙也没用，要在对方软件里重接。

返回的 `split` 列出用了多个材质的物体。MaterialX 里按“/物体/材质”指定，对方软件的模型要有同名的面组，没有就手动指定；Blender 里用 look.json 还原不受影响。

`lookdev.toon_import`（`file` 指向 **look.json**）按物体名在 Blender 里还原。

## 边界
- 只支持 EEVEE，Cycles 里不出卡通明暗。
- 每盏灯各有自己的明暗分界、投影和高光。主光决定亮部颜色，其他灯主要照亮暗部，用 `Fill` 调强弱，0 为不受影响。
- 旧版做的卡通材质重跑一次 `toon_apply` 就换成新的着色。
- `toon_lines` 只画网格，默认跳过眼睛和眉毛。
- 曲线和文字能换材质；描边、透刘海、毛发要先转成网格。
- 之后再加的修改器（骨骼、细分）会自动排在描边前面。
- `lookdev.toon_remove` 随时换回原材质；不写物体名时连主光、背景、后处理一起还原。
