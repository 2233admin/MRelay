---
name: toon-rendering
description: "给角色做日式三渲二：按部位换卡通材质、描边、主光与自阴影、眼睛透刘海、短毛、整帧后处理，并导出 MaterialX 供其他软件使用。用户要赛璐璐、三渲二、NPR、卡通渲染、二次元上色、描边，或要把材质带去别的引擎时使用。"
license: GPL-3.0-only
metadata:
  display_name: "卡通渲染"
---

# 卡通渲染

效果清单参考 [TalosShader](https://github.com/nekochan1122/TalosShader_koikatsu)（nekochan1122，Koikatsu Sunshine 用），供研究学习。节点和参数是 MRelay 自己写的，不含它的着色器、贴图和游戏素材。

## 顺序
1. 结构先确认。上色不能补救形状。
2. `lookdev.toon_apply`（`objects`）：按物体名和材质名认部位，保留原来的底色、贴图、法线和透明。看返回的 `parts` 和 `guessed`，认错的用 `part` 单独重跑。
   - 部位：`skin`、`face`、`hair`、`cloth`、`metal`、`eye`、`brow`。
   - 眼睛、眉毛要是单独的物体，它们不描边。
3. `lookdev.toon_light`：角色正面朝 -Y。主光放斜前上方；`from_light` 可照抄已有的灯。之后直接转这盏灯，材质会跟着变。
4. `lookdev.toon_outline`：调描边，不动材质参数。
   - `width` 是占角色总高的千分比；`taper` 让发梢、指尖收细；`light` 让受光面细、背光面粗；`distance` 让镜头拉远拉近时画面上的粗细不变（角色特写和全身来回切时开到 1）。
   - `paint=true` 建顶点组“描边粗细”，用户在权重绘制里画：1 全宽，0 没有线。嘴角、鼻底、关节这些要断线的地方用它。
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
- 金属：`Metal`、`Specular`；边缘光：`Rim`、`Rim Width`。

## 带去别的软件
`lookdev.toon_export` 写出一个文件夹：
- **look.mtlx**：MaterialX 1.39。卡通着色是用标准节点拼成的 `mrelay_toon`，每个材质另有一份 `_pbr`（OpenPBR）给自己算光照的渲染器用。
- **look.json**：描边、透刘海、毛发、主光、背景、后处理，以及坐标约定（右手、Z 向上、米、线性 Rec.709）。
- `textures/`：用到的贴图。

对方软件要自己给 `shadow`（0 为阴影里，1 为照亮）、`light_direction` 和 `fill_light`（其他灯照到表面的总和），并自己做描边和毛发。天使环的锯齿用的是 MaterialX 自带噪声，边缘形状和 Blender 略有不同。

返回的 `not_exported` 列出由程序节点驱动的输入，这些要先烘焙成贴图再导出。

`lookdev.toon_import`（`file` 指向 **look.json**）按物体名在 Blender 里还原。

## 边界
- 只支持 EEVEE，Cycles 里不出卡通明暗。
- 明暗分界和投影只看主光。其他灯按普通漫反射叠加上去，用 `Fill` 调强弱，0 为不受影响。白色补光太强会冲淡主光的投影。
- 曲线和文字能换材质；描边、透刘海、毛发要先转成网格。
- 之后再加的修改器（骨骼、细分）会自动排在描边前面。
- `lookdev.toon_remove` 随时换回原材质；不写物体名时连主光、背景、后处理一起还原。
