---
name: procedural-assets
description: "做道具、角色、场景资产，并让它能出变体：把做法写成带参数的配方，一次生成一批不同的版本。需要一个以上的游戏资产，或模型以后还会改尺寸和样式时使用。"
license: GPL-3.0-only
metadata:
  display_name: "程序化资产"
---

# 程序化资产

## 分类
| 类别 | 先做什么 | 看什么 |
|---|---|---|
| 道具 | 用 `builtin.run` 搭一件，通过 `model.gate` | 真实尺寸、比例、边缘 |
| 角色 | 按 `character-modeling` 分阶段 | 灰模对照三视图 |
| 场景 | 先有道具配方，再定摆放规则 | 间距、朝向、重复感 |

## 步骤
1. 先做出一件，确认是对的。
2. 找出会变的量：尺寸、比例、数量、边数、颜色。每个量写 `min`、`max`、`default` 或 `choices`。
3. 写死的数字换成以 `=` 开头的表达式，中间量放进 `let`。重复的部分用 `repeat`。
4. `recipe.save` 保存，`recipe.build` 用默认参数重建一次，和原来那件对比。
5. `recipe.variants` 出 9 个以上，看总览图。有坏的就收紧那个参数的范围，或给它加约束，例如 `=min(a, b*0.5)`。

## 照图做
手上有参考图，就先量，别凭眼估。这几条命令什么图、什么模型都行，都不开窗口：
1. `vision.parts` 看图上有几块、各是什么颜色、谁挨着谁。
2. `vision.measure` 量每个高度多宽、左右对不对称。写上 `height`（实际多高），结果里的 `view` 就能直接交给 `model.step` 的 `reference_blockout` 搭大形；先用 `sheet.add_image` 把图载入。
3. 搭好用 `vision.match` 叠回图上，看哪里多了、哪里缺了几个像素，先改差得最多的地方，再叠一次。
4. `vision.cross` 查部件之间谁穿了谁。套在外面的软东西用 `vision.push` 推开，硬的直接移开。

## 交付
不用开 Blender 窗口：`session` 的 `launch` 起一个后台的，做完用 `look` 出一张图给用户。

## 不要
- 每个变体单独建一遍。
- 只改颜色就算变体。
