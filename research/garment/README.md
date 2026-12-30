# 看图出板片，做出衣服

对应 [#65](https://github.com/2233admin/MRelay/issues/65)。Agent 看图写出二维板片，MRelay 的 `tailor.*` 负责裁、缝、上身、解算、检查。

![女仆装](maid/result.png)

## 流程

1. `tailor.body`：出一个真实的成年人体（MPFB），胸、腰、臀、高矮可调。也可以用自己的网格。
2. `tailor.measure`：像用软尺一样量身高、胸、腰、臀、颈、手臂和腿，照着这些数打版。
3. **看图写版图**，存成 JSON（例子：[maid/maid.json](maid/maid.json)）：每块板片的外轮廓、用什么布、摆在哪，哪条边缝哪条边，从里到外的穿衣顺序。
4. `tailor.sheet`：检查版图，画出 SVG 版图，相缝的边同色。缝份相差太多会提醒。
5. `tailor.dress`：裁成网格，缝合，摆到身上，存 `dressed.blend`。袖子和袜子沿手臂、腿的实际中线卷，手肘弯着也能穿。起始有相交会指出是哪两块。`detail` 小于 1 网格更细。
6. `tailor.solve`：另开一个 Blender 用显卡解算，布停稳了才结束：99% 的点每秒走不到 5 毫米，剩下的路不到 3 毫米。`tailor.status` 看进度，到时间还没停稳会说明。
7. `tailor.check`：打开 `solved.blend` 后检查：相交的面、相交是否在缝边、哪条缝没合拢。
8. 先只看版型和比例，对着原图改 JSON 再来一遍。重来前先打开只有人体的那个文件（或删掉场景里的板片），`tailor.dress` 不覆盖同名物体。版型对了再用 `tailor.finish` 加厚度、明线、扣子这些配件。

和 Marvelous Designer 的能力对照见 [能力对照.md](能力对照.md)。

## 要装的

- [ZOZO's Contact Solver](https://github.com/st-tech/ppf-contact-solver) 的 Blender 插件（装在 `user_default` 仓库）和同版本的解算器包，解压后把文件夹填给 `tailor.solve` 的 `solver`。在 2026-12-30 版、Blender 5.3.1、Windows、RTX 4070 Ti 上测过。
- [MPFB](https://extensions.blender.org/add-ons/mpfb/)（MakeHuman 的 Blender 插件，GPL-3.0-or-later，生成的人体是 CC0）：`tailor.body` 要用，试过 2.0.18。
- 都不随 MRelay 分发。不填 `body` 时，用解算器插件示例里的橱窗人台。

## 打版经验

- 贴身的先穿（第一个 stage），外面的都松着摆，解算时缝线会拉合。蓬的袖子也算外面的。
- 两层布不要缝在同一条边上：给里层加一条 `lines`，外层缝在那条线上。蝴蝶结就是这样捏出来的。
- 荷叶边用 `follow`：给出跟着哪条边、几个波。一个波至少要 5 格网格，太密会被解算器拒绝。
- 裙子用扇形（`sector`），180 度两片拼成整圆裙，平着摆在腰上，让它自己落下来。要撑开就把 `bend` 加大。

## 早先的上衣

![上衣](result.png)

第一次验证用的是 `research/q-face/Q.png` 的上衣，版图见 [pattern.png](pattern.png)。当时的脚本已由 `tailor.*` 取代，在提交 `c0b8002` 里。

## 致谢

- ZOZO, Inc. 的 ppf-contact-solver（Apache-2.0）：解算、缝合、贴身摆放、人台。`solve_worker.py` 的步骤顺序参照它的 `debug/solve.py`，裁片网格的做法参照它的衬衫示例。
- MakeHuman 社区的 MPFB：示例里的人体。
- 参考图：[TreapGoGo/deepseek-whale-girl](https://github.com/TreapGoGo/deepseek-whale-girl) 的角色设定图（MIT，社区二创，非 DeepSeek 官方）。
