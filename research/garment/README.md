# 看图出板片，做出衣服

对应 [#65](https://github.com/2233admin/MRelay/issues/65)。Agent 看图写出二维板片，MRelay 的 `tailor.*` 负责裁、缝、上身、解算、检查。

![女仆装](maid/result.png)

## 流程

按真实服装制版的顺序走：量体 → 原型 → 变化 → 质检 → 纸样 → 上身 → 细化 → 烘焙。交给另一个 Agent 做时，把 [交接.md](交接.md) 给它，里面有每一步的命令、验收标准和常见毛病。

1. `tailor.body`：出一个真实的成年人体（MPFB），胸、腰、臀、高矮可调。也可以用自己的网格。
2. `tailor.measure`：像用软尺一样量，返回的 `size` 就是制版用的尺寸卡：胸、下胸、腰、臀、背长、前长、胸点距、臂长、上臂围、腕围。做 cosplay 时，把真人的尺寸填进同样的字段。
3. **看图写制版步骤**。先读 `tailor.steps`，它是制版说明书。版图 JSON 里写 `"size"` 和 `"draft"`：先出原型（上衣、裙、袖），再转省、切公主线、剪开展开、打褶、对折裁。不凭空画曲线。围兜、领子、蝴蝶结这类零件，可以在 `pieces` 里直接写轮廓。
4. `tailor.sheet`：画出 SVG 版图，相缝的边同色；同时做纸样质检：相缝的两边一样长吗、省的两条腿一样长吗、缝合后领口和下摆会不会出尖角。
5. `tailor.paper`：出可以照着裁的真实纸样：缝份、对位刀口、缝合编号、省、布纹线、裁几片、要多少布。输出 1:1 的 SVG 和 PDF、家用打印机拼页的 A4 PDF、给服装 CAD 用的 DXF（AAMA/ASTM 图层）。
6. `tailor.dress`：裁成网格，缝合，摆到身上，存 `dressed.blend`。起始有相交、有布拉得太长，会指出是哪几块。缝线把身体左右接反了也会点名。两边等长的缝合拢后焊成一块布，不会被重裙子扯开；抽褶的缝仍用缝线拉。
7. `tailor.solve`：另开一个 Blender 用显卡解算，布停稳了才结束：99% 的点每秒走不到 5 毫米，剩下的路不到 3 毫米。`tailor.status` 看进度，到时间还没停稳会说明。
8. `tailor.check`：打开 `solved.blend` 后检查：相交的面、相交是否在缝边、哪条缝没合拢。**缝没合拢先怀疑版型**：多半是那里的布不够，回第 3 步改尺寸或松量，不要去调解算。
9. `tailor.refine`：逐级细化。打开停稳的 `solved.blend`，换个新名字、给更小的 `detail`（1 → 0.5 → 0.35），同一套板片按更密的网格重裁，照原样挂回去，再 `tailor.solve`。大形不变，长出细褶；上一级的文件原样留着，不满意就退回去。布可以写 `"fine": {"bend": 2}`：大形用硬一点的布定，细级换成软布出褶。
10. `tailor.bake`：把最细一级的褶皱烘成贴图，贴到面少的网格上。**板片就是 UV**，不用另外展开。出法线、高度、凹处阴影三张图，还有 `guide.svg`：照着它在每块板片上画花纹、印花，再用 `color` 贴回去。
11. `tailor.finish`：版型对了再加厚度、明线、扣子。布纹按真实纱线粗细织（`thread` 毫米、`twill` 斜纹），跟着裁片的布纹方向走。

先只看版型和比例，对着原图改 JSON 再来一遍。重来前先打开只有人体的那个文件（或删掉场景里的板片），`tailor.dress` 不覆盖同名物体。

## 制版规则写在哪

`blocks.py` 是原型的公式，`draft.py` 是变化的手法，`paper.py` 是纸样和质检。

- 上衣：文化式原型（1999 版）的公式。
- 胸大骨架小的人：公式默认 B 罩杯。按下胸围推出骨架，后背、肩、袖窿按骨架打，胸部另外加量，胸省跟着变大（丰胸加量，FBA）。
- 侧缝从腰侧中点往上走，前后胸围分别给。
- 袖窿一圈至少比上臂围大 13.5 厘米，不够就把袖窿底往下挖；袖肥至少比上臂围大 4.5 厘米，不够就降袖山；手臂垂着时袖山要够高（全袖窿的三成），太低肩头就合不上缝
- 肩宽、胸廓窄的人：后背、前胸、领宽按量出来的肩背宽（`back width`）打，不只看胸围。
- 衬衫领：领座长等于领围，后面高 3 厘米，前端起翘 1.2 厘米；翻领片比领座多 1.5 厘米，外口比领围长，才翻得下来。领座、翻领、袖口都粘衬。
- 袖山弧线比袖窿长出设定的吃势，一般 2% 到 6%。

和 Marvelous Designer 的能力对照见 [能力对照.md](能力对照.md)。

## 要装的

- [ZOZO's Contact Solver](https://github.com/st-tech/ppf-contact-solver) 的 Blender 插件（装在 `user_default` 仓库）和同版本的解算器包，解压后把文件夹填给 `tailor.solve` 的 `solver`。在 2026-12-30 版、Blender 5.3.1、Windows、RTX 4070 Ti 上测过。
- [MPFB](https://extensions.blender.org/add-ons/mpfb/)（MakeHuman 的 Blender 插件，GPL-3.0-or-later，生成的人体是 CC0）：`tailor.body` 要用，试过 2.0.18。
- 都不随 MRelay 分发。不填 `body` 时，用解算器插件示例里的橱窗人台。

要衣服跟着动作飘，另外装 [Newton](https://github.com/newton-physics/newton)（要英伟达显卡，驱动 580 以上），装在单独的 Python 里，不进 Blender：

```
uv venv --python 3.13 D:/tools/newton/env
uv pip install --python D:/tools/newton/env/Scripts/python.exe newton==1.9.0
```

再把这个 `python.exe` 的完整路径填进 MRelay 偏好设置的外部程序，不登记不会启动。第一次运行要编译显卡程序，会多等一会儿。

## 打版经验

- 贴身的先穿（第一个 stage），外面的都松着摆，解算时缝线会拉合。蓬的袖子也算外面的。
- 两层布不要缝在同一条边上：给里层加一条 `lines`，外层缝在那条线上。蝴蝶结就是这样捏出来的。
- 荷叶边用 `follow`：给出跟着哪条边、几个波。一个波至少要 5 格网格，太密会被解算器拒绝。
- 花边可以只跟一条边的一段：`"on": ["Front *.armhole[0.5:1]"]`。
- 裙子用扇形（`sector`），180 度两片拼成整圆裙，平着摆在腰上，让它自己落下来。要撑开就把 `bend` 加大。

- **先查真的再画**。蝴蝶结第一版是一层布捏出来的，没有布条也没有里衬，所以假。真的是双层布环、中间压凹、另缝一条布箍紧。查来的尺寸都在 `norms.py`，每个数带网页，`tailor.norms` 会拿版图去比。
- **一层一层穿**，这是 Marvelous Designer 的核心做法。同一件女仆装，一次穿完会互相压皱，还会让解算中断；分三层后每层零穿插，裙子和围裙都平整。写 `layers`，用 `tailor.layer`。
- **先粗后细**。`detail` 1.3 加 `strengthen` 2 定大形，第一层从 220 秒降到 60 秒以内。
- **百褶要一开始就折好**。平着的布解不出褶。按瓦片式叠着摆，几层布在几何上不会相碰。
- **换一件没调过的衣服验收**：[school/](school/) 是这样来的，第一次就暴露出工具不会做百褶。

- **站在骨盆上看布**（`motion.py`）。转身时手腕每秒走好几米，直接算要极小的步长。把整个身体的转动换成惯性力，布和皮肤就几乎不动了。骨盆的位置只认身体不动的部分，不然一抬腿整个视角都跟着晃。
- **用 Newton 要自己写身体的位置**。它的 `particle_target_q` 默认是起始姿势，不写就每一步把身体放回去，布会从腿里穿过去，而且不报错。
- **布的 `density` 是相对值**，1 等于每平方米 0.2 公斤。当成 1 公斤的话布重五倍，什么都往下坠。

## 早先的上衣

![上衣](result.png)

第一次验证用的是 `research/q-face/Q.png` 的上衣，版图见 [pattern.png](pattern.png)。当时的脚本已由 `tailor.*` 取代，在提交 `c0b8002` 里。

## 致谢

- ZOZO, Inc. 的 ppf-contact-solver（Apache-2.0）：解算、缝合、贴身摆放、人台。`solve_worker.py` 的步骤顺序参照它的 `debug/solve.py`，裁片网格的做法参照它的衬衫示例。
- [Newton](https://github.com/newton-physics/newton)（Apache-2.0）：衣服跟着动作的解算，用它的 VBD 解算器和 Divide and Truncate 防穿插。`move_worker.py` 只调用它，不带它的代码。
- 上衣原型的公式出自日本文化服装学院 1999 年发表的新文化式原型，代码自己写。
- 写制版部分时读过 [GarmentCode](https://github.com/maria-korosteleva/GarmentCode)（MIT）和 [FreeSewing](https://github.com/freesewing/freesewing)（MIT）的做法，没有拷贝它们的代码。
- DXF 的图层编号照 AAMA/ASTM D6673。
- MakeHuman 社区的 MPFB：示例里的人体。
- 参考图：[TreapGoGo/deepseek-whale-girl](https://github.com/TreapGoGo/deepseek-whale-girl) 的角色设定图（MIT，社区二创，非 DeepSeek 官方）。
