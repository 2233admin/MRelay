# 看图出板片，做出衣服

验证 [#65](https://github.com/2233admin/MRelay/issues/65)：看 `research/q-face/Q.png` 的上衣，写出二维板片，缝合，用布料解算穿到真人比例的人台上。

![结果](result.png)

| 步骤 | 文件 | 用什么 |
|---|---|---|
| 看图写板片：尺寸、曲线、哪条边缝哪条边 | `blouse.py` | 自己写，这是 Agent 的活 |
| 剪成网格、缝合、从里到外上身 | `dress.py` | ZOZO 插件的 `sew_seam`、`arrange_on`，样例里的人台和 `Cut` |
| 显卡解算 | `solve.sh` | ZOZO `ppf-contact-solver`（有限元、不穿插），CUDA |
| 量穿插 | `check.py` | 自己写 |

2026-12-30 实测（RTX 4070 Ti，14 块板片，1.3 万个三角）：上身约 50 秒；解算、取回、保存共 116 秒。布和身体 0 处相交；布和布有 78 对三角相交，都在离板片边 8 毫米以内的缝合处。

## 要装的
Blender 5.3.1；`ppf-contact-solver` 2026-12-30 的 win64 包解到 `$PPF_HOME/solver`，源码克隆到 `$PPF_HOME/src`，插件 zip 装进 Blender。都不进仓库。

## 学到的
- 外层不必摆到位：起始不相交就行，解算时缝线会拉合。里层要先用 `arrange_on`。
- 人台手臂先抬高再穿，腋下才不挤。
- 两层布不要缝在同一条边上，外层缝在里侧 1.2 厘米。
- 抽褶不是每处都有：盖袖底下的袖山是平的，鼓量在肘部。

## 还没做
披肩领后面翘、盖袖乱，要改版；领花、胸前荷叶边、金边没做；没换到 Q 版身体；没转四边低模。

致谢：[ZOZO's Contact Solver](https://github.com/st-tech/ppf-contact-solver)（Apache-2.0；`debug/solve.py` 为 GPL-3.0-or-later）。
