# 修形

成品不重做，改动写成时间线，一条一条叠上去（规则见 `src/mrelay/asset/aims.py`）。

```
python tools/retouch/retouch.py build                                   编译一次相机（要 Go）
python tools/retouch/retouch.py 时间线.json 名字 头 0,71                放一遍，出图
python tools/retouch/retouch.py 时间线.json x 头 0 试.json              只推演几种下一步，不动模型
python tools/retouch/retouch.py worlds 世界.json 头 0,71 甲,乙,丙       几个世界并排，报出它们在哪里分歧
```

在放着 `稿.json` 的文件夹里跑，Python 要有 bpy、numpy、scipy、Pillow。`稿.json` 写原画和模型怎么对上：

```json
{"start": "起点.blend", "drawing": "原画.png", "scale": 640, "back": 44, "floor": 731, "level": 389, "tilt": -3.35,
 "views": [{"turn": 0, "x": 271}, {"turn": 71, "x": 731}],
 "frames": {"头": {"box": [-125, 12, 128, 272], "scale": 4}},
 "mind": [{"name": "她的左眼", "turn": 0, "box": [18, 182, 96, 246]}]}
```

`scale` 一米几个像素，`back` 转轴往后多少，`floor` 脚底，`level` 镜头正对的高度，`x` 每个图里人的中线。框都从中线和画的顶边量起，单位是画里的像素。

出两张图：
- `图/名字.png` 整体：原画、上色、灰模、两张叠在一起，同一把尺子。
- `图/名字_细看.png` 细看：先粗看一遍，挑出和原画差得最多的三处，再加上 `mind` 里一直要看的，单独重新拍，一个画里的像素给 8 到 10 个像素。不是把图放大，是重新渲染；原画没有更多细节，只能放大。

## 平行世界

改的那一步就是岔路口，几种改法都留着，各算各的，不用只押一种：

```json
{"甲": {"from": "起点", "after": 0, "edits": ["……"]},
 "乙": {"from": "甲", "after": 1, "edits": ["……"]}}
```

乙从甲的第 1 步之后分出来。改甲的第 1 步，乙自动跟着变。`worlds.graft` 把每件最好的那个世界嫁接成一个新世界，例如头发用乙的、头花用丙的；互相挂着的东西不能拆到两个世界里拿。几个世界一致的地方，说明原画已经定死了；分歧大的地方，说明原画没说清，该去细看。
