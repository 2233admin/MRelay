# 绑定

做完的角色进去，量关节、装骨架、上权重、回检，再导出游戏能用的 FBX 和 GLB。

```bash
python tools/rig/rig.py 计划.json                 量关节、装骨架、上权重、配控制器，存到 out
python tools/rig/check.py 绑.blend [素体]          回检，有一样不过就报错退出
python tools/rig/pose.py 绑.blend 姿势.json 文件夹  摆几个姿势，各存一个 .blend
python tools/rig/pack.py 计划.json                并件、烘图、加表情、出三级面数，导出到 game.folder
python tools/rig/verify.py 文件夹 [图名]           把 LOD0 读回来核对；给了图名就再拍一组图
```

Python 要有 `bpy`、`numpy`。计划里的相对路径从运行命令的地方算。身体要是一张连着的网，T 或 A 姿，脚朝下，脸朝 -Y。

```json
{"model": "角色.blend", "out": "绑.blend", "body": "素体",
 "swing": [{"name": "hair", "parts": ["发束"], "bones": 4, "on": "head", "down": true}],
 "skirt": {"parts": ["裙"], "chains": 12, "bones": 3},
 "stiff": ["发饰", "扣"], "whole": ["发饰"], "only": {"袖": ["upperarm", "lowerarm"]}, "calm": 8,
 "game": {"folder": "交付", "meshes": {"Body": ["素体"], "Face": ["眼", "睫", "眉", "齿"], "Hair": ["发"]},
          "rest": "Cloth",
          "face": {"roles": {"Eye": ["眼珠"], "Lash": ["上睫"], "Brow": ["眉"]}, "mouth": "口腔"},
          "finer": ["脸"], "most": {"Hair": 20000}, "texture": 4096, "lods": [0.5, 0.25]}}
```

件名按“名字里有这几个字”匹配，只有 `body` 要写全名。渲染里隐藏的件不管。

| 字段 | 意思 |
|---|---|
| `model` / `out` | 读哪个成品，绑好的存哪里 |
| `body` | 身体那一件；关节和热力权重都从它来 |
| `swing` | 会甩的东西，每一块给一条骨链：`name` 骨头名开头，`parts` 哪些件，`bones` 几节，`on` 长在哪根骨头上，`down` 根在上梢在下（默认是） |
| `skirt` | 裙子：绕一圈 `chains` 条链，每条 `bones` 节，挂在 `pelvis` 上 |
| `stiff` | 硬的件（必填，没有就写 `[]`）：每一块整块跟着挂着的那一处 |
| `whole` | `stiff` 里整件当一块、不按不相连的小块分的 |
| `only` | 这件只向主要跟着这些骨头（名字开头）的皮肤借权重 |
| `calm` | 衣服借来的权重沿网抹几遍，默认 8 |
| `game` | 只有 `pack.py` 用：`folder` 出到哪；`meshes` 并成哪几件，对不上的归 `rest`；`face.roles` 五官各是哪些件（`Eye` 必填，另有 `Lash`、`LashLow`、`Crease`、`TeethLower`、`Brow`）；`face.mouth` 口腔材质名；`finer` 多留一级细分；`most` 某一类的面数上限；`texture` 图的边长；`lods` 后两级的面数比例 |

表情只写在叫 `Body`、`Face` 的两件上，所以 `meshes` 用这两个名字；`Body`、`Face`、`Hair` 之外的算衣服，盖住的皮肤会删掉。

## 两副骨架

- `骨架`：游戏骨架，Unreal 人台命名。权重在它上面，导出的只有它。头发和裙子的链也在上面，留给引擎的物理。
- `控制器`：Rigify 生成的，手脚有 IK，只留在 `.blend` 里。游戏骨架靠约束跟着它。

`pose.py` 转的是游戏骨架。姿势写法，角度绕世界的 X、Y、Z，骨头名可以带 `*`：

```json
{"举手": {"upperarm_l": [0, -60, 0], "skirt_*_0": [10, 0, 0]}}
```

已知问题：转控制器时，游戏骨架的子骨头会在父骨头的转动上再叠一次，和控制器对不上。修好前摆姿势用 `pose.py`。

## check.py 量什么

弯九个平常姿势（抬手、弯肘、握拳、抬腿、弯膝、弯腰、转头、低头等），结果另存 `绑_检查.json`。素体不叫 `素体` 就把名字写在第二个参数。

| 报什么 | 门槛 | 怎么改 |
|---|---|---|
| 权重加起来不是 1，或一个点超过 4 根骨头 | 差 0.01 | 在 `.blend` 里手改过权重的话重跑 `rig.py` |
| 关节露在身体外面 | 肩、肘、腕、胯、膝、踝、脖子、胸 | 查素体是不是一张连着的网、T 或 A 姿、脸朝 -Y |
| 左右关节不对称 | 身高的 0.4% | 同上，别手挪单边关节 |
| 边被拉长到 1.6 倍以上 | 超过这件 2% 的边 | 硬件放进 `stiff`；袖子一类写 `only`；会甩的写进 `swing`；台阶状就加大 `calm` |
| 新穿进身体的点 | 超过 2%（有自己骨链的件不算） | 同上，用 `only` 限住借权重的范围 |

过了还要看姿势图。
