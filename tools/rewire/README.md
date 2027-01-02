# 重排布线

```
python tools/rewire/rewire.py 计划.json
python tools/rewire/rewire.py check 成品.blend 发,刘海        有一件不匀就报错退出
python tools/rewire/rewire.py tips 成品.blend 后发            有一缕梢像手指、不是慢慢收窄的，就报错退出
```

```json
{"net": "线走向对的底模.blend", "shape": "原形.blend", "changed": "改过形状的.blend", "out": "成品.blend",
 "even": ["发", "刘海"], "size": 0.015,
 "swap": [{"from": "眼睛.blend", "parts": ["眼睛", "睫毛"]}],
 "over": [["左短侧发", "后发"], ["右短侧发", "后发"]]}
```

- `even` 名字里有这些字的件重排：整条整条地并线、加线（`src/mrelay/asset/even.py`），线还顺着原来的走向，格子接近正方。
  `shape` 和 `changed` 是同一张网改前改后，新网照改后的形状走；没重排的件也跟着挪。
- `over` 前一件整条边压在后一件外面（`src/mrelay/asset/lap.py`）。
- 不加三角面，细分留给修改器，折边、贴图坐标、材质都带过去。

每件报一行。`还不匀` 就是没过：长宽比中位数要在 2 以内，长条（长宽差四倍）不超过面积的 15%。误差两头都量，
因为只从新网量到旧网的话，整件缩成一根线也报零。数字过了还要看图：灰模、上色、线框都要看。

`python tools/rewire/rewire.py join 拼.json` 从几个成品里各挑最好的零件拼成一个：`{"base": "底.blend", "out": "合.blend", "swap": [{"from": "另一版.blend", "parts": ["刘海"]}]}`。
