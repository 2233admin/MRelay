# 参与改进

MRelay 让 AI 在 Blender 里一步步做模型。改进它不一定要写代码：说清哪里不像，也是一种贡献。

## 四种贡献，从易到难

1. **报一个毛病。** 开 issue，附上原图、`asset.walk` 的图、`asset.section` 的截面图，一句话说哪里不对。有 `tries.jsonl` 和回放页更好。只交你有权公开的图。
2. **加一条检查。** 人看得出、工具却放行的毛病，最值得变成检查。
3. **修一个操作，或补一个缺的操作。**
4. **给参考资产。** 网格和贴图要写明作者和许可，只收能再分发的；来源记进 [docs/资产.md](docs/资产.md)。

## 一条检查怎样才收

检查都在 [`src/mrelay/asset/checks.py`](src/mrelay/asset/checks.py) 的一张表里，一条一行。加检查就是加一行，再写量它的函数：

- 量一个说得清的东西，用比例，不用写死的厘米数。
- `good` 至少写两个做得好的模型的实测值，`bad` 至少写一个被退回的。门槛要分得开两边，分不开测试不过。
- 两个好模型只够起步。手上有更多成品就拿来考，把个数和 95% 的成品能过的数值写进 `crowd`。
- `fix` 写怎么改，做模型的 AI 直接照它改。
- 编号定了不再改。改完跑 `python src/mrelay/asset/checks.py` 更新 [检查规范](docs/检查规范.md)。

## 改操作、技能或提示词怎样才收

“我觉得更好”不够，要有对比：

1. 同一个角色、同一个模型、同样的推理强度，用旧的和新的各做一遍。
2. 至少再换一个你没拿来调过的角色，防止只对一个角色好用。
3. PR 里附两边的灰模图、检查表数值、用时，和 `asset.play` 的回放页。做坏的那次也放上来。
4. 新的确实更好才换掉旧的。差不多就留旧的。看起来差不多、分不出来时由人选。

测试角色用仓库里能公开的：DeepSeek 娘、Gemini 娘，或你自己的原创角色。

## 提 PR 之前

```bash
uv run --python 3.13 --with pytest --with pytest-timeout --with numpy pytest tests/unit
uvx ruff check . && uvx ruff format --check .
```

改到 Blender 里的功能，再跑 `tests/blender/` 下对应的文件，要装 `bpy` 5.3。

- 一个 PR 只做一件事，写清改之前和改之后的图或数字。
- 只管 Windows 和 Linux；macOS 的 PR 欢迎，由提的人自己验证。
- `src/mrelay/fitting/` 和它的测试、金标受保护，规则见 [CLAUDE.md](CLAUDE.md)。不要放宽容差，不要跑 `tools/reseal_fitting_guard.py`。
- 借了别人的代码或做法，写明出处和许可。本项目是 GPL-3.0-only。
- 用 AI 写的代码一样收，提的人要自己跑过、看过。
