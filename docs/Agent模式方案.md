# Agent 模式方案

目标：让外部 Agent（Claude Code、Codex 等）通过 MRelay 操作 Blender 时，比直接写 bpy 更准、更少返工，并且能做到制作级（布景、镜头、灯光、外观、交付）。

## 定位

- 官方 Blender MCP 负责文档检索和场景查看，社区 MCP 负责执行任意 bpy。MRelay 不重复造这两样，只做它们缺的：**高层制作操作、观察与验证、检查点回滚、安全边界**。
- 主力 Agent 是外部客户端，通过 MCP 接入。内置的本机 LLM 对话保留为离线兜底，不再作为主线。

## 循环：计划 → 执行 → 观察 → 验证 → 提交或回滚

| 环节 | MRelay 提供 |
|---|---|
| 计划 | `plan.propose`：步骤只能引用已注册的操作 id |
| 执行 | 注册表操作，`actor="mcp"`，路径限制在项目目录内 |
| 观察 | `observe.scene`（结构化场景图：物体、变换、包围盒、材质、灯光、相机、帧范围）、`observe.diff`（相对检查点的增删改）、`observe.render`（指定相机或视角的低分辨率预览图，作为图像返回） |
| 验证 | `verify.*`：可计算的约束先用数学判（不穿地、对齐、落在画框内、曝光范围、命名规范），不能计算的交给 Agent 看图对比参考图 |
| 提交或回滚 | `checkpoint.create` / `checkpoint.restore`；Agent 默认在沙盒场景副本中工作，人工确认后才合并进工作场景 |

## 权限

权限档只作用于外部调用方（MCP 等）。`plan.run_next` 执行的是已由人工批准的计划步骤，走原有的执行路径，不再经过权限档：批准本身就是人工同意。计划中的每一步仍然只能引用 Agent 可见的操作。

| 类别 | Agent 可否直接执行 |
|---|---|
| 可撤销、只改沙盒场景 | 可以 |
| 合并进工作场景、删除数据、覆盖文件 | 需人工确认 |
| 本机回环的生成服务（ComfyUI、本机 LLM） | 可以，记为写文件或只读 |
| 出网、云端发送、自定义工作流（任意节点） | 只限人工 |
| 执行任意 Python | 不提供 |

## 接入方式

Blender 内嵌 MCP 服务（Streamable HTTP），只监听 127.0.0.1，启动时生成随机令牌，并校验 Host 和 Origin，防止浏览器页面通过 DNS 重绑定接入。工具列表由注册表生成；工具描述附带副作用说明（可撤销、写文件、出网）。主线程执行通过 `bpy.app.timers` 排队，不在服务线程里调用 bpy。

## 制作技能

原版的 18 个技能本来就是 Agent Skills 标准格式（一个技能一个文件夹，`SKILL.md` 带 `name`、`description` frontmatter，加 `references/`），继续沿用这个格式，外部 Agent 可以直接加载。

- 技能随工具一起发布（`src/mrelay/agent/skills/`），通过 MCP 暴露，也能一键导出到项目的 `.claude/skills/`，供 Claude Code 等客户端直接使用。
- 18 个内置技能按新的操作重写正文：每个技能写清楚用哪些操作 id、按什么顺序做、用哪些 `observe`/`verify` 来验收。原版里“上游专用工具名、宿主未接入”的说明全部删掉。
- 补充制作级技能：布景与比例、三点布光与 HDRI、外观转台、镜头拆解与运镜、模型落地展示、交付检查。
- 角色、团队、工作流、指令集（`create-role` 等 5 个）保留读写兼容，但不作为 Agent 模式的主线：Agent 的分工按“计划—执行—验证”循环来，需要并行时用多个子 Agent 各自在沙盒场景里干活，而不是模仿人的岗位交接。

## 评测

用 BlenderGym 式的“起始场景 → 目标场景”任务集，对比三种方式：直接 bpy 的 MCP、MRelay 不带验证、MRelay 带验证。记录成功率、调用次数、耗时、返工次数和无关改动（对应 #1 的要求）。没有实测数据的格子留空。

## M7 接口约定（M7a 提供，M7b 使用）

| 操作 id | 参数 | 输出 |
|---|---|---|
| `observe.scene` | `scope`（ALL/SELECTED/COLLECTION）、`collection` | `{objects:[{name,type,parent,location,rotation,scale,bbox_min,bbox_max,materials,visible}], cameras, lights, frame_range, unit_scale}` |
| `observe.diff` | `checkpoint` | `{added, removed, changed:[{name, fields}]}` |
| `observe.render` | `camera`（空为当前视角）、`size`（最长边 128–1024） | `{path}`（项目内 PNG；MCP 以图像返回） |
| `verify.grounded` | `objects`（逗号分隔，空为选区）、`tolerance` | `{ok, failures:[{name, gap}]}` |
| `verify.in_frame` | `camera`、`objects`、`margin` | `{ok, failures}` |
| `verify.no_overlap` | `objects` | `{ok, pairs}` |
| `verify.exposure` | `path`、`low`、`high` | `{ok, clipped_low, clipped_high, mean}` |
| `verify.naming` | `pattern` | `{ok, bad}` |
| `checkpoint.create` | `label` | `{checkpoint}` |
| `checkpoint.restore` | `checkpoint` | `{restored}` |
| `sandbox.open` / `sandbox.merge` / `sandbox.discard` | `name` | `{scene}` |
