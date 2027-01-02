# tools

仓库里直接跑的脚本。标 bpy 的用装了 `bpy` 的 Python，标 Blender 的用 `blender -b --python 脚本 -- 参数`。能力归哪个模块看 [工具底子](../docs/工具底子.md)。

## 子文件夹

| 文件夹 | 做什么 | 怎么跑 |
|---|---|---|
| [gate/](gate/README.md) | 每一版走一次的验收：全部检查、同一套检查片、和上一版比 | `python tools/gate/gate.py 验收.json`（bpy） |
| [rig/](rig/README.md) | 绑定：量关节、上权重、回检、导出游戏资产 | `python tools/rig/rig.py 计划.json`（bpy） |
| [rewire/](rewire/README.md) | 重排布线，查布线匀不匀、发梢收没收窄 | `python tools/rewire/rewire.py 计划.json`（bpy） |
| [retouch/](retouch/README.md) | 成品上按时间线修形 | `python tools/retouch/retouch.py 时间线.json 名字 头 0,71`（bpy） |
| [showcase/](showcase/README.md) | 成品出展示片 | `python tools/showcase/show.py 配置.json` |
| [worker/](worker/README.md) | 派活给写代码的模型，先自检再开工 | `python tools/worker/worker.py run 文件夹` |
| [local_services/](local_services/README.md) | 起停本机的模型服务（Windows） | 在该目录里 `.\services.ps1 -Action Status` |

## 接 Agent 和 Blender

| 脚本 | 做什么 | 怎么跑 |
|---|---|---|
| `headless.py` | 无窗口的 Blender 给外部 Agent 用 | Blender：`headless.py -- --project 目录 [--allow-edits]` |
| `steps.py` | 不开窗口，一串操作挨个跑完再存 | `python tools/steps.py 步骤.json --file 进.blend --save 出.blend` |
| `live_review.py` | 连到一个开着的 Blender 取图和数据 | `python tools/live_review.py --pid 进程号 --out 新文件夹` |
| `mcp_server.py` | 旧配置用的 MCP 入口，实现在 `src/mrelay/agent/` | 新配置直接指向实现 |
| `MRelay.py` | 不装插件就能导入后端，给测试和工具用 | `import MRelay`，不单独运行 |

## 建角色、查模型

| 脚本 | 做什么 | 怎么跑 |
|---|---|---|
| `build_character.py` | 按一份说明从空场景建角色 | `blender -b --factory-startup --python` 它 `-- 说明 输出` |
| `check_model.py` | 模型过门槛检查，不过退出码 1 | `blender -b 文件.blend --python` 它 `-- --report 报告.json` |
| `hair_gauge.py` | 量任意几个角色的头发 | `python tools/hair_gauge.py a.blend b.blend`（bpy） |
| `cheeks.py` | 从标准素体生成 `asset.fill` 用的脸颊数据 | `python tools/cheeks.py`（bpy） |
| `take_apart.py` | 用生图工具把立绘拆成一层层透明图 | `python tools/take_apart.py 表.json 文件夹 [名字]` |
| `pmx_build.py` | `.pmx` 角色搬进 Blender，换上卡通材质 | Blender：`pmx_build.py -- 角色.pmx --save 角色.blend` |
| `unity_unpack.py` | 解开场景模组成一个文件夹 | `python tools/unity_unpack.py 模组.zipmod 输出目录` |
| `unity_build.py` | 用上一步的文件夹搭场景 | Blender：`unity_build.py -- 文件夹 --save 场景.blend` |
| `scene_cast.py` | 把角色站进场景，用场景的光 | Blender：`scene_cast.py -- 场景.blend --cast 角色.blend 1.5,2 30` |
| `study_reference.py` | 开着窗口研究参考模型 | `blender --factory-startup --python` 它 `-- 研究.json 新.blend` |
| `figure_look.py` | 卡通角色除材质外还要的灯和环境 | 供别的脚本导入 |

## 渲染测试场景

都是 `python tools/脚本 --out 目录`（bpy）。

| 脚本 | 做什么 |
|---|---|
| `cel_balls.py` | 赛璐璐的球和盒子，逐项关掉对比 |
| `pencil_balls.py` | 线条测试场景 |
| `material_balls.py` | 每个材质设置一个球 |
| `painted_cottage.py` | 手绘背景测试：花田小屋 |
| `photo_shots.py` | 景深、柔光、胶片这些摄影效果 |
| `line_motion.py` | 两段手绘线条的短动画 |
| `eye_shots.py` | 平面片上做出有深度的眼睛 |

## 构建、维护、计时

| 脚本 | 做什么 | 怎么跑 |
|---|---|---|
| `build_rust.py` | 编 `rust/` 放进插件 | `python tools/build_rust.py` |
| `build_openriglogic.py` | 编 OpenRigLogic 的 wheel | `python tools/build_openriglogic.py` |
| `restore_assets.py` | 从装好的 Studio 或扩展包补回缺的素材 | `python tools/restore_assets.py 路径` |
| `external.py` | 看外部的库和模型有哪些，按需下载 | `python tools/external.py [--fetch 名字]` |
| `vision_times.py` | 量每个通用工具花多久 | `python tools/vision_times.py` |
| `eye_speed.py` | 量分层眼睛在视口里放得多快 | `python tools/eye_speed.py --make 目录`，再 `--play 目录` |
| `reseal_fitting_guard.py` | 重新封拟合代码的指纹；只有维护者书面要求才跑（见根目录 `CLAUDE.md`） | 不要自己跑 |
