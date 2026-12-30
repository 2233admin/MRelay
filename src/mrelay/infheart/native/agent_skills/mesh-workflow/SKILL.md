---
name: mesh-workflow
description: "用 LLM 规划并执行 Blender 建模，按交付对象检查三角面预算、拓扑、UV、材质与蒙皮，针对失败项修复并复检。"
allowed-tools: [mrelay_model_step, mrelay_pipeline_gate, mrelay_production]
license: GPL-3.0-only
metadata:
  display_name: "网格建模与游戏资产预检"
---

# LLM 建模管线

只要求体检时直接检查，不改工程。技能页可检查选中的网格并保存修复清单。制作计划选用此技能时自动启用几何门禁，UV、材质和蒙皮另按约定检查。

## 1. 定义交付条件

参考图转角色先读 references/character.md。按用途确定尺寸、轮廓、预算和必要通道。按当前视图层的精确名称列出交付网格，排除参考物、刀具、预览及绑定辅助对象。对象改名、替换、合并后重查清单。

按依赖安排大形与比例、布尔与过渡面、细节、UV 与材质、绑定、导出副本。每步写明对象、预期变化、检查方法和回退点。可并行规划独立部件，在同一工程内串行修改。

## 2. 每次执行一个有界动作

Studio 先用 mrelay_model_step 查询 {"tool":"boolean","describe":true}，再提交 {"tool":"boolean","params":{"target":"Body","source":"Cutter","mode":"DIFFERENCE"}}。每次写操作走既有授权。失败先读结果，不盲目重试。没有 mrelay_ 工具的外部 Agent 用 MRelay 操作 model.list_steps 查签名，用 model.step 执行，params 写成 JSON 文本，示例如下。在本仓库里写脚本时，把 tools 加入 sys.path，再从 MRelay.automation 导入 modeling_plan as mp，用 mp.step 调用。参阅 references/modeling-tools.md。

~~~json
{"tool": "boolean", "params": "{\"target\": \"Body\", \"source\": \"Cutter\", \"mode\": \"DIFFERENCE\"}"}
~~~

在副本操作，保留刀具。读取 passed、issues、operation，再核对实际切除体积与轮廓。预览后要确认或取消。geometry_checked 为假时仍需几何检查。拓扑变动后重读点、边、面编号。

## 3. 检查、修复、复检

Studio 优先调用只读工具 mrelay_pipeline_gate，传入下方字段。外部 Agent 用 model.gate，字段相同，names 写成 JSON 文本，不接收 max_influences。按项目替换示例参数。角色需要蒙皮时开启 require_rig、require_weights。单个网格必须连通时才开启 require_connected。

~~~json
{"names": ["Body"], "limit_exclusive": 12000, "closed": true, "require_uv": true, "require_materials": true, "require_rig": false, "require_weights": false, "max_influences": 4, "require_connected": false}
~~~

读取返回的 passed、triangles 和 routing。

- 失败或异常时暂停依赖步骤。清单失效先修正调用。若 routing.next 为 repair，按 routing.tasks 的 stage、object、code、samples、fix 做最小修复，参考 mesh-editing。
- 修复后局部检查，再以原条件重查全部交付对象。连续两次无改善就换方法。无安全修复路径则保留可用副本并报告阻塞。禁止放宽预算、漏算对象或关闭必要检查。
- 只有 passed 为真、routing.next 为 accept 且额外验收完成才可交付。按 scene-health-check 核对姿态、表情、动态阴影、导出及重载效果。报告实测值与未验项。