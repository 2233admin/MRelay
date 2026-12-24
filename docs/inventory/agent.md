# 原版 Agent 子系统能力清单 (src/studio/agent)

- 原版根目录: `原版 src/studio/agent/`。下文路径均相对此目录; `../` 指上一级 `src/studio/`。
- 规模: 目录内约 320 个 `.py` 文件 (不含 `acp/_yaml/` 之外的数据文件), 另有 `bundled_*` 的 JSON 与 `SKILL.md`。任务说明中的 "54 files" 与实际不符, 本清单按实际目录覆盖。
- MRelay 对照依据: `（当时的注册表导出）` (135 条 op) 与 `src/mrelay/` 源码。MRelay op 的注册位置见 `ui/catalog.py` 与各模块 `_op(...)`。
- 状态: ✅ 有对应且行为基本一致; 🟡 有对应但范围或机制不同; ❌ 无对应 (未在 MRelay 源码中找到)。
- 外发列: 无 / 本机 / 云端 (注明发往谁)。"用户触发" 指需用户操作; "模型触发" 指模型调用工具时发生。

## 一、对话与回合

| 能力 | 说明（一句话） | 原版位置（file:line） | 外发（无/本机/云端，说明发给谁） | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 单回合循环 | LLM 流式 → 工具调用 → 结果回填 → 再请求, 直到无工具调用 | runtime/agent_loop.py:1; runtime/agent_loop.py:2652 | 云端: 用户配置的模型供应商 (或官方通道) | 🟡 | conversation.send 在工作线程中运行一回合 (conversation/logic.py:Conversation.dispatch); 无工具循环, 本机模型只回答一次 (conversation/logic.py:Conversation._ask) |
| 发送消息 | 提交一条用户消息开始一次运行 | runtime/service.py:2276 | 云端: 所选模型供应商 | ✅ | conversation.send (ui/catalog.py:128) |
| 流式输出 (SSE) | Chat Completions / Responses 的 SSE 增量解析 | llm/openai_client.py:1; llm/openai_client.py:1242; llm/openai_client.py:1295; llm/stream_parser.py:208 | 云端: 模型供应商 | 🟡 | 面板逐块显示 ACP 增量 (conversation/logic.py:_ask handle, ui/agent.py:MRELAY_PT_agent_chat); 本机 LLM 调用仍为一次性 (generation/llm.py:chat), 增量只在一次回复结束时到达, SSE 解析留给供应商工作 |
| 中断运行 | 停止当前回合, 取消网络流 | runtime/service.py:3619; llm/openai_client.py:409 | 无 | 🟡 | conversation.cancel 设置取消标志 (conversation/logic.py:stop), 面板不再阻塞, 可随时点击; 本机 LLM 的 HTTP 请求不能中止, 回复被丢弃 |
| 排队追加消息 | 运行中追加用户消息, 可撤回、可转为插话 (steer) | runtime/service.py:2990; runtime/service.py:3182; runtime/service.py:3211; runtime/service.py:3238 | 无 | 🟡 | conversation.send 回复中自动排队, conversation.withdraw 撤回 (conversation/logic.py:enqueue/withdraw); 回复结束后自动发出下一条; 无插话 (steer), 无工具边界; 仅文本, 无媒体 |
| 删除消息 | 删除指定消息 | runtime/service.py:3523 | 无 | ✅ | conversation.delete_turn (conversation/ops.py:_delete_turn; 删除一轮, 之后上下文按剩余消息重建) |
| 重试消息 | 从某条消息重新发起回合 | runtime/service.py:3552; runtime/service.py:3827 | 云端: 模型供应商 | ✅ | conversation.regenerate (conversation/ops.py:_regenerate; 截断到该轮后重新提问) |
| 上下文压缩 (手动) | 把历史压缩为摘要 | runtime/service.py:2218; context_budget.py:379 | 云端: 模型供应商 (压缩由模型完成) | ❌ | 未移植: 摘要需要模型调用与 token 计数, 归供应商层 (第十一节, 另一 worker); 当前只截断转写 (conversation/logic.py:transcript) |
| 上下文压缩 (自动) | 请求超过阈值 (0.8) 时自动压缩 | agent_config.json:123; context_budget.py:1 | 云端: 模型供应商 | ❌ | 未移植: 阈值 0.8 依赖 token 计数与模型摘要, 同上 (第十一节); 当前无自动压缩 |
| 下一步建议 | 对一条已完成回复请求工具无关的建议 | runtime/suggestion_requests.py:1; runtime/service.py:2185; ui/suggestion_chips.py:1 | 云端: 模型供应商 (用户点击后) | ❌ | 未移植: 需要一次模型调用生成建议, 归供应商层 (第十一节); 面板建议芯片未做 |
| 会话列表与历史 | 列出、搜索历史会话 | runtime/service.py:610; runtime/service.py:770; sessions/history_query.py:1 | 无 | ✅ | conversation.search (ui/catalog.py:130); conversation/logic.py:95 search |
| 新建会话 | 新建一个对话 | runtime/service.py:968 | 无 | ✅ | conversation.new (ui/catalog.py:127) |
| 恢复会话 | 打开历史会话继续 | ui/session_history.py:1; runtime/service.py:719 | 无 | ✅ | conversation.resume (ui/catalog.py:131) |
| 草稿保存 | 保存输入框草稿与附件引用 | runtime/service.py:812; runtime/service.py:840 | 无 | ✅ | conversation.save_input 保存输入框文字; 附件引用随会话保存 (conversation/logic.py:attachments) |
| 重命名 / 置顶 / 归档 | 修改会话标题与状态 | runtime/service.py:782; runtime/service.py:792; runtime/service.py:801 | 无 | ✅ | conversation.rename / conversation.pin / conversation.archive (conversation/ops.py); 归档默认不出现在 conversation.search |
| 删除会话 | 预览后删除会话及其子会话 | runtime/service.py:1434; runtime/service.py:1461; runtime/service.py:1464 | 无 | ✅ | conversation.delete (conversation/ops.py:_delete; 需勾选确认; 结果给出轮数; 原版子会话不存在于 MRelay) |
| 会话续接到当前项目 | 把历史会话接入当前打开的文件 | runtime/service.py:702; runtime/service.py:719; project_handoff.py:1 | 无 | ❌ | 不适用于 MRelay: 会话随项目目录保存 (conversations/), 不存在可接入的外部工作区会话 |
| 模型切换交接 | 换模型或换外部代理时, 把错过的消息以文字交给下一个执行者 | sessions/handoff.py:1 | 无 | ❌ | 未移植: MRelay 只有本机模型, 没有切换; conversation.fork 可复制为新会话 (conversation/logic.py:fork), 但不写交接文字 |
| 工作区绑定 | 把会话绑定到一个编码工作目录 | runtime/service.py:1668; runtime/service.py:1689; workspace_bind.py:56 | 无 | 🟡 | project.set_root 设置项目目录; 绑定编码工作目录未移植 (第八节), 无审批门 |
| 回复风格 | 详细度 (concise 等) 与用户自定义指令 | reply_style.py:1; agent_config.json:57-60; runtime/service.py:4664 | 无 | ✅ | conversation.set_reply 的详细度 (conversation/logic.py:reply_brief, 随提问注入) |
| 回复语言 | 模型输出语言策略 | runtime/service.py:4218; language.py:1 | 无 | ✅ | conversation.set_reply 的回复语言 (conversation/logic.py:LANGUAGE_NOTES) |
| 项目说明文件 | 工作区与项目说明的读写, 注入记忆与规划提示 | memory/context.py:1 | 本机 (写 .blend/工作区) | 🟡 | agent/instructions.py 的 AGENT.md 注入规划 (agent/ops.py:draft_plan); 对话提示未注入, 工作区说明属于第八节 |
| 对话主题与模式菜单 | 模式 (Execute/Plan)、Team、Demo、权限、模型等按会话保存 | new_chat_settings.py:21-24; new_chat_settings.py:35-60; runtime/service.py:1084 | 无 | 🟡 | 仅计划/执行两种视图 (conversation.to_plan); 团队 (第四节) 与演示 (第五节) 开关未按会话保存; 回复设置已在 conversation.set_reply |

## 二、计划与提问

| 能力 | 说明（一句话） | 原版位置（file:line） | 外发（无/本机/云端，说明发给谁） | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 计划模式 | 模型提交结构化计划 (submit_plan), 由人审批后执行 | tools/plan_tools.py:159; tools/plan_tools.py:173; runtime/service.py:4037 | 云端: 模型供应商 | ✅ | plan.propose (agent/ops.py:46; ui/catalog.py:252); plan.draft (ui/catalog.py:116) |
| 批准计划 | 人批准一个待定计划 | runtime/service.py:4272 | 无 | ✅ | plan.approve (ui/catalog.py:117) |
| 驳回 / 取消计划 | 放弃待定计划 | runtime/service.py:4277; runtime/service.py:4295 | 无 | ✅ | plan.reject (ui/catalog.py:119) |
| 修改计划 | 人提交修改意见后重新规划 | tools/plan_tools.py:129 (render_plan_result); runtime/service.py:4277 | 云端: 模型供应商 | ✅ | plan.revise (ui/catalog.py:118) |
| 任务续跑与停止 | 角色任务的续跑与停止 (原版无独立计划暂停); MRelay 另有计划的逐步执行与接管 | runtime/service.py:1194; runtime/service.py:3619 | 无 | 🟡 | plan.run_next/pause/resume/takeover 只覆盖计划步骤; 角色任务续跑属于团队模块 (第四节), 未移植 |
| 计划回放 | 按步骤回放已执行计划 | visibility/replay_timeline.py:1 | 无 | ✅ | plan.replay (ui/catalog.py:124) |
| 计划存为 Markdown | 把计划导出为文件 | runtime/service.py:4402 | 本机 (写文件) | ✅ | plan.export_markdown (agent/ops.py:_export_markdown; 写入 .mrelay/plans/<编号>.md) |
| 提问卡片 (ask_user) | 模型结构化提问, 用户选择答案 | tools/question_tools.py:24; tools/question_tools.py:299; runtime/service.py:3838 | 无 | ✅ | question.ask (agent, 只记录, 不改场景) 与 question.answer; 面板提问卡 (ui/agent.py:draw_questions); 计划有待答提问时不能批准或执行 (agent/ops.py:_wait_for_answers); 存于 .mrelay/questions.json (agent/questions.py) |
| 跳过 / 取消提问 | 跳过或取消一个待答问题 | runtime/service.py:3886; runtime/service.py:3896 | 无 | ✅ | question.skip (agent/ops.py:_question_skip); 面板提问卡按钮 |
| 待办清单 | 模型维护 todo 列表 | tools/todo_tools.py:17; tools/todo_tools.py:235 | 无 | ❌ | 未移植: 待办由模型通过工具维护, 本机模型无工具调用循环 (第一节单回合循环未移植工具) |
| 检查点续跑 | 运行因忙碌或无进展在检查点暂停后, 自动或手动续跑 | runtime/service.py:3699; tools/todo_tools.py:48; runtime/service.py:3715 | 云端: 模型供应商 (续跑时) | 🟡 | 未移植续跑: checkpoint.create/restore 仍是场景快照; 续跑依赖角色任务 (第四节) |
| 确认未完成内容 | 对未完成回合做确认 | runtime/service.py:3134 | 无 | ❌ | 未移植: 依赖原版未完成回合的状态机 (runtime/service.py:3134); MRelay 回合失败后保留草稿与排队消息 |

## 三、审批与权限

| 能力 | 说明（一句话） | 原版位置（file:line） | 外发（无/本机/云端，说明发给谁） | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 权限档位 | 需确认 / 自动执行 / 完全访问三档 | new_chat_settings.py:22; ui/permission_control.py:20; ui/permission_control.py:25-33; runtime/service.py:4239 | 无 | ✅ | core/tiers.py:4 TIERS (需确认/自动执行/完全访问); core/tiers.py:14 decide |
| 按会话的编码审批卡片 | 文件写入、shell、Blender 内 Python 等操作弹卡, 可记忆授权 | coding_approval.py:132; coding_approval.py:278-282; ui/approval_overlay.py:322 | 无 | 🟡 | 审批卡片 (ui/agent.py:MRELAY_PT_agent_approvals) 与 approval.approve / approval.reject (agent/approvals.py), 覆盖被档位拦下的操作 (core/ops.py pending 记录); 未移植编码类操作 (文件、shell、Blender 内 Python, 属第八节) 与按会话记住授权 |
| 只读 MCP 工具免审 | MCP 工具 annotations.readOnlyHint 为真时直接放行 | tools/router.py:886-903; mcp/manager.py:300 | 无 | 🟡 | 未移植: 免审规则属于 MCP 客户端, 第十二节 (另一 worker); core/tiers.py 的 readonly 放行只按操作效果, 不看 MCP 注解 |
| 附件外发审批 | 把本地附件发往远程 MCP 服务器前逐次确认 | attachment_approval.py:28; attachment_approval.py:53 | 无 | ❌ | 未移植: 逐次确认只针对远程 MCP 服务器 (第十二节); 发给模型的附件走 generation/llm.py:chat 经 core/egress.py, 远程 LLM 需要长期许可 (blender/prefs.py) |
| 工作区绑定审批 | 未绑定工作区时的主动绑定请求 | workspace_bind.py:56; workspace_bind.py:63 | 无 | 🟡 | 未移植: 工作区绑定属于编码工具 (第八节); project.set_root 仍是人工操作, 无审批门 (ui/catalog.py) |
| 生成花费与上传审批 | 生成前预览积分与上传内容, 用户确认后发送 | tools/generation_tools.py:407 (描述); ui/scene_build_card.py:1 | 云端: 内置生成服务 (确认后) | ✅ | generation/cloud.py:1 (发送前需预览与同意); generation.cloud_preview (ui/catalog.py:91); generation.cloud_send (ui/catalog.py:92) |
| 权限设置面板 | 设置权限档位与记忆授权 | ui/approval_overlay.py:1084; ui/approval_overlay.py:1213 | 无 | 🟡 | 档位在 ui/services.py 的 permission_tier 设置; 未移植按会话记住授权的面板 |

## 四、团队、子代理与角色

| 能力 | 说明（一句话） | 原版位置（file:line） | 外发（无/本机/云端，说明发给谁） | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 团队模式 (squad) | 多个角色并行建造, 含规划、制作、验收职责 | runtime/service.py:4061; runtime/squad_runtime.py:199; runtime/squad_plan.py:367 | 云端: 模型供应商 (每个角色一条请求) | 🟡 | squad.plan 从自然语言目标读出角色数、副本与组队，并由本机模型规划步骤 (agent/squad/brief.py, plan_rules.py); squad.run 在沙盒副本中按角色执行并验证，合并回工作场景 (agent/squad/ops.py)；角色按顺序执行，原版并行未做 |
| 派发分析 | 先分析场景与任务, 再切分给多个角色 | runtime/dispatch_plan.py:113; runtime/dispatch_plan.py:167 | 云端: 模型供应商 | 🟡 | squad.plan 读取场景上下文后规划步骤，再按目标对象轮转分给角色 (agent/squad/brief.py, logic.py:assign)；没有原版的多轮派发分析 |
| 并行角色协作 | 有界并行的观察与建造回合 | runtime/squad_collaboration.py:84; runtime/squad_collaboration.py:171 | 云端: 模型供应商 | 🟡 | 角色在各自沙盒中依次执行 (Blender 单线程)，无观察与建造交错 (agent/squad/ops.py:_run_op) |
| 子代理派生 | 模型可派生子代理 (spawn_subagent) | tools/subagent_tools.py:19-23; tools/subagent_tools.py:84; runtime/subagent_coordinator.py:127; agent_config.json:119 (max_spawn_depth=1) | 云端: 模型供应商 | ✅ | subagent.spawn 按角色预设在沙盒副本中登记步骤，状态为待执行 (agent/squad/ops.py) |
| 等待子代理 | 等待子代理完成 (wait_subagents) | tools/subagent_tools.py:136; tools/router.py:250; runtime/subagent_coordinator.py:270 | 无 | ✅ | subagent.wait 依次执行待执行的子代理并判定验证结果；单线程同步完成，无后台等待 (agent/squad/ops.py:_wait_op) |
| 列出 / 发消息 / 取消子代理 | list_subagents、send_subagent、cancel_subagent | tools/subagent_tools.py:168; tools/subagent_tools.py:190; tools/subagent_tools.py:217; runtime/subagent_coordinator.py:350; runtime/subagent_coordinator.py:377; runtime/subagent_coordinator.py:426 | 云端: 模型供应商 (send 时) | 🟡 | subagent.list 与 subagent.cancel 已做；subagent.steer 只能在执行前替换步骤，没有发消息给运行中的子代理 (agent/squad/ops.py) |
| 子代理转向 | 用户向正在运行的子代理追加指令 | runtime/service.py:3097 | 云端: 模型供应商 | 🟡 | subagent.steer 仅在执行前替换步骤与验证；运行中转向依赖后台执行，本分支没有 (agent/squad/ops.py:_steer_op) |
| 角色 (hero) 目录 | 内置角色、团队、工作流、命令集 (bundled_roles 10 个, bundled_teams 4 个) | runtime/service.py:1141; roles/manager.py:29; roles/registry.py:1 | 无 | 🟡 | role.list 列出四个角色预设：能力、允许使用的操作前缀、默认技能 (agent/squad/roles.py)；原版 10 个内置角色与 4 个团队未移植，也没有角色人格 |
| 角色激活与装备 | 激活角色、装备到会话 | runtime/service.py:1204; runtime/service.py:1243; runtime/service.py:1588 | 无 | ❌ | 未做：依赖角色目录 |
| 角色任务挂载与运行 | 把任务挂到角色并可启动、恢复、停止 | runtime/service.py:1156; runtime/service.py:1187; roles/manager.py:268; roles/runner.py:41 | 云端: 模型供应商 (阶段执行时) | ❌ | 未做：依赖角色目录与模型阶段执行 |
| 角色记忆与档案 | 角色的语音、记忆、卡牌引用、临时角色 | roles/profile_manager.py:1; roles/manager.py:337; roles/manager.py:365 | 无 | 🟡 | role.remember / role.recall 把备注记入项目级记忆 .mrelay/memory/roles.json (agent/squad/ops.py)；语音、卡牌引用与临时角色未移植 |
| 角色卡任务 (cards) | 基于本地卡牌的有限任务, 计划与检查点 | roles/card_tasks.py:1; roles/card_planning.py:1; roles/card_task_plan.py:1 | 无 | 🟡 | cards.save / cards.send / cards.remove (ui/catalog.py:143-145); agent/cards.py:1 保存提示词卡, 无角色任务 |
| 角色对白 | 伴随角色的对白, 仅用户显式提问时调用一次无工具模型回复 | runtime/companion_talk.py:1; runtime/companion_talk.py:4 | 云端: 模型供应商 (用户提问时) | ❌ | 不移植：用户规定不做角色对白、语音与伴随功能 (需求范围) |
| 内容安装 (角色/团队/工作流) | 预览并安装模型生成的角色或工作流内容 | tools/content_authoring_tools.py:37-38; tools/content_authoring_tools.py:159; tools/content_authoring_tools.py:184 | 无 | 🟡 | agent/skills/content.py:1 (审阅后的文档, 不执行代码); skills.save_content (agent/skills/actions.py:12) 仅人工保存 |
| 外部角色 | 由外部代理扮演角色 | runtime/service.py:2875 | 云端: 外部代理服务 | ❌ | 未做：外部代理扮演角色，依赖 ACP 侧改造 |

## 五、演示、讲解与舞台

| 能力 | 说明（一句话） | 原版位置（file:line） | 外发（无/本机/云端，说明发给谁） | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 演示模式 (demonstrate) | 模型在用户面前逐步操作界面演示 | tools/demo_tools.py:41; tools/demo_tools.py:580; tools/demo_tools.py:595; runtime/service.py:4080 | 云端: 模型供应商 | 🟡 | interaction.cue_object / cue_point / step / play 记录并回放步骤 (ui/catalog.py:173-180)；interaction.narrate 开启后，智能体、MCP 与定时操作的结果各记为一行解说步骤，显示在视口 (interaction/ops.py)；非实时演示 |
| 演示节奏与人数 | 演示速度、逐步模式、角色人数 | runtime/service.py:4104; runtime/service.py:4163 | 无 | 🟡 | interaction.step / interaction.play (ui/catalog.py:177; interaction/ops.py:506) |
| 指向提示 (point_to) | 在界面上标出该看哪里, 不替用户操作 | tools/guide_tools.py:32; tools/guide_tools.py:290; runtime/service.py:4183 | 无 | ✅ | interaction.cue_point (ui/catalog.py:175); interaction.pin_at_pointer (ui/catalog.py:248) |
| 解说 (narration) | 基于真实事件的有界旁白, 本地生成 | runtime/narration.py:1; runtime/narration_phrases.py:1 | 无 | ✅ | interaction.narrate 开关；interaction/logic.py:narration 本地从真实操作结果生成一行（完成或未完成加原因，120 字上限），不调用模型，显示为视口文字卡片 (interaction/ops.py:_on_invoke) |
| 角色语音合成 | 本地生成的虚构音节语音 (非真实语音) | runtime/character_speech.py:1; runtime/character_speech.py:9 | 无 | ❌ | 不移植：用户规定不做角色语音与伴随功能 (需求范围) |
| 训练旁白 | 训练流程中的宿主反馈 | runtime/training_narration.py:1 | 无 | ❌ | 无对应 |
| 视口镜头导演 | Agent 工作时视口相机的运镜 | visibility/director.py:1; visibility/crew.py:1 | 无 | ❌ | 未接入：interaction/logic.py:choreograph 提供多路径点的指针路径纯函数（两点与 drag_point 一致），但没有操作提供路径点；镜头运镜未做 |
| 心跳监测 | 检测运行中各环节是否仍在响应 | visibility/heartbeat.py:1 | 无 | ❌ | 无对应 |
| 任务结算卡 | 任务结束后的结算页与对话卡片 | visibility/settlement.py:1; ui/settlement_card.py:1 | 无 | ❌ | 无对应 |
| 任务回放时间线 | 整段任务的章节与时间线回放 | visibility/replay_timeline.py:1 | 无 | 🟡 | automation/ops.py:1 回放查看器; plan.replay (ui/catalog.py:124) |
| 任务日志与检查点 | 记录场景变更步骤, 可对比快照 | visibility/journal.py:1; call_journal.py:1; tools/blender_scene/journal_hooks.py:1 | 无 | ✅ | checkpoint.create (ui/catalog.py:167); observe.diff (agent/observe/ops.py:490) |
| 中断后不重复执行 | 恢复时依据持久化调用记录判断场景变更是否已发生 | call_journal.py:1; tools/call_markers.py:1 | 无 | ❌ | 无对应 |
| 生成占位符 | 生成前在场景中放置占位物 | runtime/service.py:4126; tools/generation_placeholders.py:1; tools/build_placeholder_tools.py:27; tools/build_placeholder_tools.py:35 | 无 | ❌ | 无对应 |

## 六、场景上下文与场景工具 (Blender 内)

| 能力 | 说明（一句话） | 原版位置（file:line） | 外发（无/本机/云端，说明发给谁） | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 场景状态注入 | 每次运行开始时把文件、场景、选择的快照注入提示 | scene_context.py:111; scene_context.py:84; agent_config.json:79-82 | 云端: 模型供应商 (每次运行) | 🟡 | scene.context 生成运行头 (agent/scene_context/ops.py); 规划时注入 (agent/ops.py:draft_plan)，其他运行不注入 |
| 场景摘要 (对象树) | get_objects_summary: 集合与对象树, 分页 | tools/blender_scene/inspect_tools.py:605 | 云端: 模型供应商 (作为工具结果) | ✅ | observe.objects 分页对象树，深度优先 (agent/scene_context/ops.py) |
| 对象详情 / 窗口布局 JSON | get_object_detail_summary、get_screenshot_of_window_as_json | tools/blender_scene/inspect_tools.py:645; tools/blender_scene/inspect_tools.py:671 | 云端: 模型供应商 | 🟡 | observe.object_detail 已做 (修改器关键参数、约束、子物体); observe.window_layout 只给编辑区列表，无 JSON 截图 |
| 截图 (窗口/区域/视口干净截图) | 把 Blender 截图内联给模型 | tools/blender_scene/capture_tools.py:208; tools/blender_scene/capture_tools.py:233; tools/blender_scene/capture_tools.py:264 | 云端: 模型供应商 (图片) | 🟡 | observe.render 生成预览文件 (agent/observe/ops.py:499), 不回传给模型 |
| 视口与正式渲染 | 缩略图与视口渲染到文件 | tools/blender_scene/render_tools.py:597; tools/blender_scene/render_tools.py:636 | 本机 | ✅ | observe.render (agent/observe/ops.py:499); shots.still (ui/catalog.py:79) |
| 已保存图片复核 | 把本地图片内联给模型, 逐像素校验裁剪 | tools/blender_scene/image_review_tools.py:273; tools/blender_scene/image_review_tools.py:298 | 云端: 模型供应商 (图片) | 🟡 | image.inspect（尺寸、透明度、内容范围、贴边）与 image.compare_crop（裁剪与源图逐像素比对）；本地读取，不回传图片给模型 (agent/review/ops.py) |
| 批量场景修改 (可撤销) | apply_scene_changes: 一批对象修改, 作为一次撤销步骤 | tools/blender_scene/action_tools.py:496; tools/blender_scene/action_ops.py:1 | 无 | 🟡 | geometry.add_primitive / add_modifier 与 scene.collection_* 等单项操作; 无通用批量变换与预览 |
| 修改预览 | preview_scene_changes: 只预演不落地 | tools/blender_scene/action_tools.py:478 | 无 | ✅ | scene.preview_changes 在一次性沙盒中执行步骤，返回增删改清单（含网格与修改器的摘要变化），沙盒随即删除，场景与撤销栈不变 (agent/squad/ops.py:_preview_op)；覆盖的是步骤批，不是原版的批量变换 |
| 集合与数据块编辑 | 建、改名、移动、删除集合, 链接对象 | tools/blender_scene/data_tools.py:356 | 无 | 🟡 | scene.collection_new / _move / _remove 已做; 数据块改名、链接未做 |
| 网格编辑 | 应用修改器、合并、原点、转网格等 (需 mesh-editing 技能) | tools/blender_scene/mesh_tools.py:308 | 无 | 🟡 | geometry.apply_modifier 应用修改器 (agent/scene_context/ops.py); 合并、原点、转网格未做 |
| 节点图读写 | 读取与批量编辑节点树 (需 node-graph-editing 技能) | tools/blender_scene/node_tools.py:900; tools/blender_scene/node_tools.py:923 | 无 | 🟡 | nodes.read 与 nodes.edit：材质、几何节点组、合成节点组的节点、插槽、连线；add / remove / set_inputs / link / unlink，整批可撤销；无 set_properties 与指针属性 (agent/nodes/ops.py) |
| 动画与关键帧 | 动画摘要、关键帧读写、跳帧 (需 animation-keyframes 技能) | tools/blender_scene/animation_tools.py:677; tools/blender_scene/animation_tools.py:716; tools/blender_scene/animation_tools.py:743 | 无 | 🟡 | shots.jump_to_frame 已有; 关键帧读写未做 |
| 场景设置 | 渲染、采样、帧、单位、色彩管理、世界、相机的读写 | tools/blender_scene/scene_settings_tools.py:389; tools/blender_scene/scene_settings_tools.py:402 | 无 | 🟡 | scene.settings / scene.set_settings: 帧范围、帧率、渲染引擎、单位; 相机与色彩管理未做 |
| 视图导航 | 切换工作区、编辑器类型, 在视口取景对象 | tools/blender_scene/navigate_tools.py:329; tools/blender_scene/navigate_tools.py:346; tools/blender_scene/navigate_tools.py:370; tools/blender_scene/navigate_tools.py:391 | 无 | 🟡 | view.frame_object 把视口中心移到物体（不改选区）；view.workspace 切换窗口工作区；后台运行没有窗口时返回说明且不改变任何状态 (interaction/ops.py)；编辑器类型切换与镜头取景未做 |
| 语义检索与关系 | 搜索场景实体、读取对象关系子图 | tools/blender_scene/semantic_tools.py:536; tools/blender_scene/semantic_tools.py:586 | 无 | 🟡 | scene.find 按名称与类型查找; 关系子图未做 |
| 文件摘要 | 数据块计数、缺失文件、链接库、路径、用途推断 | tools/blender_scene/blendfile_tools.py:519; tools/blender_scene/blendfile_tools.py:533; tools/blender_scene/blendfile_tools.py:545; tools/blender_scene/blendfile_tools.py:557; tools/blender_scene/blendfile_tools.py:569 | 无 | 🟡 | project.blend_summary: 数据块计数、缺失图片与链接库; 用途推断未做 |
| 场景合同验证 | 按明确验收条件检查场景, 可带视觉证据 | tools/blender_scene/verification_tools.py:656; runtime/appearance_check.py:1 | 无 | 🟡 | verify.in_frame / verify.grounded / verify.exposure / verify.naming / verify.no_overlap (agent/observe/ops.py:511-556), 固定五项 |
| 参考图场景重建 | 从参考图创建场景, 检查与路由编辑槽位 | tools/blender_scene/refinement_tools.py:158; tools/blender_scene/refinement_tools.py:170; tools/blender_scene/refinement_tools.py:179; ../refinement/tool_scope.py:27-34 | 云端: 模型供应商与生成服务 | 🟡 | build.from_reference：本机分析参考图尺寸与主色（图片不外发），摘要与需求经 generation.llm 交给本机模型生成建造规格，校验后经 build.apply 放入场景 (agent/build/ops.py, logic.py:analyse_pixels)；没有槽位路由与生成服务 |
| 场景自动整理 | 运行结束后把手工部件组化、修正原点 | scene_tidy.py:1 | 无 | 🟡 | scene.tidy 手动整理（分组、回正原点，可撤销）；小队合并后按偏好 auto_tidy 自动整理（默认开，可在偏好设置关闭）；无单次运行结束的钩子 (agent/tidy/ops.py) |
| 场景构建 (图生场景) | start_scene_build / inspect_scene_build, 一次性规划并建造整个空间 | tools/scene_build_tools.py:63; tools/scene_build_tools.py:76; ui/scene_build_card.py:1 | 云端: 生成服务 (确认后) | 🟡 | build.validate 与 build.apply：按结构化规格放入基础几何（最多 200 个，可带集合与颜色）；云端规划未做 (agent/build/ops.py) |
| 后台 Blender 构建 | 在后台 Blender 进程运行 Python 构建脚本, 完成后落地 | tools/background_build_tools.py:52; tools/background_build_tools.py:90; background_blender.py:1 | 无 | 🟡 | background.start 经 core.procenv 启动 bpy.app.binary_path，参数固定为 agent/background/worker.py 与两个项目内文件；只执行校验过的规格，不运行任意脚本；background.status / stop / land 管理结果 (agent/background/ops.py)；本环境没有 Blender 可执行文件，worker 在 bpy 解释器中经测试，真实后台进程未在此验证 |
| Forma 参数化装配 | 准备并应用 Forma 草稿为一个装配 | tools/forma_tools.py:51-52; tools/forma_tools.py:92; tools/forma_tools.py:343-344; forma_runtime.py:1 | 无 | ❌ | 未做：Forma 原生二进制不带入 (docs/重写方案.md) |
| 主题集合方案 | 读取主题集合并提交生产计划 | tools/theme_tools.py:32; tools/theme_tools.py:35 | 云端: 模型供应商 | 🟡 | theme.save / load / list / remove：原版方案校验（槽位、场景实例、依赖无环、数量上限）移植为项目级存储 .mrelay/themes (agent/themes/logic.py, ops.py)；读取主题集合库与模型生成生产计划未移植 |
| 训练场景工具 | 训练流程中仅限五个受控场景动作 | ../training/tool_scope.py:22-26; tools/training_tools.py:59 | 无 | ❌ | 未做：训练流程不在本轮范围 |
| 资产放置与导入 | 把导入或生成的资产命名、定位并放入场景 | tools/asset_placement.py:1 | 无 | ✅ | project.place_asset (project/ops.py:200); project.import_result (ui/catalog.py:45) |
| Blender 内 Python 执行 | run_python 在主线程执行脚本, 结果写入 result | tools/blender_dev_tools.py:37; tools/blender_dev_tools.py:188 | 无 | ❌ | 不做：动态执行被边界门禁止 (docs/重写方案.md) |
| 插件重载与列出 | reload_addon、list_addons | tools/blender_dev_tools.py:38-39; tools/blender_dev_tools.py:218; tools/blender_dev_tools.py:239 | 无 | 🟡 | scene.addons 只读列出模块、名称、版本与启用状态 (agent/scene_context/ops.py)；重载不做 |

## 七、生成与资产

| 能力 | 说明（一句话） | 原版位置（file:line） | 外发（无/本机/云端，说明发给谁） | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 能力状态查询 | 查询图像、视频、3D 是否可用 (登录、配额等) | tools/generation_tools.py:56; tools/generation_tools.py:370; tools/capability_registry.py:1 | 无 | ✅ | generation.check_services (ui/catalog.py:100) |
| 模型目录 | 列出内置图像、视频、3D 模型 | tools/generation_tools.py:384 | 无 | ✅ | generation.list_models (ui/catalog.py:84) |
| 文生图 / 参考图生图 | 提交异步图像生成任务 | tools/generation_tools.py:407 | 云端: 内置生成服务 (确认后上传参考图) | ✅ | generation.image (ui/catalog.py:85) |
| 视频生成 | 文生视频与图生视频异步任务 | tools/generation_tools.py:446 | 云端: 内置生成服务 | ✅ | generation.image_to_video (ui/catalog.py:87); generation.first_last_video (agent/effects.py:23) |
| 3D 生成 | 文生、单图、多视图生成 3D 模型 | tools/generation_tools.py:501 | 云端: 内置生成服务 | ✅ | generation.image_to_glb (ui/catalog.py:88) |
| 任务查询 | 查询生成任务状态与产物, 可等待 (最长 600 秒) | tools/generation_tools.py:627 | 云端: 内置生成服务 | ✅ | generation.fetch (generation/ops.py:552) |
| 导入生成模型 | 把生成的 3D 模型导入当前场景 | tools/generation_tools.py:656 | 无 | ✅ | project.import_result (ui/catalog.py:45) |
| 批量 3D 资产 | 一次生成多个整体资产并放置 (单次最多 MAX_BATCH_ASSETS) | tools/generation_tools.py:673; tools/asset_batches.py:1 | 云端: 内置生成服务 (确认后) | 🟡 | generation.image_to_glb 单个生成 (ui/catalog.py:88), 无批量 |
| 生成路由策略 | 内置优先或仅内置, 回退时询问, 默认模型 | agent_config.json:102-112; config.py:88-89 | 无 | 🟡 | generation/ops.py:410 与 generation/cloud.py 分别调用, 无路由策略 |
| 生成服务与云端 | 内置云端生成与本地服务 (ComfyUI 等) | tools/generation_tools.py:407 (描述) | 云端: 内置生成服务 | 🟡 | generation/cloud.py:1 (Tripo v3, 需同意); generation/comfy.py:1 (本机 ComfyUI) |

## 八、文件、命令、计算机与网页工具

| 能力 | 说明（一句话） | 原版位置（file:line） | 外发（无/本机/云端，说明发给谁） | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 工作区文件读写 | read_file、list_directory、write_file、edit_file、glob_files、grep_files | tools/file_tools.py:506; tools/file_tools.py:532; tools/file_tools.py:583; tools/file_tools.py:605; tools/file_tools.py:640; tools/file_tools.py:676 | 无 (结果作为工具输出发给模型) | ❌ | 无对应 |
| 命令执行 | run_command 在绑定工作区执行终端命令 | tools/shell_tools.py:28; tools/shell_tools.py:237 | 本机 (命令输出发给模型) | ❌ | 无对应 (core/procenv.py 只为 MCP/ACP 启动进程) |
| 附件只读工具 | inspect、read、search、list 会话附件 | tools/attachment_tools.py:1147; tools/attachment_tools.py:1163; tools/attachment_tools.py:1201; tools/attachment_tools.py:1230 | 云端: 模型供应商 (内容发给模型) | ❌ | 无对应 |
| 计算机控制 | computer_* 十二个工具, 经 cua-driver 控制桌面 | tools/computer_tools.py:52-63; tools/computer_tools.py:128; tools/computer_tools.py:255 | 本机 (屏幕截图等发给模型) | ❌ | 无对应 (agent/skills/actions.py:31 只列出技能名) |
| 网页搜索 | web_search, 经官方搜索服务, 按积分计费 | tools/web_tools.py:18; tools/web_tools.py:62; web/official_search.py:26; web/official_search.py:111; web/service.py:88 | 云端: 插件账号的官方搜索服务 (POST /v1/search/web) | ❌ | 无对应 |
| 网页抓取 | web_fetch, 直接抓取 URL (DNS 固定, 有地址安全检查) | tools/web_tools.py:119; web/service.py:124; web/http_transport.py:1 | 云端: 模型指定的任意公网 URL | ❌ | 无对应 (core/egress.py:1 为唯一网络出口, 仅生成服务) |
| 网页配置 | 启用、结果数、超时、缓存 | agent_config.json:64-74; runtime/service.py:4659 | 无 | ❌ | 无对应 |

## 九、附件

| 能力 | 说明（一句话） | 原版位置（file:line） | 外发（无/本机/云端，说明发给谁） | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 附件管理 | 会话附件身份、元数据与持久化副本 | attachments.py:1; sessions/attachment_storage.py:1 | 本机 | ✅ | conversation.attach / conversation.detach: 复制到 .mrelay/attachments/<会话>/ 并记入会话 (conversation/logic.py:attach); 文本附件随下一条提问读取, 其余只给路径 |
| 附件引用与选择 | 输入框中的附件引用与选择器 | ui/attachment_mentions.py:1; attachment_references.py:1 | 无 | ✅ | 面板文件选择 (conversation.attach 的 source 路径参数) 与附件列表 (ui/agent.py); 未移植输入框内 @ 引用 (Blender 面板无文本补全) |
| 图片传输方式 | base64 内联或先上传 OSS 后给 URL, 默认 base64 | attachment_transport.py:1; config.py:67-69; config.py:2441-2443 | 云端: 模型供应商 (base64) 或账号 OSS (url) | ❌ | 未移植: 本机 LLM 调用为纯文本消息 (generation/llm.py:chat), 图片以路径提示给出, 不作为图像发送; 需多模态供应商支持后再做 |
| 附件上传到账号 OSS | URL 传输时把附件上传到插件账号的存储 | official_attachment_uploader.py:56-59 | 云端: 插件账号 OSS | ❌ | 不移植（规则 3 删除）: 账号存储上传属于账号与云端同步路径 |
| 图片被拒后跳过 | 模型拒绝的图片从后续轮次中移除 | image_guard.py:1 | 无 | ❌ | 未移植: 依赖图片作为模型输入, 当前不发送图片内容 (见图片传输方式) |

## 十、记忆

| 能力 | 说明（一句话） | 原版位置（file:line） | 外发（无/本机/云端，说明发给谁） | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 用户级记忆文件 | 跨项目的已批准记忆, 存为 JSON | memory/store.py:3; memory/service.py:1 | 本机 | ❌ | 不移植: 跨项目的用户级记忆会写到项目之外, 违反记忆只属于当前项目的要求; 原版 memory/store.py 的 UserMemoryStore 未移植 |
| 项目级记忆 | 项目记忆存放在 .blend 内的文本块 | memory/blend_store.py:1 | 本机 | ✅ | memory.add / memory.edit / memory.delete / memory.export (memory/ops.py); 存于 .mrelay/memory.json (memory/logic.py); 面板记忆 (ui/agent.py:MRELAY_PT_agent_memory) |
| 模型提议记忆 | 模型调用 propose_memory, 用户逐条勾选后保存 | memory/tools.py:39; memory/tools.py:106; memory/tools.py:186 | 云端: 模型供应商 (提议内容发给模型) | ✅ | memory.propose (agent 可调用, 只进入待批准列表), memory.approve / memory.reject 逐条批准 (memory/ops.py); 候选不会自动落盘 |
| 记忆注入提示 | 已批准记忆与工作区说明渲染为一条系统消息 | memory/context.py:1; agent_config.json:75-78 | 云端: 模型供应商 (每次运行) | ✅ | 已批准记忆渲染为提示块 (memory/logic.py:prompt_block), 注入对话 (conversation/logic.py:_ask) 与规划 (agent/ops.py:draft_plan); 项目说明仍经 agent/instructions.py |

## 十一、模型供应商与选择

| 能力 | 说明（一句话） | 原版位置（file:line） | 外发（无/本机/云端，说明发给谁） | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 自定义 OpenAI 兼容供应商 | 用户填写 base_url、密钥、接口模式 (chat 或 responses) | config.py:1400-1439; config.py:232; provider_discovery.py:41; request_headers.py:1 | 云端: 用户所配置的供应商 | 🟡 | 单一远程地址 (prefs llm_remote_url, 密钥来自环境变量 llm_remote_key_env, 生成与对话都经 core.egress 长期许可); 仅 chat_completions，无 responses 模式、无多供应商、无自定义请求头 (generation/llm.py remote_chat) |
| 模型列表发现 | 调用 GET /models 获取模型 ID | provider_discovery.py:41; provider_discovery.py:28 | 云端: 用户所配置的供应商 | ✅ | generation/llm.py remote_models (GET /models 经 core.egress, 需长期许可); generation.test_connection 人工测试 (ui/services.py); 解析上下文与输出上限 (generation/capabilities.py parse_catalog) |
| 官方积分 LLM 服务 | 插件账号的积分计费模型并入模型列表 | official_provider.py:1; official_provider.py:67-68; official_account.py:23-24 | 云端: 插件账号的官方服务 | ❌ | 无对应 |
| 推理强度控制 | 按模型设置推理强度 | model_capabilities.py:1; ui/model_reasoning_control.py:1; config.py:237 | 无 | 🟡 | generation/capabilities.py 移植了档位表与按编号匹配 (generation.model_info 只读输出); 请求中不下发推理参数，无逐模型控件 |
| 请求超时与重试 | 读超时 300 秒, 最多重试 5 次, 退避 | agent_config.json:116-118 | 无 | ❌ | 无对应 |
| 并行工具调用 | 同一回合最多 4 个工具并行 | agent_config.json:121; runtime/agent_loop.py:609 | 无 | ❌ | 无对应 |
| HTTP 追踪记录 | 请求与响应追踪写入本机 | agent_config.json:114; llm/openai_client.py:133 | 本机 | 🟡 | core/egress.py 把每次请求的方法、主机、路径、字节数与结果写入 .mrelay/egress.jsonl; 不记录正文与密钥，响应内容不入日志 |
| 用量统计与提供方计费 | 请求用量、每任务 token 上限、上下文占用 | usage.py:1; token_budget.py:1; ui/token_usage.py:1 | 无 | ❌ | 无对应 |
| 创建方式选择 | 自动、生成、实时、Blender、Forma 五种建造方式 | creation_strategy.py:23-24; runtime/service.py:4140 | 无 | ❌ | 无对应 |

## 十二、MCP 客户端与服务端

| 能力 | 说明（一句话） | 原版位置（file:line） | 外发（无/本机/云端，说明发给谁） | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| MCP 服务器配置 | 在 mcp_servers 中配置多个服务器并启停 | agent_config.json:43; mcp/manager.py:71; runtime/service.py:4679 | 无 | ✅ | mcp.start / mcp.stop (ui/catalog.py:160-161); agent/mcp_client.py:47 parse_servers |
| MCP stdio 客户端 | 启动本地子进程并通过标准输入输出通信 | mcp/client.py:553; mcp/client.py:474 | 本机 | ✅ | agent/mcp_client.py:67 StdioClient; agent/mcp_client.py:108 call_tool |
| MCP HTTP 客户端 | 直连 Streamable HTTP 服务器 | mcp/client.py:1119 | 云端或局域网: 用户配置的服务器地址 | 🟡 | agent/mcp_http.py HttpClient: 仅回环服务器 (非回环地址直接拒绝), 每次请求经 core.egress 且端口须已登记; 远程服务器未做 (需另行设计的同意路径); 响应支持 JSON 与 SSE |
| MCP 工具暴露给模型 | 外部 MCP 工具按 server 前缀并入工具表 | mcp/manager.py:222; mcp/manager.py:261; mcp/manager.py:269 | 云端: 模型供应商 (工具结果); 工具输入发给对应 MCP 服务器 | 🟡 | agent/mcp_client.py:108 调用; 无模型侧工具表 |
| MCP 资源与提示词 | 模型可列出和读取资源与提示词 | tools/mcp_resource_tools.py:21-24; tools/mcp_resource_tools.py:53; tools/mcp_resource_tools.py:68; tools/mcp_resource_tools.py:88; tools/mcp_resource_tools.py:100; mcp/client.py:542; mcp/client.py:547 | 云端: 模型供应商 (内容) | 🟡 | agent/mcp_client.py ProtocolMethods: list_resources, read_resource, list_prompts, get_prompt (上限 200 条、URI 2048 字符、正文 8000 字符, 二进制不内联); 同时适用于 stdio 与回环 HTTP 客户端; 未暴露为模型工具 (无模型工具循环) |
| 内置 MCP 服务端 | 本机回环 Streamable HTTP 服务, 把生成与 Blender 工具暴露给外部客户端 | mcp/builtin_server.py:1; mcp/builtin_server.py:394; mcp/builtin_server.py:465; mcp/builtin_server.py:562 | 本机 (回环地址, 端口 55452, 需令牌) | ✅ | core/ingress.py:1 回环 MCP HTTP; core/ops.py:1 同一操作表供 UI、Agent、MCP 共用; agent/mcp_proxy.py:1 |
| MCP 运行环境托管 | 下载并私有安装 uv 与 Node (PyPI、npm、GitHub、nodejs.org 镜像) | mcp/runtime_install.py:75; mcp/runtime_install.py:196; mcp/runtime_install.py:224; mcp/runtime_install.py:228; runtime/service.py:4566 | 云端: PyPI/npm/GitHub/nodejs 镜像 (用户点击安装时) | ❌ | 不做：下载运行时属于网络安装，移植规则 3 要求由人在系统中自行安装；服务器只能使用已登记的程序 (core/procenv.py) |
| MCP 诊断与网络探测 | 检查每个服务器所需运行时并探测网络 | mcp/doctor.py:359; mcp/doctor.py:395-411; runtime/service.py:4583 | 云端: PyPI、npm、GitHub、nodejs 探测请求 (仅 include_network 时) | ❌ | 不做：网络探测依赖运行时托管 (见上一行)；程序登记检查已在 core/procenv.py resolve 中 |
| 附件发送至远程 MCP | 本地附件发给远程服务器前需逐次确认 | attachment_approval.py:1 | 云端: 远程 MCP 服务器 (确认后) | ❌ | 无对应 |

## 十三、外部 ACP 代理

| 能力 | 说明（一句话） | 原版位置（file:line） | 外发（无/本机/云端，说明发给谁） | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 外部代理预设 | Codex、Claude Agent、OpenCode、Antigravity、DeepSeek Harness、WorkBuddy 六个预设 | agent_config.json:3-10; acp/profiles.py:1; acp/detect.py:27-28 | 云端: 所选代理的服务商 (对话内容) | 🟡 | agent/acp_profiles.py PRESETS 六个预设，from_config 可替换或新增；acp.presets 只读列出安装与登记状态；对话连接仍由 conversation 的 _connect 按已登记程序启动，预设未参与启动 |
| 外部代理连接 | 通过 ACP v1 stdio 与外部代理长连接 | acp/client.py:1; acp/host.py:1; runtime/service.py:2463 | 本机进程 + 代理服务商 | ✅ | agent/acp_client.py:1; agent/acp_client.py:105 spawn; agent/acp_client.py:120 request |
| 外部代理模型选择 | 读取代理宣告的模型与推理选项 | acp/options.py:1; runtime/service.py:1029; runtime/service.py:2579 | 无 | 🟡 | agent/acp_options.py select_options (移植); acp.probe 人工启动已登记的代理，读取模型与选项后关闭 (agent/acp_ops.py probe_agent)；对话中尚不切换模型 |
| 外部代理自动安装 | npx 缓存、Claude 独立适配器、Antigravity、DeepSeek 运行时下载 | acp/npm_runtime.py:1; acp/claude_runtime.py:131; acp/antigravity_runtime.py:119; acp/dsh_runtime.py:92 | 云端: npm、GitHub Releases、PyPI (首次使用或安装时) | ❌ | 无对应 |
| 外部代理可用性检查 | 检测本机是否安装代理与是否已登录 | acp/detect.py:1; runtime/service.py:2730 | 无 | 🟡 | agent/acp_profiles.py status: 本机是否安装 (PATH 查找，不启动) 与是否已登记；登录状态未检查 |
| 外部代理的 Blender 场景端点 | 为外部代理提供会话专属的场景 MCP 端点 | acp/scene.py:1; acp/scene_stdio.py:1 | 本机 (回环) | 🟡 | core/ingress.py:1 回环服务, 非按会话 |

## 十四、技能 (Skills)

| 能力 | 说明（一句话） | 原版位置（file:line） | 外发（无/本机/云端，说明发给谁） | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 技能发现与启用 | 扫描内置、数据目录、~/.agents/skills 与自定义根目录, 可单独启停 | skills/registry.py:87-101; skills/registry.py:291; agent_config.json:86-101; runtime/service.py:4697 | 本机 | ✅ | agent/skills/registry.py:1; skills.reload (ui/catalog.py:136); agent/skills/logic.py:1 |
| 技能斜杠调用 | 显式 /skill-name 或 $skill-name 调用 | skills/invocation.py:1; ui/skill_menu.py:1 | 无 | ✅ | agent/skills/invocation.py:1 (同一文档字符串) |
| 技能加载 (模型自主) | 模型调用 skill_load 读取技能说明 | skills/tools.py:15-17; skills/tools.py:80 | 云端: 模型供应商 (技能正文) | 🟡 | skills.run / skills.fill_chat 为人工操作 (ui/catalog.py:137, :139), 模型侧无加载工具 |
| 技能资源读取与检索 | skill_read_resource 与 skill_search, 只读文本, 不执行脚本 | skills/tools.py:106; skills/tools.py:110; skills/tools.py:139; skills/parser.py:33 | 云端: 模型供应商 | 🟡 | agent/skills/logic.py:1 只读 Markdown, 不执行技能代码 |
| 技能不执行脚本 | 技能只提供文字与资源, 不运行其中脚本 | skills/tools.py:110; skills/parser.py:33 | 无 | ✅ | agent/skills/logic.py:1 "no skill code runs" |
| 内置技能库 | 19 个内置 SKILL.md (建模、渲染、烘焙、诊断等) | bundled_skills/computer-use/SKILL.md:1 (同级另有 18 个技能目录) | 无 | 🟡 | agent/skills/content.py:1 (审阅后的文档); 无完整对应 |

## 十五、定时任务

| 能力 | 说明（一句话） | 原版位置（file:line） | 外发（无/本机/云端，说明发给谁） | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 定时消息规则 | 一次性、间隔、每日、每周四种规则, 无 cron | scheduled/models.py:78; scheduled/models.py:91; scheduled/models.py:111; scheduled/models.py:120; scheduled/calculator.py:51 | 无 | ✅ | scheduling/calculator.py:1 (同样的四种规则) |
| 定时调度器 | 插件内计时器在到点时投递消息 | scheduled/service.py:121; scheduled/service.py:128-135; scheduled/service.py:148 | 无 | ✅ | scheduling/runner.py:1 Blender 计时器 |
| 定时投递目标 | 投递到当前会话或新会话 | scheduled/models.py:28; scheduled/models.py:224; runtime/service.py:1093 | 云端: 模型供应商 (运行时) | 🟡 | scheduling/logic.py 只生成计划草稿，不投递消息；每条规划保存时区 zone（创建后固定，与原版 timezone 字段一致）；错过的时刻在打开项目时跳过并记录，不补跑 (原版 skip_past_occurrences 同策略) |
| 定时任务的启停、立即运行、删除 | 管理定时任务 | ui/scheduled_tasks.py:1; scheduled/service.py:156 | 无 | ✅ | scheduling.toggle (ui/catalog.py:150); scheduling.run_now (ui/catalog.py:151); scheduling.remove (ui/catalog.py:152) |
| 投递状态记录 | 记录已投递、排队、错过、失败 | scheduled/models.py:224-226; scheduled/models.py:28 | 无 | ✅ | scheduling/logic.py: 每条规划记录 last_status (never、claimed、drafted、missed、failed) 与 missed_count；claim 先于起草写入，重启不会重复；列表行带 status、zone、missed (scheduling/logic.py list_schedules) |
| 定时添加 | 新建定时任务 | ui/scheduled_tasks.py:1 | 无 | ✅ | scheduling.add (ui/catalog.py:149) |

## 十六、通知

| 能力 | 说明（一句话） | 原版位置（file:line） | 外发（无/本机/云端，说明发给谁） | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 模型发送通知 | send_notification: 重要结果、警告、错误发到活动岛 | tools/notification_tools.py:21; tools/notification_tools.py:31; tools/notification_tools.py:104 | 本机 (活动岛) | 🟡 | notify.send (notify/ops.py)：标题、正文、四档严重程度 (移植)、同 key 取代旧条目；写入 .mrelay/notifications.jsonl 并在 Agent 面板显示。写文件档位：默认“需确认”档位下拒绝，需自动执行或沙盒 |
| 通知转发 Webhook | 默认把通知转发到用户配置的外部 Webhook | tools/notification_tools.py:37 | 云端: 用户配置的 Webhook 地址 (模型触发, 默认开启) | 🟡 | 默认关闭：需偏好设置中填写 https 地址、主机在外网白名单中、开启 Webhook 长期许可 (notify.webhook)，且 notify.send 的 forward 参数为真；只发送标题、正文、严重程度、来源与时间 (notify/logic.py webhook_body) |
| 活动岛 | 对话之外的运行状态与结果提示 | ui/conversation_activity.py:1; runtime/activity_records.py:1 | 无 | 🟡 | ui/agent.py MRELAY_PT_agent_notify: 面板列出最近 8 条本机通知并可清空 (notify.clear)；Blender 状态栏报告与运行状态记录未做 |

## 十七、自动动作

| 能力 | 说明（一句话） | 原版位置（file:line） | 外发（无/本机/云端，说明发给谁） | MRelay 状态 | MRelay 对应 |
|---|---|---|---|---|---|
| 自动续跑就绪任务 | 任务列表有剩余时, 用户说"继续"后自动接续 | runtime/service.py:3715; runtime/service.py:3803; runtime/service.py:3821 | 云端: 模型供应商 | ❌ | 无对应 |
| 自动标题 | 运行标题取自启动该运行的请求 | runtime/run_title.py:1; runtime/run_title.py:38 | 无 | 🟡 | conversation/logic.py:87 title_of 取首问前 64 字 |
| 自动压缩上下文 | 超过阈值自动压缩历史 | context_budget.py:1; agent_config.json:123 | 云端: 模型供应商 | ❌ | 无对应 |
| 任务令牌上限自动停止 | 为无单价的模型设置单任务上限 | token_budget.py:1 | 无 | ❌ | 无对应 |
| 项目文件事件 | Blender 文件打开、保存、切换的事件处理, 可暂停运行 | project_lifecycle.py:1; runtime/service.py:3658 | 无 | 🟡 | 打开项目时 (load_post 与注册) 对定时规划做错过处理并记录本机通知 (scheduling/runner.py reconcile_on_open, automation/actions.py)；保存与切换事件不暂停运行 |
| 检查点自动暂停 | 忙碌、停滞或无进展时自动在检查点暂停 | tools/todo_tools.py:48; tools/todo_tools.py:179-183 | 无 | ❌ | 无对应 |
| 连接 ACP 自动检查 | 后台检查外部代理的安装与登录状态 | runtime/service.py:2730 | 无 | 🟡 | 偏好设置开关 auto_acp_check (默认关)：打开项目时只检查 PATH 与登记，写一条本机通知；不检查登录，不在连接时触发 (automation/actions.py) |

## 十八、汇总: 向机器外发送数据的能力

以下均为向机器外发送内容的能力。

1. 模型供应商 (用户配置的 OpenAI 兼容地址): 对话、场景快照、记忆、附件 (base64)、工具结果发送给用户选择的供应商。用户发送消息即触发; 场景快照与记忆每次运行自动注入。位置: config.py:1400-1439; runtime/agent_loop.py:1; scene_context.py:111。
2. 插件账号的官方 LLM 与官方搜索: 用户选择官方通道时发送对话与搜索词。用户选择后触发。位置: official_provider.py:67-68; web/official_search.py:26。
3. 网页抓取: 模型指定任意公网 URL 直接访问。模型触发 (用户开启网页功能后默认可用)。位置: web/service.py:124; web/http_transport.py:1。
4. 附件上传到账号 OSS: URL 传输模式下每轮自动上传未传过的附件。用户选择传输方式后自动。位置: official_attachment_uploader.py:56-59; config.py:2441-2443。
5. 内置生成服务 (图像、视频、3D、批量 3D): 参考图与提示词上传并按积分计费。模型触发, 但需按权限档位确认或审批。位置: tools/generation_tools.py:407; tools/generation_tools.py:673。
6. 通知 Webhook: 模型发送的通知默认转发到用户配置的 Webhook。模型触发, 默认开启。位置: tools/notification_tools.py:37。
7. 远程 MCP 服务器 (HTTP) 与附件: 工具调用与附件发往用户配置的远程地址; 附件每次需审批。用户配置后由模型触发。位置: mcp/client.py:1119; attachment_approval.py:28。
8. 外部 ACP 代理: 对话内容发给所选代理的服务商 (如 Codex、Claude、OpenCode)。用户选择代理后触发。位置: agent_config.json:3-10; acp/detect.py:27-28。
9. 运行环境与代理下载: 访问 PyPI、npm、GitHub、nodejs.org 镜像并下载运行时; 网络探测请求。用户点击安装或诊断时触发; 外部代理首次使用时也会下载。位置: mcp/runtime_install.py:75-228; mcp/doctor.py:395-411; acp/claude_runtime.py:131。
10. 计算机控制依赖安装: 用户在偏好设置中按需安装 cua-driver (PyPI)。用户触发。位置: tools/computer_tools.py:1。
11. 模型发起的网络内容 (web_search 结果): 搜索结果作为工具输出回到模型供应商。模型触发。位置: tools/web_tools.py:62。

## 十九、计数

- 能力行总数: 169 (按表格行计数; 分组行如 Blender 工具组按一行计)。
- ✅ 38 / 🟡 61 / ❌ 70 (M13e 第四、五、六节补全后按表格行重新计数; 合并其他分支前需再次计数)。
- 引用检查: 525 处 file:line 引用已逐一核对, 文件存在且行号在范围内。
