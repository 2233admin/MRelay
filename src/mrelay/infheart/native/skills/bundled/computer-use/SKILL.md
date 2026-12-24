---
name: computer-use
description: "根据用户提供的界面状态或截图，制定并检查操作步骤。MRelay 不提供桌面控制。"
license: GPL-3.0-only
metadata:
  display_name: "界面操作核对"
---

<!-- Tripo InfHeartOS src/studio/agent/bundled_skills/computer-use/SKILL.md | MRelay 2026-12-14: localized interface and adapted workflow -->

# 界面操作核对

根据用户提供的界面状态或截图，制定并检查操作步骤。MRelay 不提供桌面控制。

只使用当前会话真实可用且获授权的工具。下文的上游工具名描述操作意图，缺少接口时给出 Blender 手工步骤。不要声称已执行未经核验的操作。

配套资料：references/blender-ui.md。

只处理用户明确提供的界面信息。说明目标窗口、控件名称、预期改变和核验办法。涉及写入时先说明影响；缺少界面证据时标明不确定之处。该技能不启动进程、不安装驱动、不请求系统控制权限。



- Destructive or irreversible UI actions (deleting files, sending messages, submitting forms, closing unsaved documents) require the user's explicit confirmation via the `question` tool first.
- If an unexpected system dialog or permission prompt appears, describe it to the user and ask how to proceed; do not dismiss it blindly.
- Stop after 2 failed attempts at the same interaction and report what you observed instead of retrying indefinitely.
