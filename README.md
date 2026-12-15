# MRelay

Blender 5.3 的 AI 创作工作台。功能与界面来自 InfHeartOS（GPL-3.0-only，整体移植），外加 MRelay 的安全底座和给外部 Agent 用的操作层：默认离线，每次外发先确认并留记录。

## 安装

1. 生成扩展包：`blender --command extension build --source-dir src/mrelay`。
2. Blender 5.3：编辑 → 偏好设置 → 获取扩展 → 右上角菜单 → 从磁盘安装，选中生成的 zip，启用 MRelay。
3. 在 3D 视图用 InfHeartOS 面板或 **Alt+`** 打开工作台。
4. 偏好设置的 **MRelay** 页：项目目录、本机服务端口、外网白名单、Agent 权限、MCP 接入。

平台：Windows x64、macOS 11+ Apple Silicon。Linux 只加载 MRelay 操作层，没有原版工作台界面。

## 联网与数据

- 默认不联网：不检查更新、不拉公告、不上传设备信息、不在云端保留生成图片，问题反馈默认不附带提示词与日志。
- 外网请求须在 Blender 中开启“允许联网”，主机在 MRelay 页的白名单中，且只走 HTTPS。
- 带内容的外网请求（上传图片、提交生成、远程模型对话）须逐次确认，或在 MRelay 页为该主机开启长期许可。
- 所有外发记录在项目的 `.mrelay/egress.jsonl`，可在 MRelay 面板的出网记录里查看。
- Agent 没有 shell、Blender 内 Python、桌面控制和网页工具；它读写文件只限项目目录。

## 外部 Agent

MRelay 在 Blender 内提供只监听本机、带令牌的 MCP 服务。偏好设置 MRelay 页启用后，用面板里的“复制客户端配置”把配置粘贴到 Claude Code 等客户端。说明见 [docs/MCP.md](docs/MCP.md) 与 [docs/Agent模式方案.md](docs/Agent模式方案.md)。

## 文档

- [架构与安全规则](docs/架构.md)
- [功能清单与出网审计](docs/功能完整性对照.md)（明细见 `docs/inventory/`）
- [设计规范](docs/设计规范.md)
- 原版文件出处：`docs/provenance/原包文件索引.csv`

## 开发

```
uv run --python 3.13 --with numpy --with pytest --with pytest-timeout pytest          # 单元测试与边界门
python -m pytest tests/blender                                                          # 需要 bpy 5.3
uvx ruff check . && uvx ruff format --check .
```

许可：GPL-3.0-only，见 `LICENSE` 与 `src/mrelay/infheart/THIRD_PARTY_NOTICES.md`。
